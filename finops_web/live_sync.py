"""Opt-in local synchronization; no external requests during preview or import."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import copy
import json
from pathlib import Path
import os
import re
import secrets
import threading
import time
from urllib.parse import urlsplit
from uuid import UUID

from finops_app.powerbi import PowerBIConfig
from finops_app.selection import canonical_selection, selection_label
from finops_web.simulation import OperationError

CONFIRM = "CONFIRM_LIVE_ATHENA_AND_POWERBI"
VIEWS = ("current_product_view", "current_division_view", "current_service_view")
PRODUCT = "mart_product_cfo_daily_full"
INTERNAL = "mart_division_cfo_daily_full"
TERMINAL = {"completed", "failed", "cancelled", "canceled", "disabled"}
BLOCKING = {"running", "accepted", "partial", "unknown"}


def fail(code, message, status=409):
    return OperationError(status, code, message)


@dataclass(frozen=True)
class Config:
    profile: str
    region: str
    database: str
    workgroup: str
    staging: str
    powerbi: PowerBIConfig

    @classmethod
    def from_env(cls):
        return cls(os.getenv("AWS_PROFILE", "terraform-runner"),
                   os.getenv("AWS_REGION", "us-east-1"),
                   os.getenv("ATHENA_DATABASE", "cfo_finops_db"),
                   os.getenv("ATHENA_WORKGROUP", "primary"),
                   os.getenv("ATHENA_RESULTS_S3", ""), PowerBIConfig.from_env())

    def ready(self):
        try:
            uri = urlsplit(self.staging)
        except ValueError:
            return False
        return (bool(re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", self.database))
                and uri.scheme == "s3" and bool(uri.netloc) and bool(uri.path.strip("/"))
                and not uri.query and not uri.fragment and not uri.username
                and bool(self.region and self.workgroup)
                and self.powerbi.history_ready())


def build_plan(selection, database):
    """Fixed identifiers and canonical values only. Never publishes/deletes S3 data."""
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", database):
        raise ValueError("invalid database")
    s = canonical_selection(selection)
    mode = s["mode"]
    monthly = mode == "months"
    if mode == "days":
        weeks = [s["week"]]
        days = s["day_labels"]
    elif mode == "weeks":
        weeks = s["weeks"]
        days = []
    else:
        weeks = [w for w in range(1, 13) if "ABC"[(w - 1)//4] in s["monthly_block"]]
        days = []
    week_literals = ", ".join(f"'Week {w}'" for w in weeks)
    where = f"week IN ({week_literals})"
    if days:
        where += " AND day IN (" + ", ".join("'" + d + "'" for d in days) + ")"
    expected = {(f"Week {w}", d) for w in weeks for d in days} if days else {(f"Week {w}",) for w in weeks}
    period = ("CASE WHEN week IN ('Week 1','Week 2','Week 3','Week 4') THEN 'Month 1' "
              "WHEN week IN ('Week 5','Week 6','Week 7','Week 8') THEN 'Month 2' "
              "WHEN week IN ('Week 9','Week 10','Week 11','Week 12') THEN 'Month 3' END") if monthly else "week"
    fields = "week, " + (period + " AS month" if monthly else "month")
    projections = "CAST(NULL AS varchar) AS date, CAST(NULL AS varchar) AS day"
    group = "week, " + (period if monthly else "month")
    if mode == "days":
        period = "date"
        projections = "date, day"
        group = "date, day, week, month"
    queries = []
    # Preserve the historical service-view scope: internal for day/week, products for month.
    for view, source, dims in zip(VIEWS, (PRODUCT, INTERNAL, PRODUCT if monthly else INTERNAL),
                                 ("product, division, service", "division, service", "service")):
        sql = f"""CREATE OR REPLACE VIEW {database}.{view} AS
SELECT {period} AS period_value, {projections}, {fields}, {dims},
       SUM(actual_cost_usd) AS actual_cost_usd,
       SUM(allocated_budget_usd) AS allocated_budget_usd,
       SUM(variance_usd) AS variance_usd,
       CASE WHEN SUM(allocated_budget_usd) > 0
            THEN SUM(variance_usd) / SUM(allocated_budget_usd) * 100 ELSE 0 END AS variance_percent
FROM {database}.{source}
WHERE {where}
GROUP BY {group}, {dims}"""
        queries.append((view, sql))
    # Validate each base view SELECT, including dimensions and numeric aggregations,
    # before any CREATE OR REPLACE. Only distinct coverage labels leave Athena.
    checks = [(source, f"SELECT DISTINCT {'week, day' if days else 'week'} FROM ("
                + sql.split(" AS\n", 1)[1] + ") AS coverage")
              for source, (_, sql) in zip((PRODUCT, INTERNAL), queries[:2])]
    return {"selection": s, "label": selection_label(s), "checks": checks,
            "expected": expected, "queries": queries, "service_scope": "products" if monthly else "internal"}


class AWS:
    def __init__(self, config):
        self.config = config
        self.client = None

    def _get_client(self):
        if self.client is None:
            import boto3
            from botocore.config import Config as SDKConfig
            session = boto3.Session(profile_name=self.config.profile or None, region_name=self.config.region)
            self.client = session.client("athena", config=SDKConfig(connect_timeout=10, read_timeout=30,
                                          retries={"total_max_attempts": 1}))
        return self.client

    def query(self, sql, *, read=False):
        client = self._get_client()
        c = self.config
        qid = client.start_query_execution(QueryString=sql,
              QueryExecutionContext={"Database": c.database},
              ResultConfiguration={"OutputLocation": c.staging},
              WorkGroup=c.workgroup)["QueryExecutionId"]
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            state = client.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]["State"]
            if state == "SUCCEEDED":
                if not read:
                    return qid
                result = client.get_query_results(QueryExecutionId=qid, MaxResults=100)
                if result.get("NextToken"):
                    raise RuntimeError("Unexpected preflight result size")
                return {tuple(x.get("VarCharValue", "") for x in row["Data"])
                        for row in result["ResultSet"]["Rows"][1:]}
            if state in {"FAILED", "CANCELLED"}:
                raise RuntimeError("Athena query failed")
            time.sleep(1)
        try:
            client.stop_query_execution(QueryExecutionId=qid)
        except Exception:
            pass
        raise TimeoutError("Athena query not confirmed")


class BI:
    def __init__(self, config, transport=None):
        self.c = config
        if transport is None:
            import requests
            transport = requests
        self.transport = transport
        self.token = None
        self.token_until = 0
        self.url = f"https://api.powerbi.com/v1.0/myorg/groups/{config.workspace_id}/datasets/{config.dataset_id}/refreshes"

    def _headers(self):
        if not self.token or time.monotonic() >= self.token_until:
            r = self.transport.post(f"https://login.microsoftonline.com/{self.c.tenant_id}/oauth2/v2.0/token",
                data={"grant_type": "client_credentials", "client_id": self.c.client_id,
                      "client_secret": self.c.client_secret, "scope": "https://analysis.windows.net/powerbi/api/.default"},
                timeout=30, allow_redirects=False)
            if r.status_code != 200:
                raise RuntimeError("BI authentication failed")
            token = r.json().get("access_token")
            if not isinstance(token, str) or not token or any(x.isspace() for x in token):
                raise RuntimeError("BI token missing")
            self.token = token
            self.token_until = time.monotonic() + 2400
        return {"Authorization": "Bearer " + self.token}

    def history(self):
        r = self.transport.get(self.url, params={"$top": 20}, headers=self._headers(), timeout=30, allow_redirects=False)
        if r.status_code == 429:
            raise fail("rate_limited", "Power BI rate limited; wait and verify history", 429)
        if r.status_code != 200:
            raise RuntimeError("BI history unavailable")
        rows = r.json().get("value")
        if not isinstance(rows, list) or any(not isinstance(x, dict) for x in rows):
            raise RuntimeError("Invalid history")
        return rows

    def trigger(self):
        r = self.transport.post(self.url, headers={**self._headers(), "Content-Type": "application/json"}, timeout=30, allow_redirects=False)
        if r.status_code == 429:
            raise fail("rate_limited", "Power BI rate limited; wait and verify history", 429)
        if r.status_code != 202:
            raise RuntimeError("BI refresh acceptance not confirmed")
        try:
            return str(UUID(r.headers.get("x-ms-request-id", "")))
        except (ValueError, TypeError, AttributeError):
            # Some responses provide no matching ID. Never infer completion from latest row.
            loc = r.headers.get("Location", "")
            if loc.startswith(self.url + "/"):
                try:
                    return str(UUID(loc[len(self.url)+1:]))
                except (ValueError, TypeError):
                    pass
            return None


def _when(row):
    for k in ("endTime", "startTime"):
        try:
            value = datetime.fromisoformat(row.get(k, "").replace("Z", "+00:00"))
            if value.tzinfo:
                return value.timestamp()
        except (ValueError, AttributeError, TypeError):
            pass
    return None


class LiveManager:
    def __init__(self, config, *, aws=None, bi=None, clock=time.time, pending_path=None):
        self.config = config
        self.aws = aws or AWS(config)
        self.bi = bi or BI(config.powerbi)
        self.clock = clock
        self.lock = threading.RLock()
        self.previews = {}
        self.job = None
        self.last_429 = None
        self.pending_path = Path(pending_path) if pending_path else None

    def _blocked(self):
        return ((self.job is not None and self.job["status"] in BLOCKING)
                or (self.pending_path is not None and self.pending_path.exists()))

    def _claim_mutation(self):
        if self.pending_path is None:
            return
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.pending_path.open("x", encoding="utf-8") as f:
                json.dump({"id": self.job["id"], "label": self.job["label"],
                           "status": "mutation_started", "database": self.config.database,
                           "workspace": self.config.powerbi.workspace_id, "dataset": self.config.powerbi.dataset_id,
                           "created_at": datetime.now(timezone.utc).isoformat()}, f)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            raise fail("live_busy", "Pending cloud operation marker exists; reconcile before continuing") from None

    def _record_outcome(self):
        if self.pending_path is None:
            return
        # Marker remains on any uncertain/partial outcome; never remove another job's marker.
        try:
            data = json.loads(self.pending_path.read_text(encoding="utf-8"))
            if data.get("id") != self.job["id"]:
                return
            if self.job["status"] == "completed":
                self.pending_path.unlink()
                return
            data.update({k: self.job[k] for k in ("status", "stage", "completed_views", "refresh_id", "refresh_status")})
            # Replace atomically; original marker stays if this fails.
            tmp = self.pending_path.with_name(self.pending_path.name + "." + secrets.token_hex(8) + ".tmp")
            try:
                with tmp.open("x", encoding="utf-8") as f:
                    json.dump(data, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.pending_path)
            finally:
                tmp.unlink(missing_ok=True)
        except Exception:
            # Do not misreport a provider result or remove an uncertain marker.
            self.job["message"] += " Local pending marker may require manual reconciliation."

    def prepare(self, sid, selection, mode):
        with self.lock:
            if not self.config.ready():
                raise fail("live_unconfigured", "Configure Athena and Power BI before live sync", 503)
            if self._blocked():
                raise fail("live_busy", "Previous live sync needs completion or manual reconciliation")
            if mode not in ("manual", "automatic"):
                raise fail("invalid_mode", "Invalid refresh mode", 422)
            plan = build_plan(selection, self.config.database)
            now = self.clock()
            self.previews = {k:v for k,v in self.previews.items() if v["expires"] > now and v["sid"] != sid}
            if len(self.previews) >= 128:
                raise fail("preview_limit", "Too many pending previews", 429)
            key = secrets.token_urlsafe(24)
            self.previews[key] = {"sid": sid, "plan": plan, "mode": mode, "expires": now+120}
            return {"preview_id": key, "selection": plan["selection"], "label": plan["label"],
                    "mode": mode, "confirmation": CONFIRM, "expires_in_seconds": 120,
                    "athena": {"profile": self.config.profile, "region": self.config.region,
                               "database": self.config.database, "workgroup": self.config.workgroup,
                               "result_location": self.config.staging},
                    "powerbi": {"workspace": self.config.powerbi.workspace_id, "dataset": self.config.powerbi.dataset_id},
                    "service_scope": plan["service_scope"],
                    "preflight_sql": [sql for _, sql in plan["checks"]],
                    "view_sql": [sql for _,sql in plan["queries"]],
                    "warning": "Real AWS queries and shared view replacements, then one Power BI refresh. Costs may apply. View updates are not atomic. Local charts remain CSV data."}

    def _guard(self, mode):
        if self.last_429 is not None and self.clock() - self.last_429 < 1800:
            raise fail("rate_limited", "Power BI cooldown: recent 429", 429)
        rows = self.bi.history()
        if any(str(row.get("status", "")).lower() not in TERMINAL for row in rows):
            raise fail("refresh_running", "Power BI refresh active or status uncertain")
        if mode == "automatic":
            times = [_when(r) for r in rows]
            if any(t is None for t in times):
                raise fail("unknown_history", "Automatic refresh refused: unknown history timestamp")
            ages = [self.clock()-t for t in times]
            if any(age < 1200 for age in ages) or sum(age < 3600 for age in ages) >= 3:
                raise fail("automatic_cooldown", "Automatic refresh cooldown or hourly limit; use manual after reviewing")

    def execute(self, sid, key, confirmation, selection, mode):
        with self.lock:
            if self._blocked():
                raise fail("live_busy", "Previous live sync needs completion or manual reconciliation")
            record = self.previews.get(key)
            if not record or record["sid"] != sid or record["expires"] <= self.clock():
                raise fail("invalid_preview", "Preview expired or not in this session")
            if confirmation != CONFIRM:
                raise fail("confirmation_required", "Explicit live confirmation required", 422)
            if record["plan"]["selection"] != canonical_selection(selection) or record["mode"] != mode:
                raise fail("parameters_changed", "Selection or refresh mode changed")
            del self.previews[key]
            self.previews.clear()
            plan = record["plan"]
            self.job = {"sid": sid, "id": key, "status": "running", "stage": "preflight", "label": plan["label"],
                        "completed_views": [], "refresh_id": None, "refresh_status": None,
                        "message": "Live operation started"}
        # Only one worker; status may be read without holding lock during remote I/O.
        started_mutation = False
        try:
            self._guard(mode)
            for _, sql in plan["checks"]:
                if self.aws.query(sql, read=True) != plan["expected"]:
                    raise fail("coverage_missing", "Selected dates/weeks not fully present in both full marts")
            self._claim_mutation()
            for name, sql in plan["queries"]:
                with self.lock:
                    self.job["stage"] = name
                started_mutation = True
                self.aws.query(sql)
                with self.lock:
                    self.job["completed_views"].append(name)
            self._guard(mode)
            with self.lock:
                self.job["stage"] = "powerbi_refresh"
            rid = self.bi.trigger()
            with self.lock:
                self.job.update(status="accepted" if rid else "unknown", refresh_id=rid,
                                refresh_status="accepted", message="Power BI accepted the refresh; completion not yet verified" if rid
                                else "Power BI accepted the refresh but returned no correlatable request ID; verify manually")
        except Exception as exc:
            with self.lock:
                if isinstance(exc, OperationError) and exc.code == "rate_limited":
                    self.last_429 = self.clock()
                self.job.update(status="partial" if started_mutation else "failed",
                                message=(str(exc) if isinstance(exc, OperationError) else
                                         "External call failed or outcome is uncertain. Inspect AWS/Power BI before retrying."))
        if started_mutation:
            with self.lock:
                self._record_outcome()
        return self.status(sid, key, poll=False)

    def status(self, sid, key, *, poll=True):
        with self.lock:
            if not self.job or self.job["sid"] != sid or self.job["id"] != key:
                raise fail("live_not_found", "No matching live operation", 404)
            job = copy.deepcopy(self.job)
            if not poll or job["status"] != "accepted":
                job.pop("sid", None)
                return job
            try:
                rows = self.bi.history()
                row = next((r for r in rows if str(r.get("requestId", "")).lower() == job["refresh_id"]), None)
                if row:
                    status = str(row.get("status", "")).lower()
                    self.job["refresh_status"] = status if status in TERMINAL or status in {"unknown", "queued", "inprogress", "in_progress"} else "unknown"
                    if status in TERMINAL:
                        self.job["status"] = "completed" if status == "completed" else "partial"
                        self.job["message"] = ("Matching Power BI refresh completed. Report filters and local CSV data are not verified."
                                               if status == "completed" else "Matching Power BI refresh did not complete successfully.")
                        self._record_outcome()
            except Exception as exc:
                if isinstance(exc, OperationError) and exc.code == "rate_limited":
                    self.last_429 = self.clock()
                self.job["message"] = "Refresh accepted; status lookup unavailable. Do not trigger another refresh."
            result = copy.deepcopy(self.job)
            result.pop("sid", None)
            return result
