"""Read-only Power BI adapter using the legacy application's environment names."""
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from uuid import UUID
from typing import Mapping
import os


class PowerBIError(RuntimeError):
    """Sanitized error: never disclose credentials, token or provider body."""


@dataclass(frozen=True)
class PowerBIConfig:
    report_url: str = ""
    tenant_id: str = ""
    client_id: str = ""
    client_secret: str = field(default="", repr=False)
    workspace_id: str = ""
    dataset_id: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        e = os.environ if env is None else env
        return cls(*(e.get(k, "").strip() for k in (
            "POWERBI_REPORT_URL", "TENANT_ID", "CLIENT_ID", "CLIENT_SECRET",
            "WORKSPACE_ID", "DATASET_ID")))

    def history_ready(self):
        try:
            for value in (self.tenant_id, self.client_id, self.workspace_id, self.dataset_id):
                UUID(value)
            return bool(self.client_secret)
        except (ValueError, TypeError, AttributeError):
            return False


class PowerBIConnector:
    def __init__(self, config, transport=None):
        self.config = config
        self.transport = transport

    def report(self):
        url = self.config.report_url
        try:
            u = urlsplit(url)
            if (u.scheme != "https" or u.netloc.lower() != "app.powerbi.com"
                    or not u.path or any(ord(c) < 32 for c in url)):
                raise ValueError
        except ValueError:
            return {"status": "unconfigured", "url": None}
        return {"status": "available", "url": url,
                "period_synchronized": False,
                "note": "Report link only; filters and data freshness are not verified."}

    def check(self):
        return {"report_configured": self.report()["status"] == "available",
                "refresh_history_configured": self.config.history_ready(),
                "mode": "read_only", "network_calls": 0}

    def latest_refresh(self):
        if not self.config.history_ready():
            raise PowerBIError("Power BI refresh-history configuration missing or invalid")
        c = self.config
        try:
            if self.transport is None:
                import requests
                transport = requests
            else:
                transport = self.transport
            r = transport.post(
                f"https://login.microsoftonline.com/{c.tenant_id}/oauth2/v2.0/token",
                data={"grant_type": "client_credentials", "client_id": c.client_id,
                      "client_secret": c.client_secret,
                      "scope": "https://analysis.windows.net/powerbi/api/.default"},
                timeout=30, allow_redirects=False)
            if r.status_code != 200:
                raise PowerBIError(f"Power BI authentication failed (HTTP {r.status_code})")
            token = r.json().get("access_token")
            if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
                raise PowerBIError("Power BI authentication returned no valid token")
            r = transport.get(
                f"https://api.powerbi.com/v1.0/myorg/groups/{c.workspace_id}/datasets/{c.dataset_id}/refreshes",
                params={"$top": 1}, headers={"Authorization": f"Bearer {token}"},
                timeout=30, allow_redirects=False)
            if r.status_code != 200:
                raise PowerBIError(f"Power BI history unavailable (HTTP {r.status_code})")
            rows = r.json()["value"]
            if not isinstance(rows, list):
                raise ValueError
            if not rows:
                return {"status": "no_history", "refresh": None}
            row = rows[0]
            # Allowlist only metadata. Provider error details can contain private information.
            safe = {k: row[k] for k in ("status", "startTime", "endTime", "refreshType")
                    if isinstance(row.get(k), str)}
            return {"status": "retrieved", "refresh": safe,
                    "period_synchronized": False}
        except PowerBIError:
            raise
        except Exception:
            raise PowerBIError("Power BI read failed") from None
