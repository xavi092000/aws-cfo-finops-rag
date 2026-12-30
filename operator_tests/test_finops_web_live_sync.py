from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from uuid import UUID
from finops_app.powerbi import PowerBIConfig
from finops_web.live_sync import Config, LiveManager, build_plan, VIEWS, CONFIRM, BI, fail
from finops_web.simulation import OperationError
from finops_web import server
from fastapi.testclient import TestClient

ID = str(UUID(int=1))
RID = str(UUID(int=3))
SEL = {"mode":"weeks", "weeks":[2,3]}
CONFIG = Config("profile", "us-east-1", "cfo_finops_db", "primary", "s3://bucket/results/",
                PowerBIConfig("", ID, ID, "secret", ID, ID))

class AWSFake:
    def __init__(self):
        self.calls=[]; self.coverage={("Week 2",),("Week 3",)}; self.break_at=None
    def query(self, sql, *, read=False):
        self.calls.append((sql,read))
        if self.break_at == len(self.calls):
            raise RuntimeError("secret provider error")
        return self.coverage if read else "query-id"

class BIFake:
    def __init__(self):
        self.calls=[]; self.rows=[]; self.rid=RID; self.error=None
    def history(self):
        self.calls.append("history"); return self.rows
    def trigger(self):
        self.calls.append("trigger")
        if self.error: raise self.error
        return self.rid

class LiveTests(TestCase):
    def setUp(self):
        self.aws=AWSFake(); self.bi=BIFake(); self.now=100000.
        self.m=LiveManager(CONFIG,aws=self.aws,bi=self.bi,clock=lambda:self.now)
    def prepare(self, mode="manual", sid="s"):
        return self.m.prepare(sid,SEL,mode)
    def execute(self,p, mode="manual",sid="s",confirm=CONFIRM,selection=SEL):
        return self.m.execute(sid,p["preview_id"],confirm,selection,mode)
    def test_preview_no_calls(self):
        p=self.prepare()
        self.assertEqual(len(p["view_sql"]),3)
        self.assertFalse(self.aws.calls or self.bi.calls)
        self.assertNotIn("secret",str(p))
    def test_day_full_marts_no_destructive_rebuild(self):
        p=build_plan({"mode":"days","week":1,"day_labels":["Wednesday","Thursday"]},"cfo_finops_db")
        self.assertEqual(p["expected"],{("Week 1","Wednesday"),("Week 1","Thursday")})
        for _,sql in p["queries"]:
            self.assertIn("_daily_full",sql)
            self.assertIn("'Wednesday', 'Thursday'",sql)
            self.assertNotIn("DROP",sql)
        self.assertEqual(p["service_scope"],"internal")
    def test_month_composite_and_historical_service_scope(self):
        p=build_plan({"mode":"months","monthly_block":"BC"},"cfo_finops_db")
        self.assertEqual(len(p["expected"]),8)
        self.assertNotIn(("Week 4",),p["expected"])
        self.assertEqual(p["service_scope"],"products")
        self.assertIn("mart_product_cfo_daily_full",p["queries"][2][1])
    def test_bad_db(self):
        with self.assertRaises(ValueError): build_plan(SEL,"bad;drop")
    def test_confirmation_binding(self):
        p=self.prepare()
        for kwargs in ({"confirm":"no"},{"sid":"other"},{"mode":"automatic"},{"selection":{"mode":"weeks","weeks":[4]}}):
            with self.assertRaises(OperationError): self.execute(p,**kwargs)
        self.assertFalse(self.aws.calls or self.bi.calls)
    def test_expiry(self):
        p=self.prepare(); self.now+=121
        with self.assertRaises(OperationError): self.execute(p)
        self.assertFalse(self.aws.calls or self.bi.calls)
    def test_happy_path_and_exact_refresh_match(self):
        p=self.prepare(); out=self.execute(p)
        self.assertEqual(out["status"],"accepted")
        self.assertEqual(out["completed_views"],list(VIEWS))
        self.assertEqual([x[1] for x in self.aws.calls],[True,True,False,False,False])
        self.assertEqual(self.bi.calls,["history","history","trigger"])
        self.bi.rows=[{"requestId":ID,"status":"Completed"}]
        self.assertEqual(self.m.status("s",p["preview_id"])["status"],"accepted")
        self.bi.rows.append({"requestId":RID,"status":"Completed"})
        self.assertEqual(self.m.status("s",p["preview_id"])["status"],"completed")
        with self.assertRaises(OperationError): self.execute(p)
    def test_missing_coverage_no_ddl(self):
        self.aws.coverage={("Week 2",)}
        out=self.execute(self.prepare())
        self.assertEqual(out["status"],"failed")
        self.assertTrue(all(read for _,read in self.aws.calls))
        self.assertNotIn("trigger",self.bi.calls)
    def test_partial_no_refresh_no_retry(self):
        self.aws.break_at=4
        out=self.execute(self.prepare())
        self.assertEqual(out["status"],"partial")
        self.assertEqual(out["completed_views"],[VIEWS[0]])
        self.assertNotIn("secret",str(out))
        self.assertNotIn("trigger",self.bi.calls)
        with self.assertRaises(OperationError): self.prepare(sid="other")
    def test_active_refresh_guard(self):
        self.bi.rows=[{"status":"Unknown"}]
        self.assertEqual(self.execute(self.prepare())["status"],"failed")
        self.assertFalse(self.aws.calls)
    def test_automatic_cooldown(self):
        from datetime import datetime, timezone
        self.bi.rows=[{"status":"Completed","endTime":datetime.fromtimestamp(self.now-10,timezone.utc).isoformat()}]
        self.assertEqual(self.execute(self.prepare("automatic"),mode="automatic")["status"],"failed")
        self.assertFalse(self.aws.calls)
    def test_no_refresh_id_does_not_claim_completion(self):
        self.bi.rid=None; p=self.prepare()
        self.assertEqual(self.execute(p)["status"],"unknown")
        self.bi.rows=[{"status":"Completed","requestId":RID}]
        self.assertEqual(self.m.status("s",p["preview_id"])["status"],"unknown")
    def test_429_after_views(self):
        self.bi.error=fail("rate_limited","Power BI rate limited",429)
        out=self.execute(self.prepare())
        self.assertEqual(out["status"],"partial")
        self.assertEqual(self.m.last_429,self.now)
        self.assertEqual(len(out["completed_views"]),3)
    def test_other_session_cannot_check(self):
        p=self.prepare(); self.execute(p)
        with self.assertRaises(OperationError): self.m.status("other",p["preview_id"])
    def test_config_ready(self):
        self.assertTrue(CONFIG.ready())
        self.assertFalse(Config("p","r","db","w","",CONFIG.powerbi).ready())
    def test_http_adapter_202_id(self):
        from unittest.mock import Mock
        transport=Mock()
        transport.post.side_effect=[SimpleNamespace(status_code=200,json=lambda:{"access_token":"token"}),
                                    SimpleNamespace(status_code=202,headers={"x-ms-request-id":RID})]
        adapter=BI(CONFIG.powerbi,transport)
        self.assertEqual(adapter.trigger(),RID)
        self.assertEqual(transport.post.call_count,2)
        self.assertFalse(transport.post.call_args.kwargs["allow_redirects"])
    def test_persistent_marker_blocks_restart_until_correlated_completion(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as t:
            marker=Path(t)/"pending.json"
            self.m=LiveManager(CONFIG,aws=self.aws,bi=self.bi,clock=lambda:self.now,pending_path=marker)
            p=self.prepare()
            self.execute(p)
            self.assertTrue(marker.exists())
            second=LiveManager(CONFIG,aws=self.aws,bi=self.bi,clock=lambda:self.now,pending_path=marker)
            with self.assertRaises(OperationError): second.prepare("other",SEL,"manual")
            self.bi.rows=[{"requestId":RID,"status":"Completed"}]
            self.assertEqual(self.m.status("s",p["preview_id"])["status"],"completed")
            self.assertFalse(marker.exists())

    def test_http_endpoints_with_fake_backends(self):
        from unittest.mock import patch
        saved={k:getattr(server.app.state,k,None) for k in ("harness","session_views","live_sync")}
        saved_overrides=dict(server.app.dependency_overrides)
        try:
            server.app.dependency_overrides[server.require_auth]=lambda:None
            server.app.dependency_overrides[server.live_origin]=lambda:None
            server.app.state.harness=SimpleNamespace(sessions={"s":SimpleNamespace(selection=SEL)})
            server.app.state.session_views={"s":SEL}
            server.app.state.live_sync=self.m
            client=TestClient(server.app,base_url="http://127.0.0.1:8001")
            with patch.dict("os.environ",{"FINOPS_LIVE_SYNC":"0"}):
                self.assertEqual(client.post("/ui-api/live/preview",json={"session_id":"s"}).status_code,403)
            with patch.dict("os.environ",{"FINOPS_LIVE_SYNC":"1"}):
                r=client.post("/ui-api/live/preview",json={"session_id":"s"})
                self.assertEqual(r.status_code,200)
                payload={"session_id":"s","preview_id":r.json()["preview_id"],"confirmation":CONFIRM}
                response=client.post("/ui-api/live/execute",json=payload)
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()["status"],"accepted")
                self.bi.rows=[{"requestId":RID,"status":"Completed"}]
                r=client.post("/ui-api/live/status",json={k:v for k,v in payload.items() if k!="confirmation"})
                self.assertEqual(r.json()["status"],"completed")
        finally:
            server.app.dependency_overrides.clear()
            server.app.dependency_overrides.update(saved_overrides)
            for k,v in saved.items():
                setattr(server.app.state,k,v)

    def test_disabled_and_origin_guard(self):
        from starlette.requests import Request
        req=Request({"type":"http","scheme":"http","server":("127.0.0.1",8001),
                     "path":"/","headers":[(b"host",b"127.0.0.1:8001"),(b"origin",b"http://127.0.0.1:8001")],
                     "client":("127.0.0.1",1234),"app":server.app})
        server.live_origin(req)
        with patch.dict("os.environ",{"FINOPS_LIVE_SYNC":"0"}):
            with self.assertRaises(server.APIError): server.live_manager(req)
        req.scope["client"]=("192.0.2.1",1234)
        with self.assertRaises(server.APIError): server.live_origin(req)
