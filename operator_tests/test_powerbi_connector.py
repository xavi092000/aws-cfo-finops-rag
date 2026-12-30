import unittest
from unittest.mock import Mock
from finops_app.powerbi import PowerBIConfig, PowerBIConnector, PowerBIError
from finops_app.application import FinOpsApplication

ID = "00000000-0000-0000-0000-000000000001"
URL = "https://app.powerbi.com/groups/me/reports/example"
CONFIG = PowerBIConfig(URL, ID, ID, "private-secret", ID, ID)

def response(code, data):
    r = Mock(status_code=code)
    r.json.return_value = data
    return r


class ConnectorTests(unittest.TestCase):
    def test_check_never_network(self):
        t = Mock()
        c = PowerBIConnector(CONFIG, t)
        self.assertTrue(c.check()["refresh_history_configured"])
        self.assertEqual(c.report()["url"], URL)
        self.assertFalse(c.report()["period_synchronized"])
        self.assertEqual(t.mock_calls, [])

    def test_reject_invalid_report(self):
        for url in ("http://app.powerbi.com/report", "https://app.powerbi.com.evil.test/x",
                    "https://app.powerbi.com@evil.test/x", "javascript:alert(1)", ""):
            self.assertIsNone(PowerBIConnector(PowerBIConfig(url)).report()["url"])

    def test_invalid_config_no_calls(self):
        t = Mock()
        with self.assertRaises(PowerBIError):
            PowerBIConnector(PowerBIConfig(), t).latest_refresh()
        self.assertEqual(t.mock_calls, [])

    def test_history_only_read(self):
        t = Mock()
        t.post.return_value = response(200, {"access_token": "token"})
        t.get.return_value = response(200, {"value": [{"status": "Completed",
            "startTime": "2026-01-01T00:00:00Z", "serviceExceptionJson": "secret"}]})
        out = PowerBIConnector(CONFIG, t).latest_refresh()
        self.assertEqual(out["refresh"]["status"], "Completed")
        self.assertNotIn("serviceExceptionJson", out["refresh"])
        self.assertEqual(t.post.call_count, 1)
        self.assertIn("login.microsoftonline.com", t.post.call_args.args[0])
        self.assertEqual(t.get.call_count, 1)
        self.assertTrue(t.get.call_args.args[0].endswith("/refreshes"))
        self.assertEqual(t.get.call_args.kwargs["params"], {"$top": 1})
        self.assertFalse(t.get.call_args.kwargs["allow_redirects"])

    def test_auth_failure_sanitized(self):
        t = Mock()
        t.post.return_value = response(401, {"error": "private-secret"})
        with self.assertRaisesRegex(PowerBIError, "HTTP 401") as err:
            PowerBIConnector(CONFIG, t).latest_refresh()
        self.assertNotIn("private-secret", str(err.exception))
        t.get.assert_not_called()

    def test_network_failure_sanitized(self):
        t = Mock()
        t.post.side_effect = RuntimeError("private-secret")
        with self.assertRaisesRegex(PowerBIError, "^Power BI read failed$"):
            PowerBIConnector(CONFIG, t).latest_refresh()

    def test_history_error_and_empty(self):
        t = Mock()
        t.post.return_value = response(200, {"access_token": "token"})
        t.get.return_value = response(403, {})
        with self.assertRaisesRegex(PowerBIError, "HTTP 403"):
            PowerBIConnector(CONFIG, t).latest_refresh()
        t.get.return_value = response(200, {"value": []})
        self.assertEqual(PowerBIConnector(CONFIG, t).latest_refresh()["status"], "no_history")

    def test_env_contract_and_repr(self):
        c = PowerBIConfig.from_env({"POWERBI_REPORT_URL": URL, "CLIENT_SECRET": "private-secret"})
        self.assertEqual(c.report_url, URL)
        self.assertNotIn("private-secret", repr(c))

    def test_application_attachment(self):
        op, pb = Mock(), Mock()
        trace = {"result": {"status": "released", "behavior": "answer", "answer": "Verified"}}
        op.run.return_value = trace
        pb.report.return_value = {"url": URL}
        app = FinOpsApplication(op, pb)
        self.assertNotIn("powerbi", app.ask("q", {"mode": "weeks"}))
        pb.report.assert_not_called()
        out = app.ask("q", {"mode": "weeks"}, include_report=True)
        self.assertEqual(out["powerbi"]["url"], URL)
        self.assertIs(out["result"], trace["result"])
        op.run.assert_called_with("q", {"mode": "weeks"})
        pb.latest_refresh.assert_not_called()

    def test_no_attachment_on_nonanswer_or_block(self):
        for status, behavior in (("blocked", None), ("released", "clarify"), ("released", "abstain")):
            op, pb = Mock(), Mock()
            op.run.return_value = {"result": {"status": status, "behavior": behavior}}
            self.assertNotIn("powerbi", FinOpsApplication(op, pb).ask("q", {}, include_report=True))
            pb.report.assert_not_called()
