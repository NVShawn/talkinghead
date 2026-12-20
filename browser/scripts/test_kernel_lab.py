import tempfile
import unittest
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from kernel_lab import Handler, Store, clean_result, followup


def report(match=True):
    return {
        "status": "ok" if match else "mismatch",
        "reference_ms": [20, 10, 11],
        "candidate_ms": [12, 6, 5],
        "diff": [
            {
                "elements": 10,
                "changed": 0 if match else 1,
                "first": -1 if match else 3,
                "nonfinite": 0,
                "max_abs": 0 if match else 0.01,
                "rms": 0 if match else 0.003,
            }
        ]
        * 3,
    }


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Store(Path(tmp.name))
        with closing(self.s.connect()) as db, db:
            db.execute("INSERT INTO meta VALUES('v1')")
        self.join = lambda: self.s.request("join", {"gpu": {"vendor": "test", "architecture": "mock"}})
        self.a = self.join()

    def req(self, op, **args):
        return self.s.request(op, {"id": self.a["id"], "build": "v1", **args}, self.a["token"])

    def test_leases_and_diagnostic_chain(self):
        for expected, ok in [
            ("decoder", False),
            ("decoder:fc", True),
            ("decoder:middle0", False),
            ("decoder-split:middle0", True),
            ("decoder-split", True),
        ]:
            job = self.req("next")["job"]
            self.assertEqual(job["preset"], expected)
            self.assertNotIn("job", self.req("next"))
            self.assertTrue(self.req("result", job=job["id"], result=report(ok))["accepted"])
            self.assertFalse(self.req("result", job=job["id"], result=report(ok))["accepted"])
        self.assertNotIn("job", self.req("next"))

    def test_no_cross_tab_claim_or_injection(self):
        other = self.join()
        j = self.req("next")["job"]["id"]
        with self.assertRaises(PermissionError):
            self.s.request("next", {"id": self.a["id"]}, other["token"])
        with self.assertRaises(ValueError):
            self.s.request(
                "result", {"id": other["id"], "job": j, "build": "v1", "result": report()}, other["token"]
            )
        with self.assertRaises(ValueError):
            self.req("result", job=j, build="wrong", result=report())
        with closing(self.s.connect()) as db, db, self.assertRaises(ValueError):
            self.s.enqueue(db, self.a["id"], "v1", "https://other/anything.js")
        with self.assertRaises(ValueError):
            clean_result({**report(), "tensor": [0] * 100})
        bad = report()
        bad["diff"][0]["changed"] = 1
        with self.assertRaises(ValueError):
            clean_result(bad)

    def test_stale_build_cancellation_and_expiry(self):
        self.assertEqual(self.req("next", build="old"), {"build": "v1"})
        j = self.req("next")["job"]["id"]
        with closing(self.s.connect()) as db, db:
            db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (j,))
        self.assertTrue(self.req("beat", job=j)["cancel"])
        self.req("result", job=j, result=report(False))
        self.assertNotIn("job", self.req("next"))
        with closing(self.s.connect()) as db, db:
            j = self.s.enqueue(db, self.a["id"], "v1", "warp")
        self.assertEqual(self.req("next")["job"]["id"], j)
        with closing(self.s.connect()) as db, db:
            db.execute("UPDATE jobs SET started=0 WHERE id=?", (j,))
        self.assertTrue(self.req("beat", job=j)["cancel"])
        self.assertEqual(self.req("result", job=j, result=report())["state"], "expired")
        with closing(self.s.connect()) as db, db:
            db.execute("UPDATE tabs SET expires=0")
        with self.assertRaises(PermissionError):
            self.req("next")

    def test_join_origin_policy(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.store = self.s
            server.origin = f"http://127.0.0.1:{server.server_port}"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for origin, reason in [
                    (None, "origin-missing"),
                    ("null", "origin-null"),
                    ("https://other.invalid", "origin-mismatch"),
                    (server.origin, None),
                ]:
                    headers = {"Content-Type": "application/json"}
                    if origin is not None:
                        headers["Origin"] = origin
                    with closing(HTTPConnection("127.0.0.1", server.server_port)) as conn:
                        conn.request(
                            "POST", "/lab/join", '{"gpu":{"vendor":"test","architecture":"mock"}}', headers
                        )
                        response = conn.getresponse()
                        self.assertEqual(response.status, 403 if reason else 200)
                        self.assertEqual(response.getheader("X-Lab-Refusal"), reason)
                        self.assertEqual(response.getheader("Referrer-Policy"), "same-origin")
            finally:
                server.shutdown()
                thread.join()

    def test_bounds(self):
        self.assertIsNone(followup("decoder", "unsupported"))
        self.assertIsNone(followup("decoder-split", "mismatch"))
        for key, value in [
            ("reference_ms", [float("nan")] * 3),
            ("candidate_ms", [1] * 4),
            ("detail", "x" * 241),
        ]:
            with self.assertRaises(ValueError):
                clean_result({**report(), key: value})


if __name__ == "__main__":
    unittest.main()
