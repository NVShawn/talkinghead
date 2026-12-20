"""Local-only controller for opt-in browser WebGPU lab tabs. See browser/KERNEL_LAB.md."""

import argparse
import hashlib
import hmac
import json
import math
import os
import secrets
import shutil
import sqlite3
import time
from contextlib import closing
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from serve import ROOT, DemoHandler, version_demo_modules

TAPS = ("fc", "middle0", "middle5", "up0", "up1")
PRESETS = {"warp", "warp-p2q4", "warp-p4q8", "decoder", "decoder-split"} | {
    f"{variant}:{tap}" for variant in ("decoder", "decoder-split") for tap in TAPS
}
TTL, LEASE = 8 * 3600, 8 * 60


def followup(preset, status):
    # Bounded autonomous investigation, not promotion to the renderer. Stop after
    # the first failing sampled boundary and try the shipped split-epilogue variant.
    if preset == "decoder" and status == "mismatch":
        return "decoder:fc"
    if preset.startswith("decoder:"):
        tap = preset.split(":")[1]
        if status == "mismatch":
            return "decoder-split:" + tap
        if status == "ok":
            i = TAPS.index(tap) + 1
            return "decoder:" + TAPS[i] if i < len(TAPS) else "decoder-split"
    if preset.startswith("decoder-split:") and status == "ok":
        return "decoder-split"
    return None


def clean_result(r):
    if not isinstance(r, dict) or set(r) - {"status", "reference_ms", "candidate_ms", "diff", "detail"}:
        raise ValueError("invalid result")
    status = r.get("status")
    if status not in ("ok", "mismatch", "unsupported", "error", "aborted"):
        raise ValueError("invalid status")
    for key in ("reference_ms", "candidate_ms"):
        a = r.get(key)
        if (
            not isinstance(a, list)
            or len(a) > 3
            or not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1e7 for v in a)
        ):
            raise ValueError("invalid timing series")
    ds = r.get("diff")
    if not isinstance(ds, list) or len(ds) > 3:
        raise ValueError("invalid diffs")
    for d in ds:
        required = {"elements", "changed", "first", "nonfinite", "max_abs", "rms"}
        if not isinstance(d, dict) or not required <= d.keys() <= required | {"max_ulp", "signed_zero"}:
            raise ValueError("invalid diff fields")
        if not all(type(d[k]) is int for k in ("elements", "changed", "first", "nonfinite")) or not (
            0 < d["elements"] <= 2**24
            and 0 <= d["changed"] <= d["elements"]
            and 0 <= d["nonfinite"] <= d["elements"]
            and -1 <= d["first"] < d["elements"]
        ):
            raise ValueError("invalid diff counts")
        if not all(
            type(d.get(k, 0)) is int and 0 <= d.get(k, 0) <= cap
            for k, cap in [("max_ulp", 2**32 - 1), ("signed_zero", d["changed"])]
        ):
            raise ValueError("invalid bit diagnostics")
        if not all(
            type(d[k]) in (int, float) and math.isfinite(d[k]) and d[k] >= 0 for k in ("max_abs", "rms")
        ):
            raise ValueError("invalid diff values")
    complete = len(r["reference_ms"]) == len(r["candidate_ms"]) == len(ds) == 3
    different = any(d["changed"] or d["nonfinite"] for d in ds)
    if status in ("ok", "mismatch") and (not complete or (status == "mismatch") != different):
        raise ValueError("inconsistent qualification result")
    if "detail" in r and (not isinstance(r["detail"], str) or len(r["detail"]) > 240):
        raise ValueError("invalid detail")
    return r


class Store:
    def __init__(self, state):
        self.state = state.resolve()
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.builds = self.state / "builds"
        self.builds.mkdir(exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS meta(build TEXT);
                CREATE TABLE IF NOT EXISTS tabs(id TEXT PRIMARY KEY, proof TEXT, gpu TEXT, seen REAL, expires REAL);
                CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, tab TEXT, build TEXT, preset TEXT, state TEXT,
                    auto INTEGER, created REAL, started REAL, finished REAL, cancel INTEGER DEFAULT 0, result TEXT);
                CREATE INDEX IF NOT EXISTS jobs_by_tab ON jobs(tab,state,id);""")

    def connect(self):
        db = sqlite3.connect(self.state / "lab.sqlite", timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def active(db):
        row = db.execute("SELECT build FROM meta").fetchone()
        if not row:
            raise ValueError("publish a build first")
        return row[0]

    def publish(self):
        web = ROOT / "browser/web"
        files = [
            web / f
            for f in (
                "kernel-lab.html",
                "kernel-lab.js",
                "lab-pass.js",
                "model-cache.js",
                "gpu-benchmark.js",
                "tiled-warp.js",
                "warp-kernels.js",
                "decoder-kernels.js",
                "decoder-scratch.js",
                "warp/head.onnx",
                "warp/tail.onnx",
                "warp/manifest.json",
                "decoder/manifest.json",
            )
        ] + [web / "lab-refs" / f"{tap}.onnx" for tap in TAPS]
        with TemporaryDirectory(dir=self.state) as work:
            root = Path(work) / "release"
            assets = []
            h = hashlib.sha256()
            for src in files:
                if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                    raise ValueError("Unexpected asset path")
                dst = root / "web" / src.relative_to(web)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                assets.append(dst)
                if dst.suffix not in (".html", ".js"):
                    h.update(dst.relative_to(root).as_posix().encode() + b"\0" + dst.read_bytes())
            html = root / "web/kernel-lab.html"
            html.write_text(html.read_text().replace("<!-- assets -->", "<!-- " + h.hexdigest() + " -->"))
            build = version_demo_modules(root, assets)
            if not (self.builds / build).exists():
                root.rename(self.builds / build)
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM meta")
            db.execute("INSERT INTO meta VALUES (?)", (build,))
            db.execute(
                "UPDATE jobs SET state='superseded',finished=? WHERE state='queued' AND build!=?",
                (time.time(), build),
            )
        return build

    @staticmethod
    def expire(db, now):
        # No duplicate dispatch if a reply/tab is lost. A lost lease expires; only
        # the operator can explicitly request another pass.
        db.execute(
            "UPDATE jobs SET state='expired',finished=? WHERE state='running' AND started<?",
            (now, now - LEASE),
        )
        db.execute(
            "UPDATE jobs SET state='expired',finished=? WHERE state='queued' AND tab IN (SELECT id FROM tabs WHERE expires<=?)",
            (now, now),
        )

    @staticmethod
    def enqueue(db, tab, build, preset, auto=False):
        if preset not in PRESETS:
            raise ValueError("unknown preset")
        if db.execute("SELECT count(*) FROM jobs WHERE tab=? AND state='queued'", (tab,)).fetchone()[0] >= 16:
            raise ValueError("queue full")
        return db.execute(
            "INSERT INTO jobs(tab,build,preset,state,auto,created) VALUES(?,?,?,'queued',?,?)",
            (tab, build, preset, auto, time.time()),
        ).lastrowid

    def request(self, op, data, token=""):
        now = time.time()
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            build = self.active(db)
            self.expire(db, now)
            if op == "join":
                gpu = data.get("gpu")
                if (
                    not isinstance(gpu, dict)
                    or set(gpu) != {"vendor", "architecture"}
                    or not all(isinstance(v, str) and len(v) <= 120 for v in gpu.values())
                ):
                    raise ValueError("invalid adapter")
                if db.execute("SELECT count(*) FROM tabs WHERE expires>?", (now,)).fetchone()[0] >= 128:
                    raise ValueError("session limit")
                tab = secrets.token_hex(6)
                key = secrets.token_urlsafe(24)
                db.execute(
                    "INSERT INTO tabs VALUES(?,?,?,?,?)",
                    (tab, hashlib.sha256(key.encode()).hexdigest(), json.dumps(gpu), now, now + TTL),
                )
                self.enqueue(db, tab, build, "decoder", True)
                return {"id": tab, "token": key, "expires": int((now + TTL) * 1000), "build": build}
            tab = data.get("id")
            row = db.execute("SELECT * FROM tabs WHERE id=?", (tab,)).fetchone()
            if (
                not row
                or row["expires"] < now
                or not hmac.compare_digest(row["proof"], hashlib.sha256(token.encode()).hexdigest())
            ):
                raise PermissionError("expired or unknown tab")
            db.execute("UPDATE tabs SET seen=? WHERE id=?", (now, tab))
            if op == "next":
                if data.get("build") != build:
                    return {"build": build}
                if db.execute("SELECT 1 FROM jobs WHERE tab=? AND state='running'", (tab,)).fetchone():
                    return {"build": build}
                job = db.execute(
                    "SELECT * FROM jobs WHERE tab=? AND build=? AND state='queued' ORDER BY id LIMIT 1",
                    (tab, build),
                ).fetchone()
                if not job:
                    return {"build": build}
                db.execute("UPDATE jobs SET state='running',started=? WHERE id=?", (now, job["id"]))
                return {"build": build, "job": {"id": job["id"], "preset": job["preset"]}}
            job = db.execute("SELECT * FROM jobs WHERE tab=? AND id=?", (tab, data.get("job"))).fetchone()
            if not job or job["build"] != data.get("build"):
                raise ValueError("unknown job or build")
            if op == "beat":
                return {"cancel": bool(job["cancel"] or job["state"] != "running")}
            if op != "result":
                raise ValueError("unknown operation")
            if job["state"] != "running":
                return {"accepted": False, "state": job["state"]}  # duplicate/expired: never re-run
            report = clean_result(data["result"])
            status = report["status"]
            db.execute(
                "UPDATE jobs SET state=?,finished=?,result=? WHERE id=?",
                (status, now, json.dumps(report, allow_nan=False), job["id"]),
            )
            nxt = (
                followup(job["preset"], status)
                if job["auto"] and job["build"] == build and not job["cancel"]
                else None
            )
            if (
                nxt
                and db.execute("SELECT count(*) FROM jobs WHERE tab=? AND state='queued'", (tab,)).fetchone()[
                    0
                ]
                < 16
            ):
                self.enqueue(db, tab, build, nxt, True)
            return {"accepted": True}


class Handler(DemoHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def end_headers(self):
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("X-Frame-Options", "DENY")
        # A no-referrer policy can also serialize Origin as null on same-origin
        # POSTs in WebKit. Keep referral information on-origin only.
        self.send_header("Referrer-Policy", "same-origin")
        super().end_headers()

    def send_head(self):
        if urlsplit(self.path).path == "/":
            with closing(self.server.store.connect()) as db:
                build = self.server.store.active(db)
            self.send_response(302)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Location", f"/{build}/web/kernel-lab.html")
            self.end_headers()
            return None
        return super().send_head()

    def refuse(self, reason):
        self.log_message("Lab request refused: %s", reason)
        self.send_response(403)
        self.send_header("X-Lab-Refusal", reason)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        op = self.path.removeprefix("/lab/")
        if self.path != "/lab/" + op or op not in ("join", "next", "beat", "result"):
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin != self.server.origin:
            reason = (
                "origin-missing" if not origin else "origin-null" if origin == "null" else "origin-mismatch"
            )
            return self.refuse(reason)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        if op != "join" and not self.headers.get("Authorization", "").startswith("Bearer "):
            return self.refuse("credential-missing")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                return self.send_error(413)
            data = json.loads(self.rfile.read(length))
            token = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            body = json.dumps(self.server.store.request(op, data, token)).encode()
        except PermissionError:
            return self.refuse("enrollment-invalid")
        except (
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            sqlite3.InterfaceError,
            sqlite3.ProgrammingError,
        ):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=Path.home() / ".local/state/talkinghead-kernel-lab")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("publish")
    sub.add_parser("devices")
    sub.add_parser("build")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8804)
    s.add_argument("--origin", required=True)
    q = sub.add_parser("queue")
    q.add_argument("device")
    q.add_argument("presets", nargs="+", choices=sorted(PRESETS))
    for name in ("results", "summary"):
        q = sub.add_parser(name)
        q.add_argument("--device")
        q.add_argument("--job", type=int)
    q = sub.add_parser("cancel")
    q.add_argument("job", type=int)
    a = p.parse_args()
    store = Store(a.state)
    if a.action == "publish":
        print(store.publish())
        return
    if a.action == "serve":
        with ThreadingHTTPServer(
            ("127.0.0.1", a.port), partial(Handler, directory=str(store.builds))
        ) as server:
            server.store = store
            server.origin = a.origin.rstrip("/")
            server.serve_forever()
        return
    with closing(store.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        build = store.active(db)
        store.expire(db, now)
        if a.action == "build":
            print(build)
            return
        if a.action == "devices":
            rows = db.execute("SELECT id,gpu,seen,expires FROM tabs ORDER BY seen DESC LIMIT 100")
            print(
                json.dumps(
                    [
                        {
                            "id": r["id"],
                            "gpu": json.loads(r["gpu"]),
                            "seen_s_ago": round(now - r["seen"]),
                            "expired": r["expires"] <= now,
                        }
                        for r in rows
                    ],
                    indent=2,
                )
            )
            return
        if a.action == "queue":
            if not db.execute("SELECT 1 FROM tabs WHERE id=? AND expires>?", (a.device, now)).fetchone():
                p.error("unknown or expired tab")
            print([store.enqueue(db, a.device, build, preset) for preset in a.presets])
            return
        if a.action == "cancel":
            db.execute(
                "UPDATE jobs SET cancel=1,state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END WHERE id=? AND state IN ('queued','running')",
                (a.job,),
            )
            return
        rows = db.execute(
            "SELECT id,tab,build,preset,state,created,started,finished,result FROM jobs WHERE (? IS NULL OR tab=?) AND (? IS NULL OR id=?) ORDER BY id DESC LIMIT 100",
            (a.device, a.device, a.job, a.job),
        )
        records = [{**dict(r), "result": json.loads(r["result"]) if r["result"] else None} for r in rows]
        if a.action == "summary":
            for row in records:
                r = row.pop("result") or {}
                diffs = r.get("diff", [])
                for impl in ("reference", "candidate"):
                    timed = r.get(impl + "_ms", [])[1:]
                    row[impl + "_ms"] = round(median(timed), 2) if timed else None
                row["worst_changed"] = max((d["changed"] for d in diffs), default=None)
                row["max_abs"] = max((d["max_abs"] for d in diffs), default=None)
                if r.get("detail"):
                    row["detail"] = r["detail"]
        print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
