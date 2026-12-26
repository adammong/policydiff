"""The page behind `policydiff rank --open` and `--html`.

The page holds the ranking. Runs are far too big to send up front, so the server reads each
one when it is watched, and a saved page carries only the runs most worth watching.
"""

from __future__ import annotations

import base64
import errno
import gzip
import hashlib
import json
import re
import webbrowser
from collections import Counter
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import pstdev

from .artifacts import check_pair, read_json

ROOT = Path(__file__).parent
SAVED_POLICIES = 6
SAVED_SCENES = 8
SAVED_BYTES = 40_000_000


def _rounded(value, digits):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [_rounded(v, digits) for v in value]
    return value


def _dump(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


class Board:
    """Serves or saves a ranking together with the runs behind it."""

    def __init__(self, summary, runs):
        self.summary, self.runs = summary, []
        self.models = {}
        self.grid = {}
        for policy, scenes in runs.items():
            self.grid[policy] = []
            for repeats in scenes:
                # A scene run more than once is ranked by its average. Its first run is shown.
                self.grid[policy].append(len(self.runs) if repeats else None)
                self.runs += repeats[:1]
        # Opening a recording means parsing its whole file. Keep a few, since four policies
        # on the next scene usually come from the same four files.
        self._file = lru_cache(maxsize=8)(read_json)

    def _episode(self, index):
        row = self.runs[index]
        data = self._file(row["file"])
        episode = data if isinstance(data, dict) else data[row["episode"]]
        return episode, episode["runs"][row["run"]]

    def run(self, index):
        """One run for the viewer. The robot's model is sent separately, once."""
        episode, run = self._episode(index)
        model, key = episode.get("model"), None
        poses = (run.get("motion") or {}).get("poses")
        if model and poses:
            text = _dump(model)
            key = hashlib.sha1(text.encode()).hexdigest()[:12]
            self.models[key] = text
        return {
            "dt": episode["dt"],
            "signals": episode.get("signals"),
            "frames": run["frames"],
            "poses": _rounded(poses, 5) if key else None,
            "model": key,
        }

    def pair(self, a, b):
        """The existing two-policy comparison page."""
        from .cli import render_episodes

        (first, run_a), (second, run_b) = self._episode(a), self._episode(b)
        first, second = {**first, "runs": [run_a]}, {**second, "runs": [run_b]}
        problems = [i.message for i in check_pair(first, second) if i.severity == "error"]
        if problems:
            raise ValueError(problems[0])
        return render_episodes([{**first, "runs": [run_a, run_b]}])

    def _payload(self, saved=None):
        keep = ("outcome", "score", "success", "seconds", "success_seconds", "ended_early", "view")
        return {
            **self.summary,
            "grid": self.grid,
            "runs": [{**{k: row[k] for k in keep}, "name": Path(row["file"]).name} for row in self.runs],
            "saved": saved,
        }

    def page(self, saved=None):
        data = _dump(self._payload(saved)).replace("<", r"\u003c")
        parts = {
            "STYLE": (ROOT / "rank.css").read_text(encoding="utf8"),
            "THREE": (ROOT / "three.min.js").read_text(encoding="utf8"),
            "LICENSE": (ROOT / "three-LICENSE.txt").read_text(encoding="utf8"),
            "SCRIPT": (ROOT / "rank.js").read_text(encoding="utf8"),
            "DATA": data,
        }
        template = (ROOT / "rank.html").read_text(encoding="utf8")
        return re.sub(r"%%(\w+)%%", lambda m: parts[m[1]], template)

    def _worth_saving(self):
        """Runs for the offline page: the front-runners, on the scenes where they differ most."""
        table = self.summary["policies"]
        names = [p["policy"] for p in table]
        contenders = sum(p["could_be_best"] for p in table)
        names = names[: min(SAVED_POLICIES, max(contenders, 4))]
        results = {p["policy"]: p["results"] for p in table}

        def spread(i):
            ran = [self.runs[self.grid[name][i]] for name in names if self.grid[name][i] is not None]
            return (
                pstdev(results[name][i] for name in names) > 0,
                len({r["ended_early"] for r in ran}),
                pstdev(results[name][i] for name in names),
                pstdev([r["score"] for r in ran] or [0.0]),
            )

        # Take one scene from each task before a second from any, so one task can't fill the page.
        scenes, nth, turns = self.summary["scenes"], Counter(), []
        for i in sorted(range(len(scenes)), key=spread, reverse=True):
            turns.append((not spread(i)[0], nth[scenes[i]["task"]], i))
            nth[scenes[i]["task"]] += 1
        for *_, i in sorted(turns, key=lambda turn: turn[:2])[:SAVED_SCENES]:
            yield [self.grid[name][i] for name in names if self.grid[name][i] is not None]

    def save(self, path):
        """Write one offline file and return its size in bytes."""
        saved, total = {"runs": {}, "models": {}}, 0

        def pack(text):
            return base64.b64encode(gzip.compress(text.encode(), 6)).decode()

        for scene in self._worth_saving():
            packed = {}
            for index in scene:
                packed[index] = pack(_dump(self.run(index)))
            for key, text in self.models.items():
                if key not in saved["models"]:
                    saved["models"][key] = pack(text)
                    total += len(saved["models"][key])
            size = sum(map(len, packed.values()))
            if saved["runs"] and total + size > SAVED_BYTES:
                break
            saved["runs"].update(packed)
            total += size
        page = self.page(saved).encode("utf8")
        Path(path).write_bytes(page)
        return len(page)

    def respond(self, path):
        """(content type, body) for a request path, or None when there is no such page."""
        if path in ("/", "/index.html"):
            return "text/html", self.page()
        if match := re.fullmatch(r"/run/(\d+)", path):
            if int(match[1]) < len(self.runs):
                return "application/json", _dump(self.run(int(match[1])))
        elif match := re.fullmatch(r"/model/(\w+)", path):
            if match[1] in self.models:
                return "application/json", self.models[match[1]]
        elif match := re.fullmatch(r"/pair/(\d+)/(\d+)", path):
            a, b = int(match[1]), int(match[2])
            if max(a, b) < len(self.runs):
                return "text/html", self.pair(a, b)
        return None

    def serve(self, port, launch):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port or 8765), _handler(self))
        except OSError as exc:
            if port or exc.errno != errno.EADDRINUSE:
                raise
            server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        with server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Ranking at {url} (Ctrl+C to stop)", flush=True)
            if launch:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


def _handler(board):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            # Recordings may be private. Refuse other sites that point a domain at this port.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return self.send_error(403)
            try:
                found = board.respond(self.path.partition("?")[0])
                status = 200
            except (ValueError, OSError, KeyError) as exc:
                found, status = ("text/plain", str(exc)), 422
            if not found:
                return self.send_error(404)
            body = found[1].encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{found[0]}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if len(body) > 10_000 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
                body = gzip.compress(body, 1)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler
