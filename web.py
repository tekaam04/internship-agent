"""
web.py - a local web page for the agent: type a request, see the ranked roles.

    uv run python web.py              # then open http://127.0.0.1:8000
    uv run python web.py --port 8001

Standard library only. The server listens on 127.0.0.1, so only this computer
can reach it, and it refuses requests whose Host or Origin is not that
address (so a web page you visit can't start runs that cost money).

Routes:
    GET  /                 the page (web/index.html)
    GET  /api/runs         past runs, newest first
    GET  /api/runs/<id>    one saved run (runs/<id>.json)
    POST /api/run          {"request": "...", "refresh": true} -> runs the agent
    GET  /api/usage        this month's spend and the budget
    GET  /api/applications roles you saved, applied to, or are not interested in
    GET  /api/closing      open roles whose deadline is in the next 14 days
    POST /api/status       {"listing_id": "...", "status": "saved"} -> sets it;
                           status null clears it (undo)

Only one run happens at a time; a second POST while one is running gets 409.
"""
from __future__ import annotations

import argparse
import json
import re
import socketserver
import sys
import threading
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import applications
import deadlines
import run_agent
import usage
from student_profile import ProfileError, load_profile

HOST = "127.0.0.1"
PAGE = Path(__file__).parent / "web" / "index.html"
RUN_ID = re.compile(r"[0-9-]{1,40}")
MAX_BODY = 16_000          # bytes of POST body
MAX_REQUEST_CHARS = 2_000  # characters of request text
RUN_LOCK = threading.Lock()


def valid_run_id(run_id: str) -> bool:
    """valid_run_id - True if ``run_id`` is only digits and dashes (no path parts)."""
    return bool(RUN_ID.fullmatch(run_id or ""))


def run_path(run_id: str, runs_dir: Path | None = None) -> Path | None:
    """run_path - runs/<id>.json for a valid id that exists, else None."""
    if not valid_run_id(run_id):
        return None
    path = (runs_dir or run_agent.RUNS) / f"{run_id}.json"
    return path if path.is_file() else None


def _run_time(run_id: str) -> str | None:
    try:
        return datetime.strptime(run_id, "%Y%m%d-%H%M%S").isoformat()
    except ValueError:
        return None


def list_runs(runs_dir: Path | None = None) -> list[dict]:
    """list_runs - a summary of each saved run, newest first.

    Returns:
        list[dict]: ``id``, ``request``, ``time`` (ISO, from the file name),
        ``roles`` (count), and ``cost_usd`` (None if not recorded). Files that
        can't be read or have an unexpected name are skipped.
    """
    runs_dir = runs_dir or run_agent.RUNS
    if not runs_dir.is_dir():
        return []
    out = []
    for path in runs_dir.glob("*.json"):
        if not valid_run_id(path.stem):
            continue
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        roles = result.get("roles") if isinstance(result.get("roles"), list) else []
        totals = record.get("totals") if isinstance(record.get("totals"), dict) else {}
        out.append({"id": path.stem, "request": str(record.get("request") or ""),
                    "time": _run_time(path.stem), "roles": len(roles),
                    "cost_usd": totals.get("cost_usd")})
    out.sort(key=lambda r: r["id"], reverse=True)
    return out


def usage_status() -> dict:
    """usage_status - this month's spend and the budget (None if not set)."""
    spent, budget = usage.budget_status()
    return {"month_start": usage.month_start(), "spent_usd": round(spent, 6),
            "budget_usd": budget}


def with_deadline_label(role: dict) -> dict:
    """with_deadline_label - add ``deadline_label`` when the role's deadline is a real date."""
    deadline = deadlines.parse_deadline(role.get("deadline"))
    role["deadline_label"] = deadlines.label(deadline) if deadline else None
    return role


def with_statuses(record: dict) -> dict:
    """with_statuses - the record ready to show: each role's status as it is now
    (not as it was in the run), and its deadline written as a date."""
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    roles = result.get("roles") if isinstance(result.get("roles"), list) else []
    roles = [role for role in roles if isinstance(role, dict)]
    marked = applications.statuses_by_id([str(role.get("listing_id")) for role in roles])
    for role in roles:
        role["application"] = marked.get(str(role.get("listing_id")))
        with_deadline_label(role)
    return record


class Handler(BaseHTTPRequestHandler):
    server_version = "InternshipAgent/1"

    # --- helpers -------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _local_origin(self) -> bool:
        """Refuse DNS-rebinding and cross-site requests: Host (and Origin, if sent) must be us."""
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in allowed:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{a}" for a in allowed}

    # --- routes --------------------------------------------------------
    def do_GET(self) -> None:
        if not self._local_origin():
            return self._error(403, "Only requests from this computer's own page are accepted.")
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                return self._error(500, f"Page missing: {PAGE}")
        if path == "/api/runs":
            return self._json(200, list_runs())
        if path.startswith("/api/runs/"):
            found = run_path(path[len("/api/runs/"):])
            if found is None:
                return self._error(404, "No saved run with that id.")
            try:
                record = json.loads(found.read_text())
            except (OSError, ValueError) as error:
                return self._error(500, f"Could not read {found.name}: {error}")
            if isinstance(record, dict):
                record["id"] = found.stem
                with_statuses(record)
            return self._json(200, record)
        if path == "/api/usage":
            return self._json(200, usage_status())
        if path == "/api/applications":
            return self._json(200, [with_deadline_label(a) for a in applications.all_applications()])
        if path == "/api/closing":
            try:
                profile, _ = load_profile(run_agent.DEFAULT_PROFILE)
            except (OSError, ProfileError) as error:
                return self._error(400, f"Profile error: {error}")
            return self._json(200, {"days": deadlines.CLOSING_DAYS,
                                    "roles": deadlines.closing_soon(profile)})
        return self._error(404, "Not found.")

    def do_POST(self) -> None:
        if not self._local_origin():
            return self._error(403, "Only requests from this computer's own page are accepted.")
        path = self.path.split("?", 1)[0]
        if path not in ("/api/run", "/api/status"):
            return self._error(404, "Not found.")
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._error(415, "Send JSON (Content-Type: application/json).")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._error(400, "Missing or too large request body.")
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            return self._error(400, "The body is not valid JSON.")
        if path == "/api/status":
            return self._set_status(body if isinstance(body, dict) else {})
        request = body.get("request") if isinstance(body, dict) else None
        if not isinstance(request, str) or not request.strip():
            return self._error(400, "Type a request first.")
        if len(request) > MAX_REQUEST_CHARS:
            return self._error(400, f"The request is over {MAX_REQUEST_CHARS} characters.")
        refresh = body.get("refresh", True) is not False

        if not RUN_LOCK.acquire(blocking=False):
            return self._error(409, "A run is already in progress. Wait for it to finish.")
        messages: list[str] = []
        try:
            def log(message: str) -> None:
                print(message)
                messages.append(message)
            record = run_agent.run_request(request.strip(), refresh=refresh, log=log)
            record["messages"] = messages
            self._json(200, with_statuses(record))
        except run_agent.RunError as error:
            self._error(400, str(error))
        except Exception as error:   # show it on the page; full traceback in the terminal
            traceback.print_exc()
            self._error(500, f"The run failed: {type(error).__name__}: {error}")
        finally:
            RUN_LOCK.release()

    def _set_status(self, body: dict) -> None:
        """POST /api/status - set a role's status, or clear it when ``status`` is null."""
        listing_id, status = body.get("listing_id"), body.get("status")
        if not isinstance(listing_id, str) or not listing_id or "status" not in body:
            return self._error(400, "Send listing_id and status.")
        if status is None:
            applications.clear_status(listing_id)
            return self._json(200, {"listing_id": listing_id, "application": None})
        try:
            mark = applications.set_status(listing_id, status)
        except ValueError as error:
            return self._error(400, str(error))
        except KeyError:
            return self._error(404, "That role is no longer in the list.")
        self._json(200, {"listing_id": listing_id, "application": mark})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} {fmt % args}")


class Server(ThreadingHTTPServer):
    """ThreadingHTTPServer without the reverse-DNS lookup in server_bind (slow on some Macs)."""
    daemon_threads = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the agent's web page on this computer.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # show the log live even when piped
    try:
        server = Server((HOST, args.port), Handler)
    except OSError as error:
        if error.errno in (48, 98):   # address in use (macOS, Linux)
            raise SystemExit(
                f"Port {args.port} is already in use: the page may already be running "
                f"(open http://{HOST}:{args.port}), or another program has the port. "
                f"Stop it, or start this one with --port {args.port + 1}.")
        raise
    print(f"Serving on http://{HOST}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
