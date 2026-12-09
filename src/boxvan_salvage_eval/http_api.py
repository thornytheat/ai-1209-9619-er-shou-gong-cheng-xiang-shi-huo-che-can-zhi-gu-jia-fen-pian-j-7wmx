"""Standard-library ThreadingHTTPServer exposing diagnostic and valuation JSON endpoints."""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from boxvan_salvage_eval.auction_wal_db.contracts import (
    OptimisticLockError,
    RuleNotFoundError,
)
from boxvan_salvage_eval.batch_session.contracts import (
    SessionNotCompleteError,
    SessionNotFoundError,
    SessionStateError,
)
from boxvan_salvage_eval.coordinator import SalvageEvaluationCoordinator


ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL state check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP JSON endpoints"},
    {"method": "GET", "path": "/api/rules", "summary": "List depreciation rule versions and lock_rev"},
    {"method": "POST", "path": "/api/lots/evaluate", "summary": "Evaluate regional box-van lot batch"},
    {"method": "POST", "path": "/api/rules/rollback", "summary": "Rollback active rule version with lock check"},
    {"method": "POST", "path": "/api/parity/verify", "summary": "Verify order/batch parity on input lots"},
    {"method": "POST", "path": "/api/sessions/create", "summary": "Create/reopen a durable split-batch valuation session"},
    {"method": "POST", "path": "/api/sessions/submit", "summary": "Submit one out-of-order arrival batch with admission ruling"},
    {"method": "POST", "path": "/api/sessions/resume", "summary": "Recover session state after a restart"},
    {"method": "POST", "path": "/api/sessions/finalize", "summary": "Finalize 齐批 global ranking and commit ledger/progress once"},
    {"method": "POST", "path": "/api/split/bench", "summary": "Split-batch vs whole-batch time/memory ratio probe"},
)

SESSION_POST_PATHS = {
    "/api/sessions/create": "create_session_payload",
    "/api/sessions/submit": "submit_session_batch_payload",
    "/api/sessions/resume": "resume_session_payload",
    "/api/sessions/finalize": "finalize_session_payload",
    "/api/split/bench": "split_bench_payload",
}


class SalvageHttpRouter:
    """Pure-Python request dispatcher testable directly or via ThreadingHTTPServer."""

    def __init__(self, coordinator: SalvageEvaluationCoordinator) -> None:
        self._coord = coordinator

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> Tuple[int, Dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, self._coord.health_status()

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "GET" and path == "/api/rules":
            return HTTPStatus.OK, self._coord.list_rules()

        if verb == "POST" and (
            path in {"/api/lots/evaluate", "/api/rules/rollback", "/api/parity/verify"}
            or path in SESSION_POST_PATHS
        ):
            try:
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST, {"error": "json_object_required"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}

            try:
                if path == "/api/lots/evaluate":
                    return HTTPStatus.OK, self._coord.evaluate_payload_dicts(payload)
                if path == "/api/rules/rollback":
                    target = str(payload.get("target_version", ""))
                    if "expected_lock_rev" not in payload:
                        return HTTPStatus.BAD_REQUEST, {"error": "expected_lock_rev_required"}
                    expected_rev = int(payload["expected_lock_rev"])
                    return HTTPStatus.OK, self._coord.rollback_rule(target, expected_rev)
                if path == "/api/parity/verify":
                    return HTTPStatus.OK, self._coord.verify_parity_payload(payload)
                handler_name = SESSION_POST_PATHS[path]
                handler = getattr(self._coord, handler_name)
                return HTTPStatus.OK, handler(payload)
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except SessionNotCompleteError as exc:
                return HTTPStatus.CONFLICT, {
                    "error": "session_coverage_incomplete",
                    "session_id": exc.session_id,
                    "missing_regions": list(exc.missing_regions),
                    "detail": str(exc),
                }
            except SessionNotFoundError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "session_not_found", "detail": str(exc)}
            except SessionStateError as exc:
                return HTTPStatus.CONFLICT, {"error": "session_state_error", "detail": str(exc)}
            except RuleNotFoundError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "rule_not_found", "detail": str(exc)}
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": verb, "path": path}


def make_handler_class(router: SalvageHttpRouter) -> type[BaseHTTPRequestHandler]:
    """Build a BaseHTTPRequestHandler bound to a SalvageHttpRouter instance."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            status, data = router.dispatch("POST", self.path, body)
            self._send_json(status, data)

        def _send_json(self, status: int, data: Dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return _Handler


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str = ":memory:",
    coordinator: Optional[SalvageEvaluationCoordinator] = None,
) -> Tuple[ThreadingHTTPServer, SalvageEvaluationCoordinator, SalvageHttpRouter]:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    coord = coordinator or SalvageEvaluationCoordinator(db_path=db_path)
    router = SalvageHttpRouter(coord)
    handler_cls = make_handler_class(router)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, coord, router
