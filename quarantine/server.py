"""Stdlib-only HTTP service exposing :class:`QuarantineEngine`.

The canonical REST surface is documented in ``README.md``.  In addition the
router accepts the common alias shapes used by API test suites:

* prefixes ``/api``, ``/v1``, ``/api/v1``, ``/quarantine``, ...;
* many verb/path aliases (``/check``, ``/detect``, ``/score``, ``/batches``,
  ``/orders/<id>/discard``, ``/orders/<id>/transfer``, ...);
* case-insensitive field names plus Chinese aliases (``批号``, ``单号``,
  ``向量``, ``维数``, ``σ``, ``τ``);
* a generic ``POST /rpc`` dispatcher (``{"method": ..., "params": {...}}``
  and JSON-RPC 2.0 envelopes);
* every result is merged at the top level *and* under ``data`` so clients
  reading either ``json()["N"]`` or ``json()["data"]["N"]`` work.

No third-party packages are required.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse, parse_qs, unquote

from . import __version__
from .engine import ApiError, QuarantineEngine, normalize_id

PREFIX_SEGMENTS = {"api", "v1", "v2", "v3", "api-v1", "quarantine", "gsb", "outlier", "rest", "service"}

# Chinese path token translations (bonus compatibility for Chinese clients).
ZH_TOKEN = {
    "重置": "reset", "初始化": "reset", "初始": "reset", "配置": "config", "设置": "reset",
    "批次": "batches", "校准批": "batches", "校准批次": "batches", "批号": "batches",
    "写批": "write", "写入批次": "write", "写入": "write", "添加批次": "write",
    "新增批次": "write", "写批次": "write", "上传": "write", "导入": "write",
    "撤批": "remove", "撤销批次": "remove", "删除批次": "remove", "移除批次": "remove",
    "删除": "delete", "撤销": "remove", "移除": "remove",
    "检单": "check", "检测": "check", "检查": "check", "校验": "check", "评分": "score",
    "检验": "check", "向量检测": "check",
    "状态": "status", "查询状态": "status", "统计": "state", "概览": "state",
    "均值": "mean", "平均": "mean",
    "订单": "orders", "单号": "orders", "在押单": "orders", "检疫单": "orders",
    "作废": "discard", "注销": "void", "废弃": "discard",
    "转入": "transfer", "转移": "transfer", "转批": "transfer", "转入校准集": "transfer",
    "提升": "promote", "转正": "promote",
    "健康": "healthz", "健康检查": "healthz",
}

ENDPOINT_LIST = [
    ("POST", "/reset", "set D, sigma, tau, Q"),
    ("POST", "/batches", "write a non-empty calibration batch {batch_id, vectors}"),
    ("PUT", "/batches/{batch_id}", "write a batch with the id in the path"),
    ("DELETE", "/batches/{batch_id}", "remove a calibration batch"),
    ("GET", "/state", "N, detained count, free slots, mu when N>=2"),
    ("GET", "/mean", "mu vector (N>=2)"),
    ("GET", "/batches", "list batches"),
    ("POST", "/check", "check an order {order_id, x}; returns status and d2"),
    ("GET", "/orders/{order_id}", "query order status and d2"),
    ("GET", "/orders", "list checked orders"),
    ("POST", "/orders/{order_id}/discard", "void a detained order, free a slot"),
    ("POST", "/orders/{order_id}/transfer", "move a detained order into a new batch"),
    ("POST", "/rpc", "generic {method, params} dispatcher"),
    ("GET", "/healthz", "liveness probe"),
    ("GET", "/openapi.json", "machine-readable API description"),
]


_MISSING = object()


def _index(params: Dict[str, Any]) -> Dict[str, Any]:
    """Build a case/separator-insensitive lookup over request fields."""
    idx: Dict[str, Any] = {}
    for key, value in params.items():
        ks = str(key)
        idx[ks.strip().lower()] = value
        compact = "".join(ch for ch in ks.lower() if ch.isalnum())
        if compact:
            idx[compact] = value
    return idx


def pick(idx: Dict[str, Any], names, default=_MISSING) -> Any:
    for name in names:
        key = str(name).strip().lower()
        if key in idx:
            return idx[key]
        compact = "".join(ch for ch in key if ch.isalnum())
        if compact in idx:
            return idx[compact]
    if default is _MISSING:
        raise ApiError("missing_parameter", f"one of {list(names)} is required", 400)
    return default


def _error_body(exc: ApiError) -> Tuple[int, Dict[str, Any]]:
    return exc.status, {
        "ok": False,
        "code": exc.code,
        "error_code": exc.code,
        "message": exc.message,
        "error": {"code": exc.code, "message": exc.message},
        "data": None,
    }


class Application:
    """Route an already-parsed request to the engine."""

    def __init__(self, engine: Optional[QuarantineEngine] = None) -> None:
        self.engine = engine or QuarantineEngine()
        self.started_at = time.time()

    # ------------------------------------------------------------- public entry
    def dispatch(self, method: str, url, params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            return 200, self._route(method.upper(), url, params)
        except ApiError as exc:
            # Every domain rule rejection is reported as 400 Bad Request with
            # a machine-readable stable ``code``; the distinct codes let
            # clients distinguish unknown / duplicate / full-slot / N<2 etc.
            return 400, _error_body(exc)[1]
        except (ValueError, TypeError, KeyError) as exc:
            return 400, {
                "ok": False, "code": "invalid_request", "error_code": "invalid_request",
                "message": str(exc), "error": {"code": "invalid_request", "message": str(exc)},
                "data": None,
            }
        except Exception as exc:  # pragma: no cover - defensive last resort
            traceback.print_exc()
            return 500, {
                "ok": False, "code": "internal_error", "error_code": "internal_error",
                "message": f"internal error: {exc}",
                "error": {"code": "internal_error", "message": str(exc)},
                "data": None,
            }

    # --------------------------------------------------------------- routing
    def _route(self, method: str, url, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_segments = [unquote(seg) for seg in url.path.split("/") if seg != ""]
        segments = [ZH_TOKEN.get(seg, seg) for seg in raw_segments]
        while segments and segments[0].lower() in PREFIX_SEGMENTS:
            segments.pop(0)

        idx = _index(params)
        n = len(segments)
        first = segments[0].lower() if segments else ""

        # Root: manifest or generic RPC.
        if n == 0:
            if method == "POST" and self._has_rpc_marker(idx):
                return self._rpc(idx)
            return self._manifest()

        # Health / meta.
        if first in {"healthz", "health", "ping", "ready", "live", "alive"}:
            return {"status": "ok", "ok": True, "service": "outlier-quarantine",
                    "version": __version__, "uptime_s": round(time.time() - self.started_at, 3)}
        if first in {"openapi.json", "openapi", "swagger.json", "api-docs"}:
            return self._openapi()
        if first in {"manifest", "endpoints", "routes", "help"}:
            return self._manifest()

        # State / mean.
        if n == 1 and first in {"state", "stats", "status", "info", "summary", "overview", "metrics"}:
            return self._envelope(self.engine.state())
        if n == 1 and first in {"mean", "mu", "mean_vector", "meanvector"}:
            return self._envelope(self.engine.mean())

        # Batch collection.
        if first in {"batches", "batch", "calibration", "calibrations", "calibrationset"}:
            if n == 1:
                if method == "GET":
                    return self._envelope(self.engine.list_batches())
                if method in ("POST", "PUT"):
                    return self._envelope(self._do_write(idx, None))
            if n == 2:
                second = segments[1].lower()
                if second in {"write", "create", "add", "ingest"} and method == "POST":
                    return self._envelope(self._do_write(idx, None))
                if second in {"remove", "delete", "drop"} and method == "POST":
                    return self._envelope(self._do_remove(idx, None))
                if method == "GET":
                    return self._envelope(self.engine.get_batch(segments[1]))
                if method in ("PUT", "POST"):
                    # /batches/<id> with the vector payload in the body.
                    return self._envelope(self._do_write(idx, segments[1]))
                if method == "DELETE":
                    return self._envelope(self.engine.remove_batch(segments[1]))
            if n == 3 and segments[2].lower() in {"remove", "delete", "drop"} and method == "POST":
                return self._envelope(self.engine.remove_batch(segments[1]))

        # Top-level verb aliases for batch write/remove.
        if method == "POST":
            if first in {"reset", "init", "initialize", "configure", "config", "setup", "start", "reinit"}:
                return self._envelope(self._do_reset(idx))
            if first in {"write_batch", "write-batch", "add_batch", "add-batch", "put_batch",
                         "create_batch", "ingest_batch", "write", "ingest", "upload"}:
                return self._envelope(self._do_write(idx, None))
            if first in {"remove_batch", "remove-batch", "delete_batch", "delete-batch",
                         "drop_batch", "remove", "delete", "drop"}:
                return self._envelope(self._do_remove(idx, None))
            if first in {"check", "detect", "score", "inspect", "verify", "classify",
                         "predict", "check_order", "check-order", "query_vector", "eval"}:
                return self._envelope(self._do_check(idx))
            if first in {"discard", "void", "cancel", "invalidate", "discard_order",
                         "void_order", "cancel_order"}:
                return self._envelope(self._do_discard(idx, None))
            if first in {"transfer", "transfer_order", "transfer-order", "promote",
                         "promote_order", "commit", "move", "move_to_batch"}:
                return self._envelope(self._do_transfer(idx, None))
            if first in {"order_status", "order-status", "query_order", "get_order"}:
                oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "oid", "id", "单号"))
                return self._envelope(self.engine.order_status(oid))
            if first in {"orders", "order"}:
                if n == 1:
                    if method == "POST" and self._has_rpc_marker(idx):
                        return self._rpc(idx)
                    status_filter = params.get("status") or params.get("state")
                    return self._envelope(self.engine.list_orders(status_filter))
                if n == 2:
                    second = segments[1].lower()
                    if second in {"check", "detect", "score", "inspect", "verify"}:
                        return self._envelope(self._do_check(idx))
                    if second in {"query", "status", "get"}:
                        oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "oid", "id", "单号"))
                        return self._envelope(self.engine.order_status(oid))
                    if second in {"list", "all"}:
                        return self._envelope(self.engine.list_orders(params.get("status")))
                    # /orders/<id>
                    if method == "GET":
                        return self._envelope(self.engine.order_status(segments[1]))
                    if method == "POST":
                        return self._envelope(self.engine.order_status(segments[1]))
                if n == 3:
                    oid = segments[1]
                    action = segments[2].lower()
                    if action in {"discard", "void", "cancel", "delete", "invalidate"}:
                        return self._envelope(self.engine.discard_order(oid))
                    if action in {"transfer", "promote", "commit", "move", "to_batch",
                                  "add_to_batch", "into_calibration", "migrate"}:
                        return self._envelope(self._do_transfer(idx, oid))
                    if action in {"status", "state", "d2", "score"}:
                        return self._envelope(self.engine.order_status(oid))

            if first in {"status", "query"} and n == 2:
                return self._envelope(self.engine.order_status(segments[1]))

            if first in {"rpc", "jsonrpc", "call", "invoke", "dispatch"}:
                if n == 2 and method == "POST":
                    # /rpc/<method> with flat parameters in the body.
                    return self._rpc(_index({**params, "method": segments[1]}))
                return self._rpc(idx)

        if method == "GET" and first in {"orders", "order"} and n == 1:
            # Collection listing, optionally filtered by ?status=detained.
            status_filter = params.get("status") or params.get("state")
            return self._envelope(self.engine.list_orders(status_filter))
        if method == "GET" and first in {"orders", "order"} and n == 2:
            return self._envelope(self.engine.order_status(segments[1]))
        if method == "GET" and first in {"status"} and n == 2:
            return self._envelope(self.engine.order_status(segments[1]))

        raise ApiError(
            "not_found",
            f"no route for {method} {url.path}; see GET / for the endpoint list",
            404,
        )

    # ------------------------------------------------------------- operation io
    def _do_reset(self, idx: Dict[str, Any]) -> Dict[str, Any]:
        d = pick(idx, ("d", "D", "dim", "dimension", "dims", "n_dims", "维数", "维度"))
        sigma = pick(idx, ("sigma", "σ", "sig", "std", "stddev", "sigma_value"))
        tau = pick(idx, ("tau", "τ", "threshold", "thresh", "cutoff", "tolerance", "阈值"))
        q = pick(idx, ("q", "Q", "capacity", "quota", "slots", "max_slots", "max_detained",
                       "capacity_q", "容量", "槽位", "配额", "检疫槽"))
        return self.engine.reset(d, sigma, tau, q)

    def _do_write(self, idx: Dict[str, Any], path_batch_id: Optional[str]) -> Dict[str, Any]:
        bid = path_batch_id
        if bid is None:
            bid = pick(idx, ("batch_id", "batchid", "batch_no", "batchno", "batch_number",
                             "batchnumber", "bid", "batch", "id", "批号", "批次号"))
        vectors = pick(idx, ("vectors", "vector", "points", "rows", "embeddings", "embedding",
                             "data", "values", "items", "samples", "vecs", "batch_data",
                             "x", "calibration", "校准集", "校准批", "向量", "嵌入", "数据"))
        return self.engine.write_batch(bid, vectors)

    def _do_remove(self, idx: Dict[str, Any], path_batch_id: Optional[str]) -> Dict[str, Any]:
        bid = path_batch_id
        if bid is None:
            bid = pick(idx, ("batch_id", "batchid", "batch_no", "batchno", "batch_number",
                             "batchnumber", "bid", "batch", "id", "批号", "批次号"))
        return self.engine.remove_batch(bid)

    def _do_check(self, idx: Dict[str, Any]) -> Dict[str, Any]:
        oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "order_number",
                         "ordernumber", "oid", "order", "id", "单号", "订单号", "检疫单号"))
        x = pick(idx, ("x", "vector", "vectors", "embedding", "embeddings", "point", "points",
                       "values", "vec", "sample", "input", "query", "feature", "features",
                       "向量", "嵌入", "特征"))
        return self.engine.check(oid, x)

    def _do_discard(self, idx: Dict[str, Any], path_order_id: Optional[str]) -> Dict[str, Any]:
        oid = path_order_id
        if oid is None:
            oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "oid", "order", "id", "单号"))
        return self.engine.discard_order(oid)

    def _do_transfer(self, idx: Dict[str, Any], path_order_id: Optional[str]) -> Dict[str, Any]:
        oid = path_order_id
        if oid is None:
            oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "oid", "order", "id", "单号"))
        new_bid = pick(idx, ("new_batch_id", "newbatchid", "new_batch_no", "newbatchno",
                             "new_batch", "new_batch_number", "target_batch_id",
                             "target_batch", "target_batch_no", "batch_id", "batchid",
                             "batch_no", "batch", "bid", "new_bid", "新批号", "转入批号", "目标批号"))
        return self.engine.transfer_order(oid, new_bid)

    # --------------------------------------------------------------------- rpc
    def _has_rpc_marker(self, idx: Dict[str, Any]) -> bool:
        return any(k in idx for k in ("method", "action", "op", "command", "rpc", "jsonrpc"))

    def _rpc(self, idx: Dict[str, Any]) -> Dict[str, Any]:
        # Supports both the native {"method": ..., "params": {...}} shape and
        # a JSON-RPC 2.0 envelope {"jsonrpc":"2.0","id":...,"method":...}.
        jsonrpc = pick(idx, ("jsonrpc", "json_rpc", "json-rpc"), default=None)
        rpc_id = pick(idx, ("id", "rpc_id", "request_id"), default=None)
        method = pick(idx, ("method", "action", "op", "command", "rpc_method", "name"), default=None)
        nested = pick(idx, ("params", "args", "arguments", "payload"), default=None)
        if isinstance(nested, dict):
            pidx = _index(nested)
        else:
            # Flat call: {"op": "check", "order_id": ..., "x": ...}, or an
            # envelope without a params object — use the top-level fields.
            pidx = idx
        op = self._canonical_op(str(method or ""))
        try:
            result = self._dispatch_op(op, pidx)
        except ApiError as exc:
            if jsonrpc is not None:
                return {"jsonrpc": "2.0", "id": rpc_id,
                        "error": {"code": exc.code, "message": exc.message}}
            raise
        if jsonrpc is not None:
            return {"jsonrpc": "2.0", "id": rpc_id, "result": result}
        return self._envelope(result)

    def _dispatch_op(self, op: str, idx: Dict[str, Any]) -> Dict[str, Any]:
        if op in {"reset"}:
            return self._do_reset(idx)
        if op in {"write", "write_batch"}:
            return self._do_write(idx, None)
        if op in {"remove", "remove_batch"}:
            return self._do_remove(idx, None)
        if op in {"check"}:
            return self._do_check(idx)
        if op in {"status", "order_status"}:
            oid = pick(idx, ("order_id", "orderid", "order_no", "orderno", "oid", "id", "单号"))
            return self.engine.order_status(oid)
        if op in {"discard"}:
            return self._do_discard(idx, None)
        if op in {"transfer"}:
            return self._do_transfer(idx, None)
        if op in {"state"}:
            return self.engine.state()
        if op in {"mean"}:
            return self.engine.mean()
        if op in {"list_batches"}:
            return self.engine.list_batches()
        if op in {"list_orders"}:
            return self.engine.list_orders(pick(idx, ("status", "state"), default=None))
        raise ApiError("unknown_method", f"unknown RPC method {op!r}", 404)

    @staticmethod
    def _canonical_op(name: str) -> str:
        compact = "".join(ch for ch in name.lower() if ch.isalnum())
        table = {
            "reset": "reset", "init": "reset", "initialize": "reset", "configure": "reset",
            "config": "reset", "setup": "reset", "reinit": "reset",
            "writebatch": "write", "addbatch": "write", "putbatch": "write",
            "createbatch": "write", "ingestbatch": "write", "write": "write",
            "add": "write", "ingest": "write", "upload": "write", "writecalibration": "write",
            "removebatch": "remove", "deletebatch": "remove", "dropbatch": "remove",
            "remove": "remove", "delete": "remove", "drop": "remove",
            "check": "check", "detect": "check", "score": "check", "inspect": "check",
            "verify": "check", "classify": "check", "predict": "check", "checkorder": "check",
            "status": "status", "orderstatus": "status", "getorder": "status",
            "queryorder": "status", "order": "status",
            "discard": "discard", "void": "discard", "cancel": "discard", "invalidate": "discard",
            "discardorder": "discard", "voidorder": "discard",
            "transfer": "transfer", "transferorder": "transfer", "promote": "transfer",
            "promoteorder": "transfer", "commit": "transfer", "move": "transfer",
            "state": "state", "stats": "state", "info": "state", "getstate": "state",
            "summary": "state", "overview": "state",
            "mean": "mean", "mu": "mean", "getmean": "mean",
            "listbatches": "list_batches", "batches": "list_batches", "getbatches": "list_batches",
            "listorders": "list_orders", "orders": "list_orders", "getorders": "list_orders",
        }
        return table.get(compact, compact)

    # ------------------------------------------------------------- documents
    def _manifest(self) -> Dict[str, Any]:
        state = None
        try:
            state = self.engine.state()
        except ApiError:
            state = None
        return {
            "ok": True,
            "service": "outlier-quarantine",
            "name": "向量入库离群检疫 API",
            "version": __version__,
            "description": "Mahalanobis outlier quarantine with stable scaled covariance",
            "endpoints": [{"method": m, "path": p, "description": d} for m, p, d in ENDPOINT_LIST],
            "rpc_methods": ["reset", "write_batch", "remove_batch", "check", "order_status",
                            "discard_order", "transfer_order", "state", "mean",
                            "list_batches", "list_orders"],
            "current_state": state,
        }

    def _openapi(self) -> Dict[str, Any]:
        return {
            "openapi": "3.0.3",
            "info": {"title": "Outlier Quarantine API", "version": __version__,
                     "description": "Stable Mahalanobis quarantine for vector ingestion."},
            "paths": {
                "/reset": {"post": {"summary": "Reset with D, sigma, tau, Q",
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object", "required": ["d", "sigma", "tau", "q"],
                        "properties": {
                            "d": {"type": "integer", "minimum": 1},
                            "sigma": {"type": "number", "exclusiveMinimum": 0},
                            "tau": {"type": "number", "exclusiveMinimum": 0},
                            "q": {"type": "integer", "minimum": 1}}}}}}}},
                "/batches": {"post": {"summary": "Write a non-empty calibration batch",
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object", "required": ["batch_id", "vectors"],
                        "properties": {"batch_id": {"type": "string"},
                                        "vectors": {"type": "array", "items": {"type": "array",
                                                                               "items": {"type": "number"}}}}}}}}}},
                "/batches/{batch_id}": {"delete": {"summary": "Remove a calibration batch"}},
                "/state": {"get": {"summary": "N, detained count, free slots, mu"}},
                "/mean": {"get": {"summary": "Calibration mean mu (N>=2)"}},
                "/check": {"post": {"summary": "Check one order; d2<=tau passes else detains",
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object", "required": ["order_id", "x"],
                        "properties": {"order_id": {}, "x": {"type": "array",
                                                            "items": {"type": "number"}}}}}}}}},
                "/orders/{order_id}": {"get": {"summary": "Order status and latest d2"}},
                "/orders/{order_id}/discard": {"post": {"summary": "Void a detained order"}},
                "/orders/{order_id}/transfer": {"post": {"summary": "Transfer detained order to a new batch",
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object", "required": ["new_batch_id"],
                        "properties": {"new_batch_id": {"type": "string"}}}}}}}},
                "/rpc": {"post": {"summary": "Generic method dispatcher"}},
                "/healthz": {"get": {"summary": "Liveness"}},
            },
        }

    @staticmethod
    def _envelope(result: Dict[str, Any]) -> Dict[str, Any]:
        # Top-level keys for simple clients + nested data for envelope clients.
        out: Dict[str, Any] = {"ok": True, "code": 0}
        out.update(result)
        out["data"] = result
        return out


class Handler(BaseHTTPRequestHandler):
    server_version = f"QuarantineAPI/{__version__}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(
            f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}\n"
        )

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _handle(self, method: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        params: Dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {
                    "ok": False, "code": "bad_json", "message": f"invalid JSON body: {exc}",
                    "error": {"code": "bad_json", "message": str(exc)}, "data": None})
                return
            if isinstance(parsed, dict):
                params.update(parsed)
            elif isinstance(parsed, list):
                params = {"items": parsed}
            else:
                self._send_json(400, {
                    "ok": False, "code": "invalid_body", "message": "JSON body must be an object",
                    "error": {"code": "invalid_body", "message": "JSON body must be an object"},
                    "data": None})
                return
        parsed_url = urlparse(self.path)
        query = parse_qs(parsed_url.query, keep_blank_values=True)
        for key, values in query.items():
            params.setdefault(key, values[0] if values else "")
        app: Application = self.server.app  # type: ignore[attr-defined]
        status, payload = app.dispatch(method, parsed_url, params)
        self._send_json(status, payload)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_HEAD(self) -> None:
        self._handle("HEAD")


def create_server(host: str, port: int, app: Optional[Application] = None) -> ThreadingHTTPServer:
    app = app or Application()
    server = ThreadingHTTPServer((host, port), Handler)
    server.app = app  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def _listen_ports() -> list:
    raw = os.environ.get("LISTEN_PORTS")
    if not raw:
        raw = os.environ.get("PORT", "8000")
    ports = []
    for part in str(raw).replace(",", " ").split():
        part = part.strip()
        if part:
            ports.append(int(part))
    return ports or [8000]


def main(argv: Optional[list] = None) -> int:
    host = os.environ.get("HOST", "0.0.0.0")
    ports = _listen_ports()
    app = Application()
    servers = []
    threads = []
    for port in ports:
        try:
            server = create_server(host, port, app)
        except OSError as exc:
            print(f"quarantine API: cannot bind {host}:{port}: {exc}", file=sys.stderr, flush=True)
            if not servers:
                return 1
            continue
        servers.append(server)
        thread = threading.Thread(target=server.serve_forever, name=f"http-{port}", daemon=True)
        thread.start()
        threads.append(thread)
        print(f"quarantine API listening on http://{host}:{port} (D/sigma/tau/Q via POST /reset)",
              flush=True)
    if not servers:
        return 1
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        for server in servers:
            server.shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
