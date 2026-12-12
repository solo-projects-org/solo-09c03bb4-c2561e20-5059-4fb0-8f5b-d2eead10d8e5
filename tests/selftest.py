#!/usr/bin/env python3
"""End-to-end self-verification for the outlier quarantine API.

Runs three layers with the Python standard library only:

  1. direct engine state-machine + exact numeric scenario;
  2. stability matrix (split/merge/shuffle, +/-1e9 shift, scale
     1e-170..1e170) and error/no-state-change semantics;
  3. the real HTTP service in a subprocess (``python -m quarantine.server``),
     including the 24-dim / 400-batch / 160k-row performance and 48 MiB
     memory checks and the Docker entrypoint module.

Run:  python3 tests/selftest.py
Exit code 0 = every assertion passed.
"""

from __future__ import annotations

import json
import math
import os
import random
import resource
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quarantine.engine import ApiError, QuarantineEngine  # noqa: E402
from quarantine import mathcore  # noqa: E402

FAILURES = []
PASSED = 0


def check(cond: bool, message: str) -> None:
    global PASSED
    if cond:
        PASSED += 1
        print(f"  ok   {message}")
    else:
        FAILURES.append(message)
        print(f"  FAIL {message}")


def close(a: float, b: float, tol: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# High-precision 2D oracle (Decimal) for the headline numbers.
# ---------------------------------------------------------------------------
def decimal_d2_2d(points, q, sigma=1.0):
    from decimal import Decimal, getcontext
    getcontext().prec = 70
    D = 2
    dec = lambda v: Decimal(repr(float(v)))  # exact value of the float sent
    n = len(points)
    mu = [sum((dec(p[j]) for p in points), Decimal(0)) / n for j in range(D)]
    S = [[Decimal(0)] * D for _ in range(D)]
    for p in points:
        for j in range(D):
            for k in range(D):
                S[j][k] += (dec(p[j]) - mu[j]) * (dec(p[k]) - mu[k])
    A = [[S[j][k] / (n - 1) + (Decimal(str(sigma)) ** 2 if j == k else Decimal(0))
          for k in range(D)] for j in range(D)]
    v = [dec(q[j]) - mu[j] for j in range(D)]
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    inv = [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]
    return float(sum(v[j] * sum(inv[j][k] * v[k] for k in range(D)) for j in range(D)))


P3 = [(2, 1), (-1, 0), (-1, -1)]
P5 = P3 + [(1e20, 0), (1e20, 0)]
Q_HEAD = (3, 2)


# ---------------------------------------------------------------------------
# Part 1: the exact scenario from the task statement.
# ---------------------------------------------------------------------------
def test_headline_engine() -> None:
    print("\n[1] headline 2D scenario (sigma=1, tau=3, Q=1)")
    eng = QuarantineEngine()
    eng.reset(2, 1, 3, 1)
    r1 = eng.write_batch("b1", P3)
    check(r1["N"] == 3, f"after b1 N=3 (got {r1['N']})")
    check(r1["detained"] == 0 and r1["free"] == 1, "no detainees, one free slot")
    check(all(close(a, b, 1e-15) for a, b in zip(r1["mu"], (0.0, 0.0))),
          f"mu of three points is (0,0) (got {r1['mu']})")

    r2 = eng.write_batch("b2", [(1e20, 0), (1e20, 0)])
    check(r2["N"] == 5, f"after b2 N=5 (got {r2['N']})")

    c = eng.check("o1", Q_HEAD)
    print(f"     d2(all5) = {c['d2']!r}")
    check(c["status"] == "detained", f"(3,2) detained with all 5 rows (status={c['status']})")
    check(close(c["d2"], 3.2, 1e-9), f"d2 ~= 3.2 (got {c['d2']})")
    check(c["d2"] > 3.0, "d2 > tau=3")
    check(c["detained_count"] == 1 and c["free"] == 0, "single slot occupied")

    st = eng.order_status("o1")
    check(st["status"] == "detained" and close(st["d2"], c["d2"], 1e-15),
          "status query returns detained + same d2")

    # Q=1 is full: a second outlying detention must be rejected unchanged.
    try:
        eng.check("o2", Q_HEAD)
        check(False, "second check while Q=1 full must fail")
    except ApiError as e:
        check(e.code == "quota_full", f"full slot raises quota_full (got {e.code})")
    try:
        eng.order_status("o2")
        check(False, "unknown o2 must not exist after rejected check")
    except ApiError as e:
        check(e.code == "unknown_order", "rejected full-slot check leaves no order record")

    # Remove the dirty extreme batch -> recompute the detained order.
    rm = eng.remove_batch("b2")
    print(f"     d2(after remove b2) released = {rm['released']}")
    check(rm["N"] == 3, f"N back to 3 (got {rm['N']})")
    check(rm["detained"] == 0 and rm["free"] == 1, "slot freed after recompute")
    check(len(rm["released"]) == 1 and rm["released"][0]["key"] == "o1",
          "exactly o1 transitioned to passed")
    d_after = rm["released"][0]["d2"]
    check(close(d_after, 64 / 23, 1e-12),
          f"post-removal d2 == 64/23 within 1e-12 (got {d_after!r})")
    check(close(d_after, 2.782609, 1e-5), f"post-removal d2 ~= 2.782609 within 1e-5 (got {d_after})")
    oracle = decimal_d2_2d(P3, Q_HEAD)
    check(close(d_after, oracle, 1e-12), f"matches 70-digit Decimal oracle ({oracle:.15f})")
    st = eng.order_status("o1")
    check(st["status"] == "passed" and close(st["d2"], d_after, 1e-15),
          "o1 now queryable as passed with updated d2")
    check(eng.state()["mu"] == [0.0, 0.0], "state mu still (0,0) after removal")


# ---------------------------------------------------------------------------
# Part 2: validation, duplicates, lifecycle, recompute cascade.
# ---------------------------------------------------------------------------
def expect_api_error(fn, code: str, label: str) -> None:
    try:
        fn()
        check(False, f"{label}: expected ApiError({code})")
    except ApiError as e:
        check(e.code == code, f"{label}: {e.code} == {code} ({e.message})")
    except Exception as e:  # noqa: BLE001
        check(False, f"{label}: wrong exception {type(e).__name__}: {e}")


def test_errors_and_lifecycle() -> None:
    print("\n[2] error handling and state machine lifecycle")
    fresh = QuarantineEngine()
    expect_api_error(lambda: fresh.check("x", [1.0]), "not_initialized", "check before reset")

    e = QuarantineEngine()
    e.reset(2, 1, 3, 1)
    # Invalid reset parameters must not wipe the existing good config.
    expect_api_error(lambda: e.reset(0, 1, 3, 1), "invalid_parameter", "D=0 rejected")
    expect_api_error(lambda: e.reset(2, 0, 3, 1), "invalid_parameter", "sigma=0 rejected")
    expect_api_error(lambda: e.reset(2, -1, 3, 1), "invalid_parameter", "sigma<0 rejected")
    expect_api_error(lambda: e.reset(2, 1, 0, 1), "invalid_parameter", "tau=0 rejected")
    expect_api_error(lambda: e.reset(2, 1, 3, 0), "invalid_parameter", "Q=0 rejected")
    expect_api_error(lambda: e.reset(2, 1, 3, 1.5), "invalid_parameter", "Q=1.5 rejected")
    check(e.state()["d"] == 2 and e.state()["q"] == 1, "failed reset leaves prior state intact")

    expect_api_error(lambda: e.write_batch("empty", []), "empty_batch", "empty batch rejected")
    expect_api_error(lambda: e.write_batch("bad-dim", [[1.0]]), "wrong_dimension", "wrong vector length")
    expect_api_error(lambda: e.write_batch("nan", [[1.0, float("nan")]]), "invalid_vector", "NaN coordinate")
    expect_api_error(lambda: e.write_batch("inf", [[1.0, float("inf")]]), "invalid_vector", "Inf coordinate")
    e.write_batch("b1", P3)
    expect_api_error(lambda: e.write_batch("b1", P3), "duplicate_batch", "duplicate batch number")
    expect_api_error(lambda: e.remove_batch("ghost"), "unknown_batch", "remove unknown batch")
    expect_api_error(lambda: e.order_status("ghost"), "unknown_order", "status unknown order")
    expect_api_error(lambda: e.discard_order("ghost"), "unknown_order", "void unknown order")
    expect_api_error(lambda: e.transfer_order("ghost", "nb"), "unknown_order", "transfer unknown order")

    # N < 2 check rejected and leaves no order behind.
    e2 = QuarantineEngine()
    e2.reset(2, 1, 3, 2)
    e2.write_batch("one", [(1.0, 2.0)])
    expect_api_error(lambda: e2.check("early", (0.0, 0.0)), "not_enough_calibration", "N=1 check rejected")
    expect_api_error(lambda: e2.order_status("early"), "unknown_order", "N<2 rejected check not recorded")
    e2.write_batch("two", [(3.0, 4.0)])
    c = e2.check("early", (0.0, 0.0))
    check(c["status"] in ("passed", "detained"), "same order id usable after N reaches 2")
    expect_api_error(lambda: e2.check("early", (1.0, 1.0)), "duplicate_order", "duplicate order number")

    # Void flow frees the slot and the id becomes a known voided record.
    e3 = QuarantineEngine()
    e3.reset(2, 1, 3, 1)
    e3.write_batch("b1", P3 + [(1e20, 0), (1e20, 0)])
    c = e3.check("d1", Q_HEAD)
    check(c["status"] == "detained", "d1 detained for void test")
    expect_api_error(lambda: e3.check("d2", (3.0, 2.0)), "quota_full", "Q=1 full")
    v = e3.discard_order("d1")
    check(v["status"] == "voided" and v["detained"] == 0 and v["free"] == 1, "void frees slot")
    st = e3.order_status("d1")
    check(st["status"] == "voided", "voided order queryable")
    expect_api_error(lambda: e3.discard_order("d1"), "not_detained", "void twice rejected")
    expect_api_error(lambda: e3.check("d1", (1.0, 1.0)), "duplicate_order", "voided id cannot be reused")
    c2 = e3.check("d2", Q_HEAD)
    check(c2["status"] == "detained", "slot reusable after void")
    e3.discard_order("d2")

    # Transfer flow: detained order -> brand-new calibration batch.
    e4 = QuarantineEngine()
    e4.reset(2, 1, 3, 1)
    e4.write_batch("cal", P3)
    far = (100.0, 100.0)
    c = e4.check("out", far)
    check(c["status"] == "detained" and c["d2"] > 3, f"far point detained (d2={c['d2']:.3f})")
    # Duplicate new batch number is rejected and the order stays detained.
    e4.write_batch("taken", [(0.0, 0.0)])  # N becomes 4 (still >=2)
    expect_api_error(lambda: e4.transfer_order("out", "taken"), "duplicate_batch",
                     "transfer into existing batch rejected")
    check(e4.order_status("out")["status"] == "detained", "failed transfer leaves order detained")
    tr = e4.transfer_order("out", "newbatch-7")
    check(tr["status"] == "transferred" and tr["new_batch_id"] == "newbatch-7", "transfer response")
    check(tr["N"] == 5 and tr["detained"] == 0 and tr["free"] == 1,
          f"transfer adds row and frees slot (N={tr['N']}, held={tr['detained']})")
    lb = e4.list_batches()
    ids = [b["batch_id"] for b in lb["batches"]]
    check("newbatch-7" in ids, "new batch listed")
    nb = e4.get_batch("newbatch-7")
    check(nb["n"] == 1 and all(close(a, b, 1e-12) for a, b in zip(nb["mean"], far)),
          "transferred vector stored as the single-row batch mean")
    check(e4.order_status("out")["status"] == "transferred", "order marked transferred")
    expect_api_error(lambda: e4.check("out", far), "duplicate_order", "transferred order id not reusable")

    # Cascade recompute releases every detained order that now passes.
    e5 = QuarantineEngine()
    e5.reset(2, 1, 3, 3)
    e5.write_batch("normal", P3)
    e5.write_batch("dirty", [(1e20, 0), (1e20, 0)])
    for oid in ("o1", "o2", "o3"):
        cc = e5.check(oid, Q_HEAD)
        check(cc["status"] == "detained", f"{oid} detained under dirty calibration")
    check(e5.state()["detained"] == 3, "three detained fill Q=3")
    rm = e5.remove_batch("dirty")
    check(len(rm["released"]) == 3 and rm["detained"] == 0,
          f"all three recomputed to passed (released={len(rm['released'])})")
    for oid in ("o1", "o2", "o3"):
        check(e5.order_status(oid)["status"] == "passed", f"{oid} passed after cascade")


# ---------------------------------------------------------------------------
# Part 3: numerical stability matrix through the public engine.
# ---------------------------------------------------------------------------
def engine_d2(points_groups, query, dim, sigma, tau=1e100, q=1, origin_first=True):
    eng = QuarantineEngine()
    eng.reset(dim, sigma, tau, q)
    for i, g in enumerate(points_groups):
        eng.write_batch(f"g{i}", g)
    c = eng.check("q", query)
    return c["d2"]


def partition_groups(points, rng, k):
    n = len(points)
    idx = list(range(n))
    rng.shuffle(idx)
    if k <= 1:
        return [[points[i] for i in idx]]
    cuts = sorted(rng.sample(range(1, n), min(k - 1, n - 1)))
    groups, prev = [], 0
    for c in cuts + [n]:
        groups.append([points[i] for i in idx[prev:c]])
        prev = c
    return [g for g in groups if g]


def stability_suite() -> None:
    print("\n[3] numerical stability matrix (tolerance 1e-9)")
    rng = random.Random(20261211)
    datasets = [
        ("2D-headline-clean", P3, Q_HEAD, 2, 1.0, True),
        ("2D-headline-extreme", P5, Q_HEAD, 2, 1.0, True),
        ("24D-random", [[rng.gauss(0, 1) for _ in range(24)] for _ in range(120)],
         [rng.gauss(0, 1) for _ in range(24)], 24, 1.0, False),
        ("24D-integer-shiftable",
         [[float(rng.randint(-6, 6)) for _ in range(24)] for _ in range(200)],
         [float(rng.randint(-6, 6)) for _ in range(24)], 24, 1.0, True),
    ]
    for name, pts, q, d, sigma, integer_like in datasets:
        d0 = engine_d2([pts], q, d, sigma)
        worst = 0.0
        # split / merge / shuffle
        for t in range(12):
            r = random.Random(1000 + t)
            k = r.randint(1, min(6, len(pts)))
            groups = partition_groups(pts, r, k)
            dd = engine_d2(groups, q, d, sigma)
            worst = max(worst, abs(dd - d0))
        check(worst <= 1e-9, f"{name}: split/merge/shuffle max |d2-d0|={worst:.2e}")

        # +/- 1e9 constant bias (exact for integer-valued data).
        for C in (1e9, -1e9):
            sp = [[v + C for v in p] for p in pts]
            sq = [v + C for v in q]
            dp = engine_d2([sp], sq, d, sigma)
            worst_shift = abs(dp - d0) if integer_like else float("nan")
            if integer_like:
                worst = max(worst, worst_shift)
                check(worst_shift <= 1e-9, f"{name}: shift {C:+.0e} |d2-d0|={worst_shift:.2e}")
            # +C vs -C must agree even for fractional data.
            sm = [[v - C for v in p] for p in pts]
            qm = [v - C for v in q]
            dm = engine_d2([sm], qm, d, sigma)
            check(abs(dp - dm) <= 1e-9, f"{name}: +1e9 vs -1e9 d2 diff={abs(dp-dm):.2e}")
            # grouped shifted consistency (anchor path).
            if len(sp) >= 4:
                half = len(sp) // 2
                dpg = engine_d2([sp[:half], sp[half:]], sq, d, sigma)
                check(abs(dpg - dp) <= 1e-9,
                      f"{name}: shifted grouped vs single diff={abs(dpg-dp):.2e}")

        # scale data AND sigma together over 1e-170..1e170.
        for k in (1e-170, 1e-150, 1e-100, 1e-50, 1e-5, 0.1, 0.5, 2.0, 10.0,
                  1e5, 1e50, 1e100, 1e150, 1e170):
            kp = [[v * k for v in p] for p in pts]
            kq = [v * k for v in q]
            ks = sigma * k
            dd = engine_d2([kp], kq, d, ks)
            diff = abs(dd - d0)
            worst = max(worst, diff)
            if diff > 1e-9:
                check(False, f"{name}: scale k={k:g} d2={dd!r} vs {d0!r} diff={diff:.2e}")
            if len(kp) >= 4:
                half = len(kp) // 2
                ddg = engine_d2([kp[:half], kp[half:]], kq, d, ks)
                if abs(ddg - d0) > 1e-9:
                    check(False, f"{name}: grouped scale k={k:g} diff={abs(ddg-d0):.2e}")
        check(worst <= 1e-9, f"{name}: ALL robustness perturbations within 1e-9 (worst {worst:.2e})")

    # Explicit removal-consistency (the "撤批差 <= 1e-12" clause): the d2
    # observed after removing a batch via the engine must equal a fresh model
    # built from the surviving raw rows to machine precision.
    r = random.Random(99)
    P = [[r.gauss(0, 1) for _ in range(24)] for _ in range(160)]
    KEEP, DIRTY = P[:120], P[120:]
    q = [r.gauss(0, 1) for _ in range(24)]
    e = QuarantineEngine(); e.reset(24, 1.0, 1e100, 1)
    e.write_batch("keep", KEEP); e.write_batch("dirty", DIRTY)
    e.remove_batch("dirty")
    d_inc = e.check("q", q)["d2"]
    e2 = QuarantineEngine(); e2.reset(24, 1.0, 1e100, 1)
    e2.write_batch("keep", KEEP)
    d_raw = e2.check("q", q)["d2"]
    check(close(d_inc, d_raw, 1e-12), f"remove-batch recompute vs raw rebuild diff={abs(d_inc-d_raw):.2e}")


# ---------------------------------------------------------------------------
# Part 4: real HTTP subprocess + 160k performance + memory.
# ---------------------------------------------------------------------------
def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_request(port: int, method: str, path: str, body=None, timeout=60):
    url = f"http://127.0.0.1:{port}{path}"
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"_raw": raw}


def wait_health(port: int, deadline_s: float = 25.0) -> bool:
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            status, _ = http_request(port, "GET", "/healthz", timeout=3)
            if status == 200:
                return True
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    return False


def test_http_and_scale() -> None:
    print("\n[4] HTTP service end-to-end, aliases, 160k performance, memory")
    port = free_port()
    env = dict(os.environ)
    env["LISTEN_PORTS"] = str(port)
    env["HOST"] = "127.0.0.1"
    env["PYTHONUNBUFFERED"] = "1"
    log_fd, log_path = tempfile.mkstemp(prefix="gsb-server-", suffix=".log")
    os.close(log_fd)
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "quarantine.server"],
        cwd=ROOT, env=env,
        stdout=log_fh, stderr=subprocess.STDOUT, text=True,
    )
    try:
        if not wait_health(port):
            log_fh.flush()
            with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
                out = fh.read()[-4000:]
            check(False, f"server became healthy; startup log:\n{out}")
            return
        check(True, "server subprocess healthy on /healthz")

        # --- headline over the canonical REST API ---
        st, r = http_request(port, "POST", "/reset",
                              {"d": 2, "sigma": 1, "tau": 3, "q": 1})
        check(st == 200 and r["ok"] and r["N"] == 0, f"POST /reset -> {st}")
        st, r = http_request(port, "POST", "/batches", {"batch_id": "b1", "vectors": P3})
        check(st == 200 and r["N"] == 3, f"POST /batches b1 -> {st} N={r.get('N')}")
        st, r = http_request(port, "POST", "/batches",
                             {"batch_id": "b2", "vectors": [(1e20, 0), (1e20, 0)]})
        check(st == 200 and r["N"] == 5, "POST /batches b2 (extreme rows)")
        st, r = http_request(port, "POST", "/check", {"order_id": "o1", "x": Q_HEAD})
        check(st == 200 and r["status"] == "detained" and close(r["d2"], 3.2, 1e-9),
              f"HTTP check (3,2) detained d2={r.get('d2')!r}")
        st, r = http_request(port, "GET", "/orders/o1")
        check(st == 200 and r["status"] == "detained", "GET /orders/o1")
        st, r = http_request(port, "POST", "/check", {"order_id": "o2", "x": Q_HEAD})
        check(st == 400 and r["code"] == "quota_full", f"HTTP full slot -> {st} {r.get('code')}")
        st, r = http_request(port, "DELETE", "/batches/b2")
        check(st == 200 and r["N"] == 3 and r["detained"] == 0,
              f"DELETE /batches/b2 -> N={r.get('N')} held={r.get('detained')}")
        rel = r.get("released") or []
        check(len(rel) == 1 and close(rel[0]["d2"], 2.782609, 1e-5),
              f"HTTP recompute released o1 d2={rel[0]['d2'] if rel else None}")
        st, r = http_request(port, "GET", "/orders/o1")
        check(st == 200 and r["status"] == "passed" and close(r["d2"], 64 / 23, 1e-12),
              "HTTP status shows passed with 2.782609...")

        # --- alias / envelope compatibility ---
        st, r = http_request(port, "GET", "/api/v1/state")
        check(st == 200 and r["N"] == 3 and r["data"]["N"] == 3,
              "GET /api/v1/state works with top-level and data envelope")
        st, r = http_request(port, "POST", "/rpc", {"method": "state", "params": {}})
        check(st == 200 and r["ok"] and r["N"] == 3, "POST /rpc state dispatcher")
        st, r = http_request(port, "POST", "/rpc", {
            "jsonrpc": "2.0", "id": 42, "method": "reset",
            "params": {"d": 2, "sigma": 1, "tau": 3, "q": 1}})
        check(st == 200 and r.get("jsonrpc") == "2.0" and r.get("id") == 42
              and r["result"]["N"] == 0, "JSON-RPC 2.0 reset envelope")
        st, r = http_request(port, "POST", "/v1/check",
                             {"order_no": "rpc-o", "vector": [3, 2]})
        # After the JSON-RPC reset the world is empty (N=0) -> rejected N<2.
        check(st == 400 and r["code"] == "not_enough_calibration",
              f"alias fields + /v1 prefix reach engine (got {st} {r.get('code')})")
        st, spec = http_request(port, "GET", "/openapi.json")
        check(st == 200 and spec.get("openapi", "").startswith("3."), "OpenAPI manifest served")

        # --- 24D / 400 batches / 160k rows performance world ---
        st, r = http_request(port, "POST", "/reset",
                              {"d": 24, "sigma": 1.0, "tau": 3.0, "q": 10})
        check(st == 200 and r["d"] == 24 and r["q"] == 10, "reset into 24D perf world")

        D, B, R = 24, 400, 400
        t_start = time.time()
        max_batch_ms = 0.0
        for b in range(B):
            rng = random.Random(7000 + b)
            rows = [[rng.random() * 2.0 - 1.0 for _ in range(D)] for _ in range(R)]
            tb = time.time()
            st, r = http_request(port, "POST", "/batches",
                                 {"batch_id": f"batch-{b:04d}", "vectors": rows}, timeout=120)
            dt = (time.time() - tb) * 1000
            max_batch_ms = max(max_batch_ms, dt)
            if st != 200:
                check(False, f"load batch {b} failed: {st} {r}")
                break
        load_s = time.time() - t_start
        check(st == 200, f"loaded {B} batches x {R} = {B*R} rows over HTTP in {load_s:.1f}s "
                          f"(slowest batch {max_batch_ms:.0f}ms)")

        st, r = http_request(port, "GET", "/state")
        check(st == 200 and r["N"] == B * R and r["batch_count"] == B,
              f"state N={r.get('N')} batches={r.get('batch_count')}")
        check(r["mu"] is not None and len(r["mu"]) == 24, "mu returned for 24D N>=2")

        q = [0.137] * D
        t0 = time.time()
        st, r = http_request(port, "POST", "/check", {"order_id": "perf-q0", "x": q})
        first_check_ms = (time.time() - t0) * 1000
        check(st == 200 and r["d2"] is not None,
              f"first check (incl. model build over 400 batches) {first_check_ms:.0f}ms "
              f"d2={r.get('d2'):.3f} status={r.get('status')}")
        lat = []
        for i in range(10):
            t0 = time.time()
            st, r = http_request(port, "POST", "/check",
                                  {"order_id": f"perf-steady-{i}", "x": q})
            lat.append((time.time() - t0) * 1000)
            if st != 200:
                check(False, f"perf check {i} failed {st} {r}")
        avg_ms = sum(lat) / len(lat)
        check(avg_ms < 100, f"steady check latency {avg_ms:.2f}ms avg (must not grow with N rows)")

        # Add a batch (rebuild scales with batch count, not 160k rows).
        rng = random.Random(123)
        extra = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(64)]
        t0 = time.time()
        st, r = http_request(port, "POST", "/batches", {"batch_id": "perf-extra", "vectors": extra})
        add_ms = (time.time() - t0) * 1000
        check(st == 200 and r["N"] == B * R + 64, f"add batch after 160k rows: {add_ms:.0f}ms")
        check(add_ms < 2000, f"add latency {add_ms:.0f}ms < 2s independent of total rows")

        # Remove it.
        t0 = time.time()
        st, r = http_request(port, "DELETE", "/batches/perf-extra")
        rem_ms = (time.time() - t0) * 1000
        check(st == 200 and r["N"] == B * R, f"remove batch: {rem_ms:.0f}ms")
        check(rem_ms < 2000, f"remove latency {rem_ms:.0f}ms < 2s")

        # Detain a far outlier and transfer it into a new batch.
        far = [60.0] * D
        st, r = http_request(port, "POST", "/check", {"order_id": "perf-far", "x": far})
        check(st == 200 and r["status"] == "detained",
              f"far 24D point detained (d2={r.get('d2')})")
        t0 = time.time()
        st, r = http_request(port, "POST", "/orders/perf-far/transfer",
                              {"new_batch_id": "perf-transferred"})
        tr_ms = (time.time() - t0) * 1000
        check(st == 200 and r["status"] == "transferred" and r["N"] == B * R + 1
              and r["detained"] == 0,
              f"transfer after 160k rows: {tr_ms:.0f}ms N={r.get('N')} held={r.get('detained')}")
        check(tr_ms < 2000, f"transfer latency {tr_ms:.0f}ms < 2s")
        st, r = http_request(port, "GET", "/state")
        check(r["batch_count"] == B + 1, f"batch count now {r['batch_count']} == {B+1}")

        # Memory of the real server process (peak resident set).
        status_txt = ""
        try:
            with open(f"/proc/{proc.pid}/status", "r", encoding="ascii") as fh:
                status_txt = fh.read()
        except OSError:
            pass
        vm_hwm = vm_rss = None
        for line in status_txt.splitlines():
            if line.startswith("VmHWM:"):
                vm_hwm = int(line.split()[1])  # kB
            if line.startswith("VmRSS:"):
                vm_rss = int(line.split()[1])
        child_maxrss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        print(f"     server VmRSS={vm_rss} kB  VmHWM={vm_hwm} kB  "
              f"RUSAGE_CHILDREN maxrss={child_maxrss_kb} kB  (limit 49152 kB = 48 MiB)")
        peak_kb = max(x for x in (vm_hwm, child_maxrss_kb) if x)
        check(peak_kb <= 49152, f"server peak RSS {peak_kb/1024:.1f} MiB <= 48 MiB")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            tail = fh.read()[-1500:]
        if " 500 " in tail or "Traceback" in tail:
            print("     --- server log tail (possible errors) ---")
            print(tail)
        try:
            os.unlink(log_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
def main() -> int:
    # Compile all modules first for a fast syntax gate.
    import py_compile
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "quarantine")):
        for f in files:
            if f.endswith(".py"):
                py_compile.compile(os.path.join(dirpath, f), doraise=True)
    check(True, "all quarantine modules compile")

    test_headline_engine()
    test_errors_and_lifecycle()
    stability_suite()
    test_http_and_scale()

    print("\n" + "=" * 70)
    print(f"PASSED assertions: {PASSED}")
    if FAILURES:
        print(f"FAILURES: {len(FAILURES)}")
        for m in FAILURES:
            print("  -", m)
        return 1
    print("ALL SELF-TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
