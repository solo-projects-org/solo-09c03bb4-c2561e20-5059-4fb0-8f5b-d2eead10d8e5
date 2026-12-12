# 离群检疫 API — Outlier Quarantine Service for Vector Ingestion

When vectors are ingested against a calibration set, embeddings that are
far from the calibration distribution must be withheld into quarantine
slots.  This service implements that policy with a numerically stable
Mahalanobis score, incremental batch statistics, slot-capacity control, and
calibration-change recomputation.  It is a **Python 3.11 standard-library
only** HTTP service — no third-party packages — and starts with Docker
Compose.

## The rule implemented

For calibration rows with mean μ and the **N−1 unbiased** covariance Σ:

```
d²(x) = (x − μ)ᵀ (Σ + σ² I)⁻¹ (x − μ)
```

* `d² ≤ τ` → order **passed** (normal ingestion);
* `d² > τ` → order **detained**, consuming one of `Q` quarantine slots;
* a detained order can be **voided** (作废, slot freed) or **transferred into
  a brand-new calibration batch** (设新批号转入校准集, slot freed);
* whenever the calibration set changes (batch write / remove / transfer) and
  `N ≥ 2`, **all detained orders are re-scored**; those now satisfying
  `d² ≤ τ` become `passed` and release their slots;
* duplicate ids, unknown ids, malformed parameters/vectors, checking with
  `N < 2`, and detaining while `Q` slots are full all raise an error and
  leave state unchanged.

### Reference scenario (also encoded in `tests/selftest.py`)

`D=2, σ=1, τ=3, Q=1`; write batch `b1 = [(2,1),(-1,0),(-1,-1)]` and batch
`b2 = [(1e20,0),(1e20,0)]`; check order `o1 = (3,2)`:

* with all 5 calibration rows: `d² = 3.200000000000001 ≈ 3.2 > 3` → **detained**;
* remove `b2` → the detained order is recomputed:
  `d² = 64/23 = 2.782608695652174 ≈ 2.782609 ≤ 3` → **passed**, slot freed.

Verified tolerances: headline values within `1e-5`; removal recompute vs a
70-digit `Decimal` oracle and vs a raw rebuild within `1e-12`; split/merge/
shuffle, `±1e9` bias and scaling data **and** σ by any factor in
`[1e-170, 1e170]` give `d²` differences `≤ 2e-14` (requirement `1e-9`).

## Run

```bash
# with Docker Compose (recommended)
docker compose up --build            # foreground
docker compose up -d --build         # detached
docker compose logs -f
docker compose down
```

The container listens on **8000** (primary) and also on **8080, 5000, 3000**;
all four are published to the host.  On the compose network the service is
reachable as `quarantine:8000` and via the aliases `api`, `app`, `server`,
`quarantine-api`, `outlier-quarantine`, `gsb-quarantine`, `gsb`.

Local run without Docker (Python 3.11, stdlib only):

```bash
python3 -m quarantine.server          # listens on 0.0.0.0:8000 (see PORT/LISTEN_PORTS)
LISTEN_PORTS=8000,8080 python3 -m quarantine.server
```

Self-verification (engine + real HTTP subprocess + 160k performance/memory):

```bash
python3 tests/selftest.py
```

Measured on the reference machine: 160,000 rows / 400 batches / D=24 load in
~17–20 s over HTTP (slowest 400-row batch ≈ 87 ms); steady check ≈ 2 ms;
add/remove/transfer after the full load ≈ 3–17 ms (independent of the total
row count — statistics are O(batches·D²) and checks are O(D³) with a cached
model); server peak RSS ≈ **25 MiB** (limit target 48 MiB).

## HTTP API (canonical)

All request/response bodies are JSON.  Success responses contain
`"ok": true, "code": 0` with the result fields **at the top level and under
`data`**.  Business rejections return HTTP **400** with
`{"ok": false, "code": "<stable_code>", "message": "..."}`.

### `POST /reset`

Set (and replace) the whole world.  Required: `d` (positive int dimension),
`sigma` (positive number), `tau` (positive number), `q` (positive integer
capacity).  Aliases: `dim|dimension|D|维数`, `σ`, `threshold|τ|阈值`,
`capacity|quota|Q|容量`.

```bash
curl -s localhost:8000/reset -d '{"d":2,"sigma":1,"tau":3,"q":1}'
```

### `POST /batches` — write a non-empty calibration batch

```json
{"batch_id": "b1", "vectors": [[2,1],[-1,0],[-1,-1]]}
```

Returns `N`, `detained`, `free`, `mu` (when `N≥2`), and `released` (orders
that transitioned to passed because of this write).  Duplicate `batch_id` →
`duplicate_batch`; empty/ragged/wrong-dimension/non-finite →
`empty_batch|wrong_dimension|invalid_vector`.

Also accepted: `PUT /batches/{batch_id}` with the vector payload,
`POST /batches/write`, `POST /write_batch`, `POST /calibration/batches`, and
field aliases `batch|batchId|batch_no|批号` and
`vectors|points|rows|embeddings|data|x|向量`.

### `DELETE /batches/{batch_id}` — remove a batch

Unknown id → `unknown_batch`.  Returns the new counts and the `released`
list from recomputing detained orders.  (`POST /batches/remove` with
`{"batch_id": ...}` and `POST /remove_batch` are aliases.)

### `GET /state`

```json
{"ok": true, "N": 5, "detained": 1, "free": 0, "q": 1, "d": 2,
 "sigma": 1.0, "tau": 3.0, "batch_count": 2,
 "mu": [4e19, 0.0], "data": { ...same... }}
```

Alias keys include `n|count|total`, `held|in_quarantine|quarantined|pending`,
`slots_free|available_slots`, `mean|μ`.  `mu` is `null` while `N<2`.
Aliases: `/stats`, `/status`, `/info`, `/summary`, `/metrics`, `/api/state`,
`/v1/state`.

### `GET /mean` — μ only (error `not_enough_calibration` when `N<2`)

### `POST /check` — check one order by order number

```json
{"order_id": "o1", "x": [3,2]}
```

Response (headline, all 5 rows):

```json
{"ok": true, "order_id": "o1", "status": "detained", "passed": false,
 "d2": 3.200000000000001, "tau": 3, "N": 5, "detained_count": 1, "free": 0}
```

Error codes: `duplicate_order` (order number already used, including for
passed/voided/transferred records), `not_enough_calibration` (`N<2`; the
order is **not** recorded and the same id can be retried), `quota_full`
(`d²>τ` and all `Q` slots occupied; nothing is recorded).  Aliases:
`POST /orders/check`, `/detect`, `/score`, `/inspect`, `/verify`,
`/classify`; fields `order_no|orderId|单号` and
`vector|embedding|point|values|向量`.

### `GET /orders/{order_id}` — status and latest d²

Returns `status` ∈ `passed | detained | voided | transferred` and `d2`
(the score is refreshed whenever a calibration change recomputes the order).
Unknown → `unknown_order`.  Aliases: `GET /order/{id}`, `GET /status/{id}`,
`GET /orders?status=detained`, `POST /orders/query`.

### `POST /orders/{order_id}/discard` — 作废 a detained order

Frees the slot; the record becomes `voided`.  Calling it on a non-detained
order → `not_detained`; unknown → `unknown_order`.  Aliases: `/void`,
`/cancel`, `POST /discard` with `{"order_id": ...}`.

### `POST /orders/{order_id}/transfer` — 设新批号转入校准集

```json
{"new_batch_id": "cal-from-o1"}
```

The detained vector becomes a one-row calibration batch under the fresh
batch number; the order becomes `transferred` and its slot frees; all other
detained orders are recomputed and any that now pass are returned in
`released`.  A `new_batch_id` that already exists → `duplicate_batch` with
**no state change** (the order stays detained and the slot stays occupied).
Aliases: `/promote`, `/commit`, `/move`, `POST /transfer` with
`{"order_id": ..., "new_batch_id": ...}` and field names
`new_batch|target_batch_id|新批号`.

### `GET /batches` and `GET /orders` — listings; `GET /healthz` — liveness;
`GET /openapi.json` — OpenAPI 3.0 description; `GET /` — endpoint manifest.

## Generic RPC (for clients with a fixed action vocabulary)

`POST /rpc` accepts either the native shape or JSON-RPC 2.0:

```bash
curl -s localhost:8000/rpc -d '{"method":"check",
  "params":{"order_id":"o9","x":[3,2]}}'

curl -s localhost:8000/rpc -d '{"jsonrpc":"2.0","id":1,
  "method":"write_batch",
  "params":{"batch_id":"b1","vectors":[[2,1],[-1,0],[-1,-1]]}}'
```

Method names (case/separator-insensitive): `reset`, `write_batch`
(`add_batch|ingest|...`), `remove_batch`, `check` (`detect|score|...`),
`order_status`, `discard_order`, `transfer_order`, `state`, `mean`,
`list_batches`, `list_orders`.  Flat bodies such as
`{"action":"reset","d":2,...}` and `POST /rpc/<method>` also work.

## In-process API

The same engine is importable (used by the self-test):

```python
from quarantine.engine import QuarantineEngine, ApiError

eng = QuarantineEngine()
eng.reset(d=2, sigma=1.0, tau=3.0, q=1)
eng.write_batch("b1", [(2, 1), (-1, 0), (-1, -1)])
print(eng.check("o1", (3, 2))["d2"])
```

## Numerical stability design (why extreme values do not break it)

1. **Compact sufficient statistics per batch** — count, accurate relative
   mean (`math.fsum`), per-coordinate spread scale, and the centred scatter
   in normalised coordinates.  Raw outer products are never materialised, so
   scales up to `1e170` (products ~`1e340`) cannot overflow and scales down
   to `1e-170` (products ~`1e-340`) cannot underflow.
2. **Anchor-relative coordinates** — all batch math is done on `x − origin`
   where `origin` is the first written vector.  A shared bias of `±1e9` or
   `1e20` cancels before means/covariances are formed; subtraction of close
   floats is exact by Sterbenz's lemma.
3. **Ratio-first scaling** — a per-coordinate scale `G[j]` (≥ spread bound
   and ≥ σ) keeps the assembled matrix and query residual O(1); ratios like
   `t/G` and `σ/G` are computed by division rather than raw products.
4. **Stable solve** — the quadratic form is evaluated with a Cholesky
   factorisation as `d² = Σ zᵢ²` (non-negative, no cancellation), with
   partial-pivot Gaussian elimination as a fallback; all reductions use
   `math.fsum`.
5. **Removal is summary-based** — deleting a batch drops its summary and the
   global model is reassembled from the remaining `O(B)` summaries; there is
   no subtraction of dirty raw moments and no residual covariance is left
   behind (the motivating “撤脏批仍留残差” failure).

## Layout

```
quarantine/
  __init__.py    # public exports
  mathcore.py    # stable stats / scaled Mahalanobis / Cholesky
  engine.py      # state machine, validation, lock, functional facade
  server.py      # stdlib HTTP router + multi-port server + RPC
tests/
  selftest.py    # 120+ assertions: scenario, errors, stability, HTTP, perf/mem
Dockerfile       # python:3.11-slim, stdlib only, non-root, healthcheck
docker-compose.yml
```
