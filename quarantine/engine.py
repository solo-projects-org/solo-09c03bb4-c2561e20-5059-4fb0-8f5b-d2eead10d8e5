"""Domain state machine for the outlier quarantine API.

One :class:`QuarantineEngine` owns a single reset-scoped world:

* configuration ``(D, sigma, tau, Q)`` from ``reset``;
* calibration batches keyed by batch number, each a removable compact
  sufficient summary (see :mod:`quarantine.mathcore`);
* checked orders keyed by order number.  Detained orders additionally keep
  their vector so they can be re-scored after a calibration change or be
  transferred into a new calibration batch.

All public methods are guarded by a re-entrant lock and never mutate state
when a call is rejected (validation happens before any insertion/removal).
"""

from __future__ import annotations

import threading
from array import array
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from . import mathcore


class ApiError(Exception):
    """A rejected request.  ``status`` is the suggested HTTP status."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def normalize_id(value: Any, what: str = "id") -> str:
    """Normalise a client-supplied identifier to a stable string key."""
    if isinstance(value, bool):
        raise ApiError("invalid_id", f"{what} must be a non-empty string or integer", 400)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if mathcore.is_finite_number(value) and value.is_integer():
            return str(int(value))
        raise ApiError("invalid_id", f"{what} must be a non-empty string or integer", 400)
    if isinstance(value, str):
        key = value
        if key == "":
            raise ApiError("invalid_id", f"{what} must be non-empty", 400)
        return key
    raise ApiError("invalid_id", f"{what} must be a string or integer", 400)


def validate_positive_number(value: Any, name: str, *, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError("invalid_parameter", f"{name} must be a positive number", 400)
    fv = float(value)
    if not mathcore.isfinite(fv) or fv <= 0.0:
        raise ApiError("invalid_parameter", f"{name} must be a finite positive number", 400)
    if integer:
        if not isinstance(value, int) and not (isinstance(value, float) and fv.is_integer()):
            raise ApiError("invalid_parameter", f"{name} must be a positive integer", 400)
        if fv != int(fv):
            raise ApiError("invalid_parameter", f"{name} must be a positive integer", 400)
    return fv


def validate_dimension(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ApiError("invalid_parameter", "d (dimension) must be a positive integer", 400)
    if value < 1:
        raise ApiError("invalid_parameter", "d (dimension) must be a positive integer", 400)
    if value > 1_000_000:
        raise ApiError("invalid_parameter", "d is too large", 400)
    return value


def validate_vector(value: Any, dim: int, name: str = "x") -> List[float]:
    if not isinstance(value, (list, tuple)):
        raise ApiError("invalid_vector", f"{name} must be an array of {dim} numbers", 400)
    if len(value) != dim:
        raise ApiError(
            "wrong_dimension",
            f"{name} has length {len(value)} but dimension D={dim}",
            400,
        )
    out: List[float] = []
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ApiError("invalid_vector", f"{name}[{i}] is not a number", 400)
        fv = float(v)
        if not mathcore.isfinite(fv):
            raise ApiError("invalid_vector", f"{name}[{i}] must be finite", 400)
        out.append(fv)
    return out


def validate_rows(value: Any, dim: int) -> List[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ApiError("empty_batch", "calibration batch must be a non-empty array of vectors", 400)
    rows: List[List[float]] = []
    for i, row in enumerate(value):
        if not isinstance(row, (list, tuple)):
            raise ApiError("invalid_batch", f"batch row {i} must be an array", 400)
        rows.append(validate_vector(row, dim, f"batch row {i}"))
    return rows


@dataclass(slots=True)
class OrderRecord:
    key: str
    raw_id: Any
    status: str  # "passed" | "detained" | "voided" | "transferred"
    d2: Optional[float]
    x: Optional[array]  # compact float64 vector while detained


class QuarantineEngine:
    """In-memory, thread-safe implementation of the quarantine API."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._configured = False
        self.dim = 0
        self.sigma = 0.0
        self.tau = 0.0
        self.capacity = 0
        self.batches: Dict[str, mathcore.BatchSummary] = {}
        self.batch_raw: Dict[str, Any] = {}
        self.orders: Dict[str, OrderRecord] = {}
        self.detained: Dict[str, OrderRecord] = {}
        self.origin: Optional[List[float]] = None
        self._model: Optional[mathcore.Model] = None
        # Monotonic generations used by the staged (snapshot/compute/commit)
        # transfer path: ``_epoch`` changes on reset, ``_cal_version`` on any
        # calibration-batch insertion/removal.
        self._epoch = 0
        self._cal_version = 0

    # ------------------------------------------------------------------ config
    def reset(self, d: Any, sigma: Any, tau: Any, q: Any) -> Dict[str, Any]:
        dim = validate_dimension(d)
        sig = validate_positive_number(sigma, "sigma")
        thr = validate_positive_number(tau, "tau")
        cap = int(validate_positive_number(q, "q", integer=True))
        if cap < 1:
            raise ApiError("invalid_parameter", "q (capacity) must be a positive integer", 400)

        with self._lock:
            # Validate everything before replacing state so a bad reset leaves
            # the previous world untouched.
            self.dim = dim
            self.sigma = sig
            self.tau = thr
            self.capacity = cap
            self.batches = {}
            self.batch_raw = {}
            self.orders = {}
            self.detained = {}
            self.origin = None
            self._model = None
            self._epoch += 1
            self._cal_version = 0
            self._configured = True
            return self.state_locked()

    def _ensure_configured(self) -> None:
        if not self._configured:
            raise ApiError("not_initialized", "call reset with D, sigma, tau and Q first", 409)

    def n_total_locked(self) -> int:
        return sum(b.n for b in self.batches.values())

    def _get_model_locked(self) -> mathcore.Model:
        if self._model is None:
            if self.origin is None or self.n_total_locked() < 2:
                raise ApiError("not_enough_calibration", "N < 2: covariance is undefined", 409)
            self._model = mathcore.build_model(
                list(self.batches.values()), self.dim, self.sigma, self.origin
            )
        return self._model

    # ------------------------------------------------------------------- state
    def state(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            return self.state_locked()

    def state_locked(self) -> Dict[str, Any]:
        n = self.n_total_locked() if self._configured else 0
        held = len(self.detained)
        mu_abs: Optional[List[float]] = None
        if self._configured and n >= 2 and self.origin is not None:
            # Cheap O(B*D) mean; do not assemble the D*D matrix just for /state.
            try:
                mu_abs = mathcore.absolute_mean(
                    list(self.batches.values()), self.dim, self.origin
                )
            except Exception:
                mu_abs = None
        return {
            # canonical domain keys
            "d": self.dim,
            "dim": self.dim,
            "dimension": self.dim,
            "sigma": self.sigma,
            "tau": self.tau,
            "threshold": self.tau,
            "q": self.capacity,
            "Q": self.capacity,
            "capacity": self.capacity,
            "quota": self.capacity,
            "N": n,
            "n": n,
            "count": n,
            "total": n,
            "calibration_count": n,
            "detained": held,
            "held": held,
            "in_quarantine": held,
            "quarantined": held,
            "pending": held,
            "slot_count": held,
            "free": max(0, self.capacity - held),
            "slots_free": max(0, self.capacity - held),
            "available_slots": max(0, self.capacity - held),
            "batch_count": len(self.batches),
            "batches": len(self.batches),
            "mu": mu_abs,
            "mean": mu_abs,
            "mean_vector": mu_abs,
            "mu_vector": mu_abs,
            "μ": mu_abs,
            "initialized": self._configured,
        }

    def mean(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            n = self.n_total_locked()
            if n < 2 or self.origin is None:
                raise ApiError("not_enough_calibration", "mu is only available when N >= 2", 409)
            mu_abs = mathcore.absolute_mean(list(self.batches.values()), self.dim, self.origin)
            return {"mu": mu_abs, "mean": mu_abs, "μ": mu_abs, "N": n}

    def list_batches(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            items = [
                {
                    "batch_id": self.batch_raw.get(key, key),
                    "id": self.batch_raw.get(key, key),
                    "key": key,
                    "n": b.n,
                    "count": b.n,
                    "mean": b.mean,
                }
                for key, b in self.batches.items()
            ]
            return {"batches": items, "items": items, "count": len(items), "N": self.n_total_locked()}

    def list_orders(self, status_filter: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            items = []
            for rec in self.orders.values():
                if status_filter and rec.status != status_filter:
                    continue
                items.append(self._order_dict_locked(rec))
            return {"orders": items, "items": items, "count": len(items),
                    "detained": len(self.detained)}

    # ------------------------------------------------------------------ batches
    def write_batch(self, batch_id: Any, vectors: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(batch_id, "batch_id")
            rows = validate_rows(vectors, self.dim)
            if key in self.batches:
                raise ApiError(
                    "duplicate_batch",
                    f"batch {key!r} already exists; batch numbers must be unique",
                    409,
                )
            # The state anchor is the first vector of the first batch ever
            # written (fixed until reset).  Build relative statistics against
            # it so huge shared offsets never touch the covariance math.
            anchor = self.origin
            if anchor is None:
                anchor = [float(v) for v in rows[0]]
            # Build the summary before committing state so a numerical failure
            # cannot leave a half-written batch or a stray anchor.
            summary = mathcore.build_batch(key, rows, self.dim, origin=anchor)
            self.batches[key] = summary
            self.batch_raw[key] = batch_id
            if self.origin is None:
                self.origin = anchor
            self._model = None
            self._cal_version += 1
            released = self._recompute_detained_locked()
            result = self.state_locked()
            result.update(
                {
                    "batch_id": batch_id,
                    "id": batch_id,
                    "key": key,
                    "written": summary.n,
                    "n_written": summary.n,
                    "released": released,
                    "recomputed": released,
                }
            )
            return result

    def remove_batch(self, batch_id: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(batch_id, "batch_id")
            if key not in self.batches:
                raise ApiError("unknown_batch", f"unknown batch {key!r}", 404)
            removed = self.batches.pop(key)
            raw = self.batch_raw.pop(key, batch_id)
            self._model = None
            self._cal_version += 1
            released = self._recompute_detained_locked()
            result = self.state_locked()
            result.update(
                {
                    "batch_id": raw,
                    "id": raw,
                    "key": key,
                    "removed": removed.n,
                    "n_removed": removed.n,
                    "released": released,
                    "recomputed": released,
                }
            )
            return result

    def get_batch(self, batch_id: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(batch_id, "batch_id")
            b = self.batches.get(key)
            if b is None:
                raise ApiError("unknown_batch", f"unknown batch {key!r}", 404)
            return {
                "batch_id": self.batch_raw.get(key, key),
                "id": self.batch_raw.get(key, key),
                "n": b.n,
                "dim": b.dim,
                "mean": b.mean,
            }

    # -------------------------------------------------------------------- check
    def check(self, order_id: Any, x: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(order_id, "order_id")
            vec = validate_vector(x, self.dim, "x")
            if key in self.orders:
                raise ApiError(
                    "duplicate_order",
                    f"order {key!r} already exists; order numbers must be unique",
                    409,
                )
            n = self.n_total_locked()
            if n < 2:
                raise ApiError(
                    "not_enough_calibration",
                    f"N={n} < 2: cannot compute covariance / Mahalanobis distance",
                    409,
                )
            model = self._get_model_locked()
            d2 = mathcore.mahalanobis_d2(vec, model)
            tau = self.tau

            if d2 <= tau:
                rec = OrderRecord(
                    key=key, raw_id=order_id, status="passed", d2=d2, x=None
                )
                self.orders[key] = rec
                status = "passed"
                detained_now = len(self.detained)
                free = self.capacity - detained_now
            else:
                if len(self.detained) >= self.capacity:
                    raise ApiError(
                        "quota_full",
                        f"quarantine capacity Q={self.capacity} is full; "
                        "void or transfer a detained order first",
                        409,
                    )
                rec = OrderRecord(
                    key=key,
                    raw_id=order_id,
                    status="detained",
                    d2=d2,
                    x=array("d", vec),
                )
                self.orders[key] = rec
                self.detained[key] = rec
                status = "detained"
                detained_now = len(self.detained)
                free = self.capacity - detained_now

            return {
                "order_id": order_id,
                "id": order_id,
                "order_no": order_id,
                "key": key,
                "status": status,
                "state": status,
                "passed": status == "passed",
                "detained": status == "detained",
                "quarantined": status == "detained",
                "d2": d2,
                "d_squared": d2,
                "d2_value": d2,
                "mahalanobis_d2": d2,
                "mahalanobis_distance": d2,
                "distance_squared": d2,
                "distance": d2,
                "score": d2,
                "d²": d2,
                "tau": tau,
                "threshold": tau,
                "N": n,
                "detained_count": detained_now,
                "held": detained_now,
                "free": free,
                "slots_free": free,
                "capacity": self.capacity,
            }

    def order_status(self, order_id: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(order_id, "order_id")
            rec = self.orders.get(key)
            if rec is None:
                raise ApiError("unknown_order", f"unknown order {key!r}", 404)
            return self._order_dict_locked(rec)

    def _order_dict_locked(self, rec: OrderRecord) -> Dict[str, Any]:
        return {
            "order_id": rec.raw_id,
            "id": rec.raw_id,
            "order_no": rec.raw_id,
            "key": rec.key,
            "status": rec.status,
            "state": rec.status,
            "d2": rec.d2,
            "d_squared": rec.d2,
            "mahalanobis_d2": rec.d2,
            "mahalanobis_distance": rec.d2,
            "distance_squared": rec.d2,
            "distance": rec.d2,
            "score": rec.d2,
            "d²": rec.d2,
            "detained": rec.status == "detained",
            "quarantined": rec.status == "detained",
            "passed": rec.status == "passed",
            "voided": rec.status == "voided",
            "transferred": rec.status == "transferred",
        }

    # ------------------------------------------------------------- detention ops
    def discard_order(self, order_id: Any) -> Dict[str, Any]:
        with self._lock:
            self._ensure_configured()
            key = normalize_id(order_id, "order_id")
            rec = self.orders.get(key)
            if rec is None:
                raise ApiError("unknown_order", f"unknown order {key!r}", 404)
            if rec.status != "detained":
                raise ApiError(
                    "not_detained",
                    f"order {key!r} is {rec.status}, not detained; only detained orders can be voided",
                    409,
                )
            del self.detained[key]
            rec.status = "voided"
            rec.x = None
            result = self.state_locked()
            result.update(self._order_dict_locked(rec))
            result["action"] = "voided"
            result["message"] = "order voided; quarantine slot freed"
            return result

    def transfer_order(self, order_id: Any, new_batch_id: Any) -> Dict[str, Any]:
        """Transfer a detained order into a brand-new calibration batch.

        The operation is split in three phases so the expensive part —
        rebuilding the model and re-scoring every detained order after the
        calibration change — runs WITHOUT holding the engine lock:

        1. short locked validation + snapshot (all rejection codes, including
           ``duplicate_batch``, are raised here with zero state change);
        2. lock-free model assembly and bulk re-scoring on the snapshot;
        3. short locked commit with re-validation against concurrent changes.

        While phase 2 runs, other requests (e.g. a /check arriving 25 ms after
        the transfer starts) keep being served against the old world: a full
        quarantine pool still yields ``quota_full`` and leaves no record.
        """
        # ------------------------------------------------- phase 1: validate
        with self._lock:
            self._ensure_configured()
            key = normalize_id(order_id, "order_id")
            rec = self.orders.get(key)
            if rec is None:
                raise ApiError("unknown_order", f"unknown order {key!r}", 404)
            if rec.status != "detained":
                raise ApiError(
                    "not_detained",
                    f"order {key!r} is {rec.status}, not detained; only detained orders can be transferred",
                    409,
                )
            new_key = normalize_id(new_batch_id, "new_batch_id")
            if new_key in self.batches:
                raise ApiError(
                    "duplicate_batch",
                    f"new batch number {new_key!r} already exists; choose a fresh batch number",
                    409,
                )
            if rec.x is None:  # pragma: no cover - defensive
                raise ApiError("internal", "detained order vector is missing", 500)

            # Build the one-row summary now (cheap) against the fixed anchor.
            row = [float(v) for v in rec.x]
            new_summary = mathcore.build_batch(
                new_key, [row], self.dim, origin=self.origin
            )

            # Snapshot the orders that must be re-scored: every detained order
            # except the transferred one, in the detained map's insertion
            # order (the same order the locked recompute used).  Vectors are
            # copied so a concurrent discard cannot invalidate the scoring.
            candidates: List[tuple] = []
            for ckey, crec in self.detained.items():
                if ckey == key:
                    continue
                assert crec.x is not None
                candidates.append((ckey, crec, array("d", crec.x)))

            batches_snapshot = list(self.batches.values())
            epoch = self._epoch
            cal_version = self._cal_version
            dim = self.dim
            sigma = self.sigma
            tau = self.tau
            origin = self.origin
            raw_new_id = new_batch_id

        # --------------------------------------- phase 2: lock-free recompute
        # The committed batch map will be the snapshot batches plus the new
        # one-row batch (appended last, exactly like the locked commit does).
        new_model = mathcore.build_model(
            batches_snapshot + [new_summary], dim, sigma, origin
        )
        # One factorisation + one tight O(Q*D^2) bulk pass for all detained
        # orders; this is the hot path the original spent ~1.8 s on because it
        # re-factored the same matrix inside every per-query Cholesky call.
        vecs = [vec for _ckey, _crec, vec in candidates]
        d2_values = mathcore.score_many(vecs, new_model)
        scored: List[tuple] = [
            (ckey, d2) for (ckey, _crec, _vec), d2 in zip(candidates, d2_values)
        ]

        # ------------------------------------------------ phase 3: locked commit
        with self._lock:
            if self._epoch != epoch:
                # A reset replaced the whole world while we were scoring; the
                # snapshot and its results no longer belong to live state.
                raise ApiError(
                    "state_changed", "world was reset during transfer; retry the transfer", 409
                )
            if new_key in self.batches:
                # A concurrent write/transfer grabbed the fresh batch number.
                raise ApiError(
                    "duplicate_batch",
                    f"new batch number {new_key!r} already exists; choose a fresh batch number",
                    409,
                )
            cur = self.orders.get(key)
            if cur is None or cur.status != "detained" or key not in self.detained:
                raise ApiError(
                    "not_detained",
                    f"order {key!r} is no longer detained; transfer aborted",
                    409,
                )

            cal_changed = self._cal_version != cal_version

            # Commit the transfer atomically with respect to the slot map.
            self.batches[new_key] = new_summary
            self.batch_raw[new_key] = raw_new_id
            del self.detained[key]
            cur.status = "transferred"
            cur.x = None
            self._cal_version += 1
            self._model = None

            released: List[Dict[str, Any]] = []
            if cal_changed:
                # A concurrent batch write/remove changed the calibration set
                # while we computed.  Rebuild authoritatively under the lock
                # (rare contention path; correctness over latency).
                released = self._recompute_detained_locked()
            else:
                # Fast path: apply the precomputed scores in snapshot order.
                # Orders concurrently voided are skipped rather than resurrected.
                for ckey, d2 in scored:
                    crec = self.orders.get(ckey)
                    if (
                        crec is None
                        or ckey not in self.detained
                        or crec.status != "detained"
                    ):
                        continue
                    crec.d2 = d2
                    if d2 <= tau:
                        crec.status = "passed"
                        crec.x = None
                        del self.detained[ckey]
                        released.append(
                            {"order_id": crec.raw_id, "key": ckey, "d2": d2}
                        )
                # The model we scored with is built from exactly the batch set
                # now committed; publish it (with its cached Cholesky factor)
                # so the next /check is a pure O(D^2) solve.
                self._model = new_model

            result = self.state_locked()
            result.update(self._order_dict_locked(cur))
            result.update(
                {
                    "action": "transferred",
                    "new_batch_id": raw_new_id,
                    "new_batch": raw_new_id,
                    "new_batch_key": new_key,
                    "added_to_batch": new_key,
                    "released": released,
                    "recomputed": released,
                    "message": "order transferred into calibration set; quarantine slot freed",
                }
            )
            return result

    # ------------------------------------------------- calibration-change recompute
    def _recompute_detained_locked(self) -> List[Dict[str, Any]]:
        """Re-score every detained order after a calibration-set change.

        Orders whose new d2 <= tau become ``passed`` and leave the quarantine
        slots.  When N < 2 the covariance is undefined and detained orders
        keep their previous status/score (slots stay occupied).
        """
        released: List[Dict[str, Any]] = []
        if self.n_total_locked() < 2 or not self.detained:
            return released
        model = self._get_model_locked()
        for key, rec in list(self.detained.items()):
            assert rec.x is not None
            d2 = mathcore.mahalanobis_d2(rec.x, model)
            rec.d2 = d2
            if d2 <= self.tau:
                rec.status = "passed"
                rec.x = None
                del self.detained[key]
                released.append({"order_id": rec.raw_id, "key": key, "d2": d2})
        return released


# ---------------------------------------------------------------------------
# Module-level default engine + functional facade (handy for in-process use).
# ---------------------------------------------------------------------------
default_engine = QuarantineEngine()


def reset(d: Any, sigma: Any, tau: Any, q: Any) -> Dict[str, Any]:
    return default_engine.reset(d, sigma, tau, q)


def write_batch(batch_id: Any, vectors: Any) -> Dict[str, Any]:
    return default_engine.write_batch(batch_id, vectors)


def remove_batch(batch_id: Any) -> Dict[str, Any]:
    return default_engine.remove_batch(batch_id)


def check(order_id: Any, x: Any) -> Dict[str, Any]:
    return default_engine.check(order_id, x)


def order_status(order_id: Any) -> Dict[str, Any]:
    return default_engine.order_status(order_id)


def discard_order(order_id: Any) -> Dict[str, Any]:
    return default_engine.discard_order(order_id)


def transfer_order(order_id: Any, new_batch_id: Any) -> Dict[str, Any]:
    return default_engine.transfer_order(order_id, new_batch_id)


def state() -> Dict[str, Any]:
    return default_engine.state()
