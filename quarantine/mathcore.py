"""Numerical core for the outlier quarantine API.

The Mahalanobis score is

    d^2(x) = (x - mu)^T (Sigma + sigma^2 I)^{-1} (x - mu)

where Sigma is the N-1 unbiased covariance of the calibration set.

The implementation is deliberately stable against the failure modes called
out by the task: huge biases (e.g. coordinates around 1e9 / 1e20), extreme
scales (data and sigma multiplied by factors in [1e-170, 1e170]), and
different batch partitions / row orders.

Strategy
--------
* Every calibration batch is summarised once with its accurate mean and a
  centred scatter accumulated in per-coordinate *normalised* coordinates.
  Raw outer products are never formed, so a scale of 1e170 (products ~1e340)
  cannot overflow and 1e-170 (products ~1e-340) cannot underflow.
* All global statistics are expressed relative to a fixed ``origin`` taken
  from the first written vector.  Constant offsets (``x + 1e9``) therefore
  cancel before any matrix arithmetic.
* A per-coordinate scale ``G[j]`` keeps the assembled regularised matrix
  and the query residual O(1).  Normalisation ratios are computed as
  divisions (``t / G``), never as raw products that could overflow.
* The quadratic form is evaluated through a Cholesky factorisation
  (``d2 = ||L^{-1} w||^2``, all non-negative squares) with a Gaussian
  elimination fallback.
* ``math.fsum`` is used for every reduction that sums several terms so that
  batch order / partition changes only leave rounding at the ~1e-15 level.

The module uses only the Python standard library.
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

# A number is accepted as a real finite coordinate.  bool is a subclass of
# int but never a valid coordinate.
Number = float

# Convenience alias used by the engine validation layer.
isfinite = math.isfinite


def is_finite_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def as_float(v: object) -> float:
    return float(v)


@dataclass(slots=True)
class BatchSummary:
    """Compact, removable sufficient summary of one calibration batch."""

    batch_id: str
    n: int
    dim: int
    #: Accurate batch mean in original coordinates (length D), for display.
    mean: List[float]
    #: Accurate batch mean of (x - origin), i.e. the translation-free mean
    #: used by all covariance assembly (length D).
    mean_rel: List[float]
    #: Per-coordinate max |(x_ij - origin_j) - mean_rel_j| (length D); 0 for
    #: constant columns.
    scale: List[float]
    #: Upper-triangle centred scatter in normalised coordinates.
    #: K[j*D+k] for j <= k holds sum_i u_ij * u_ik with
    #: u_ij = ((x_ij - origin_j) - mean_rel_j) / scale[j]
    #: (u = 0 when scale[j] == 0).
    k: array

    def scatter_entry(self, j: int, k: int) -> float:
        if j > k:
            j, k = k, j
        return self.k[j * self.dim + k]


@dataclass(slots=True)
class Model:
    """Assembled, scale-normalised regularised Gaussian model."""

    dim: int
    n_total: int
    sigma: float
    origin: List[float]          # fixed translation anchor (original coords)
    mu_abs: List[float]         # global calibration mean in original coords
    mu_rel: List[float]         # global mean relative to origin
    g: List[float]               # per-coordinate normalisation scale
    a: List[List[float]]         # G^{-1} (Sigma + sigma^2 I) G^{-1}


def build_batch(
    batch_id: str,
    rows: Sequence[Sequence[object]],
    dim: int,
    origin: Optional[Sequence[float]] = None,
) -> BatchSummary:
    """Build a stable summary for one non-empty batch of ``dim``-vectors.

    When ``origin`` is supplied every coordinate is first translated by it
    (``y = x - origin``).  This makes the mean/covariance math operate on the
    actual variation even when all vectors carry a huge shared bias such as
    ``+1e9`` or a ``1e170`` scale: the subtraction is exact (Sterbenz) for
    nearby floats and no large-magnitude mean ever gets quantised into the
    centred residuals.
    """
    n = len(rows)
    if n == 0:
        raise ValueError("batch must be non-empty")

    if origin is None:
        origin_vals = [0.0] * dim

        def rel_coord(row: Sequence[object], j: int) -> float:
            return float(row[j])
    else:
        origin_vals = [float(v) for v in origin]

        def rel_coord(row: Sequence[object], j: int) -> float:
            return float(row[j]) - origin_vals[j]

    # Accurate relative column means (fsum gives a correctly rounded sum).
    mean_rel: List[float] = [
        math.fsum(rel_coord(row, j) for row in rows) / n for j in range(dim)
    ]
    # Absolute mean for API presentation only.
    mean_abs = [origin_vals[j] + mean_rel[j] for j in range(dim)]

    # Per-coordinate spread scale, computed from centred relative differences.
    scale = [0.0] * dim
    for j in range(dim):
        mj = mean_rel[j]
        max_dev = 0.0
        for row in rows:
            dev = abs(rel_coord(row, j) - mj)
            if dev > max_dev:
                max_dev = dev
        scale[j] = max_dev

    # Normalised centred scatter (upper triangle, mirrored on access).
    k = [0.0] * (dim * dim)
    for row in rows:
        u = [0.0] * dim
        for j in range(dim):
            tj = scale[j]
            if tj != 0.0:
                u[j] = (rel_coord(row, j) - mean_rel[j]) / tj
        for j in range(dim):
            uj = u[j]
            if uj == 0.0:
                continue
            base = j * dim
            for kk in range(j, dim):
                k[base + kk] += uj * u[kk]

    return BatchSummary(
        batch_id=batch_id,
        n=n,
        dim=dim,
        mean=mean_abs,
        mean_rel=mean_rel,
        scale=scale,
        k=array("d", k),
    )


def relative_mean(
    batches: Sequence[BatchSummary], dim: int, origin: Optional[Sequence[float]] = None
) -> List[float]:
    """Global mean in anchor-relative coordinates, merged with fsum.

    Batch summaries already store ``mean_rel`` (mean of ``x - origin``), so
    no large-magnitude subtraction or ``n * mean`` product can re-introduce
    bias from a shared offset.  ``origin`` is accepted for API symmetry.
    """
    n_total = sum(b.n for b in batches)
    return [
        math.fsum(b.n * b.mean_rel[j] for b in batches) / n_total
        for j in range(dim)
    ]


def absolute_mean(
    batches: Sequence[BatchSummary], dim: int, origin: Sequence[float]
) -> List[float]:
    """Global calibration mean in original coordinates (anchor-stable)."""
    mu_rel = relative_mean(batches, dim, origin)
    return [origin[j] + mu_rel[j] for j in range(dim)]


def build_model(
    batches: Sequence[BatchSummary],
    dim: int,
    sigma: float,
    origin: Sequence[float],
) -> Model:
    """Assemble the stable scaled model from all current batch summaries.

    Requires ``n_total >= 2`` (the caller enforces the N >= 2 rule).
    """
    n_total = sum(b.n for b in batches)
    if n_total < 2:
        raise ValueError("covariance requires at least 2 calibration rows")

    mu_rel = relative_mean(batches, dim, origin)
    mu_abs = [origin[j] + mu_rel[j] for j in range(dim)]

    # Per-coordinate normalisation scale.  It is an upper bound on the
    # centred spread (within-batch deviation plus batch-mean offset) and is
    # never smaller than sigma, so every assembled quantity stays O(1) and
    # the regularisation ratios stay in [0, 1].
    g = [sigma] * dim
    for b in batches:
        for j in range(dim):
            # Batch mean deviation from the global relative mean.
            batch_delta = b.mean_rel[j] - mu_rel[j]
            bound = b.scale[j] + abs(batch_delta)
            if bound > g[j]:
                g[j] = bound

    a = [[0.0] * dim for _ in range(dim)]
    n_minus_1 = n_total - 1
    for j in range(dim):
        gj = g[j]
        for kk in range(j, dim):
            gk = g[kk]
            terms = []
            for b in batches:
                # Ratio-first normalisation: never multiply raw scales.
                rj = b.scale[j] / gj
                rk = b.scale[kk] / gk
                dj = (b.mean_rel[j] - mu_rel[j]) / gj
                dk = (b.mean_rel[kk] - mu_rel[kk]) / gk
                within = rj * rk * b.scatter_entry(j, kk)
                between = b.n * dj * dk
                terms.append(within + between)
            # Sample (N-1) unbiased covariance.
            p_jk = math.fsum(terms) / n_minus_1
            value = p_jk
            if j == kk:
                reg = sigma / gj
                value += reg * reg
            a[j][kk] = value
            a[kk][j] = value

    return Model(
        dim=dim,
        n_total=n_total,
        sigma=sigma,
        origin=list(origin),
        mu_abs=mu_abs,
        mu_rel=mu_rel,
        g=g,
        a=a,
    )


def query_residual(x: Sequence[float], model: Model) -> List[float]:
    """Stable scaled residual w = G^{-1} (x - mu)."""
    d = model.dim
    w = [0.0] * d
    for j in range(d):
        # Compute relative to the anchor first to avoid cancellation of a
        # large shared offset.
        rel = (float(x[j]) - model.origin[j]) - model.mu_rel[j]
        w[j] = rel / model.g[j]
    return w


def _cholesky_quadratic(a: Sequence[Sequence[float]], w: Sequence[float], d: int) -> float:
    """Return w^T A^{-1} w via Cholesky; all terms are non-negative squares."""
    lower = [[0.0] * d for _ in range(d)]
    for i in range(d):
        row_i = lower[i]
        a_i = a[i]
        for j in range(i + 1):
            s = math.fsum(row_i[k] * lower[j][k] for k in range(j))
            if i == j:
                pivot = a_i[i] - s
                if not math.isfinite(pivot) or pivot <= 0.0:
                    return _gepp_quadratic(a, w, d)
                row_i[j] = math.sqrt(pivot)
            else:
                row_i[j] = (a_i[j] - s) / lower[j][j]

    # Forward solve L z = w; d2 = z^T z.
    z = [0.0] * d
    for i in range(d):
        s = math.fsum(lower[i][k] * z[k] for k in range(i))
        z[i] = (w[i] - s) / lower[i][i]
    return math.fsum(zi * zi for zi in z)


def _gepp_quadratic(a: Sequence[Sequence[float]], w: Sequence[float], d: int) -> float:
    """Fallback: Gaussian elimination with partial pivoting."""
    m = [list(a[i]) + [w[i]] for i in range(d)]
    for col in range(d):
        pivot = col
        best = abs(m[col][col])
        for r in range(col + 1, d):
            cand = abs(m[r][col])
            if cand > best:
                best = cand
                pivot = r
        if best == 0.0 or not math.isfinite(best):
            # Singular even after regularisation: report infinity semantics.
            return math.inf
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        pv = m[col][col]
        for r in range(col + 1, d):
            factor = m[r][col] / pv
            if factor == 0.0:
                continue
            row_r = m[r]
            row_c = m[col]
            for c in range(col, d + 1):
                row_r[c] -= factor * row_c[c]

    y = [0.0] * d
    for i in range(d - 1, -1, -1):
        s = math.fsum(m[i][k] * y[k] for k in range(i + 1, d))
        y[i] = (m[i][d] - s) / m[i][i]
    return math.fsum(w[i] * y[i] for i in range(d))


def mahalanobis_d2(x: Sequence[float], model: Model) -> float:
    """Compute d^2 for one query vector against a built model."""
    w = query_residual(x, model)
    d2 = _cholesky_quadratic(model.a, w, model.dim)
    # Guard against any residual NaN propagation into JSON comparisons.
    if math.isnan(d2):
        return math.inf
    return d2


def sanitize_float(v: float) -> float:
    """Convert non-finite scores to a JSON-friendly sentinel via the encoder.

    We keep ``inf`` (Python's json module emits the widely accepted
    ``Infinity`` token); callers may choose to present ``None`` instead.
    """
    return v
