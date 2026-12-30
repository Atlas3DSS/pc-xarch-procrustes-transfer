"""Explicit overlap audit & read-only bridge with cleared public Atlas3DSS/platos-compass.

Documents both what does NOT overlap (orthogonal layers) and the exact mathematical
bridges where Plato's Compass (BatonPair / BatonReading / optimal_opening) composes
with PC-XARCH-PROCRUSTES-TRANSFER, PDK-DARK-07, and prospective Diphthong Discovery.

Uses ONLY cleared public Plato's Compass geometry (zero private hold code).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import sys
from typing import Any

COMPASS_SCHEMA = "platos_compass.v1"
COMPASS_REFERENCE_COMMIT = "33b9dfc"


def _key(value: str) -> None:
    if type(value) is not str or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", value
    ):
        raise ValueError("expected an opaque local key")


def _real(x: float | int) -> None:
    if type(x) not in (int, float) or abs(x) > 1e100 or not math.isfinite(x):
        raise ValueError("finite chart value required")


def _observe_two_arm_compat(
    *,
    scope: str,
    chart: str,
    radius: float,
    opening_deg: float,
    left_interval: tuple[int, int] | None,
    right_interval: tuple[int, int] | None,
    center_interval: tuple[int, int] | None,
    margin: int = 0,
    curvature_bound: float | None = None,
    bound_receipt: str | None = None,
    vertical_scale: float | None = None,
    prices: tuple[int, int, int] = (1, 1, 1),
    receipts: tuple[str, str, str] = ("L1", "R1", "C1"),
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Run cleared public platos_compass.BatonPair directly if supplied, else exact stdlib mirror.

    Always enforces identical integer-interval, pin, curvature-widening, and abstention rules.
    """
    if platos_compass_module is not None:
        bp = platos_compass_module.BatonPair(
            scope=scope,
            chart=chart,
            radius=radius,
            opening_deg=opening_deg,
            margin=margin,
            curvature_bound=curvature_bound,
            bound_receipt=bound_receipt,
            vertical_scale=vertical_scale,
        )
        left = platos_compass_module.BatonReading(
            bp.pin, "left", receipts[0], left_interval, prices[0]
        )
        right = platos_compass_module.BatonReading(
            bp.pin, "right", receipts[1], right_interval, prices[1]
        )
        center = (
            None
            if center_interval is None and len(receipts) < 3
            else platos_compass_module.BatonReading(
                bp.pin, "center", receipts[2], center_interval, prices[2]
            )
        )
        return bp.observe(left, right, center)

    _key(scope)
    _key(chart)
    _real(radius)
    _real(opening_deg)
    if not 1e-12 <= radius <= 1e12 or not 0 <= opening_deg <= 180:
        raise ValueError("outside numerical chart")
    if type(margin) is not int or not 0 <= margin < 2**50:
        raise ValueError("invalid difference tolerance")
    if curvature_bound is not None:
        _real(curvature_bound)
        _key(bound_receipt or "")
        if curvature_bound < 0:
            raise ValueError("nonnegative bound required")
    elif bound_receipt is not None:
        raise ValueError("bound missing")
    if vertical_scale is not None:
        _real(vertical_scale)
        if vertical_scale <= 0:
            raise ValueError("positive scale required")

    fields = (
        ("scope", scope),
        ("chart", chart),
        ("radius", radius),
        ("opening_deg", opening_deg),
        ("margin", margin),
        ("curvature_bound", curvature_bound),
        ("bound_receipt", bound_receipt),
        ("vertical_scale", vertical_scale),
    )
    pin = sha256(
        json.dumps((COMPASS_SCHEMA, fields), separators=(",", ":")).encode()
    ).hexdigest()

    has_center_obj = center_interval is not None or len(receipts) >= 3
    used_receipts = list(receipts[:3] if has_center_obj else receipts[:2])
    used_prices = list(prices[:3] if has_center_obj else prices[:2])
    for r in used_receipts:
        _key(r)
    if len(set(used_receipts)) != len(used_receipts):
        raise ValueError("duplicate receipt")
    for pr in used_prices:
        if type(pr) is not int or not 0 <= pr < 2**62:
            raise ValueError("integer price required")
    for iv in (left_interval, right_interval, center_interval):
        if iv is not None:
            if (
                type(iv) is not tuple
                or len(iv) != 2
                or any(type(x) is not int or abs(x) >= 2**50 for x in iv)
                or iv[1] < iv[0]
            ):
                raise ValueError("use ordered integer tick bounds")

    f = radius * math.sin(math.radians((180 - opening_deg) / 2))
    s = radius * math.sin(math.radians(opening_deg / 2))
    out: dict[str, Any] = {
        "schema": COMPASS_SCHEMA,
        "pin": pin,
        "reads": used_receipts,
        "spent": sum(used_prices),
        "separation": 2 * s,
        "relation": "unknown",
        "delta": None,
        "side_slope": None,
        "forward_slope": None,
        "gradient_box": None,
        "heading_deg": None,
        "rise_deg": None,
        "strength": None,
        "reason": "missing_pole",
        "live_activation": False,
    }
    if left_interval is None or right_interval is None:
        return out
    l0, l1 = left_interval
    r0, r1 = right_interval
    lo, hi = r0 - l1, r1 - l0
    out["delta"] = (lo, hi)
    if s <= radius * 1e-10:
        out["reason"] = "collapsed_or_ill_conditioned"
        return out
    if lo > margin:
        out["relation"] = "right"
    elif hi < -margin:
        out["relation"] = "left"
    elif lo >= -margin and hi <= margin:
        out["relation"] = "within_margin"
    out["side_slope"] = (lo / (2 * s), hi / (2 * s))
    if f <= radius * 1e-10:
        out["reason"] = "opposite_or_ill_conditioned"
        return out
    if center_interval is None:
        out["reason"] = "missing_center"
        return out
    c0, c1 = center_interval
    front = ((l0 + r0 - 2 * c1) / (2 * f), (l1 + r1 - 2 * c0) / (2 * f))
    out["forward_slope"] = front
    if curvature_bound is None:
        out["reason"] = "secants_only"
        return out

    rem = curvature_bound * radius**2 / 2

    def _widen(bounds: tuple[float, float], arm: float) -> tuple[float, float]:
        spread = rem / arm
        scale = max(abs(bounds[0]), abs(bounds[1]), spread)
        pad = spread + 64 * sys.float_info.epsilon * scale
        return bounds[0] - pad, bounds[1] + pad

    g = _widen(front, f)
    h = _widen(out["side_slope"], s)
    out["gradient_box"] = (g, h)
    if g[0] <= 0 <= g[1] and h[0] <= 0 <= h[1]:
        out["reason"] = "zero_in_box"
        return out
    x, y = sum(g) / 2, sum(h) / 2
    u, v = min(x * g[0], x * g[1]), min(y * h[0], y * h[1])
    if u + v <= 32 * sys.float_info.epsilon * (abs(u) + abs(v)):
        out["reason"] = "uncertain_orientation"
        return out
    mag = math.hypot(x, y)
    out["reason"] = "conditional_2d"
    out["heading_deg"] = math.degrees(math.atan2(y, x))
    out["strength"] = mag
    if vertical_scale is not None:
        out["rise_deg"] = math.degrees(math.atan(mag * vertical_scale))
    return out


def compass_steering_abstention_probe(
    *,
    scope: str,
    raw_center_bp: tuple[int, int],
    left_arm_bp: tuple[int, int],
    right_arm_bp: tuple[int, int],
    radius: float = math.sqrt(2.0),
    opening_deg: float = 90.0,
    curvature_bound: float | None = None,
    bound_receipt: str | None = None,
    margin_bp: int = 50,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Use Plato's Compass 2D abstention logic on a local (steering, recipient-norm) probe.

    Demonstrates why a positive 1-step chord does NOT certify a finite multi-step move
    when curvature_bound is omitted (reason='secants_only') or large enough to enclose
    zero (reason='zero_in_box').
    """
    obs = _observe_two_arm_compat(
        scope=scope,
        chart="steer_norm_2d",
        radius=radius,
        opening_deg=opening_deg,
        left_interval=left_arm_bp,
        right_interval=right_arm_bp,
        center_interval=raw_center_bp,
        margin=margin_bp,
        curvature_bound=curvature_bound,
        bound_receipt=bound_receipt,
        platos_compass_module=platos_compass_module,
    )
    return {
        "bridge_kind": "COMPASS_LOCAL_STEERING_ABSTENTION",
        "compass_output": obs,
        "heading_withheld": obs["heading_deg"] is None,
        "live_activation": False,
        "note": (
            "A positive finite chord (relation='right'/'left') does not certify multi-step "
            "chaining without an externally verified curvature bound covering the full arm."
        ),
    }


def compass_3pt_diphthong_decomposition(
    *,
    scope: str,
    anchor_1_bp: tuple[int, int],
    anchor_2_bp: tuple[int, int],
    midpoint_bp: tuple[int, int] | None,
    radius: float = math.sqrt(2.0),
    opening_deg: float = 90.0,
    curvature_bound: float | None = None,
    bound_receipt: str | None = None,
    margin_bp: int = 0,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Decompose a 3-point trajectory probe (anchor_1, midpoint, anchor_2) via Plato's Compass.

    Algebraic identity at (L, R, C) = (anchor_1, anchor_2, midpoint):
      - side_slope    = (R - L) / (2w)       -> antisymmetric directed glide contrast
      - forward_slope = (L + R - 2C) / (2h)  -> symmetric endpoint-vs-static-midpoint curvature
    Missing midpoint yields reason='missing_center' while preserving side_slope.
    """
    obs = _observe_two_arm_compat(
        scope=scope,
        chart="diphthong_3pt_decomp",
        radius=radius,
        opening_deg=opening_deg,
        left_interval=anchor_1_bp,
        right_interval=anchor_2_bp,
        center_interval=midpoint_bp,
        margin=margin_bp,
        curvature_bound=curvature_bound,
        bound_receipt=bound_receipt,
        platos_compass_module=platos_compass_module,
    )
    return {
        "bridge_kind": "COMPASS_3PT_DIPHTHONG_DECOMPOSITION",
        "compass_output": obs,
        "directed_glide_slope_interval": obs["side_slope"],
        "midpoint_curvature_slope_interval": obs["forward_slope"],
        "heading_withheld": obs["heading_deg"] is None,
        "does_not_replace": [
            "time_reversal_AB_vs_BA_comparator",
            "equal_budget_4_comparator_dominance",
            "1000x_fpf_derangement_fwer",
            "duplicated_or_shared_sensor_verification",
        ],
        "live_activation": False,
    }


@dataclass(frozen=True)
class CompassOverlapReport:
    """Structured overlap vs non-overlap matrix between PC-XARCH and Plato's Compass."""

    compass_schema: str
    compass_reference_commit: str
    core_method_duplication_exists: bool
    stdlib_compat_mirror_included: bool
    orthogonal_non_overlap: tuple[str, ...]
    genuine_overlaps_and_bridges: tuple[dict[str, str], ...]
    verified_counterexample_match: dict[str, Any]
    live_activation: bool = False


def analyze_platos_compass_overlap(
    *,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Produce a machine-verifiable overlap audit between PC-XARCH and Plato's Compass."""
    # Replicate Plato's Compass counterexample: f(u)=u vs g(u)=2u^2-u agree at u=0 and u=1 (values 0, 1, 1)
    unbounded = compass_steering_abstention_probe(
        scope="xarch_counterexample",
        raw_center_bp=(0, 0),
        left_arm_bp=(1000, 1000),
        right_arm_bp=(1000, 1000),
        curvature_bound=None,
        bound_receipt=None,
        platos_compass_module=platos_compass_module,
    )
    bounded_curved = compass_steering_abstention_probe(
        scope="xarch_counterexample",
        raw_center_bp=(0, 0),
        left_arm_bp=(1000, 1000),
        right_arm_bp=(1000, 1000),
        curvature_bound=4000.0,
        bound_receipt="quadratic_m4000",
        platos_compass_module=platos_compass_module,
    )
    # 3-point diphthong decomposition: anchor_1=100, midpoint=100 (static midpoint flat), anchor_2=220
    diphthong_demo = compass_3pt_diphthong_decomposition(
        scope="diphthong_glide_demo",
        anchor_1_bp=(100, 100),
        anchor_2_bp=(220, 220),
        midpoint_bp=(100, 100),
        curvature_bound=0.0,
        bound_receipt="affine_demo",
        platos_compass_module=platos_compass_module,
    )
    diphthong_missing_mid = compass_3pt_diphthong_decomposition(
        scope="diphthong_missing_mid",
        anchor_1_bp=(100, 100),
        anchor_2_bp=(220, 220),
        midpoint_bp=None,
        platos_compass_module=platos_compass_module,
    )

    report = CompassOverlapReport(
        compass_schema=COMPASS_SCHEMA,
        compass_reference_commit=COMPASS_REFERENCE_COMMIT,
        core_method_duplication_exists=False,
        stdlib_compat_mirror_included=True,
        orthogonal_non_overlap=(
            "platos-compass operates on 2D local scalar-field finite differences (BatonPair/BatonReading); it does NOT compute high-dimensional orthogonal Procrustes maps Q=UV^T.",
            "platos-compass does NOT implement cross-architecture recipient normalization, diagonal self-probes (A->A, B->B), LOCO/15-subset LSO splits, 1000x FPF derangement FWER, or multi-step compositional unlock cliffs.",
            "PC-XARCH does NOT implement 2D simplex-gradient optimal opening angle formulas tan^4(a/2)=q(1-rho)/(1+rho+2v_c) or Taylor Mr^2/2 local heading recovery.",
        ),
        genuine_overlaps_and_bridges=(
            {
                "bridge": "Shared Epistemic & Packaging Contract",
                "detail": (
                    "Both credit Stanford Hazy Research's Plato's Key (empirical generals + caveats, "
                    "never universals), use stdlib-only Python >=3.10, integer ticks, SHA-256 contract pins, "
                    "zero network calls, live_activation=False, and explicit abstention over silent guessing."
                ),
            },
            {
                "bridge": "1-Step Chord vs Multi-Step Curvature Abstention",
                "detail": (
                    "Plato's Compass's f(u)=u vs g(u)=2u^2-u counterexample is the exact local geometric "
                    "reason a positive 1-step Procrustes chord (avoid_acc=0.7283) fails to certify multi-step "
                    "unlock (0.3133, 30/30 drop): without an independent curvature bound M, heading is withheld."
                ),
            },
            {
                "bridge": "3-Point Diphthong (Midpoint Curvature vs Directed Glide) Decomposition",
                "detail": (
                    "Passing (anchor_1, anchor_2, midpoint) to BatonPair decomposes the probe orthogonally into "
                    "side_slope=(anchor_2-anchor_1)/(2w) [directed glide] and forward_slope=(a1+a2-2*mid)/(2h) "
                    "[endpoint-vs-midpoint contrast], abstaining cleanly when midpoint is missing (missing_center)."
                ),
            },
        ),
        verified_counterexample_match={
            "unbounded_reason": unbounded["compass_output"]["reason"],
            "unbounded_heading_withheld": unbounded["heading_withheld"],
            "curved_M4000_reason": bounded_curved["compass_output"]["reason"],
            "curved_M4000_heading_withheld": bounded_curved["heading_withheld"],
            "diphthong_demo_side_slope": diphthong_demo["directed_glide_slope_interval"],
            "diphthong_demo_forward_slope": diphthong_demo["midpoint_curvature_slope_interval"],
            "diphthong_missing_mid_reason": diphthong_missing_mid["compass_output"]["reason"],
            "platos_compass_runtime_verified": platos_compass_module is not None,
        },
        live_activation=False,
    )
    return {
        "schema": "pc_xarch_compass_overlap.v1",
        "compass_schema": report.compass_schema,
        "compass_reference_commit": report.compass_reference_commit,
        "core_method_duplication_exists": report.core_method_duplication_exists,
        "stdlib_compat_mirror_included": report.stdlib_compat_mirror_included,
        "orthogonal_non_overlap": list(report.orthogonal_non_overlap),
        "genuine_overlaps_and_bridges": list(report.genuine_overlaps_and_bridges),
        "verified_counterexample_match": report.verified_counterexample_match,
        "live_activation": report.live_activation,
        "certifies_zero_unknowns": False,
    }
