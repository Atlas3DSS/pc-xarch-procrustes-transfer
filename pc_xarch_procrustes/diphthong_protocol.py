"""Prospective Gym-ready falsifier for Dynamic / Diphthong Signal Discovery (M >= 16, 4 comparators).

Addresses the exact failure modes that yielded 0/6 retrospective diphthong survivors:
  1. Small M (< 16) unable to clear 1,000x fixed-point-free derangement + Holm FWER.
  2. Missing anchor_1 / anchor_2 comparators or unmatched compute budgets.
  3. Duplicated/shared sensors or undetected single-comparator opportunity gaps.
  4. Conflating confidence, scarcity, and unlock potential with premature market payback.

Pairs the 4 equal-budget comparators (vs_anchor_1, vs_anchor_2, vs_static_midpoint,
vs_reversal) with the cleared public Plato's Compass 3-point (forward, right) diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from statistics import mean
from typing import Any

from .compass_bridge import compass_3pt_diphthong_decomposition
from .prospective_steering import ExplorationBudgetLedger

REQUIRED_COMPARATORS = (
    "vs_anchor_1_alone",
    "vs_anchor_2_alone",
    "vs_static_midpoint",
    "vs_reversal",
)


@dataclass(frozen=True)
class DiphthongTrial:
    """One independent cluster/unit observation for a directed diphthong anchor_1 -> anchor_2."""

    unit_id: str
    receipt_id: str
    sensor_source_id: str
    budget_unit: str
    budget_forward: int
    budget_anchor_1: int
    budget_anchor_2: int
    budget_midpoint: int
    budget_reversal: int
    score_forward_bp: int
    score_anchor_1_bp: int | None
    score_anchor_2_bp: int | None
    score_midpoint_bp: int | None
    score_reversal_bp: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.unit_id, str) or not self.unit_id:
            raise ValueError("UNIT_ID_REQUIRED")
        if not isinstance(self.receipt_id, str) or not self.receipt_id:
            raise ValueError("RECEIPT_ID_REQUIRED")
        if not isinstance(self.sensor_source_id, str) or not self.sensor_source_id:
            raise ValueError("SENSOR_SOURCE_ID_REQUIRED")
        if not isinstance(self.budget_unit, str) or not self.budget_unit:
            raise ValueError("BUDGET_UNIT_REQUIRED")
        for b in (
            self.budget_forward,
            self.budget_anchor_1,
            self.budget_anchor_2,
            self.budget_midpoint,
            self.budget_reversal,
        ):
            if type(b) is not int or b <= 0:
                raise ValueError("POSITIVE_INT_BUDGET_REQUIRED")
        for s in (
            self.score_forward_bp,
            self.score_anchor_1_bp,
            self.score_anchor_2_bp,
            self.score_midpoint_bp,
            self.score_reversal_bp,
        ):
            if s is not None and (type(s) is not int or not -10000 <= s <= 10000):
                raise ValueError(f"SCORE_OUT_OF_BASIS_PTS_DOMAIN:{s}")


@dataclass(frozen=True)
class DiphthongEvaluationReport:
    """Structured prospective diphthong verdict with 3-axis separation."""

    scope: str
    verdict: str
    n_units: int
    comparator_results: dict[str, Any]
    compass_3pt_diagnostic: dict[str, Any] | None
    live_activation: bool = False


def _fpf_two_arm_derangement(
    fwd: list[int],
    comp: list[int],
    *,
    n_perms: int = 1000,
    seed: int = 20261231,
) -> tuple[Fraction, int]:
    """1,000x fixed-point-free label derangement on M >= 16 forward vs comparator scores."""
    m = len(fwd)
    if m != len(comp) or m < 16:
        raise ValueError("DIPHTHONG_FPF_REQUIRES_M_GE_16")
    pooled = list(fwd) + list(comp)
    obs = mean(fwd) - mean(comp)
    rng = random.Random(seed)
    n = len(pooled)
    idx = list(range(n))
    n_ge = 0
    for _ in range(n_perms):
        while True:
            rng.shuffle(idx)
            if all(idx[i] != i for i in range(n)):
                break
        perm = [pooled[j] for j in idx]
        stat = mean(perm[:m]) - mean(perm[m:])
        if stat >= obs - 1e-12:
            n_ge += 1
    return Fraction(n_ge + 1, n_perms + 1), n_ge


def evaluate_prospective_diphthong(
    scope: str,
    trials: list[DiphthongTrial],
    *,
    prospective_blind: bool,
    separate_confirmation: bool,
    min_margin_bp: int = 100,
    alpha: Fraction = Fraction(1, 20),
    n_perms: int = 1000,
    seed: int = 20261231,
    budget_ledger: ExplorationBudgetLedger | None = None,
    attempt_id: str | None = None,
    attempt_cost: int = 1,
    platos_compass_module: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a prospective directed diphthong key across M >= 16 units & all 4 equal-budget comparators."""
    if not isinstance(scope, str) or not scope:
        raise ValueError("SCOPE_REQUIRED")
    if type(prospective_blind) is not bool or type(separate_confirmation) is not bool:
        raise ValueError("LITERAL_BOOL_CONFIRMATION_FLAGS_REQUIRED")
    if n_perms < 1000:
        raise ValueError("N_PERMS_MUST_BE_AT_LEAST_1000")

    if budget_ledger is not None:
        aid = attempt_id or f"diph-{scope}"
        if not budget_ledger.reserve(aid, attempt_cost, authorized=True):
            raise ValueError(f"EXPLORATION_BUDGET_CAP_EXCEEDED_OR_DUP:{aid}")

    unit_ids = [t.unit_id for t in trials]
    receipt_ids = [t.receipt_id for t in trials]
    sensor_ids = [t.sensor_source_id for t in trials]
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError("DUPLICATE_UNIT_ID_IN_DIPHTHONG_TRIALS")
    if len(set(receipt_ids)) != len(receipt_ids):
        raise ValueError("DUPLICATE_RECEIPT_ID_IN_DIPHTHONG_TRIALS")

    # Detect duplicated/shared sensors (require at least 2 distinct sensor sources across cohort, or flag if 1)
    distinct_sensors = len(set(sensor_ids))
    shared_sensor_warning = (
        f"SHARED_SINGLE_SENSOR:{sensor_ids[0]}"
        if trials and distinct_sensors < 2
        else None
    )

    # Check equal budget across all 5 arms (forward + 4 comparators) and single budget unit
    budget_units = {t.budget_unit for t in trials}
    budget_mismatches = [
        t.unit_id
        for t in trials
        if len(
            {
                t.budget_forward,
                t.budget_anchor_1,
                t.budget_anchor_2,
                t.budget_midpoint,
                t.budget_reversal,
            }
        )
        != 1
    ]
    equal_budget_ok = (len(budget_units) == 1) and (len(budget_mismatches) == 0)

    # Check comparator completeness & detect single-comparator opportunity gap
    comp_extractors = {
        "vs_anchor_1_alone": lambda t: t.score_anchor_1_bp,
        "vs_anchor_2_alone": lambda t: t.score_anchor_2_bp,
        "vs_static_midpoint": lambda t: t.score_midpoint_bp,
        "vs_reversal": lambda t: t.score_reversal_bp,
    }
    missing_comps = [
        cname
        for cname, fn in comp_extractors.items()
        if any(fn(t) is None for t in trials)
    ]
    single_gap = missing_comps[0] if len(missing_comps) == 1 else None

    m = len(trials)
    comp_results: dict[str, Any] = {}
    all_4_pass = False
    max_holm_p: Fraction | None = None

    if m >= 16 and not missing_comps and equal_budget_ok and shared_sensor_warning is None:
        fwd_scores = [t.score_forward_bp for t in trials]
        raw_ps: list[tuple[str, Fraction, int, float, int]] = []
        for idx, cname in enumerate(REQUIRED_COMPARATORS):
            c_scores = [int(comp_extractors[cname](t)) for t in trials]  # type: ignore[arg-type]
            deltas = [f - c for f, c in zip(fwd_scores, c_scores)]
            p_raw, n_ge = _fpf_two_arm_derangement(
                fwd_scores, c_scores, n_perms=n_perms, seed=seed + idx
            )
            raw_ps.append((cname, p_raw, n_ge, mean(deltas), min(deltas)))

        # Exact rational Holm-Bonferroni across the 4 mandatory comparators
        ranked = sorted(enumerate(raw_ps), key=lambda kv: kv[1][1])
        holm_adj: dict[str, Fraction] = {}
        running = Fraction(0, 1)
        for rank_idx, (_, (cname, p_raw, _, _, _)) in enumerate(ranked):
            cand = min(Fraction(1, 1), p_raw * (4 - rank_idx))
            running = max(running, cand)
            holm_adj[cname] = running

        passes = []
        for cname, p_raw, n_ge, m_delta, min_delta in raw_ps:
            hp = holm_adj[cname]
            passed = (m_delta > min_margin_bp) and (hp <= alpha)
            passes.append(passed)
            comp_results[cname] = {
                "status": "PASS" if passed else "FAIL",
                "mean_delta_bp": round(m_delta, 2),
                "min_delta_bp": min_delta,
                "fpf_p_raw": f"{p_raw.numerator}/{p_raw.denominator}",
                "fpf_p_holm": f"{hp.numerator}/{hp.denominator}",
                "fpf_n_ge": n_ge,
            }
        all_4_pass = all(passes)
        max_holm_p = max(holm_adj.values())
    else:
        for cname in REQUIRED_COMPARATORS:
            comp_results[cname] = {
                "status": "MISSING" if cname in missing_comps else "NOT_RUN_BLOCKED"
            }

    # Plato's Compass 3-point decomposition companion (anchor_1, midpoint, anchor_2)
    compass_diag = None
    if trials and all(
        t.score_anchor_1_bp is not None and t.score_anchor_2_bp is not None
        for t in trials
    ):
        a1_vals = [int(t.score_anchor_1_bp) for t in trials]  # type: ignore[arg-type]
        a2_vals = [int(t.score_anchor_2_bp) for t in trials]  # type: ignore[arg-type]
        mid_iv: tuple[int, int] | None = None
        if all(t.score_midpoint_bp is not None for t in trials):
            m_vals = [int(t.score_midpoint_bp) for t in trials]  # type: ignore[arg-type]
            mid_iv = (min(m_vals), max(m_vals))
        compass_diag = compass_3pt_diphthong_decomposition(
            scope=f"diph_{scope}",
            anchor_1_bp=(min(a1_vals), max(a1_vals)),
            anchor_2_bp=(min(a2_vals), max(a2_vals)),
            midpoint_bp=mid_iv,
            curvature_bound=None,
            bound_receipt=None,
            margin_bp=min_margin_bp,
            platos_compass_module=platos_compass_module,
        )

    if m < 16:
        verdict = "UNDERPOWERED_M_LT_16"
    elif not equal_budget_ok:
        verdict = "KILLED_BUDGET_MISMATCH"
    elif shared_sensor_warning is not None:
        verdict = "BLOCKED_SHARED_OR_DUPLICATED_SENSOR"
    elif missing_comps:
        verdict = "BLOCKED_MISSING_COMPARATOR"
    elif not all_4_pass:
        verdict = "KILLED_BY_COMPARATOR"
    elif not (prospective_blind and separate_confirmation):
        verdict = "WITHHELD_NOT_PROSPECTIVE_BLIND_CONFIRMED"
    else:
        verdict = "SURVIVED_PROSPECTIVE_DIPHTHONG"

    return {
        "schema": "pc_xarch_prospective_diphthong_report.v1",
        "scope": scope,
        "verdict": verdict,
        "n_units": m,
        "distinct_sensor_sources": distinct_sensors,
        "equal_budget_verified": equal_budget_ok,
        "budget_mismatch_units": budget_mismatches,
        "shared_sensor_warning": shared_sensor_warning,
        "missing_comparators": missing_comps,
        "single_opportunity_gap": single_gap,
        "comparator_results": comp_results,
        "compass_3pt_diagnostic": compass_diag,
        "confidence": {
            "n_units": m,
            "n_perms": n_perms,
            "alpha_exact": f"{alpha.numerator}/{alpha.denominator}",
            "max_holm_p_exact": (
                f"{max_holm_p.numerator}/{max_holm_p.denominator}"
                if max_holm_p is not None
                else None
            ),
            "prospective_blind": prospective_blind,
            "separate_confirmation": separate_confirmation,
        },
        "scarcity": {
            "retrospective_v1_0_7_survivors": "0/6",
            "comparators_cleared": sum(
                1 for v in comp_results.values() if v.get("status") == "PASS"
            ),
            "comparators_required": 4,
        },
        "unlock_potential": {
            "capability_question": (
                "Does an irreducible directed 2-anchor trajectory (anchor_1 -> anchor_2) "
                "expose contrast destroyed by single-endpoint, static-midpoint, and reversed probes "
                "at equal compute budget?"
            ),
            "market_payback_gate_applied": False,
            "exploration_ledger": (
                budget_ledger.summary() if budget_ledger is not None else None
            ),
        },
        "live_activation": False,
        "certifies_zero_unknowns": False,
    }


def run_diphthong_synthetic_selftest(
    *, platos_compass_module: Any | None = None
) -> dict[str, Any]:
    """Clean-room synthetic PASS & KILL self-test suite (zero real-model claim!)."""
    ledger = ExplorationBudgetLedger(
        scope="diphthong_m16_synthetic_selftest",
        compute_cap=10,
        capability_question="Verify M>=16 equal-budget 4-comparator diphthong gate.",
    )

    def _make_cohort(
        n: int,
        *,
        fwd: int = 8600,
        a1: int = 5200,
        a2: int = 5300,
        mid: int | None = 5100,
        rev: int | None = 4900,
        budget_rev: int = 100,
        single_sensor: bool = False,
    ) -> list[DiphthongTrial]:
        out = []
        for i in range(n):
            jitter = (i % 5) * 40 - 80
            out.append(
                DiphthongTrial(
                    unit_id=f"u{i:02d}",
                    receipt_id=f"rec_{i:02d}",
                    sensor_source_id="ONLY_SENSOR" if single_sensor else f"sensor_{i % 4}",
                    budget_unit="eval_flops_unit",
                    budget_forward=100,
                    budget_anchor_1=100,
                    budget_anchor_2=100,
                    budget_midpoint=100,
                    budget_reversal=budget_rev,
                    score_forward_bp=fwd + jitter,
                    score_anchor_1_bp=a1 + jitter,
                    score_anchor_2_bp=a2 + jitter,
                    score_midpoint_bp=None if mid is None else mid + jitter,
                    score_reversal_bp=None if rev is None else rev + jitter,
                )
            )
        return out

    # 1. Synthetic PASS at M=16 equal budget
    res_pass = evaluate_prospective_diphthong(
        "synth_glide_m16",
        _make_cohort(16),
        prospective_blind=True,
        separate_confirmation=True,
        budget_ledger=ledger,
        attempt_id="diph_pass_16",
        attempt_cost=2,
        platos_compass_module=platos_compass_module,
    )
    assert res_pass["verdict"] == "SURVIVED_PROSPECTIVE_DIPHTHONG"

    # 2. UNDERPOWERED M=8
    res_m8 = evaluate_prospective_diphthong(
        "synth_m8", _make_cohort(8), prospective_blind=True, separate_confirmation=True
    )
    assert res_m8["verdict"] == "UNDERPOWERED_M_LT_16"

    # 3. KILLED budget mismatch
    res_bud = evaluate_prospective_diphthong(
        "synth_bud",
        _make_cohort(16, budget_rev=250),
        prospective_blind=True,
        separate_confirmation=True,
    )
    assert res_bud["verdict"] == "KILLED_BUDGET_MISMATCH"

    # 4. KILLED reversal-symmetric (fwd == rev)
    res_rev = evaluate_prospective_diphthong(
        "synth_rev_sym",
        _make_cohort(16, fwd=8600, rev=8600),
        prospective_blind=True,
        separate_confirmation=True,
    )
    assert res_rev["verdict"] == "KILLED_BY_COMPARATOR"

    # 5. BLOCKED single missing comparator (midpoint) -> single opportunity gap + Compass missing_center!
    res_gap = evaluate_prospective_diphthong(
        "synth_missing_mid",
        _make_cohort(16, mid=None),
        prospective_blind=True,
        separate_confirmation=True,
        platos_compass_module=platos_compass_module,
    )
    assert res_gap["verdict"] == "BLOCKED_MISSING_COMPARATOR"
    assert res_gap["single_opportunity_gap"] == "vs_static_midpoint"
    assert res_gap["compass_3pt_diagnostic"]["compass_output"]["reason"] == "missing_center"

    # 6. BLOCKED duplicated/shared single sensor
    res_sensor = evaluate_prospective_diphthong(
        "synth_single_sensor",
        _make_cohort(16, single_sensor=True),
        prospective_blind=True,
        separate_confirmation=True,
    )
    assert res_sensor["verdict"] == "BLOCKED_SHARED_OR_DUPLICATED_SENSOR"

    return {
        "mode": "SYNTHETIC_FIXTURE_ONLY",
        "prospective_blind_confirmation": False,
        "live_activation": False,
        "checks_passed": 6,
        "pass_verdict": res_pass["verdict"],
        "m8_verdict": res_m8["verdict"],
        "budget_kill_verdict": res_bud["verdict"],
        "reversal_kill_verdict": res_rev["verdict"],
        "single_gap_verdict": res_gap["verdict"],
        "shared_sensor_verdict": res_sensor["verdict"],
        "ledger": ledger.summary(),
    }
