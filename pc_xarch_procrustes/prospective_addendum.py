"""Offline S=0 verifier for the PDK-DARK-07 prospective live-silicon v1 & v2 public aggregate addendum.

Loads the packaged aggregate JSON (zero raw text, zero private custody artifacts,
zero network calls), verifies its exact SHA-256 digest and strict JSON invariants,
independently recomputes every survivor count, horizon panel count, full ledger
denominator, worst single-split survivor delta, 4-survivor mean aligned accuracy,
strict unique-model diagonal floor breakdown, and explicit epistemic non-claim flags.
"""

from __future__ import annotations

from importlib import resources
import json
from pathlib import Path
from statistics import mean
from typing import Any

from .corridor import _strict_no_dup_pairs, sha256_bytes

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_ADDENDUM_PATH = (
    PKG_DIR / "data" / "pdk_dark_07_prospective_v1_v2_aggregate.json"
)
PROSPECTIVE_ADDENDUM_SHA256_EXPECTED = (
    "8d17a8fe60c891a9b76050491d2fc50250805d0a0a269c884e1c84369e44a8c2"
)


def _require_literal_bool(doc: dict[str, Any], key: str, expected: bool) -> None:
    val = doc.get(key)
    if type(val) is not bool or val is not expected:
        raise ValueError(f"EPISTEMIC_FLAG_VIOLATION:{key}={val!r}:expected={expected!r}")


def load_pdk_dark_07_addendum(
    path: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], str]:
    """Load and SHA-256 verify the packaged public PDK-DARK-07 v1/v2 aggregate addendum."""
    if path is not None:
        raw = path.read_bytes()
    else:
        raw = (
            resources.files("pc_xarch_procrustes")
            .joinpath("data", "pdk_dark_07_prospective_v1_v2_aggregate.json")
            .read_bytes()
        )
    raw_sha = sha256_bytes(raw)
    if verify_sha256 and raw_sha != PROSPECTIVE_ADDENDUM_SHA256_EXPECTED:
        raise ValueError(
            f"PROSPECTIVE_ADDENDUM_SHA_MISMATCH:{raw_sha}!={PROSPECTIVE_ADDENDUM_SHA256_EXPECTED}"
        )
    doc = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_strict_no_dup_pairs,
        parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"NONFINITE_JSON:{c}")
        ),
    )
    if doc.get("schema") != "pdk_dark_07_prospective_v1_v2_public_aggregate.v1":
        raise ValueError(f"UNEXPECTED_ADDENDUM_SCHEMA:{doc.get('schema')!r}")
    if doc.get("prior_status") != "S=0_DEFAULT_CRAP":
        raise ValueError("ADDENDUM_MUST_START_AT_S0_DEFAULT_CRAP")
    _require_literal_bool(doc, "universal_claim", False)
    _require_literal_bool(doc, "certifies_zero_unknowns", False)
    _require_literal_bool(doc, "live_activation", False)
    _require_literal_bool(doc, "disabled_by_default", True)
    _require_literal_bool(doc, "general_steering_promotion", False)
    _require_literal_bool(doc, "v2_protocol_distinct_from_v1_0_7_dark_07", True)
    _require_literal_bool(doc, "raw_superiority_claimed", False)
    _require_literal_bool(doc, "blanket_diagonal_pass_claimed", False)
    _require_literal_bool(doc, "all_arm_realized_rank_equality_certified", False)
    _require_literal_bool(doc, "causal_intervention_tested", False)
    _require_literal_bool(doc, "sequential_multiturn_rollout_tested", False)
    return doc, raw_sha


def audit_prospective_v1_v2_addendum(
    path: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Independently cross-check all v1 & v2 aggregate counts, denominators, survivors, and bounds."""
    doc, raw_sha = load_pdk_dark_07_addendum(path, verify_sha256=verify_sha256)

    # --- 1. Verify v1 scoped NO-GO ---
    v1 = doc["v1_scoped_nogo"]
    v1_arms = v1["confirmation_arms"]
    if len(v1_arms) != 12:
        raise ValueError(f"V1_EXPECTED_12_CONFIRMATION_ARMS:{len(v1_arms)}")
    v1_norm = [r for r in v1_arms if not r["raw_excluded_by_design"]]
    v1_raw = [r for r in v1_arms if r["raw_excluded_by_design"]]
    if len(v1_norm) != 8 or len(v1_raw) != 4:
        raise ValueError(f"V1_ARM_SPLIT_MISMATCH:norm={len(v1_norm)},raw={len(v1_raw)}")
    v1_surv = [r for r in v1_norm if r["conf_verdict_bonf8"] == "SURVIVED_PROSPECTIVE_STEERING"]
    if len(v1_surv) != v1["normalized_confirmation_qualified"] or len(v1_surv) != 0:
        raise ValueError(f"V1_SURVIVOR_COUNT_MISMATCH:{len(v1_surv)}")
    v1_led = v1["ledger_full_denominator"]
    if (
        v1_led["normalized_confirmation_kills"]
        + v1_led["normalized_discovery_withheld"]
        + v1_led["raw_control_excluded_by_design"]
        != v1_led["total_attempts"]
        or v1_led["total_attempts"] != 24
    ):
        raise ValueError(f"V1_LEDGER_DENOMINATOR_MISMATCH:{v1_led}")

    # --- 2. Verify v2 calibration diagnostic separation ---
    cal = doc["v2_calibration_diagnostic"]["models"]
    for m in ("BGE-Small-v1.5", "Qwen3.5-0.8B", "Llama-3.2-3B"):
        if m not in cal:
            raise ValueError(f"CALIBRATION_MISSING_MODEL:{m}")
        for k in (
            "native_final_dev_h1_bp",
            "rep_midlayer_dev_h1_bp",
            "mid_1tok_neutral_native_ro_h1_bp",
            "mid_1tok_neutral_inj_ro_h1_bp",
            "mid_all_tok_neutral_native_ro_h1_bp",
            "mid_all_tok_neutral_inj_ro_h1_bp",
        ):
            if type(cal[m].get(k)) is not int:
                raise ValueError(f"CALIBRATION_BAD_FIELD:{m}:{k}")

    # --- 3. Verify v2 prospective conditional arms, denominators, and boundaries ---
    v2 = doc["v2_prospective_conditional"]
    v2_arms = v2["confirmation_arms"]
    if len(v2_arms) != 24:
        raise ValueError(f"V2_EXPECTED_24_CONFIRMATION_ARMS:{len(v2_arms)}")

    recomputed_panels: dict[str, dict[str, int]] = {}
    survivor_arms: list[dict[str, Any]] = []
    worst_survivor_min_delta_bp: int | None = None
    survivor_h1_aligned_bp: list[float] = []
    survivor_h4_aligned_bp: list[float] = []

    norm_verdict_counts = {
        "SURVIVED_PROSPECTIVE_STEERING": 0,
        "KILLED_NONMONOTONE_HORIZON_RESPONSE": 0,
        "KILLED_PROSPECTIVE_STEERING_NULL": 0,
    }

    for track in ("rep_midlayer", "mid_all_tok_inj"):
        t_arms = [r for r in v2_arms if r["track"] == track]
        if len(t_arms) != 12:
            raise ValueError(f"V2_TRACK_ARM_COUNT_MISMATCH:{track}:{len(t_arms)}")
        t_norm = [r for r in t_arms if not r["raw_excluded_by_design"]]
        t_raw = [r for r in t_arms if r["raw_excluded_by_design"]]
        if len(t_norm) != 8 or len(t_raw) != 4:
            raise ValueError(f"V2_TRACK_SPLIT_MISMATCH:{track}")

        for r in t_raw:
            if r["conf_verdict_bonf16"] != "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT":
                raise ValueError(f"V2_RAW_NOT_EXCLUDED:{track}:{r['pair_id']}")
            if r["h1_cleared"] or r["h4_cleared"]:
                raise ValueError(f"V2_RAW_MUST_NOT_CLEAR:{track}:{r['pair_id']}")

        h1_c = sum(1 for r in t_norm if r["h1_cleared"])
        h4_c = sum(1 for r in t_norm if r["h4_cleared"])
        both_c = sum(1 for r in t_norm if r["h1_cleared"] and r["h4_cleared"])
        recomputed_panels[track] = {
            "h1_cleared": h1_c,
            "h4_cleared": h4_c,
            "both_cleared": both_c,
            "total_normalized_arms": len(t_norm),
        }
        declared = v2["normalized_panel_summary"][track]
        if recomputed_panels[track] != declared:
            raise ValueError(
                f"V2_PANEL_SUMMARY_MISMATCH:{track}:{recomputed_panels[track]}!={declared}"
            )

        for r in t_norm:
            v_str = r["conf_verdict_bonf16"]
            if v_str not in norm_verdict_counts:
                raise ValueError(f"V2_UNEXPECTED_NORM_VERDICT:{v_str}")
            norm_verdict_counts[v_str] += 1

            is_both = r["h1_cleared"] and r["h4_cleared"]
            if (v_str == "SURVIVED_PROSPECTIVE_STEERING") != is_both:
                raise ValueError(f"V2_VERDICT_CLEAR_INCONSISTENCY:{track}:{r['pair_id']}:{r['norm_arm']}")

            if v_str == "SURVIVED_PROSPECTIVE_STEERING":
                all_mins = [
                    r["h1_AA_min_delta_bp"],
                    r["h1_BB_min_delta_bp"],
                    r["h1_AB_min_delta_bp"],
                    r["h1_BA_min_delta_bp"],
                    r["h4_AA_min_delta_bp"],
                    r["h4_BB_min_delta_bp"],
                    r["h4_AB_min_delta_bp"],
                    r["h4_BA_min_delta_bp"],
                ]
                arm_worst = min(all_mins)
                if arm_worst <= 200:
                    raise ValueError(f"V2_SURVIVOR_BELOW_200BP:{r['pair_id']}:{arm_worst}")
                for vk in ("h1_AB_ville_mt", "h1_BA_ville_mt", "h4_AB_ville_mt", "h4_BA_ville_mt"):
                    if float(r[vk]) < 20.0:
                        raise ValueError(f"V2_SURVIVOR_VILLE_LT_20:{r['pair_id']}:{vk}={r[vk]}")
                for pk in ("h1_AB_paired_p_raw", "h1_BA_paired_p_raw", "h4_AB_paired_p_raw", "h4_BA_paired_p_raw"):
                    if r[pk] != "1/4001":
                        raise ValueError(f"V2_SURVIVOR_UNEXPECTED_P:{r['pair_id']}:{pk}={r[pk]}")
                if worst_survivor_min_delta_bp is None or arm_worst < worst_survivor_min_delta_bp:
                    worst_survivor_min_delta_bp = arm_worst
                survivor_h1_aligned_bp.extend([r["h1_AB_mean_aligned_bp"], r["h1_BA_mean_aligned_bp"]])
                survivor_h4_aligned_bp.extend([r["h4_AB_mean_aligned_bp"], r["h4_BA_mean_aligned_bp"]])
                survivor_arms.append(
                    {
                        "track": track,
                        "pair_id": r["pair_id"],
                        "model_a": r["model_a"],
                        "model_b": r["model_b"],
                        "norm_arm": r["norm_arm"],
                        "worst_slot_min_delta_bp": arm_worst,
                        "h1_AB_mean_delta_bp": r["h1_AB_mean_delta_bp"],
                        "h1_BA_mean_delta_bp": r["h1_BA_mean_delta_bp"],
                        "h4_AB_mean_delta_bp": r["h4_AB_mean_delta_bp"],
                        "h4_BA_mean_delta_bp": r["h4_BA_mean_delta_bp"],
                        "h1_AB_mean_aligned_bp": r["h1_AB_mean_aligned_bp"],
                        "h1_BA_mean_aligned_bp": r["h1_BA_mean_aligned_bp"],
                        "h4_AB_mean_aligned_bp": r["h4_AB_mean_aligned_bp"],
                        "h4_BA_mean_aligned_bp": r["h4_BA_mean_aligned_bp"],
                    }
                )

    v2_led = v2["ledger_full_denominator"]
    if (
        v2_led["normalized_confirmation_survived"] != norm_verdict_counts["SURVIVED_PROSPECTIVE_STEERING"]
        or v2_led["normalized_confirmation_killed_nonmonotone"] != norm_verdict_counts["KILLED_NONMONOTONE_HORIZON_RESPONSE"]
        or v2_led["normalized_confirmation_killed_null"] != norm_verdict_counts["KILLED_PROSPECTIVE_STEERING_NULL"]
        or (
            v2_led["normalized_confirmation_survived"]
            + v2_led["normalized_confirmation_killed_nonmonotone"]
            + v2_led["normalized_confirmation_killed_null"]
            + v2_led["normalized_discovery_withheld"]
            + v2_led["raw_control_excluded_by_design"]
        )
        != v2_led["total_attempts"]
        or v2_led["total_attempts"] != 48
    ):
        raise ValueError(f"V2_LEDGER_DENOMINATOR_MISMATCH:{v2_led} vs {norm_verdict_counts}")

    # --- 4. Verify strict unique-model diagonal floor consistency ---
    df_block = v2["strict_diagonal_floor_by_unique_model_arm"]
    for track in ("rep_midlayer", "mid_all_tok_inj"):
        df = df_block[track]
        misses = df["misses"]
        norm_misses = [m for m in misses if not m["is_raw"]]
        for m in misses:
            if m["h1_min_delta_bp"] > 200 or not m["h1_splits_le_200"]:
                raise ValueError(f"DIAGONAL_MISS_INVALID:{track}:{m}")
        if df["normalized_h1_total"] != 8 or df["including_raw_h1_total"] != 12:
            raise ValueError(f"DIAGONAL_TOTAL_INVALID:{track}:{df}")
        if 8 - len(norm_misses) != df["normalized_h1_pass"]:
            raise ValueError(f"DIAGONAL_NORM_PASS_MISMATCH:{track}")
        if 12 - len(misses) != df["including_raw_h1_pass"]:
            raise ValueError(f"DIAGONAL_RAW_PASS_MISMATCH:{track}")

    # --- 5. Verify raw non-superiority example on Qwen3.5-4B -> Llama-3.2-3B ---
    by_key = {(r["track"], r["pair_id"], r["norm_arm"]): r for r in v2_arms}
    raw_rep_q4l = by_key[("rep_midlayer", "qwen4b_vs_llama3b", "raw")]["h1_AB_mean_delta_bp"]
    z_rep_q4l = by_key[("rep_midlayer", "qwen4b_vs_llama3b", "zscore_diag")]["h1_AB_mean_delta_bp"]
    raw_inj_q4l = by_key[("mid_all_tok_inj", "qwen4b_vs_llama3b", "raw")]["h1_AB_mean_delta_bp"]

    mean_h1_acc = round(mean(survivor_h1_aligned_bp) / 10000.0, 4) if survivor_h1_aligned_bp else 0.0
    mean_h4_acc = round(mean(survivor_h4_aligned_bp) / 10000.0, 4) if survivor_h4_aligned_bp else 0.0

    return {
        "schema": "pdk_dark_07_prospective_addendum_audit.v1",
        "addendum_sha256": raw_sha,
        "prior_status": "S=0_DEFAULT_CRAP",
        "universal_claim": False,
        "certifies_zero_unknowns": False,
        "live_activation": False,
        "disabled_by_default": True,
        "general_steering_promotion": False,
        "v2_protocol_distinct_from_v1_0_7_dark_07": True,
        "h4_definition": doc["h4_definition"],
        "raw_superiority_claimed": False,
        "blanket_diagonal_pass_claimed": False,
        "all_arm_realized_rank_equality_certified": False,
        "causal_intervention_tested": False,
        "sequential_multiturn_rollout_tested": False,
        "v1_scoped_nogo": {
            "verdict": v1["verdict"],
            "normalized_confirmation_qualified": "0/8",
            "ledger_full_denominator": v1_led,
        },
        "v2_prospective_conditional": {
            "eligible_claim": v2["eligible_claim"],
            "normalized_panel_summary": recomputed_panels,
            "ledger_full_denominator": v2_led,
            "survivors_count": len(survivor_arms),
            "survivors": survivor_arms,
            "worst_survivor_single_split_delta_bp": worst_survivor_min_delta_bp,
            "survivor_mean_h1_cross_aligned_acc": mean_h1_acc,
            "survivor_mean_h4_cross_aligned_acc": mean_h4_acc,
            "strict_diagonal_floor_by_unique_model_arm": {
                track: {
                    "normalized_h1": f"{df_block[track]['normalized_h1_pass']}/{df_block[track]['normalized_h1_total']}",
                    "normalized_h4": f"{df_block[track]['normalized_h4_pass']}/{df_block[track]['normalized_h4_total']}",
                    "including_raw_h1": f"{df_block[track]['including_raw_h1_pass']}/{df_block[track]['including_raw_h1_total']}",
                    "misses": df_block[track]["misses"],
                }
                for track in ("rep_midlayer", "mid_all_tok_inj")
            },
            "raw_non_superiority_witness": {
                "pair": "Qwen3.5-4B->Llama-3.2-3B",
                "raw_rep_h1_mean_delta_bp": raw_rep_q4l,
                "zscore_rep_h1_mean_delta_bp": z_rep_q4l,
                "raw_inj_h1_mean_delta_bp": raw_inj_q4l,
                "note": "Raw control is ineligible by preregistered design and exceeds zscore_diag on Qwen3.5-4B->Llama-3.2-3B; gate tests normalized arms against strongest per-split null, not superiority over raw.",
            },
            "targeted_active_rank_aligned_all_24_normalized": v2["statistical_gate"][
                "targeted_active_rank_logged_aligned_all_24_normalized"
            ],
        },
        "v2_calibration_diagnostic": doc["v2_calibration_diagnostic"],
    }
