"""Offline S=0 verifier for the PDK-DARK-07 prospective live-silicon v1 & v2 public aggregate addendum.

Two-layer verification contract (shared by BOTH `load_pdk_dark_07_addendum` and
`audit_prospective_v1_v2_addendum`):
1. Pinned mode (`verify_sha256=True`, default for CLI and API): requires an exact
   byte-for-byte SHA-256 match against `PROSPECTIVE_ADDENDUM_SHA256_EXPECTED`,
   then runs full structural/mathematical derivations and canonical digest check.
2. Opt-out format-independent mode (`verify_sha256=False`): permits whitespace,
   indentation, JSON object key order, and keyed-list ordering differences ONLY,
   while still enforcing every structural/mathematical invariant (keyed grids,
   literal bools, finite bounded numbers, derived horizon clears/verdicts, exact
   ledgers, unique model x norm diagonal floors, pinned calibration/provenance,
   and raw-witness inequality) PLUS an exact release-bound canonical content
   SHA-256 check (`PROSPECTIVE_ADDENDUM_CANONICAL_SHA256_EXPECTED`).
"""

from __future__ import annotations

import copy
from fractions import Fraction
from importlib import resources
import json
import math
from pathlib import Path
import re
from statistics import mean
from typing import Any

from .corridor import _strict_no_dup_pairs, sha256_bytes

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_ADDENDUM_PATH = (
    PKG_DIR / "data" / "pdk_dark_07_prospective_v1_v2_aggregate.json"
)
PROSPECTIVE_ADDENDUM_SHA256_EXPECTED = (
    "7f7f8dbf0fdf05e1032f877168bc9b1b370d514077ca299d0f00fec03b112fe4"
)
PROSPECTIVE_ADDENDUM_CANONICAL_SHA256_EXPECTED = (
    "fd2ec6aba1798d3759b8b4333c28d73c8aeecadd26e3647bf1384092ebe1e1a5"
)

EXPECTED_MODELS: tuple[str, ...] = (
    "Qwen3.5-0.8B",
    "Qwen3.5-4B",
    "Llama-3.2-3B",
    "BGE-Small-v1.5",
)
EXPECTED_PAIR_MODELS: dict[str, tuple[str, str]] = {
    "qwen08b_vs_bge": ("Qwen3.5-0.8B", "BGE-Small-v1.5"),
    "qwen08b_vs_llama3b": ("Qwen3.5-0.8B", "Llama-3.2-3B"),
    "qwen4b_vs_bge": ("Qwen3.5-4B", "BGE-Small-v1.5"),
    "qwen4b_vs_llama3b": ("Qwen3.5-4B", "Llama-3.2-3B"),
}
EXPECTED_TRACKS: tuple[str, ...] = ("rep_midlayer", "mid_all_tok_inj")
EXPECTED_NORMS: tuple[str, ...] = ("raw", "rms_norm", "zscore_diag")

EXPECTED_H4_DEFINITION = (
    "single_prompt_four_label_joint_correctness_NOT_sequential_rollout"
)
EXPECTED_V1_SCOPE = (
    "frozen neutral-prompt, single-token mid-layer replacement + native-trained "
    "frozen readout, 4 pairs x {rms_norm, zscore_diag}, H1/H4"
)
EXPECTED_V1_VERDICT = "SCOPED_NOGO_PIPELINE_CONTROL_FAILURE"
EXPECTED_V1_NOTE = (
    "0/8 normalized confirmation arms qualified; all 4 diagonal self-probes failed floor under "
    "single-token neutral-prompt mid-layer replacement + native readout (normalized H1 mean deltas: "
    "Qwen3.5-0.8B +104.06 bp RMS / +26.06 bp zscore; Qwen3.5-4B, Llama-3.2-3B, BGE-Small-v1.5 0.00 bp vs null). "
    "Mechanistic attribution and general transfer verdict withheld."
)
EXPECTED_CAL_SCOPE = (
    "Disjoint calibration seeds, A->A self-probe only across 3 models; "
    "1-token vs all-token neutral replacement arms reported separately (never conflated)."
)
EXPECTED_V2_SCOPE = (
    "Blind prospective live-silicon two-track test (rep_midlayer vs mid_all_tok_inj) "
    "across 4 cross-family pairs x {rms_norm, zscore_diag} (+ raw excluded by design), "
    "H1 avoid + H4 single-prompt 4-label joint correctness."
)
EXPECTED_V2_ELIGIBLE_CLAIM = "SCOPED_B_CONDITIONAL_REPRESENTATION_TRANSFER_ONLY"
EXPECTED_COMPARATOR = (
    "strongest_per_split_null_of_{null_neutral,null_shuffled,null_rand_orth}"
)
EXPECTED_REALIZED_RANK_CAVEAT = (
    "Aligned Procrustes arms logged targeted active rank 303 across all 24 normalized arms; "
    "shuffled baseline uses min(r_active, r_s). Exact all-arm realized-rank equality is withheld."
)

EXPECTED_PROVENANCE_SHA256: dict[str, str] = {
    "v1_prereg_sha256": "85c061f07200bbbe8a3bd674326de19afecfbf34fe35ee726a21f76f10d38ab0",
    "v1_dataset_text_sha256": "e997c8d33aa86dfd75f270c83f3ce330dddc92ae135ebf415d8b11206568d945",
    "v1_results_sha256": "4b38c819f03d2ef89df889c3089d7786d0c11771759ce877fbfaaa04289f3642",
    "v1_bundle_sha256sums_sha256": "6021d3dffad3032204faa9e1e41c01b61ce4e7fdab323c18d5bdfa1417a3d47a",
    "v2_prereg_sha256": "b614ec72730ffd7243bce7c42174478f8978d2d57e0e9580b817acb5e9d584cd",
    "v2_dataset_text_sha256": "2571f7347aea2be35a07fe031e2c25a871e5d163cb5652c09668c1b803ffe9c9",
    "v2_results_sha256": "85b1b0b20192ac51c1a7640b34e64f85473800d2c9043b57b46ac612d71996d7",
    "v2_raw_per_split_evidence_sha256": "9ca2f6048e1200f9b2f6b5c942e30d93667085549c5376e6217f8cc17edead9e",
    "v2_calibration_diag_sha256": "cd6a7c49d7eebcc18489f5c58bfdec03858559fb25414a51a6ae7d8113b17b14",
    "v2_bundle_sha256sums_sha256": "fefeadbf0076b8bd154409117481b08d0a8904e5cdb98a84a89849dd7dc7d5ba",
}

EXPECTED_CALIBRATION_18_CELLS: dict[str, dict[str, int]] = {
    "BGE-Small-v1.5": {
        "native_final_dev_h1_bp": 7500,
        "rep_midlayer_dev_h1_bp": 7656,
        "mid_1tok_neutral_native_ro_h1_bp": 5000,
        "mid_1tok_neutral_inj_ro_h1_bp": 7109,
        "mid_all_tok_neutral_native_ro_h1_bp": 5000,
        "mid_all_tok_neutral_inj_ro_h1_bp": 7109,
    },
    "Qwen3.5-0.8B": {
        "native_final_dev_h1_bp": 8906,
        "rep_midlayer_dev_h1_bp": 8828,
        "mid_1tok_neutral_native_ro_h1_bp": 5000,
        "mid_1tok_neutral_inj_ro_h1_bp": 7109,
        "mid_all_tok_neutral_native_ro_h1_bp": 5000,
        "mid_all_tok_neutral_inj_ro_h1_bp": 7969,
    },
    "Llama-3.2-3B": {
        "native_final_dev_h1_bp": 8281,
        "rep_midlayer_dev_h1_bp": 8438,
        "mid_1tok_neutral_native_ro_h1_bp": 5156,
        "mid_1tok_neutral_inj_ro_h1_bp": 6797,
        "mid_all_tok_neutral_native_ro_h1_bp": 5000,
        "mid_all_tok_neutral_inj_ro_h1_bp": 7266,
    },
}

EXPECTED_DIAGONAL_MISS_SPLITS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("rep_midlayer", "BGE-Small-v1.5", "rms_norm"): {
        "h1_min_split": "conf_07",
        "h1_splits_le_200": [["conf_07", -208]],
        "h4_min_split": "conf_00",
    },
    ("rep_midlayer", "BGE-Small-v1.5", "raw"): {
        "h1_min_split": "conf_12",
        "h1_splits_le_200": [["conf_02", 0], ["conf_08", 0], ["conf_12", -625]],
        "h4_min_split": "conf_00",
    },
    ("mid_all_tok_inj", "Qwen3.5-0.8B", "zscore_diag"): {
        "h1_min_split": "conf_04",
        "h1_splits_le_200": [["conf_04", 0]],
        "h4_min_split": "conf_02",
    },
    ("mid_all_tok_inj", "Qwen3.5-0.8B", "raw"): {
        "h1_min_split": "conf_04",
        "h1_splits_le_200": [["conf_04", -625], ["conf_08", 0]],
        "h4_min_split": "conf_12",
    },
    ("mid_all_tok_inj", "Llama-3.2-3B", "rms_norm"): {
        "h1_min_split": "conf_11",
        "h1_splits_le_200": [["conf_11", 0]],
        "h4_min_split": "conf_02",
    },
    ("mid_all_tok_inj", "BGE-Small-v1.5", "zscore_diag"): {
        "h1_min_split": "conf_08",
        "h1_splits_le_200": [["conf_08", -417], ["conf_10", 0]],
        "h4_min_split": "conf_08",
    },
    ("mid_all_tok_inj", "BGE-Small-v1.5", "raw"): {
        "h1_min_split": "conf_12",
        "h1_splits_le_200": [["conf_08", 0], ["conf_12", -209]],
        "h4_min_split": "conf_08",
    },
}

# Exact anchor regexes (\A...\Z so trailing newlines are strictly rejected!)
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_RATIONAL_RE = re.compile(r"\A([1-9][0-9]*)/([1-9][0-9]*)\Z")
_SPLIT_RE = re.compile(r"\Aconf_(0[0-9]|1[0-5])\Z")
_ALL_16_VILLE_EXACT = round((5.0 / 4.0) ** 16, 4)


def _require_literal_bool(val: Any, ctx: str, expected: bool | None = None) -> bool:
    if type(val) is not bool:
        raise ValueError(f"LITERAL_BOOL_REQUIRED:{ctx}={val!r}")
    if expected is not None and val is not expected:
        raise ValueError(f"EPISTEMIC_FLAG_VIOLATION:{ctx}={val!r}:expected={expected!r}")
    return val


def _require_int(val: Any, ctx: str, *, lo: int, hi: int) -> int:
    if type(val) is not int or val < lo or val > hi:
        raise ValueError(f"INT_OUT_OF_RANGE:{ctx}={val!r}:bounds=[{lo},{hi}]")
    return val


def _require_finite_num(val: Any, ctx: str, *, lo: float, hi: float) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"NUMERIC_TYPE_REQUIRED:{ctx}={val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        raise ValueError(f"NONFINITE_OR_OUT_OF_BOUNDS:{ctx}={val!r}:bounds=[{lo},{hi}]")
    return fval


def _parse_exact_p_fraction(val: Any, ctx: str) -> Fraction:
    if type(val) is not str:
        raise ValueError(f"RATIONAL_STRING_REQUIRED:{ctx}={val!r}")
    m = _RATIONAL_RE.match(val)
    if m is None:
        raise ValueError(f"MALFORMED_RATIONAL_P:{ctx}={val!r}")
    num, den = int(m.group(1)), int(m.group(2))
    if num > den or den not in (1, 4001):
        raise ValueError(f"UNEXPECTED_RATIONAL_P_BOUNDS:{ctx}={val!r}")
    return Fraction(num, den)


def _validate_dataset_splits(ds: Any, ctx: str, *, require_zero_overlap: bool) -> None:
    if not isinstance(ds, dict):
        raise ValueError(f"SPLITS_DICT_REQUIRED:{ctx}")
    _require_int(ds.get("total_unique_prompts"), f"{ctx}.total_unique_prompts", lo=1840, hi=1840)
    _require_int(ds.get("train"), f"{ctx}.train", lo=304, hi=304)
    _require_int(
        ds.get("examples_per_joint_label_per_eval_split"),
        f"{ctx}.examples_per_joint_label_per_eval_split",
        lo=3,
        hi=3,
    )
    for split_k in ("discovery", "confirmation"):
        sp = ds.get(split_k)
        if not isinstance(sp, dict):
            raise ValueError(f"SPLIT_SUBDICT_REQUIRED:{ctx}.{split_k}")
        _require_int(sp.get("n_splits"), f"{ctx}.{split_k}.n_splits", lo=16, hi=16)
        _require_int(sp.get("prompts_per_split"), f"{ctx}.{split_k}.prompts_per_split", lo=48, hi=48)
        _require_int(sp.get("total"), f"{ctx}.{split_k}.total", lo=768, hi=768)
    if require_zero_overlap:
        _require_literal_bool(
            ds.get("zero_overlap_with_v1_and_calibration_incl_id_stripped"),
            f"{ctx}.zero_overlap_with_v1_and_calibration_incl_id_stripped",
            True,
        )


def _canonical_addendum_sha256(doc: dict[str, Any]) -> str:
    """Hash parsed addendum after sorting keys and keyed lists (format-independent content pin)."""
    c = copy.deepcopy(doc)
    c["v1_scoped_nogo"]["confirmation_arms"] = sorted(
        c["v1_scoped_nogo"]["confirmation_arms"],
        key=lambda r: (r["pair_id"], r["norm_arm"]),
    )
    c["v2_prospective_conditional"]["confirmation_arms"] = sorted(
        c["v2_prospective_conditional"]["confirmation_arms"],
        key=lambda r: (r["track"], r["pair_id"], r["norm_arm"]),
    )
    for track in EXPECTED_TRACKS:
        df = c["v2_prospective_conditional"]["strict_diagonal_floor_by_unique_model_arm"][track]
        for miss in df["misses"]:
            miss["h1_splits_le_200"] = sorted(miss["h1_splits_le_200"], key=lambda x: x[0])
        df["misses"] = sorted(df["misses"], key=lambda m: (m["model"], m["norm_arm"]))
    canonical_bytes = json.dumps(
        c, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256_bytes(canonical_bytes)


def _validate_and_audit_doc(
    doc: Any,
    *,
    raw_sha: str,
    verify_sha256: bool,
) -> dict[str, Any]:
    """Full shared semantic, structural, mathematical, and canonical validation."""
    if not isinstance(doc, dict):
        raise ValueError("ADDENDUM_ROOT_MUST_BE_OBJECT")
    if doc.get("schema") != "pdk_dark_07_prospective_v1_v2_public_aggregate.v1":
        raise ValueError(f"UNEXPECTED_ADDENDUM_SCHEMA:{doc.get('schema')!r}")
    if doc.get("prior_status") != "S=0_DEFAULT_CRAP":
        raise ValueError("ADDENDUM_MUST_START_AT_S0_DEFAULT_CRAP")
    if doc.get("h4_definition") != EXPECTED_H4_DEFINITION:
        raise ValueError(f"H4_DEFINITION_MISMATCH:{doc.get('h4_definition')!r}")

    _require_literal_bool(doc.get("universal_claim"), "universal_claim", False)
    _require_literal_bool(doc.get("certifies_zero_unknowns"), "certifies_zero_unknowns", False)
    _require_literal_bool(doc.get("live_activation"), "live_activation", False)
    _require_literal_bool(doc.get("disabled_by_default"), "disabled_by_default", True)
    _require_literal_bool(doc.get("general_steering_promotion"), "general_steering_promotion", False)
    _require_literal_bool(
        doc.get("v2_protocol_distinct_from_v1_0_7_dark_07"),
        "v2_protocol_distinct_from_v1_0_7_dark_07",
        True,
    )
    _require_literal_bool(doc.get("raw_superiority_claimed"), "raw_superiority_claimed", False)
    _require_literal_bool(
        doc.get("readout_shift_only_v1_attribution_claimed"),
        "readout_shift_only_v1_attribution_claimed",
        False,
    )
    _require_literal_bool(doc.get("blanket_diagonal_pass_claimed"), "blanket_diagonal_pass_claimed", False)
    _require_literal_bool(
        doc.get("all_arm_realized_rank_equality_certified"),
        "all_arm_realized_rank_equality_certified",
        False,
    )
    _require_literal_bool(
        doc.get("causal_or_withdrawal_intervention_tested"),
        "causal_or_withdrawal_intervention_tested",
        False,
    )
    _require_literal_bool(
        doc.get("sequential_multiturn_rollout_tested"),
        "sequential_multiturn_rollout_tested",
        False,
    )

    # --- 0. Verify all 10 pinned source provenance SHA-256 digests and 4 model records ---
    prov = doc.get("provenance_sha256")
    if not isinstance(prov, dict) or set(prov.keys()) != set(EXPECTED_PROVENANCE_SHA256.keys()):
        raise ValueError("PROVENANCE_SHA256_KEYS_MISMATCH")
    for pk, exp_hex in EXPECTED_PROVENANCE_SHA256.items():
        val = prov.get(pk)
        if type(val) is not str or not _SHA256_RE.match(val) or val != exp_hex:
            raise ValueError(f"PROVENANCE_SHA256_MISMATCH:{pk}={val!r}")

    models_blk = doc.get("models")
    if not isinstance(models_blk, dict) or set(models_blk.keys()) != set(EXPECTED_MODELS):
        raise ValueError("MODELS_KEYS_MISMATCH")
    for m_name in EXPECTED_MODELS:
        md = models_blk[m_name]
        if not isinstance(md, dict):
            raise ValueError(f"MODEL_RECORD_NOT_DICT:{m_name}")
        for hk in ("config_sha256", "tokenizer_config_sha256"):
            hv = md.get(hk)
            if type(hv) is not str or not _SHA256_RE.match(hv):
                raise ValueError(f"MODEL_HASH_INVALID:{m_name}.{hk}")
        _require_int(md.get("hidden_dim"), f"models.{m_name}.hidden_dim", lo=1, hi=65536)
        _require_int(md.get("mid_layer_1idx"), f"models.{m_name}.mid_layer_1idx", lo=1, hi=256)
        _require_finite_num(md.get("v1_mid_l2_norm_mean"), f"models.{m_name}.v1_mid_l2_norm_mean", lo=0.0, hi=1e6)
        _require_finite_num(md.get("v2_mid_l2_norm_mean"), f"models.{m_name}.v2_mid_l2_norm_mean", lo=0.0, hi=1e6)
        _require_finite_num(
            md.get("v2_mid_outlier_ratio_max_over_med"),
            f"models.{m_name}.v2_mid_outlier_ratio_max_over_med",
            lo=0.0,
            hi=1e6,
        )
        for bpk in (
            "v1_native_conf_h1_avoid_bp",
            "v1_native_conf_h4_unlock_bp",
            "v2_native_final_conf_h1_avoid_bp",
            "v2_native_final_conf_h4_unlock_bp",
            "v2_native_mid_conf_h1_avoid_bp",
            "v2_native_mid_conf_h4_unlock_bp",
        ):
            _require_int(md.get(bpk), f"models.{m_name}.{bpk}", lo=0, hi=10000)

    # --- 1. Verify v1 scoped NO-GO full keyed grid, duplicate diagonals, and derived ledger ---
    v1 = doc.get("v1_scoped_nogo")
    if not isinstance(v1, dict):
        raise ValueError("V1_BLOCK_REQUIRED")
    if v1.get("scope") != EXPECTED_V1_SCOPE:
        raise ValueError(f"V1_SCOPE_MISMATCH:{v1.get('scope')!r}")
    if v1.get("verdict") != EXPECTED_V1_VERDICT:
        raise ValueError(f"V1_VERDICT_MISMATCH:{v1.get('verdict')!r}")
    if v1.get("note") != EXPECTED_V1_NOTE:
        raise ValueError(f"V1_NOTE_MISMATCH:{v1.get('note')!r}")
    _validate_dataset_splits(v1.get("dataset_splits"), "v1.dataset_splits", require_zero_overlap=False)

    v1_arms = v1.get("confirmation_arms")
    if not isinstance(v1_arms, list) or len(v1_arms) != 12:
        raise ValueError("V1_EXPECTED_12_CONFIRMATION_ARMS")
    expected_v1_keys = {
        (pid, n) for pid in EXPECTED_PAIR_MODELS for n in EXPECTED_NORMS
    }
    seen_v1_keys: set[tuple[str, str]] = set()
    v1_diag_obs: dict[tuple[str, str], float] = {}
    v1_norm_kills = 0
    v1_raw_count = 0
    v1_norm_count = 0
    for i, r in enumerate(v1_arms):
        if not isinstance(r, dict):
            raise ValueError(f"V1_ARM_NOT_DICT:{i}")
        pid = r.get("pair_id")
        norm = r.get("norm_arm")
        if pid not in EXPECTED_PAIR_MODELS or norm not in EXPECTED_NORMS:
            raise ValueError(f"V1_ARM_BAD_KEY:{i}:{pid}:{norm}")
        key = (pid, norm)
        if key in seen_v1_keys:
            raise ValueError(f"V1_DUPLICATE_ARM_KEY:{key}")
        seen_v1_keys.add(key)
        exp_ma, exp_mb = EXPECTED_PAIR_MODELS[pid]
        if r.get("model_a") != exp_ma or r.get("model_b") != exp_mb:
            raise ValueError(f"V1_ARM_MODEL_MISMATCH:{key}")
        is_raw = _require_literal_bool(
            r.get("raw_excluded_by_design"),
            f"v1[{i}].raw_excluded_by_design",
            norm == "raw",
        )
        v1_vals: dict[str, float] = {}
        for dk in (
            "h1_AA_mean_delta_bp",
            "h1_BB_mean_delta_bp",
            "h1_AB_mean_delta_bp",
            "h1_BA_mean_delta_bp",
            "h4_AB_mean_delta_bp",
            "h4_BA_mean_delta_bp",
        ):
            v1_vals[dk] = _require_finite_num(r.get(dk), f"v1[{i}].{dk}", lo=-10000.0, hi=10000.0)
        # Verify v1 duplicate diagonals match across pairs sharing (model, norm_arm)
        for m_diag, dk in ((exp_ma, "h1_AA_mean_delta_bp"), (exp_mb, "h1_BB_mean_delta_bp")):
            v1_dk = (m_diag, norm)
            if v1_dk in v1_diag_obs:
                if v1_diag_obs[v1_dk] != v1_vals[dk]:
                    raise ValueError(
                        f"V1_DUPLICATE_DIAGONAL_DISAGREEMENT:{v1_dk}:{v1_diag_obs[v1_dk]}!={v1_vals[dk]}"
                    )
            else:
                v1_diag_obs[v1_dk] = v1_vals[dk]
        v_nom = r.get("conf_verdict_nominal")
        v_bonf = r.get("conf_verdict_bonf8")
        if is_raw:
            v1_raw_count += 1
            if v_nom != "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT" or v_bonf != "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT":
                raise ValueError(f"V1_RAW_VERDICT_INVALID:{key}:{v_nom}/{v_bonf}")
        else:
            v1_norm_count += 1
            if v_nom != "KILLED_PROSPECTIVE_STEERING_NULL" or v_bonf != "KILLED_PROSPECTIVE_STEERING_NULL":
                raise ValueError(f"V1_NORM_VERDICT_INVALID:{key}:{v_nom}/{v_bonf}")
            v1_norm_kills += 1
    if seen_v1_keys != expected_v1_keys:
        raise ValueError(f"V1_GRID_INCOMPLETE:missing={expected_v1_keys - seen_v1_keys}")

    _require_int(v1.get("normalized_confirmation_qualified"), "v1.normalized_confirmation_qualified", lo=0, hi=0)
    _require_int(v1.get("normalized_confirmation_total"), "v1.normalized_confirmation_total", lo=v1_norm_count, hi=v1_norm_count)
    v1_led = v1.get("ledger_full_denominator")
    if not isinstance(v1_led, dict):
        raise ValueError("V1_LEDGER_REQUIRED")
    if (
        _require_int(v1_led.get("normalized_confirmation_kills"), "v1.led.kills", lo=0, hi=24) != v1_norm_kills
        or _require_int(v1_led.get("normalized_discovery_withheld"), "v1.led.withheld", lo=0, hi=24) != v1_norm_count
        or _require_int(v1_led.get("raw_control_excluded_by_design"), "v1.led.raw", lo=0, hi=24) != 2 * v1_raw_count
        or _require_int(v1_led.get("total_attempts"), "v1.led.total", lo=24, hi=24)
        != v1_norm_kills + v1_norm_count + 2 * v1_raw_count
    ):
        raise ValueError(f"V1_LEDGER_DENOMINATOR_MISMATCH:{v1_led}")

    # --- 2. Verify v2 calibration scope and all 18 calibration diagnostic cells ---
    cal_blk = doc.get("v2_calibration_diagnostic")
    if not isinstance(cal_blk, dict):
        raise ValueError("CALIBRATION_BLOCK_REQUIRED")
    if cal_blk.get("scope") != EXPECTED_CAL_SCOPE:
        raise ValueError(f"CALIBRATION_SCOPE_MISMATCH:{cal_blk.get('scope')!r}")
    cal = cal_blk.get("models")
    if not isinstance(cal, dict) or set(cal.keys()) != set(EXPECTED_CALIBRATION_18_CELLS.keys()):
        raise ValueError("CALIBRATION_MODELS_MISMATCH")
    for m_name, exp_cells in EXPECTED_CALIBRATION_18_CELLS.items():
        actual_cells = cal[m_name]
        if not isinstance(actual_cells, dict) or set(actual_cells.keys()) != set(exp_cells.keys()):
            raise ValueError(f"CALIBRATION_KEYS_MISMATCH:{m_name}")
        for ck, exp_v in exp_cells.items():
            got_v = _require_int(actual_cells.get(ck), f"calibration.{m_name}.{ck}", lo=0, hi=10000)
            if got_v != exp_v:
                raise ValueError(f"CALIBRATION_CELL_MISMATCH:{m_name}.{ck}={got_v}!={exp_v}")

    # --- 3. Verify v2 scope, statistical gate, full 24-key grid, derived clears/verdicts, and exact ledger ---
    v2 = doc.get("v2_prospective_conditional")
    if not isinstance(v2, dict):
        raise ValueError("V2_BLOCK_REQUIRED")
    if v2.get("scope") != EXPECTED_V2_SCOPE:
        raise ValueError(f"V2_SCOPE_MISMATCH:{v2.get('scope')!r}")
    if v2.get("eligible_claim") != EXPECTED_V2_ELIGIBLE_CLAIM:
        raise ValueError(f"V2_ELIGIBLE_CLAIM_MISMATCH:{v2.get('eligible_claim')!r}")
    _validate_dataset_splits(v2.get("dataset_splits"), "v2.dataset_splits", require_zero_overlap=True)

    sg = v2.get("statistical_gate")
    if not isinstance(sg, dict):
        raise ValueError("V2_STATISTICAL_GATE_REQUIRED")
    _require_int(sg.get("bonferroni_normalized_arms"), "sg.bonf_arms", lo=16, hi=16)
    if sg.get("family_alpha") != "1/320" or sg.get("per_slot_alpha") != "1/1280":
        raise ValueError("V2_STATISTICAL_GATE_ALPHA_MISMATCH")
    _require_int(sg.get("cross_tests_per_panel"), "sg.cross_tests", lo=4, hi=4)
    _require_int(sg.get("paired_sign_flip_perms"), "sg.perms", lo=4000, hi=4000)
    _require_int(sg.get("min_delta_bp_floor"), "sg.floor", lo=200, hi=200)
    _require_int(sg.get("ville_threshold"), "sg.ville_threshold", lo=20, hi=20)
    if sg.get("comparator") != EXPECTED_COMPARATOR:
        raise ValueError(f"V2_COMPARATOR_MISMATCH:{sg.get('comparator')!r}")
    _require_int(
        sg.get("targeted_active_rank_logged_aligned_all_24_normalized"),
        "sg.targeted_active_rank",
        lo=303,
        hi=303,
    )
    if sg.get("realized_rank_caveat") != EXPECTED_REALIZED_RANK_CAVEAT:
        raise ValueError(f"V2_REALIZED_RANK_CAVEAT_MISMATCH:{sg.get('realized_rank_caveat')!r}")

    v2_arms = v2.get("confirmation_arms")
    if not isinstance(v2_arms, list) or len(v2_arms) != 24:
        raise ValueError("V2_EXPECTED_24_CONFIRMATION_ARMS")

    expected_v2_keys = {
        (t, pid, n)
        for t in EXPECTED_TRACKS
        for pid in EXPECTED_PAIR_MODELS
        for n in EXPECTED_NORMS
    }
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    diag_obs: dict[tuple[str, str, str], tuple[float, int, float, int]] = {}

    recomputed_panels: dict[str, dict[str, int]] = {
        t: {"h1_cleared": 0, "h4_cleared": 0, "both_cleared": 0, "total_normalized_arms": 0}
        for t in EXPECTED_TRACKS
    }
    survivor_arms: list[dict[str, Any]] = []
    worst_survivor_min_delta_bp: int | None = None
    survivor_h1_aligned_bp: list[float] = []
    survivor_h4_aligned_bp: list[float] = []
    norm_verdict_counts = {
        "SURVIVED_PROSPECTIVE_STEERING": 0,
        "KILLED_NONMONOTONE_HORIZON_RESPONSE": 0,
        "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF": 0,
        "KILLED_PROSPECTIVE_STEERING_NULL": 0,
    }
    v2_raw_arms_count = 0
    v2_norm_arms_count = 0
    per_slot_alpha = Fraction(1, 1280)

    for i, r in enumerate(v2_arms):
        if not isinstance(r, dict):
            raise ValueError(f"V2_ARM_NOT_DICT:{i}")
        track = r.get("track")
        pid = r.get("pair_id")
        norm = r.get("norm_arm")
        if track not in EXPECTED_TRACKS or pid not in EXPECTED_PAIR_MODELS or norm not in EXPECTED_NORMS:
            raise ValueError(f"V2_ARM_BAD_KEY:{i}:{track}:{pid}:{norm}")
        key = (track, pid, norm)
        if key in by_key:
            raise ValueError(f"V2_DUPLICATE_ARM_KEY:{key}")
        by_key[key] = r

        exp_ma, exp_mb = EXPECTED_PAIR_MODELS[pid]
        if r.get("model_a") != exp_ma or r.get("model_b") != exp_mb:
            raise ValueError(f"V2_ARM_MODEL_MISMATCH:{key}")
        is_raw = _require_literal_bool(
            r.get("raw_excluded_by_design"),
            f"v2[{i}].raw_excluded_by_design",
            norm == "raw",
        )
        h1_c = _require_literal_bool(r.get("h1_cleared"), f"v2[{i}].h1_cleared")
        h4_c = _require_literal_bool(r.get("h4_cleared"), f"v2[{i}].h4_cleared")

        slot_means: dict[str, float] = {}
        slot_mins: dict[str, int] = {}
        slot_aligned: dict[str, float] = {}
        slot_villes: dict[str, float] = {}
        slot_ps: dict[str, Fraction] = {}
        for h_tag in ("h1", "h4"):
            for d_tag in ("AA", "BB", "AB", "BA"):
                mk = f"{h_tag}_{d_tag}_mean_delta_bp"
                nk = f"{h_tag}_{d_tag}_min_delta_bp"
                mv = _require_finite_num(r.get(mk), f"v2[{i}].{mk}", lo=-10000.0, hi=10000.0)
                nv = _require_int(r.get(nk), f"v2[{i}].{nk}", lo=-10000, hi=10000)
                if nv > mv + 1e-6:
                    raise ValueError(f"MIN_EXCEEDS_MEAN:{key}:{nk}={nv}>{mk}={mv}")
                slot_means[f"{h_tag}_{d_tag}"] = mv
                slot_mins[f"{h_tag}_{d_tag}"] = nv
            for d_tag in ("AB", "BA"):
                ak = f"{h_tag}_{d_tag}_mean_aligned_bp"
                vk = f"{h_tag}_{d_tag}_ville_mt"
                pk = f"{h_tag}_{d_tag}_paired_p_raw"
                av = _require_finite_num(r.get(ak), f"v2[{i}].{ak}", lo=0.0, hi=10000.0)
                vv = _require_finite_num(r.get(vk), f"v2[{i}].{vk}", lo=0.0, hi=1000.0)
                pf = _parse_exact_p_fraction(r.get(pk), f"v2[{i}].{pk}")
                # Null accuracy >= 0 -> aligned_bp >= mean_delta_bp always!
                if av + 1e-6 < slot_means[f"{h_tag}_{d_tag}"]:
                    raise ValueError(
                        f"ALIGNED_LT_MEAN_DELTA:{key}:{ak}={av}<{slot_means[f'{h_tag}_{d_tag}']}"
                    )
                # If all 16 splits strictly exceed +200 bp, every split is a Ville hit (35.5271)
                # and every non-identity sign flip strictly lowers the sum (p == 1/4001)!
                if slot_mins[f"{h_tag}_{d_tag}"] > 200:
                    if abs(vv - _ALL_16_VILLE_EXACT) > 1e-4:
                        raise ValueError(
                            f"ALL16_VILLE_MISMATCH:{key}:{vk}={vv}!={_ALL_16_VILLE_EXACT}"
                        )
                    if pf != Fraction(1, 4001):
                        raise ValueError(f"ALL16_PAIRED_P_MISMATCH:{key}:{pk}={pf}!=1/4001")
                slot_aligned[f"{h_tag}_{d_tag}"] = av
                slot_villes[f"{h_tag}_{d_tag}"] = vv
                slot_ps[f"{h_tag}_{d_tag}"] = pf

        # Joint 4-label H4 accuracy is bounded above by component H1 accuracy!
        for d_tag in ("AB", "BA"):
            if slot_aligned[f"h4_{d_tag}"] > slot_aligned[f"h1_{d_tag}"] + 1e-6:
                raise ValueError(
                    f"H4_ALIGNED_EXCEEDS_H1:{key}:{d_tag}:{slot_aligned[f'h4_{d_tag}']}>{slot_aligned[f'h1_{d_tag}']}"
                )

        # Record & compare duplicate diagonal observations for (track, model, norm_arm)
        for m_diag, d_tag in ((exp_ma, "AA"), (exp_mb, "BB")):
            d_key = (track, m_diag, norm)
            d_tuple = (
                slot_means[f"h1_{d_tag}"],
                slot_mins[f"h1_{d_tag}"],
                slot_means[f"h4_{d_tag}"],
                slot_mins[f"h4_{d_tag}"],
            )
            if d_key in diag_obs:
                if diag_obs[d_key] != d_tuple:
                    raise ValueError(
                        f"DUPLICATE_DIAGONAL_DISAGREEMENT:{d_key}:{diag_obs[d_key]}!={d_tuple}"
                    )
            else:
                diag_obs[d_key] = d_tuple

        v_nom = r.get("conf_verdict_nominal")
        v_bonf = r.get("conf_verdict_bonf16")
        if is_raw:
            v2_raw_arms_count += 1
            if h1_c or h4_c:
                raise ValueError(f"V2_RAW_MUST_NOT_CLEAR:{key}")
            if v_nom != "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT" or v_bonf != "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT":
                raise ValueError(f"V2_RAW_NOT_EXCLUDED:{key}:{v_nom!r}/{v_bonf!r}")
        else:
            v2_norm_arms_count += 1
            recomputed_panels[track]["total_normalized_arms"] += 1

            derived_h1 = (
                slot_mins["h1_AA"] > 200
                and slot_mins["h1_BB"] > 200
                and slot_mins["h1_AB"] > 200
                and slot_mins["h1_BA"] > 200
                and slot_villes["h1_AB"] >= 20.0
                and slot_villes["h1_BA"] >= 20.0
                and slot_ps["h1_AB"] <= per_slot_alpha
                and slot_ps["h1_BA"] <= per_slot_alpha
            )
            derived_h4 = (
                slot_mins["h4_AA"] > 200
                and slot_mins["h4_BB"] > 200
                and slot_mins["h4_AB"] > 200
                and slot_mins["h4_BA"] > 200
                and slot_villes["h4_AB"] >= 20.0
                and slot_villes["h4_BA"] >= 20.0
                and slot_ps["h4_AB"] <= per_slot_alpha
                and slot_ps["h4_BA"] <= per_slot_alpha
            )
            if h1_c is not derived_h1:
                raise ValueError(f"V2_DERIVED_H1_MISMATCH:{key}:stored={h1_c}:derived={derived_h1}")
            if h4_c is not derived_h4:
                raise ValueError(f"V2_DERIVED_H4_MISMATCH:{key}:stored={h4_c}:derived={derived_h4}")

            derived_verdict = (
                "SURVIVED_PROSPECTIVE_STEERING"
                if (derived_h1 and derived_h4)
                else "KILLED_NONMONOTONE_HORIZON_RESPONSE"
                if ((not derived_h1) and derived_h4)
                else "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
                if (derived_h1 and (not derived_h4))
                else "KILLED_PROSPECTIVE_STEERING_NULL"
            )
            if v_bonf != derived_verdict:
                raise ValueError(
                    f"V2_DERIVED_VERDICT_MISMATCH:{key}:stored={v_bonf!r}:derived={derived_verdict!r}"
                )
            if derived_verdict == "SURVIVED_PROSPECTIVE_STEERING" and v_nom != "SURVIVED_PROSPECTIVE_STEERING":
                raise ValueError(f"V2_NOMINAL_CONTRADICTS_BONF_PASS:{key}:{v_nom!r}")
            if v_nom not in norm_verdict_counts:
                raise ValueError(f"V2_INVALID_NOMINAL_VERDICT:{key}:{v_nom!r}")

            norm_verdict_counts[derived_verdict] += 1
            recomputed_panels[track]["h1_cleared"] += int(derived_h1)
            recomputed_panels[track]["h4_cleared"] += int(derived_h4)
            recomputed_panels[track]["both_cleared"] += int(derived_h1 and derived_h4)

            if derived_verdict == "SURVIVED_PROSPECTIVE_STEERING":
                arm_worst = min(slot_mins.values())
                if worst_survivor_min_delta_bp is None or arm_worst < worst_survivor_min_delta_bp:
                    worst_survivor_min_delta_bp = arm_worst
                survivor_h1_aligned_bp.extend([slot_aligned["h1_AB"], slot_aligned["h1_BA"]])
                survivor_h4_aligned_bp.extend([slot_aligned["h4_AB"], slot_aligned["h4_BA"]])
                survivor_arms.append(
                    {
                        "track": track,
                        "pair_id": pid,
                        "model_a": exp_ma,
                        "model_b": exp_mb,
                        "norm_arm": norm,
                        "worst_slot_min_delta_bp": arm_worst,
                        "h1_AB_mean_delta_bp": slot_means["h1_AB"],
                        "h1_BA_mean_delta_bp": slot_means["h1_BA"],
                        "h4_AB_mean_delta_bp": slot_means["h4_AB"],
                        "h4_BA_mean_delta_bp": slot_means["h4_BA"],
                        "h1_AB_mean_aligned_bp": slot_aligned["h1_AB"],
                        "h1_BA_mean_aligned_bp": slot_aligned["h1_BA"],
                        "h4_AB_mean_aligned_bp": slot_aligned["h4_AB"],
                        "h4_BA_mean_aligned_bp": slot_aligned["h4_BA"],
                    }
                )

    if set(by_key.keys()) != expected_v2_keys:
        raise ValueError(f"V2_GRID_INCOMPLETE:missing={expected_v2_keys - set(by_key.keys())}")

    # Strict int checks (reject bool False == 0!) on normalized_panel_summary
    panel_summary_blk = v2.get("normalized_panel_summary")
    if not isinstance(panel_summary_blk, dict) or set(panel_summary_blk.keys()) != set(EXPECTED_TRACKS):
        raise ValueError("V2_PANEL_SUMMARY_KEYS_MISMATCH")
    for track in EXPECTED_TRACKS:
        declared = panel_summary_blk[track]
        if not isinstance(declared, dict) or set(declared.keys()) != {
            "h1_cleared", "h4_cleared", "both_cleared", "total_normalized_arms"
        }:
            raise ValueError(f"V2_PANEL_SUMMARY_SHAPE_MISMATCH:{track}")
        for pk, exp_val in recomputed_panels[track].items():
            got_val = _require_int(declared.get(pk), f"v2.panel.{track}.{pk}", lo=0, hi=8)
            if got_val != exp_val:
                raise ValueError(
                    f"V2_PANEL_SUMMARY_MISMATCH:{track}.{pk}:stored={got_val}:derived={exp_val}"
                )

    # Exact v2 ledger conservation including cliff==0 and exact 4/9/3/16/16 release totals
    if norm_verdict_counts["SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"] != 0:
        raise ValueError(
            f"V2_UNACCOUNTED_CLIFF_BUCKET:{norm_verdict_counts['SURVIVED_1STEP_WITH_MULTISTEP_CLIFF']}"
        )
    v2_led = v2.get("ledger_full_denominator")
    if not isinstance(v2_led, dict):
        raise ValueError("V2_LEDGER_REQUIRED")
    led_surv = _require_int(v2_led.get("normalized_confirmation_survived"), "v2.led.survived", lo=4, hi=4)
    led_nonmono = _require_int(v2_led.get("normalized_confirmation_killed_nonmonotone"), "v2.led.nonmono", lo=9, hi=9)
    led_null = _require_int(v2_led.get("normalized_confirmation_killed_null"), "v2.led.null", lo=3, hi=3)
    led_withheld = _require_int(v2_led.get("normalized_discovery_withheld"), "v2.led.withheld", lo=16, hi=16)
    led_raw = _require_int(v2_led.get("raw_control_excluded_by_design"), "v2.led.raw", lo=16, hi=16)
    led_total = _require_int(v2_led.get("total_attempts"), "v2.led.total", lo=48, hi=48)
    if (
        led_surv != norm_verdict_counts["SURVIVED_PROSPECTIVE_STEERING"]
        or led_nonmono != norm_verdict_counts["KILLED_NONMONOTONE_HORIZON_RESPONSE"]
        or led_null != norm_verdict_counts["KILLED_PROSPECTIVE_STEERING_NULL"]
        or led_withheld != v2_norm_arms_count
        or led_raw != 2 * v2_raw_arms_count
        or led_surv + led_nonmono + led_null + led_withheld + led_raw != led_total
    ):
        raise ValueError(f"V2_LEDGER_DENOMINATOR_MISMATCH:{v2_led} vs {norm_verdict_counts}")

    # --- 4. Derive unique model x norm H1/H4 diagonal floors & require derived == declared == pinned miss sets ---
    df_block = v2.get("strict_diagonal_floor_by_unique_model_arm")
    if not isinstance(df_block, dict) or set(df_block.keys()) != set(EXPECTED_TRACKS):
        raise ValueError("DIAGONAL_FLOOR_TRACK_KEYS_MISMATCH")

    for track in EXPECTED_TRACKS:
        df = df_block[track]
        if not isinstance(df, dict):
            raise ValueError(f"DIAGONAL_FLOOR_NOT_DICT:{track}")
        expected_diag_keys = {(track, m, n) for m in EXPECTED_MODELS for n in EXPECTED_NORMS}
        if not expected_diag_keys.issubset(diag_obs.keys()):
            raise ValueError(f"MISSING_DIAGONAL_OBSERVATIONS:{track}")

        der_norm_h1 = sum(
            1 for m in EXPECTED_MODELS for n in ("rms_norm", "zscore_diag")
            if diag_obs[(track, m, n)][1] > 200
        )
        der_norm_h4 = sum(
            1 for m in EXPECTED_MODELS for n in ("rms_norm", "zscore_diag")
            if diag_obs[(track, m, n)][3] > 200
        )
        der_all_h1 = sum(
            1 for m in EXPECTED_MODELS for n in EXPECTED_NORMS
            if diag_obs[(track, m, n)][1] > 200
        )
        der_all_h4 = sum(
            1 for m in EXPECTED_MODELS for n in EXPECTED_NORMS
            if diag_obs[(track, m, n)][3] > 200
        )
        if (
            _require_int(df.get("normalized_h1_total"), f"df.{track}.norm_h1_tot", lo=8, hi=8) != 8
            or _require_int(df.get("normalized_h4_total"), f"df.{track}.norm_h4_tot", lo=8, hi=8) != 8
            or _require_int(df.get("including_raw_h1_total"), f"df.{track}.all_h1_tot", lo=12, hi=12) != 12
            or _require_int(df.get("including_raw_h4_total"), f"df.{track}.all_h4_tot", lo=12, hi=12) != 12
            or _require_int(df.get("normalized_h1_pass"), f"df.{track}.norm_h1_pass", lo=0, hi=8) != der_norm_h1
            or _require_int(df.get("normalized_h4_pass"), f"df.{track}.norm_h4_pass", lo=0, hi=8) != der_norm_h4
            or _require_int(df.get("including_raw_h1_pass"), f"df.{track}.all_h1_pass", lo=0, hi=12) != der_all_h1
            or _require_int(df.get("including_raw_h4_pass"), f"df.{track}.all_h4_pass", lo=0, hi=12) != der_all_h4
        ):
            raise ValueError(
                f"DIAGONAL_FLOOR_COUNT_MISMATCH:{track}:stored={df}:derived={(der_norm_h1, der_norm_h4, der_all_h1, der_all_h4)}"
            )

        derived_miss_keys = {
            (m, n)
            for m in EXPECTED_MODELS
            for n in EXPECTED_NORMS
            if diag_obs[(track, m, n)][1] <= 200 or diag_obs[(track, m, n)][3] <= 200
        }
        pinned_miss_keys = {
            (m, n) for (t_k, m, n) in EXPECTED_DIAGONAL_MISS_SPLITS if t_k == track
        }
        if derived_miss_keys != pinned_miss_keys:
            raise ValueError(
                f"DIAGONAL_DERIVED_VS_PINNED_MISS_MISMATCH:{track}:derived={derived_miss_keys}:pinned={pinned_miss_keys}"
            )

        misses = df.get("misses")
        if not isinstance(misses, list):
            raise ValueError(f"DIAGONAL_MISSES_NOT_LIST:{track}")
        seen_miss_keys: set[tuple[str, str]] = set()
        for miss in misses:
            if not isinstance(miss, dict):
                raise ValueError(f"DIAGONAL_MISS_NOT_DICT:{track}")
            m_name = miss.get("model")
            n_arm = miss.get("norm_arm")
            if m_name not in EXPECTED_MODELS or n_arm not in EXPECTED_NORMS:
                raise ValueError(f"DIAGONAL_MISS_BAD_KEY:{track}:{m_name}:{n_arm}")
            mk = (m_name, n_arm)
            if mk in seen_miss_keys:
                raise ValueError(f"DIAGONAL_MISS_DUPLICATE:{track}:{mk}")
            seen_miss_keys.add(mk)
            _require_literal_bool(miss.get("is_raw"), f"miss.{track}.{mk}.is_raw", n_arm == "raw")

            obs_h1_min = diag_obs[(track, m_name, n_arm)][1]
            obs_h4_min = diag_obs[(track, m_name, n_arm)][3]
            got_h1_min = _require_int(miss.get("h1_min_delta_bp"), f"miss.{track}.{mk}.h1_min", lo=-10000, hi=200)
            got_h4_min = _require_int(miss.get("h4_min_delta_bp"), f"miss.{track}.{mk}.h4_min", lo=-10000, hi=10000)
            if got_h1_min != obs_h1_min or got_h4_min != obs_h4_min:
                raise ValueError(
                    f"DIAGONAL_MISS_MIN_MISMATCH:{track}:{mk}:stored={(got_h1_min, got_h4_min)}:arm={(obs_h1_min, obs_h4_min)}"
                )
            h1_ms = miss.get("h1_min_split")
            h4_ms = miss.get("h4_min_split")
            if type(h1_ms) is not str or not _SPLIT_RE.match(h1_ms):
                raise ValueError(f"DIAGONAL_MISS_BAD_H1_SPLIT:{track}:{mk}:{h1_ms!r}")
            if type(h4_ms) is not str or not _SPLIT_RE.match(h4_ms):
                raise ValueError(f"DIAGONAL_MISS_BAD_H4_SPLIT:{track}:{mk}:{h4_ms!r}")
            sp_list = miss.get("h1_splits_le_200")
            if not isinstance(sp_list, list) or not sp_list:
                raise ValueError(f"DIAGONAL_MISS_SPLITS_EMPTY:{track}:{mk}")
            seen_sp: set[str] = set()
            sp_vals: list[int] = []
            found_min_pair = False
            for pair in sp_list:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError(f"DIAGONAL_MISS_SPLIT_PAIR_BAD:{track}:{mk}:{pair!r}")
                sp_id, sp_v = pair
                if type(sp_id) is not str or not _SPLIT_RE.match(sp_id) or sp_id in seen_sp:
                    raise ValueError(f"DIAGONAL_MISS_SPLIT_ID_BAD:{track}:{mk}:{sp_id!r}")
                seen_sp.add(sp_id)
                iv = _require_int(sp_v, f"miss.{track}.{mk}.{sp_id}", lo=-10000, hi=200)
                sp_vals.append(iv)
                if sp_id == h1_ms and iv == got_h1_min:
                    found_min_pair = True
            if not found_min_pair or min(sp_vals) != got_h1_min:
                raise ValueError(f"DIAGONAL_MISS_SPLIT_MIN_INCONSISTENT:{track}:{mk}")

            pinned_miss = EXPECTED_DIAGONAL_MISS_SPLITS.get((track, m_name, n_arm))
            if pinned_miss is None or (
                h1_ms != pinned_miss["h1_min_split"]
                or h4_ms != pinned_miss["h4_min_split"]
                or sorted(sp_list, key=lambda x: x[0]) != sorted(pinned_miss["h1_splits_le_200"], key=lambda x: x[0])
            ):
                raise ValueError(f"DIAGONAL_MISS_PIN_MISMATCH:{track}:{mk}")

        if seen_miss_keys != derived_miss_keys:
            raise ValueError(
                f"DIAGONAL_MISS_SET_MISMATCH:{track}:stored={seen_miss_keys}:derived={derived_miss_keys}"
            )

    # --- 5. Verify raw non-superiority witness actual inequality on Qwen3.5-4B -> Llama-3.2-3B ---
    raw_rep_q4l = float(by_key[("rep_midlayer", "qwen4b_vs_llama3b", "raw")]["h1_AB_mean_delta_bp"])
    z_rep_q4l = float(by_key[("rep_midlayer", "qwen4b_vs_llama3b", "zscore_diag")]["h1_AB_mean_delta_bp"])
    raw_inj_q4l = float(by_key[("mid_all_tok_inj", "qwen4b_vs_llama3b", "raw")]["h1_AB_mean_delta_bp"])
    if not (raw_rep_q4l > z_rep_q4l and raw_inj_q4l > 200.0):
        raise ValueError(
            f"RAW_NON_SUPERIORITY_WITNESS_VIOLATED:raw_rep={raw_rep_q4l},z_rep={z_rep_q4l},raw_inj={raw_inj_q4l}"
        )

    # --- 6. Release-bound canonical content digest check (permits formatting/key-order opt-out only) ---
    canon_sha = _canonical_addendum_sha256(doc)
    if canon_sha != PROSPECTIVE_ADDENDUM_CANONICAL_SHA256_EXPECTED:
        raise ValueError(
            f"PROSPECTIVE_ADDENDUM_CANONICAL_SHA_MISMATCH:{canon_sha}!={PROSPECTIVE_ADDENDUM_CANONICAL_SHA256_EXPECTED}"
        )

    mean_h1_acc = round(mean(survivor_h1_aligned_bp) / 10000.0, 4) if survivor_h1_aligned_bp else 0.0
    mean_h4_acc = round(mean(survivor_h4_aligned_bp) / 10000.0, 4) if survivor_h4_aligned_bp else 0.0

    return {
        "schema": "pdk_dark_07_prospective_addendum_audit.v1",
        "addendum_sha256": raw_sha,
        "canonical_content_sha256": canon_sha,
        "sha256_verified": bool(verify_sha256),
        "prior_status": "S=0_DEFAULT_CRAP",
        "universal_claim": False,
        "certifies_zero_unknowns": False,
        "live_activation": False,
        "disabled_by_default": True,
        "general_steering_promotion": False,
        "v2_protocol_distinct_from_v1_0_7_dark_07": True,
        "h4_definition": doc["h4_definition"],
        "raw_superiority_claimed": False,
        "readout_shift_only_v1_attribution_claimed": False,
        "blanket_diagonal_pass_claimed": False,
        "all_arm_realized_rank_equality_certified": False,
        "causal_or_withdrawal_intervention_tested": False,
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
                for track in EXPECTED_TRACKS
            },
            "raw_non_superiority_witness": {
                "pair": "Qwen3.5-4B->Llama-3.2-3B",
                "raw_rep_h1_mean_delta_bp": raw_rep_q4l,
                "zscore_rep_h1_mean_delta_bp": z_rep_q4l,
                "raw_inj_h1_mean_delta_bp": raw_inj_q4l,
                "note": (
                    "Raw control is ineligible by preregistered design and exceeds zscore_diag on "
                    "Qwen3.5-4B->Llama-3.2-3B; gate tests normalized arms against strongest per-split "
                    "null, not superiority over raw, and does not prove v1 failed solely from readout shift."
                ),
            },
            "targeted_active_rank_aligned_all_24_normalized": sg[
                "targeted_active_rank_logged_aligned_all_24_normalized"
            ],
        },
        "v2_calibration_diagnostic": doc["v2_calibration_diagnostic"],
    }


def _read_and_parse_addendum(
    path: Path | None,
    *,
    verify_sha256: bool,
) -> tuple[dict[str, Any], str]:
    _require_literal_bool(verify_sha256, "verify_sha256")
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
    return doc, raw_sha


def load_pdk_dark_07_addendum(
    path: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], str]:
    """Load and fully validate the packaged public PDK-DARK-07 v1/v2 aggregate addendum.

    Default `verify_sha256=True` pins exact raw bytes; `verify_sha256=False` permits
    whitespace/key-order/keyed-list-order differences only while still enforcing full
    semantic derivations and the release-bound canonical content SHA-256 digest.
    """
    doc, raw_sha = _read_and_parse_addendum(path, verify_sha256=verify_sha256)
    _validate_and_audit_doc(doc, raw_sha=raw_sha, verify_sha256=verify_sha256)
    return doc, raw_sha


def audit_prospective_v1_v2_addendum(
    path: Path | None = None,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Independently cross-check all v1 & v2 counts, grids, derivations, pins, and canonical digest."""
    doc, raw_sha = _read_and_parse_addendum(path, verify_sha256=verify_sha256)
    return _validate_and_audit_doc(doc, raw_sha=raw_sha, verify_sha256=verify_sha256)
