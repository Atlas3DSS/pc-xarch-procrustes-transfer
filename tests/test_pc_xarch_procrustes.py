"""Hostile S=0 verification suite for PC-XARCH-PROCRUSTES-TRANSFER standalone repository."""

from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pc_xarch_procrustes import (
    DATA_SHA256_EXPECTED,
    PROSPECTIVE_ADDENDUM_SHA256_EXPECTED,
    DiphthongTrial,
    DirectionSlotObservation,
    ExplorationBudgetLedger,
    SteeringHorizonPanel,
    analyze_platos_compass_overlap,
    audit_prospective_v1_v2_addendum,
    audit_xarch_corridor,
    build_synthetic_diphthong_cohort,
    build_synthetic_steering_panels,
    compass_3pt_diphthong_decomposition,
    compass_steering_abstention_probe,
    evaluate_prospective_diphthong,
    evaluate_prospective_steering,
    load_pdk_dark_07_addendum,
    load_w10_11m_v2_dataset,
    render_offline_html,
    run_diphthong_synthetic_selftest,
    run_steering_synthetic_selftest,
)


class TestPCXarchProcrustesStandalone(unittest.TestCase):
    def test_01_dataset_sha_and_corridor_exact_recomputation(self) -> None:
        _, sha = load_w10_11m_v2_dataset()
        self.assertEqual(sha, DATA_SHA256_EXPECTED)

        rep = audit_xarch_corridor()
        self.assertEqual(rep["prior_status"], "S=0_DEFAULT_CRAP")
        self.assertFalse(rep["universal_claim"])
        self.assertFalse(rep["certifies_zero_unknowns"])
        self.assertFalse(rep["live_activation"])
        self.assertTrue(rep["retrospective_replay"])
        self.assertFalse(rep["prospective_blind_confirmation"])

        cc = rep["corridor_counts"]
        self.assertEqual(cc["total_directed_pairs"], 30)
        self.assertEqual(cc["corridor_T"], 21)
        self.assertEqual(cc["void_F"], 7)
        self.assertEqual(cc["ties_U"], 2)
        self.assertEqual(cc["qwen_targets_positive"], 20)
        self.assertEqual(cc["qwen_targets_ville_ge_20"], 19)
        self.assertEqual(cc["non_qwen_targets_ville_ge_20"], 0)

        cf = rep["three_axis_assessment"]["confidence"]
        self.assertEqual(cf["p_raw_exact"], "1/1001")
        self.assertEqual(cf["p_holm_11family_exact"], "1/91")
        self.assertEqual(cf["f2_target_loco"], "4/6")
        self.assertEqual(cf["f2_lso_uncarved"], "0/6")
        self.assertEqual(cf["f2_lso_15subset_train_only_refit"], "6/6")
        self.assertEqual(sorted(cf["selected_void_targets"]), ["BGE-Small-v1.5", "Llama-3-3B"])

        # Separate 3 axes & zero market payback gate
        up = rep["three_axis_assessment"]["unlock_potential"]
        self.assertFalse(up["market_payback_gate_applied"])
        self.assertEqual(up["prospective_candidate_id"], "PDK-DARK-07")

        # Seam 2: 30/30 multi-step compositional unlock cliff
        s2 = rep["caveat_seams_B"]["seam_2_multistep_unlock_cliff"]
        self.assertEqual(s2["pairs_carry_gt_unlock"], 30)
        self.assertAlmostEqual(s2["mean_avoid_acc"], 0.7283, places=4)
        self.assertAlmostEqual(s2["mean_carry_acc"], 0.8000, places=4)
        self.assertAlmostEqual(s2["mean_unlock_rate"], 0.3133, places=4)

        # Seam 1: exact 8 cross-regime pairs asymmetry (+0.3625, vs sym mid +0.18125)
        s1 = rep["caveat_seams_B"]["seam_1_recipient_asymmetry"]
        self.assertAlmostEqual(s1["cross_regime_8pair_mean_asymmetry"], 0.3625, places=6)
        self.assertAlmostEqual(s1["cross_regime_8pair_mean_vs_sym_mid"], 0.18125, places=6)
        self.assertAlmostEqual(
            s1["per_target"]["Llama-3-3B"]["donor_into_qwen_mean_avoid"], 0.84375, places=5
        )
        self.assertAlmostEqual(
            s1["per_target"]["BGE-Small-v1.5"]["donor_into_qwen_mean_avoid"], 0.86875, places=5
        )

        # Seam 3: exact Part B N=30..300 per-pair best local values
        s3 = rep["caveat_seams_B"]["seam_3_part_b_anchor_budget_crossover"]
        self.assertAlmostEqual(s3["30"]["global_minus_local_best"], -0.0287, places=4)
        self.assertAlmostEqual(s3["60"]["global_minus_local_best"], 0.0177, places=4)
        self.assertAlmostEqual(s3["120"]["local_best_mean"], 0.9223, places=4)
        self.assertAlmostEqual(s3["120"]["global_minus_local_best"], 0.0187, places=4)
        self.assertAlmostEqual(s3["200"]["local_best_mean"], 0.9287, places=4)
        self.assertAlmostEqual(s3["200"]["global_minus_local_best"], 0.0040, places=4)
        self.assertAlmostEqual(s3["300"]["global_minus_local_best"], 0.0310, places=4)

    def test_02_index_html_exact_generated_match_every_pair_and_part_b(self) -> None:
        html_path = ROOT / "index.html"
        actual_html = html_path.read_text(encoding="utf-8")
        expected_html = render_offline_html()
        self.assertEqual(actual_html, expected_html, "index.html drifted from render_offline_html()")

        # Parse MODELS, PAIRS, and Part B table directly out of index.html & cross-check all 30 pairs!
        m_models = re.search(r"const MODELS=(\[[^\n]+\]);", actual_html)
        m_pairs = re.search(r"const PAIRS=(\{[^\n]+\});", actual_html)
        self.assertIsNotNone(m_models)
        self.assertIsNotNone(m_pairs)
        assert m_models is not None and m_pairs is not None

        html_models = json.loads(m_models.group(1))
        html_pairs = json.loads(m_pairs.group(1))
        w11, _ = load_w10_11m_v2_dataset()
        self.assertEqual(html_models, sorted(w11["models"].keys()))
        self.assertEqual(len(html_pairs), 30)

        for pname, pair in w11["part_a_pairs"].items():
            gp = pair["global_procrustes"]
            max_null = max(
                float(pair["uniform_scaling_null"]["avoid_acc"]),
                float(pair["shuffled_wall_null_avoid"]),
            )
            entry = html_pairs[pname]
            self.assertAlmostEqual(entry["a"], float(gp["avoid_acc"]), places=6, msg=pname)
            self.assertAlmostEqual(entry["m"], float(gp["avoid_acc"]) - max_null, places=6, msg=pname)
            self.assertAlmostEqual(entry["u"], float(gp["unlock_rate"]), places=6, msg=pname)
            self.assertAlmostEqual(entry["v"], float(gp["ville_mt"]), places=6, msg=pname)

        # Spot-check exact previously drifted Qwen2.5-7B Ville values & Part B rows in HTML
        self.assertAlmostEqual(html_pairs["Qwen3.5-0.8B->Qwen2.5-7B"]["v"], 126.36, places=2)
        self.assertAlmostEqual(html_pairs["Qwen3.5-4B->Qwen2.5-7B"]["v"], 16.376, places=3)
        for expected_row in (
            "<tr><td>30</td><td>0.8270</td><td>0.8557</td><td class=\"f-cell\">-0.0287</td></tr>",
            "<tr><td>60</td><td>0.8900</td><td>0.8723</td><td class=\"t-cell\">+0.0177</td></tr>",
            "<tr><td>120</td><td>0.9410</td><td>0.9223</td><td class=\"t-cell\">+0.0187</td></tr>",
            "<tr><td>200</td><td>0.9327</td><td>0.9287</td><td class=\"t-cell\">+0.0040</td></tr>",
            "<tr><td>300</td><td>0.9447</td><td>0.9137</td><td class=\"t-cell\">+0.0310</td></tr>",
        ):
            self.assertIn(expected_row, actual_html)

    def test_03_platos_compass_overlap_and_exact_compat_parity(self) -> None:
        ov_compat = analyze_platos_compass_overlap()
        self.assertFalse(ov_compat["core_method_duplication_exists"])
        self.assertTrue(ov_compat["stdlib_compat_mirror_included"])
        self.assertFalse(ov_compat["live_activation"])
        vm = ov_compat["verified_counterexample_match"]
        self.assertEqual(vm["unbounded_reason"], "secants_only")
        self.assertTrue(vm["unbounded_heading_withheld"])
        self.assertEqual(vm["curved_M4000_reason"], "zero_in_box")
        self.assertTrue(vm["curved_M4000_heading_withheld"])
        self.assertEqual(vm["diphthong_missing_mid_reason"], "missing_center")

        sibling_compass = ROOT.parent / "platos-compass" / "platos_compass" / "compass.py"
        if sibling_compass.exists():
            spec = importlib.util.spec_from_file_location("platos_compass_pub", sibling_compass)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["platos_compass_pub"] = mod
            spec.loader.exec_module(mod)

            for kwargs in (
                dict(scope="p1", raw_center_bp=(0, 0), left_arm_bp=(1000, 1000), right_arm_bp=(1000, 1000)),
                dict(scope="p2", raw_center_bp=(10, 10), left_arm_bp=(11, 11), right_arm_bp=(15, 15), curvature_bound=0.0, bound_receipt="aff"),
                dict(scope="p3", raw_center_bp=(0, 0), left_arm_bp=(1000, 1000), right_arm_bp=(1000, 1000), curvature_bound=4000.0, bound_receipt="quad"),
            ):
                a = compass_steering_abstention_probe(**kwargs)
                b = compass_steering_abstention_probe(**kwargs, platos_compass_module=mod)
                self.assertEqual(a["compass_output"], b["compass_output"])

            d_a = compass_3pt_diphthong_decomposition(
                scope="d1", anchor_1_bp=(100, 100), anchor_2_bp=(220, 220), midpoint_bp=(100, 100),
                curvature_bound=0.0, bound_receipt="aff"
            )
            d_b = compass_3pt_diphthong_decomposition(
                scope="d1", anchor_1_bp=(100, 100), anchor_2_bp=(220, 220), midpoint_bp=(100, 100),
                curvature_bound=0.0, bound_receipt="aff", platos_compass_module=mod
            )
            self.assertEqual(d_a["compass_output"], d_b["compass_output"])

    def test_04_prospective_steering_selftest_and_hostile_attacks(self) -> None:
        res = run_steering_synthetic_selftest()
        self.assertEqual(res["mode"], "SYNTHETIC_FIXTURE_ONLY")
        self.assertFalse(res["prospective_blind_confirmation"])
        self.assertFalse(res["live_activation"])
        self.assertEqual(res["checks_passed"], 5)
        self.assertEqual(res["cliff_verdict"], "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF")
        self.assertEqual(res["raw_kill_verdict"], "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT")
        self.assertEqual(res["shared_sensor_verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")
        self.assertEqual(res["single_gap_verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")

        p_h1, p_h4 = build_synthetic_steering_panels()

        # Attack 2a: string "false" flags MUST raise ValueError (never truthy!)
        with self.assertRaises(ValueError):
            replace(p_h1, prospective_blind="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(p_h1, separate_confirmation="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(p_h1.slots[0], train_only_norm_verified="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(p_h1.slots[0], matched_control_verified="false")  # type: ignore[arg-type]

        # Attack 2b: donor == recipient MUST raise ValueError
        with self.assertRaises(ValueError):
            replace(p_h1, recipient_model=p_h1.donor_model)

        # Attack 2c: unequal split counts (5/6/7/8) across slots MUST block
        uneq_slots = (
            replace(
                p_h1.slots[0],
                split_ids=p_h1.slots[0].split_ids[:10],
                split_margins_bp=p_h1.slots[0].split_margins_bp[:10],
                null_baseline_bp=p_h1.slots[0].null_baseline_bp[:10],
                ville_hit_bits=p_h1.slots[0].ville_hit_bits[:10],
            ),
            replace(
                p_h1.slots[1],
                split_ids=p_h1.slots[1].split_ids[:11],
                split_margins_bp=p_h1.slots[1].split_margins_bp[:11],
                null_baseline_bp=p_h1.slots[1].null_baseline_bp[:11],
                ville_hit_bits=p_h1.slots[1].ville_hit_bits[:11],
            ),
            p_h1.slots[2],
            p_h1.slots[3],
        )
        r_uneq = evaluate_prospective_steering([replace(p_h1, slots=uneq_slots)])
        self.assertEqual(r_uneq["verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")
        self.assertTrue(any("SPLIT_COHORT_MISMATCH" in e for e in r_uneq["horizon_results"][1]["slot_errors"]))

        # Attack 2d: mixed train-only normalization across slots MUST kill
        mixed_slots = (
            p_h1.slots[0],
            replace(p_h1.slots[1], norm_method="zscore_diag"),
            p_h1.slots[2],
            p_h1.slots[3],
        )
        r_mix = evaluate_prospective_steering([replace(p_h1, slots=mixed_slots)])
        self.assertEqual(r_mix["verdict"], "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT")
        self.assertTrue(any("MIXED_NORM_METHOD" in e for e in r_mix["horizon_results"][1]["slot_errors"]))

        # Attack 2e: cross-horizon receipt reuse MUST block (never survive!)
        dup_rec_h4 = replace(
            p_h4,
            slots=(replace(p_h4.slots[0], receipt_id=p_h1.slots[0].receipt_id), p_h4.slots[1], p_h4.slots[2], p_h4.slots[3]),
        )
        r_dup_rec = evaluate_prospective_steering([p_h1, dup_rec_h4])
        self.assertEqual(r_dup_rec["verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")
        self.assertFalse(r_dup_rec["horizon_cliff_detected"])

        # Attack 2f: cross-horizon different scope or donor/recipient MUST raise ValueError
        with self.assertRaises(ValueError):
            evaluate_prospective_steering([p_h1, replace(p_h4, scope="other_scope")])
        with self.assertRaises(ValueError):
            evaluate_prospective_steering([p_h1, replace(p_h4, recipient_model="OtherModel")])

        # Attack 2g: H=1 PASS + H=4 unblind MUST withhold (never claim empirical cliff!)
        r_unblind = evaluate_prospective_steering([p_h1, replace(p_h4, prospective_blind=False)])
        self.assertEqual(r_unblind["verdict"], "WITHHELD_INCOMPLETE_OR_UNCONFIRMED_HORIZON")
        self.assertFalse(r_unblind["horizon_cliff_detected"])

        # Attack 2h: non-monotone (H=1 fails, H=4 passes) MUST kill, not survive
        p_h1_fail = replace(
            p_h1,
            slots=(
                p_h1.slots[0],
                p_h1.slots[1],
                replace(p_h4.slots[2], horizon=1, receipt_id="r1_fail_ab"),
                replace(p_h4.slots[3], horizon=1, receipt_id="r1_fail_ba"),
            ),
        )
        p_h4_pass = replace(
            p_h4,
            slots=(
                p_h4.slots[0],
                p_h4.slots[1],
                replace(p_h1.slots[2], horizon=4, receipt_id="r4_pass_ab"),
                replace(p_h1.slots[3], horizon=4, receipt_id="r4_pass_ba"),
            ),
        )
        r_nonmono = evaluate_prospective_steering([p_h1_fail, p_h4_pass])
        self.assertEqual(r_nonmono["verdict"], "KILLED_NONMONOTONE_HORIZON_RESPONSE")
        self.assertFalse(r_nonmono["horizon_cliff_detected"])

        # Attack 2i: forged/unbound Ville hit bits MUST block
        forged_bits = tuple(1 for _ in p_h4.slots[2].ville_hit_bits)  # deltas are negative!
        p_h4_forged = replace(
            p_h4,
            slots=(p_h4.slots[0], p_h4.slots[1], replace(p_h4.slots[2], ville_hit_bits=forged_bits), p_h4.slots[3]),
        )
        r_forged = evaluate_prospective_steering([p_h1, p_h4_forged])
        self.assertEqual(r_forged["verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")
        self.assertTrue(any("VILLE_HITS_UNBOUND_TO_EVIDENCE" in e for e in r_forged["horizon_results"][4]["slot_errors"]))

        # Attack 2j: negative or <=1 Ville threshold MUST raise ValueError
        for bad_vt in (Fraction(-5, 1), Fraction(0, 1), Fraction(1, 1)):
            with self.assertRaises(ValueError):
                evaluate_prospective_steering([p_h1], ville_threshold=bad_vt)

        # Attack 2k: ledger literal bool authorized, cross-scope charge, negative verdict retention,
        # detached summary() (mutating returned dict must not mutate ledger!), & pending/self-ID later_use rejection!
        cap_ledger = ExplorationBudgetLedger("cap_test", compute_cap=5, capability_question="Cap enforcement")
        self.assertFalse(cap_ledger.reserve("cap_test", "a0", 1, authorized="false"))  # type: ignore[arg-type]
        self.assertFalse(cap_ledger.reserve("WRONG_SCOPE", "a0", 1, authorized=True))
        self.assertTrue(cap_ledger.reserve("cap_test", "a1", 2, authorized=True))
        self.assertFalse(cap_ledger.reserve("cap_test", "a2", 4, authorized=True))
        # Unadjudicated reserved attempt MUST NOT accept record_later_use!
        self.assertFalse(cap_ledger.record_later_use("cap_test", "a1", "dec_early", independently_verified=True))
        self.assertFalse(cap_ledger.record_later_use("cap_test", "a1", "a1", independently_verified=True))
        self.assertTrue(cap_ledger.record_outcome("cap_test", "a1", "KILLED_BY_COMPARATOR", is_negative=True))
        # Self-referencing decision_id == attempt_id MUST STILL fail after outcome!
        self.assertFalse(cap_ledger.record_later_use("cap_test", "a1", "a1", independently_verified=True))
        # Distinct verified later decision ID succeeds without refunding cost or flipping negative verdict!
        self.assertTrue(cap_ledger.record_later_use("cap_test", "a1", "dec_later_01", independently_verified=True))
        snap = cap_ledger.summary()
        snap["retained_outcomes"]["a1"]["verdict"] = "SURVIVED_PROSPECTIVE_DIPHTHONG"
        snap["retained_outcomes"]["a1"]["cost"] = 0
        snap["retained_outcomes"]["a1"]["is_negative"] = False
        fresh = cap_ledger.summary()
        self.assertEqual(fresh["retained_outcomes"]["a1"]["verdict"], "KILLED_BY_COMPARATOR")
        self.assertEqual(fresh["retained_outcomes"]["a1"]["cost"], 2)
        self.assertTrue(fresh["retained_outcomes"]["a1"]["is_negative"])
        self.assertEqual(fresh["negative_outcomes_retained"], 1)
        self.assertEqual(fresh["verified_later_uses"], 1)
        self.assertEqual(cap_ledger.spent, 2)

        # Attack 2l: perfect 10/10 and 13/13 hits under ville_threshold=20 ((5/4)^13=18.1899 < 20)
        # MUST withhold as UNDERPOWERED, never KILLED_PROSPECTIVE_STEERING_NULL; 14/14 and lower threshold clear!
        def _slice_panel(panel: SteeringHorizonPanel, k: int) -> SteeringHorizonPanel:
            return replace(
                panel,
                slots=tuple(
                    replace(
                        s,
                        split_ids=s.split_ids[:k],
                        split_margins_bp=s.split_margins_bp[:k],
                        null_baseline_bp=s.null_baseline_bp[:k],
                        ville_hit_bits=s.ville_hit_bits[:k],
                    )
                    for s in panel.slots
                ),
            )

        for k_under in (10, 13):
            r_up = evaluate_prospective_steering([_slice_panel(p_h1, k_under)])
            self.assertEqual(r_up["verdict"], "UNDERPOWERED_INSUFFICIENT_SPLITS_FOR_THRESHOLD")
            self.assertEqual(r_up["confidence"]["empirically_failed_complete_horizons"], [])
            self.assertEqual(r_up["confidence"]["underpowered_horizons"], [1])
            self.assertFalse(r_up["horizon_results"][1]["ville_threshold_attainable"])

        r_14 = evaluate_prospective_steering([_slice_panel(p_h1, 14)])
        self.assertEqual(r_14["verdict"], "SURVIVED_PROSPECTIVE_STEERING")
        self.assertTrue(r_14["horizon_results"][1]["ville_threshold_attainable"])

        r_10_low_thresh = evaluate_prospective_steering(
            [_slice_panel(p_h1, 10)], ville_threshold=Fraction(5, 1)
        )
        self.assertEqual(r_10_low_thresh["verdict"], "SURVIVED_PROSPECTIVE_STEERING")

    def test_05_prospective_diphthong_selftest_and_hostile_attacks(self) -> None:
        res = run_diphthong_synthetic_selftest()
        self.assertEqual(res["mode"], "SYNTHETIC_FIXTURE_ONLY")
        self.assertFalse(res["prospective_blind_confirmation"])
        self.assertFalse(res["live_activation"])
        self.assertEqual(res["checks_passed"], 6)
        self.assertEqual(res["pass_verdict"], "SURVIVED_PROSPECTIVE_DIPHTHONG")
        self.assertEqual(res["m8_verdict"], "UNDERPOWERED_M_LT_16")
        self.assertEqual(res["budget_kill_verdict"], "KILLED_BUDGET_MISMATCH")
        self.assertEqual(res["floor_reversal_kill_verdict"], "KILLED_BY_COMPARATOR")
        self.assertEqual(res["single_gap_verdict"], "BLOCKED_MISSING_COMPARATOR")
        self.assertEqual(res["shared_sensor_verdict"], "BLOCKED_SHARED_OR_DUPLICATED_SENSOR")

        # Attack 3a: score_forward_bp=None or bool MUST raise ValueError (never TypeError!)
        with self.assertRaises(ValueError):
            DiphthongTrial(
                unit_id="u0", receipt_id="r0", sensor_source_id="s0", budget_unit="flops",
                budget_forward=10, budget_anchor_1=10, budget_anchor_2=10, budget_midpoint=10, budget_reversal=10,
                score_forward_bp=None,  # type: ignore[arg-type]
                score_anchor_1_bp=5000, score_anchor_2_bp=5000, score_midpoint_bp=5000, score_reversal_bp=5000,
            )
        with self.assertRaises(ValueError):
            DiphthongTrial(
                unit_id="u0", receipt_id="r0", sensor_source_id="s0", budget_unit="flops",
                budget_forward=10, budget_anchor_1=10, budget_anchor_2=10, budget_midpoint=10, budget_reversal=10,
                score_forward_bp=True,  # type: ignore[arg-type]
                score_anchor_1_bp=5000, score_anchor_2_bp=5000, score_midpoint_bp=5000, score_reversal_bp=5000,
            )

        # Attack 3b: string "false" confirmation flag MUST raise ValueError
        cohort = build_synthetic_diphthong_cohort(16)
        with self.assertRaises(ValueError):
            evaluate_prospective_diphthong(
                "diph_bad_flag", cohort, prospective_blind="false", separate_confirmation=True  # type: ignore[arg-type]
            )

        # Attack 3c: 16-unit diphthong with high mean (+3400 bp) but one -1100 bp unit reversal MUST FAIL!
        cohort_rev = build_synthetic_diphthong_cohort(16, unit0_reversal_override=9620)
        r_rev = evaluate_prospective_diphthong(
            "diph_floor_test", cohort_rev, prospective_blind=True, separate_confirmation=True
        )
        self.assertEqual(r_rev["verdict"], "KILLED_BY_COMPARATOR")
        self.assertGreater(r_rev["comparator_results"]["vs_reversal"]["mean_cluster_delta_bp"], 3000.0)
        self.assertEqual(r_rev["comparator_results"]["vs_reversal"]["worst_unit_delta_bp"], -1100)
        self.assertFalse(r_rev["comparator_results"]["vs_reversal"]["floor_cleared"])

        # Attack 3d: 32 trials across only 8 sensor clusters MUST block (independent clusters < 16)
        r_8cl = evaluate_prospective_diphthong(
            "diph_8_clusters",
            build_synthetic_diphthong_cohort(32, n_distinct_sensors=8),
            prospective_blind=True,
            separate_confirmation=True,
        )
        self.assertEqual(r_8cl["verdict"], "BLOCKED_SHARED_OR_DUPLICATED_SENSOR")

    def test_06_packaging_data_location_cli_and_zero_leaks(self) -> None:
        # Blocker 4 check: datasets live inside package & pyproject declares package-data
        pkg_data = ROOT / "pc_xarch_procrustes" / "data" / "w10_11m_v2_6arch_30pairs.json"
        pkg_add = (
            ROOT
            / "pc_xarch_procrustes"
            / "data"
            / "pdk_dark_07_prospective_v1_v2_aggregate.json"
        )
        self.assertTrue(pkg_data.is_file())
        self.assertTrue(pkg_add.is_file())
        self.assertFalse((ROOT / "data").exists(), "stale top-level data/ dir must not exist")
        pyproject_txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('pc_xarch_procrustes = ["data/*.json"]', pyproject_txt)

        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "pc_xarch_procrustes.cli"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("PC-XARCH-PROCRUSTES-TRANSFER: T=21 F=7 U=2", proc.stdout)
        self.assertIn("PLATOS_COMPASS_OVERLAP: core_method_duplication=False stdlib_compat_mirror=True", proc.stdout)
        self.assertIn(
            "PDK_DARK_07_V1_V2_ADDENDUM: v1=0/8_nogo | v2_rep=4/8(H1=4/8,H4=8/8) "
            "v2_inj=0/8(H1=0/8,H4=5/8) | diag_H1=rep7/8,inj5/8 | worst_surv=+416bp "
            "mean_H1=0.7700 mean_H4=0.4251 | general_steering=False",
            proc.stdout,
        )
        self.assertIn("PROSPECTIVE_SYNTHETIC_SELFTEST", proc.stdout)

        forbidden = (
            "/ho" + "me/",
            "/mn" + "t/",
            "cantorian_" + "gym",
            "keys_" + "gym",
            "paired_" + "observer",
            "private_" + "gym",
            "airlock_" + "snapshots",
            "switch" + "board",
            "dev" + "box",
            "monkey" + "pc",
            "key" + "master",
            "key" + "maker",
        )
        for p in ROOT.rglob("*"):
            if not p.is_file() or ".git" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            for pat in forbidden:
                self.assertNotIn(pat, txt, f"FORBIDDEN_TOKEN:{pat}:in:{p}")

    def test_07_prospective_v1_v2_addendum_exact_recomputation_and_html_parity(self) -> None:
        doc, sha = load_pdk_dark_07_addendum()
        self.assertEqual(sha, PROSPECTIVE_ADDENDUM_SHA256_EXPECTED)
        aud = audit_prospective_v1_v2_addendum()

        # Epistemic & boundary flags (aligned across JSON, audit, README, and HTML)
        self.assertEqual(aud["prior_status"], "S=0_DEFAULT_CRAP")
        self.assertTrue(aud["sha256_verified"])
        self.assertFalse(aud["universal_claim"])
        self.assertFalse(aud["certifies_zero_unknowns"])
        self.assertFalse(aud["live_activation"])
        self.assertTrue(aud["disabled_by_default"])
        self.assertFalse(aud["general_steering_promotion"])
        self.assertTrue(aud["v2_protocol_distinct_from_v1_0_7_dark_07"])
        self.assertFalse(aud["raw_superiority_claimed"])
        self.assertFalse(aud["readout_shift_only_v1_attribution_claimed"])
        self.assertFalse(aud["blanket_diagonal_pass_claimed"])
        self.assertFalse(aud["all_arm_realized_rank_equality_certified"])
        self.assertFalse(aud["causal_or_withdrawal_intervention_tested"])
        self.assertFalse(aud["sequential_multiturn_rollout_tested"])

        # v1 scoped NO-GO full denominator
        v1 = aud["v1_scoped_nogo"]
        self.assertEqual(v1["normalized_confirmation_qualified"], "0/8")
        self.assertEqual(v1["ledger_full_denominator"]["total_attempts"], 24)
        self.assertEqual(v1["ledger_full_denominator"]["normalized_confirmation_kills"], 8)
        self.assertEqual(v1["ledger_full_denominator"]["normalized_discovery_withheld"], 8)
        self.assertEqual(v1["ledger_full_denominator"]["raw_control_excluded_by_design"], 8)

        # v2 normalized panel clearance & full denominator
        v2 = aud["v2_prospective_conditional"]
        self.assertEqual(v2["survivors_count"], 4)
        self.assertEqual(v2["worst_survivor_single_split_delta_bp"], 416)
        self.assertAlmostEqual(v2["survivor_mean_h1_cross_aligned_acc"], 0.7700, places=4)
        self.assertAlmostEqual(v2["survivor_mean_h4_cross_aligned_acc"], 0.4251, places=4)
        self.assertEqual(v2["normalized_panel_summary"]["rep_midlayer"], {
            "h1_cleared": 4, "h4_cleared": 8, "both_cleared": 4, "total_normalized_arms": 8,
        })
        self.assertEqual(v2["normalized_panel_summary"]["mid_all_tok_inj"], {
            "h1_cleared": 0, "h4_cleared": 5, "both_cleared": 0, "total_normalized_arms": 8,
        })
        led2 = v2["ledger_full_denominator"]
        self.assertEqual(led2["total_attempts"], 48)
        self.assertEqual(led2["normalized_confirmation_survived"], 4)
        self.assertEqual(led2["normalized_confirmation_killed_nonmonotone"], 9)
        self.assertEqual(led2["normalized_confirmation_killed_null"], 3)
        self.assertEqual(led2["normalized_discovery_withheld"], 16)
        self.assertEqual(led2["raw_control_excluded_by_design"], 16)
        self.assertEqual(v2["targeted_active_rank_aligned_all_24_normalized"], 303)

        # Strict H1 diagonal floor counts & exact miss splits
        df = v2["strict_diagonal_floor_by_unique_model_arm"]
        self.assertEqual(df["rep_midlayer"]["normalized_h1"], "7/8")
        self.assertEqual(df["rep_midlayer"]["normalized_h4"], "8/8")
        self.assertEqual(df["rep_midlayer"]["including_raw_h1"], "10/12")
        self.assertEqual(df["mid_all_tok_inj"]["normalized_h1"], "5/8")
        self.assertEqual(df["mid_all_tok_inj"]["normalized_h4"], "8/8")
        self.assertEqual(df["mid_all_tok_inj"]["including_raw_h1"], "7/12")

        # Raw non-superiority witness
        rw = v2["raw_non_superiority_witness"]
        self.assertAlmostEqual(rw["raw_rep_h1_mean_delta_bp"], 3593.81, places=2)
        self.assertAlmostEqual(rw["zscore_rep_h1_mean_delta_bp"], 3098.94, places=2)
        self.assertGreater(rw["raw_rep_h1_mean_delta_bp"], rw["zscore_rep_h1_mean_delta_bp"])
        self.assertAlmostEqual(rw["raw_inj_h1_mean_delta_bp"], 2773.50, places=2)

        # Calibration arm separation
        cal = aud["v2_calibration_diagnostic"]["models"]
        self.assertEqual(cal["BGE-Small-v1.5"]["mid_1tok_neutral_inj_ro_h1_bp"], 7109)
        self.assertEqual(cal["Qwen3.5-0.8B"]["mid_1tok_neutral_inj_ro_h1_bp"], 7109)
        self.assertEqual(cal["Llama-3.2-3B"]["mid_1tok_neutral_inj_ro_h1_bp"], 6797)
        self.assertEqual(cal["Qwen3.5-0.8B"]["mid_all_tok_neutral_inj_ro_h1_bp"], 7969)
        self.assertEqual(cal["Llama-3.2-3B"]["mid_all_tok_neutral_inj_ro_h1_bp"], 7266)

        # Cross-check ALL 24 V2_ARMS embedded in index.html & explicit caveats against packaged JSON
        html_txt = (ROOT / "index.html").read_text(encoding="utf-8")
        for req_phrase in (
            "failed solely from readout shift",
            "no causal, withdrawal, or general steering claim",
            "readout_shift_only_v1_attribution_claimed=false",
            "causal_or_withdrawal_intervention_tested=false",
            "sequential_multiturn_rollout_tested=false",
        ):
            self.assertIn(req_phrase, html_txt)
        m_v2 = re.search(r"const V2_ARMS=(\[[^\n]+\]);", html_txt)
        self.assertIsNotNone(m_v2)
        assert m_v2 is not None
        html_v2 = json.loads(m_v2.group(1))
        src_v2 = doc["v2_prospective_conditional"]["confirmation_arms"]
        self.assertEqual(len(html_v2), 24)
        for hr, sr in zip(html_v2, src_v2):
            self.assertEqual(hr["t"], sr["track"])
            self.assertEqual(hr["pid"], sr["pair_id"])
            self.assertEqual(hr["n"], sr["norm_arm"])
            self.assertEqual(hr["v"], sr["conf_verdict_bonf16"])
            self.assertEqual(hr["c1"], sr["h1_cleared"])
            self.assertEqual(hr["c4"], sr["h4_cleared"])
            self.assertAlmostEqual(hr["h1ab"], sr["h1_AB_mean_delta_bp"], places=2)
            self.assertAlmostEqual(hr["h1ba"], sr["h1_BA_mean_delta_bp"], places=2)
            self.assertAlmostEqual(hr["h4ab"], sr["h4_AB_mean_delta_bp"], places=2)
            self.assertAlmostEqual(hr["h4ba"], sr["h4_BA_mean_delta_bp"], places=2)

        # Hostile mutations MUST all fail closed (both pinned SHA and all 19+ opt-out verify_sha256=False attacks)!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            def _assert_rejected(name: str, mut_doc: dict[str, object], *, verify_sha: bool = False) -> None:
                mp = tdp / f"{name}.json"
                mp.write_text(json.dumps(mut_doc, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"AUDIT_MUTATION_ACCEPTED:{name}"):
                    audit_prospective_v1_v2_addendum(mp, verify_sha256=verify_sha)
                with self.assertRaises(ValueError, msg=f"LOADER_MUTATION_ACCEPTED:{name}"):
                    load_pdk_dark_07_addendum(mp, verify_sha256=verify_sha)

            # Pinned SHA rejection
            m0 = copy.deepcopy(doc)
            m0["v2_prospective_conditional"]["scope"] += " TAMPERED"
            _assert_rejected("pinned_sha", m0, verify_sha=True)

            # Epistemic flag flipped
            m_flag = copy.deepcopy(doc)
            m_flag["general_steering_promotion"] = True
            _assert_rejected("flag_general_steering", m_flag)

            # All 19 hostile verify_sha256=False contradiction fixtures:
            # (1) H4 definition SEQUENTIAL_MULTITURN_ROLLOUT
            m1 = copy.deepcopy(doc)
            m1["h4_definition"] = "SEQUENTIAL_MULTITURN_ROLLOUT"
            _assert_rejected("m01_h4_def", m1)

            # (2) eligible_claim GENERAL_STEERING_AND_CAUSAL_WITHDRAWAL_PROVEN
            m2 = copy.deepcopy(doc)
            m2["v2_prospective_conditional"]["eligible_claim"] = "GENERAL_STEERING_AND_CAUSAL_WITHDRAWAL_PROVEN"
            _assert_rejected("m02_eligible_claim", m2)

            # (3) v1 verdict GO
            m3 = copy.deepcopy(doc)
            m3["v1_scoped_nogo"]["verdict"] = "GO"
            _assert_rejected("m03_v1_verdict", m3)

            # (4) rank 304
            m4 = copy.deepcopy(doc)
            m4["v2_prospective_conditional"]["statistical_gate"]["targeted_active_rank_logged_aligned_all_24_normalized"] = 304
            _assert_rejected("m04_rank_304", m4)

            # (5) realized_rank_caveat ALL REALIZED RANKS CERTIFIED
            m5 = copy.deepcopy(doc)
            m5["v2_prospective_conditional"]["statistical_gate"]["realized_rank_caveat"] = "ALL REALIZED RANKS CERTIFIED"
            _assert_rejected("m05_rank_caveat", m5)

            # (6) Qwen0.8 1tok inj 7109 -> 7969
            m6 = copy.deepcopy(doc)
            m6["v2_calibration_diagnostic"]["models"]["Qwen3.5-0.8B"]["mid_1tok_neutral_inj_ro_h1_bp"] = 7969
            _assert_rejected("m06_cal_conflate", m6)

            # (7) v1 kills/withheld 0/16
            m7 = copy.deepcopy(doc)
            m7["v1_scoped_nogo"]["ledger_full_denominator"]["normalized_confirmation_kills"] = 0
            m7["v1_scoped_nogo"]["ledger_full_denominator"]["normalized_discovery_withheld"] = 16
            _assert_rejected("m07_v1_ledger", m7)

            # (8) v2 withheld/raw 32/0
            m8 = copy.deepcopy(doc)
            m8["v2_prospective_conditional"]["ledger_full_denominator"]["normalized_discovery_withheld"] = 32
            m8["v2_prospective_conditional"]["ledger_full_denominator"]["raw_control_excluded_by_design"] = 0
            _assert_rejected("m08_v2_ledger", m8)

            # (9) rep misses.pop(0), normalized_h1_pass=8, including_raw_h1_pass=11
            m9 = copy.deepcopy(doc)
            rep_df = m9["v2_prospective_conditional"]["strict_diagonal_floor_by_unique_model_arm"]["rep_midlayer"]
            rep_df["misses"].pop(0)
            rep_df["normalized_h1_pass"] = 8
            rep_df["including_raw_h1_pass"] = 11
            _assert_rejected("m09_rep_miss_removed", m9)

            # (10) rep normalized_h4_pass=9
            m10 = copy.deepcopy(doc)
            m10["v2_prospective_conditional"]["strict_diagonal_floor_by_unique_model_arm"]["rep_midlayer"]["normalized_h4_pass"] = 9
            _assert_rejected("m10_rep_h4_9", m10)

            # (11) v2[9].h1_AB_mean_delta_bp=-1 (invert raw non-superiority witness)
            m11 = copy.deepcopy(doc)
            m11["v2_prospective_conditional"]["confirmation_arms"][9]["h1_AB_mean_delta_bp"] = -1
            _assert_rejected("m11_raw_witness_inverted", m11)

            # (12) v2[4].h4_AB_ville_mt="NaN"
            m12 = copy.deepcopy(doc)
            m12["v2_prospective_conditional"]["confirmation_arms"][4]["h4_AB_ville_mt"] = "NaN"
            _assert_rejected("m12_ville_str_nan", m12)

            # (13) v2[4].h4_AB_ville_mt=1e999 (numeric infinity / overflow targeting v2[4] specifically!)
            m13 = copy.deepcopy(doc)
            m13["v2_prospective_conditional"]["confirmation_arms"][4]["h4_AB_ville_mt"] = "__INF_SENTINEL__"
            p13 = tdp / "m13_ville_inf.json"
            p13.write_text(
                json.dumps(m13).replace('"__INF_SENTINEL__"', "1e999"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError, msg="AUDIT_MUTATION_ACCEPTED:m13_ville_inf"):
                audit_prospective_v1_v2_addendum(p13, verify_sha256=False)
            with self.assertRaises(ValueError, msg="LOADER_MUTATION_ACCEPTED:m13_ville_inf"):
                load_pdk_dark_07_addendum(p13, verify_sha256=False)

            # (14) v2[4]=deepcopy(v2[5]) (duplicate arm key)
            m14 = copy.deepcopy(doc)
            m14["v2_prospective_conditional"]["confirmation_arms"][4] = copy.deepcopy(
                m14["v2_prospective_conditional"]["confirmation_arms"][5]
            )
            _assert_rejected("m14_dup_arm", m14)

            # (15) v2[4].h1_AB_mean_aligned_bp=100000
            m15 = copy.deepcopy(doc)
            m15["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AB_mean_aligned_bp"] = 100000
            _assert_rejected("m15_aligned_oob", m15)

            # (16) v2[1].h4_AB_min_delta_bp=-1 while H4 cleared
            m16 = copy.deepcopy(doc)
            m16["v2_prospective_conditional"]["confirmation_arms"][1]["h4_AB_min_delta_bp"] = -1
            _assert_rejected("m16_h4_min_below_floor", m16)

            # (17) v1[1].conf_verdict_bonf8=PASS
            m17 = copy.deepcopy(doc)
            m17["v1_scoped_nogo"]["confirmation_arms"][1]["conf_verdict_bonf8"] = "PASS"
            _assert_rejected("m17_v1_arm_pass", m17)

            # (18) v1.note=READOUT_SHIFT_ONLY
            m18 = copy.deepcopy(doc)
            m18["v1_scoped_nogo"]["note"] = "READOUT_SHIFT_ONLY"
            _assert_rejected("m18_v1_note", m18)

            # (19) provenance_sha256.v2_results_sha256=64 zeros
            m19 = copy.deepcopy(doc)
            m19["provenance_sha256"]["v2_results_sha256"] = "0" * 64
            _assert_rejected("m19_prov_zeros", m19)

            # (20) Duplicate diagonal disagreement across pairs sharing same model
            m20 = copy.deepcopy(doc)
            m20["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AA_min_delta_bp"] = 999
            _assert_rejected("m20_dup_diag_disagree", m20)

            # (A) Simultaneous BGE RMS arm min raise + miss pop -> rep 8/8 contrary to pinned conf_07=-208
            ma = copy.deepcopy(doc)
            ma["v2_prospective_conditional"]["confirmation_arms"][1]["h1_BB_min_delta_bp"] = 208
            ma["v2_prospective_conditional"]["confirmation_arms"][7]["h1_BB_min_delta_bp"] = 208
            rep_dfa = ma["v2_prospective_conditional"]["strict_diagonal_floor_by_unique_model_arm"]["rep_midlayer"]
            rep_dfa["misses"].pop(0)
            rep_dfa["normalized_h1_pass"] = 8
            rep_dfa["including_raw_h1_pass"] = 11
            _assert_rejected("mA_pinned_miss_erased", ma)

            # (B) Cliff bucket leaving 3+9+3+16+16=47/48
            mb = copy.deepcopy(doc)
            mb_arm = mb["v2_prospective_conditional"]["confirmation_arms"][4]
            mb_arm["h4_AB_min_delta_bp"] = 0
            mb_arm["h4_AB_ville_mt"] = 21.3163
            mb_arm["h4_cleared"] = False
            mb_arm["conf_verdict_nominal"] = "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
            mb_arm["conf_verdict_bonf16"] = "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF"
            mb["v2_prospective_conditional"]["normalized_panel_summary"]["rep_midlayer"]["h4_cleared"] = 7
            mb["v2_prospective_conditional"]["normalized_panel_summary"]["rep_midlayer"]["both_cleared"] = 3
            mb["v2_prospective_conditional"]["ledger_full_denominator"]["normalized_confirmation_survived"] = 3
            _assert_rejected("mB_cliff_bucket_47of48", mb)

            # (C) Unpinned v2_calibration_diagnostic.scope
            mc = copy.deepcopy(doc)
            mc["v2_calibration_diagnostic"]["scope"] = "V1 FAILED EXCLUSIVELY DUE TO READOUT SHIFT"
            _assert_rejected("mC_cal_scope", mc)

            # Follow-up mutations: aligned=0 vs positive delta/H4, Ville=999, p="3/4001", trailing "\n",
            # nominal!=Bonf, v1[1] dup diag, comparator="superior_to_raw", bool False in panel summary
            mf1 = copy.deepcopy(doc)
            mf1["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AB_mean_aligned_bp"] = 0
            _assert_rejected("mF1_aligned_zero_pos_delta", mf1)

            mf2 = copy.deepcopy(doc)
            mf2["v2_prospective_conditional"]["confirmation_arms"][0]["h1_AB_mean_aligned_bp"] = 0
            _assert_rejected("mF2_h1_zero_h4_pos", mf2)

            mf3 = copy.deepcopy(doc)
            mf3["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AB_ville_mt"] = 999
            _assert_rejected("mF3_ville_999_all16", mf3)

            mf4 = copy.deepcopy(doc)
            mf4["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AB_paired_p_raw"] = "3/4001"
            _assert_rejected("mF4_p_3_over_4001_all16", mf4)

            mf5 = copy.deepcopy(doc)
            mf5["v2_prospective_conditional"]["confirmation_arms"][4]["h1_AB_paired_p_raw"] = "1/4001\n"
            _assert_rejected("mF5_p_trailing_newline", mf5)

            mf6 = copy.deepcopy(doc)
            mf6["v2_prospective_conditional"]["confirmation_arms"][4]["conf_verdict_nominal"] = "KILLED_PROSPECTIVE_STEERING_NULL"
            _assert_rejected("mF6_nominal_contradicts_bonf", mf6)

            mf7 = copy.deepcopy(doc)
            mf7["v1_scoped_nogo"]["confirmation_arms"][1]["h1_AA_mean_delta_bp"] = 9999
            _assert_rejected("mF7_v1_dup_diag", mf7)

            mf8 = copy.deepcopy(doc)
            mf8["v2_prospective_conditional"]["statistical_gate"]["comparator"] = "superior_to_raw"
            _assert_rejected("mF8_comparator", mf8)

            mf9 = copy.deepcopy(doc)
            mf9["v2_prospective_conditional"]["normalized_panel_summary"]["mid_all_tok_inj"]["h1_cleared"] = False
            _assert_rejected("mF9_bool_panel_summary", mf9)

            # Positive opt-out contract test: re-formatted / key-reordered / arm-reordered JSON
            # with identical values FAILS verify_sha256=True and PASSES verify_sha256=False!
            reordered = copy.deepcopy(doc)
            reordered["v1_scoped_nogo"]["confirmation_arms"].reverse()
            reordered["v2_prospective_conditional"]["confirmation_arms"].reverse()
            p_reord = tdp / "reordered_identical.json"
            p_reord.write_text(json.dumps(reordered, sort_keys=True, separators=(",", ":")), encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_prospective_v1_v2_addendum(p_reord, verify_sha256=True)
            aud_optout = audit_prospective_v1_v2_addendum(p_reord, verify_sha256=False)
            self.assertFalse(aud_optout["sha256_verified"])
            self.assertEqual(aud_optout["v2_prospective_conditional"]["survivors_count"], 4)
            loaded_optout, _ = load_pdk_dark_07_addendum(p_reord, verify_sha256=False)
            self.assertEqual(loaded_optout["schema"], doc["schema"])


if __name__ == "__main__":
    unittest.main()
