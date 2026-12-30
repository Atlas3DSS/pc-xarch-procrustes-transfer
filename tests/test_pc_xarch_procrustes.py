"""Hostile S=0 verification suite for PC-XARCH-PROCRUSTES-TRANSFER standalone repository."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pc_xarch_procrustes import (
    DATA_SHA256_EXPECTED,
    ExplorationBudgetLedger,
    analyze_platos_compass_overlap,
    audit_xarch_corridor,
    compass_3pt_diphthong_decomposition,
    compass_steering_abstention_probe,
    load_w10_11m_v2_dataset,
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

        # Seam 3: Part B N=30 mixed vs N=60..300 global wins
        s3 = rep["caveat_seams_B"]["seam_3_part_b_anchor_budget_crossover"]
        self.assertLess(s3["30"]["global_minus_local_best"], 0.0)
        for nk in ("60", "120", "200", "300"):
            self.assertGreater(s3[nk]["global_minus_local_best"], 0.0)

    def test_02_platos_compass_overlap_and_exact_compat_parity(self) -> None:
        # Test stdlib mirror
        ov_compat = analyze_platos_compass_overlap()
        self.assertFalse(ov_compat["code_duplication_exists"])
        self.assertFalse(ov_compat["live_activation"])
        vm = ov_compat["verified_counterexample_match"]
        self.assertEqual(vm["unbounded_reason"], "secants_only")
        self.assertTrue(vm["unbounded_heading_withheld"])
        self.assertEqual(vm["curved_M4000_reason"], "zero_in_box")
        self.assertTrue(vm["curved_M4000_heading_withheld"])
        self.assertEqual(vm["diphthong_missing_mid_reason"], "missing_center")

        # If sibling public platos-compass checkout is present locally, verify EXACT output equality!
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

    def test_03_prospective_steering_synthetic_pass_kill_and_budget_cap(self) -> None:
        res = run_steering_synthetic_selftest()
        self.assertEqual(res["mode"], "SYNTHETIC_FIXTURE_ONLY")
        self.assertFalse(res["prospective_blind_confirmation"])
        self.assertFalse(res["live_activation"])
        self.assertEqual(res["checks_passed"], 5)
        self.assertEqual(res["cliff_verdict"], "SURVIVED_1STEP_WITH_MULTISTEP_CLIFF")
        self.assertEqual(res["raw_kill_verdict"], "KILLED_UNNORMALIZED_OR_LEAKY_RECIPIENT")
        self.assertEqual(res["shared_sensor_verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")
        self.assertEqual(res["single_gap_verdict"], "BLOCKED_INCOMPLETE_OR_SHARED_CONTROLS")

        # Hard compute cap enforcement
        cap_ledger = ExplorationBudgetLedger("cap_test", compute_cap=2, capability_question="Cap enforcement")
        self.assertTrue(cap_ledger.reserve("a1", 2))
        self.assertFalse(cap_ledger.reserve("a2", 1))
        self.assertEqual(cap_ledger.spent, 2)

    def test_04_prospective_diphthong_synthetic_pass_and_kills(self) -> None:
        res = run_diphthong_synthetic_selftest()
        self.assertEqual(res["mode"], "SYNTHETIC_FIXTURE_ONLY")
        self.assertFalse(res["prospective_blind_confirmation"])
        self.assertFalse(res["live_activation"])
        self.assertEqual(res["checks_passed"], 6)
        self.assertEqual(res["pass_verdict"], "SURVIVED_PROSPECTIVE_DIPHTHONG")
        self.assertEqual(res["m8_verdict"], "UNDERPOWERED_M_LT_16")
        self.assertEqual(res["budget_kill_verdict"], "KILLED_BUDGET_MISMATCH")
        self.assertEqual(res["reversal_kill_verdict"], "KILLED_BY_COMPARATOR")
        self.assertEqual(res["single_gap_verdict"], "BLOCKED_MISSING_COMPARATOR")
        self.assertEqual(res["shared_sensor_verdict"], "BLOCKED_SHARED_OR_DUPLICATED_SENSOR")

    def test_05_cli_exit_zero_and_zero_home_or_private_leaks(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "pc_xarch_procrustes.cli"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("PC-XARCH-PROCRUSTES-TRANSFER: T=21 F=7 U=2", proc.stdout)
        self.assertIn("PLATOS_COMPASS_OVERLAP: duplication=False", proc.stdout)
        self.assertIn("PROSPECTIVE_SYNTHETIC_SELFTEST", proc.stdout)

        forbidden = (
            "/ho" + "me/",
            "/mn" + "t/",
            "cantorian_" + "gym",
            "keys_" + "gym",
        )
        for p in ROOT.rglob("*"):
            if not p.is_file() or ".git" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden:
                self.assertNotIn(pat, txt, f"FORBIDDEN_TOKEN:{pat}:in:{p}")


if __name__ == "__main__":
    unittest.main()
