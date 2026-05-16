#!/usr/bin/env python3
"""Top-level driver for the UCIe reliability simulator.

Usage:
    python run_all.py               # runs tests + all experiments
    python run_all.py --quick       # smaller MC budgets for fast iteration
    python run_all.py --tests-only  # only run unit tests
    python run_all.py --figs-only   # skip tests, only generate figures
    python run_all.py --figure A    # run a single experiment (A-J, T)

For an interactive demo of the same content, run instead:
    streamlit run app.py
"""

from __future__ import annotations
import argparse
import importlib
import os
import sys
import time
import traceback

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)


EXPERIMENTS = {
    "A": ("experiments.fig_a_retry_vs_ber",        "Retry rate vs BER"),
    "B": ("experiments.fig_b_latency_vs_ber",      "Latency overhead vs BER"),
    "C": ("experiments.fig_c_lane_repair",         "Lane-repair survival"),
    "D": ("experiments.fig_d_undetected_error_bound", "Undetected-error bound"),
    "E": ("experiments.fig_e_thermal_drift",       "Thermal drift + recalibration"),
    "F": ("experiments.fig_f_multi_hop_residual", "Multi-hop residual (CXL.mem)"),
    "G": ("experiments.fig_g_replay_buffer_occupancy", "Replay-buffer dynamics"),
    "H": ("experiments.fig_h_correlated_defects",  "Correlated lane defects"),
    "I": ("experiments.fig_i_fec_pipeline",        "PCIe FEC-then-CRC pipeline"),
    "J": ("experiments.fig_j_compliance_ber",      "Compliance margin -> BER"),
    "T": ("experiments.table_ii_residual_error",   "Table II residual error per flit format"),
}

TESTS = [
    "tests.test_channel",
    "tests.test_analytical",
    "tests.test_lane_repair",
    "tests.test_fec",
    "tests.test_multi_hop",
    "tests.test_replay_buffer",
    "tests.test_correlated_defects",
    "tests.test_fec_and_compliance",
]


def run_tests() -> bool:
    """Execute every test_* function in every tests.test_* module.

    Returns True iff all tests pass.
    """
    print("=" * 60)
    print("Running unit tests")
    print("=" * 60)
    all_ok = True
    for mod_name in TESTS:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            print(f"[FAIL] could not import {mod_name}")
            traceback.print_exc()
            all_ok = False
            continue
        for attr in dir(mod):
            if attr.startswith("test_"):
                func = getattr(mod, attr)
                t0 = time.time()
                try:
                    func()
                    print(f"  [ok]   {mod_name}.{attr}  ({time.time()-t0:.2f}s)")
                except Exception:
                    print(f"  [FAIL] {mod_name}.{attr}")
                    traceback.print_exc()
                    all_ok = False
    print("=" * 60)
    print(f"Tests {'PASSED' if all_ok else 'FAILED'}")
    print("=" * 60)
    return all_ok


def run_experiment(key: str) -> None:
    mod_name, label = EXPERIMENTS[key]
    print(f"\n--- [{key}] {label} ({mod_name}) ---")
    t0 = time.time()
    mod = importlib.import_module(mod_name)
    mod.run()
    print(f"--- [{key}] done in {time.time()-t0:.1f}s ---")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests-only", action="store_true",
                        help="run only the unit tests, no experiments")
    parser.add_argument("--figs-only", action="store_true",
                        help="run only the experiments, no tests")
    parser.add_argument("--quick", action="store_true",
                        help="not yet wired: placeholder for smaller MC budgets")
    parser.add_argument("--figure", choices=list(EXPERIMENTS.keys()),
                        help="run a single experiment by letter")
    args = parser.parse_args()

    if not args.figs_only:
        ok = run_tests()
        if args.tests_only:
            sys.exit(0 if ok else 1)
        if not ok:
            print("Tests failed; aborting experiments.  Use --figs-only to override.")
            sys.exit(1)

    if args.figure:
        run_experiment(args.figure)
    else:
        for key in EXPERIMENTS:
            try:
                run_experiment(key)
            except Exception:
                print(f"Experiment {key} crashed:")
                traceback.print_exc()


if __name__ == "__main__":
    main()
