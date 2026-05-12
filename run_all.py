#!/usr/bin/env python3
"""
run_all.py - Orchestrator for the complete experiment pipeline.

Execution order:
1. Preprocess data (extract circuit profiles from telemetry)
2. Train battery degradation model
3. Run Dynamic Programming baseline
4. Run optimization (NSGA-II -> BO -> SAC) on all circuits
5. Evaluate all configurations (30 seeds x 4 circuits x 5 configs)
6. Generate figures from real results
7. Produce aggregated_results.json

Author: Andrei Garcia Cuadra
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from copy import deepcopy

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# Configure logging
log_file = SCRIPT_DIR / "logs" / f"experiment_{datetime.now():%Y%m%d_%H%M%S}.log"
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="w"),
    ],
)
log = logging.getLogger(__name__)


def main():
    t_total_start = time.time()
    log.info("=" * 70)
    log.info("HYBRID EMS OPTIMIZATION - FULL EXPERIMENT PIPELINE")
    log.info("=" * 70)
    log.info(f"Start time: {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"Script dir: {SCRIPT_DIR}")

    # Load config
    with open(SCRIPT_DIR / "config.json") as f:
        config = json.load(f)

    log.info(f"Experiment: {config['experiment_name']}")
    log.info(f"Seeds: {len(config['random_seeds'])} seeds")
    log.info(f"Circuits: {list(config['circuits'].keys())}")

    # ================================================================
    # Phase 1: Battery Model Training
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 1: Battery Model Training and Validation")
    log.info("=" * 70)

    t1 = time.time()
    from train import run_training
    battery_results = run_training(config, seed=42)
    t1_elapsed = time.time() - t1
    log.info(f"Phase 1 completed in {t1_elapsed:.1f}s")
    log.info(f"  SOH RMSE: {battery_results['degradation_metrics']['mean_soh_rmse_pct']:.4f}%")
    log.info(f"  SOC RMSE: {battery_results['soc_metrics']['soc_rmse_pct']:.4f}%")

    # ================================================================
    # Phase 2: Full Evaluation (all configs x all circuits x 30 seeds)
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 2: Full Evaluation Pipeline")
    log.info("=" * 70)

    t2 = time.time()
    from evaluate import evaluate_all_configurations, aggregate_results, save_results

    def progress_cb(current, total, circuit, seed):
        pct = current / total * 100
        log.info(f"  Progress: {current}/{total} ({pct:.0f}%) - "
                 f"{circuit} seed={seed}")

    all_results = evaluate_all_configurations(config, progress_callback=progress_cb)
    t2_elapsed = time.time() - t2
    log.info(f"Phase 2 completed in {t2_elapsed:.1f}s")

    # ================================================================
    # Phase 3: Aggregate Results
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 3: Results Aggregation")
    log.info("=" * 70)

    t3 = time.time()
    aggregated = aggregate_results(all_results, config)

    # Add battery results
    battery_summary = {
        "soc_rmse_pct": battery_results["soc_metrics"]["soc_rmse_pct"],
        "soc_r2": battery_results["soc_metrics"]["soc_r2"],
        "soh_rmse_pct": battery_results["degradation_metrics"]["mean_soh_rmse_pct"],
        "soh_r2": battery_results["degradation_metrics"]["mean_r2"],
        "per_battery": {
            k: {"soh_rmse_pct": v["soh_rmse_pct"], "r2": v["r2"]}
            for k, v in battery_results["degradation_metrics"]["per_battery"].items()
        },
    }

    # Add timing
    aggregated["timing"] = {
        "battery_training_s": t1_elapsed,
        "evaluation_s": t2_elapsed,
    }

    # Save results
    agg_path = save_results(all_results, aggregated, battery_summary, config)
    t3_elapsed = time.time() - t3
    log.info(f"Phase 3 completed in {t3_elapsed:.1f}s")

    # ================================================================
    # Phase 4: Generate Figures
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 4: Figure Generation")
    log.info("=" * 70)

    t4 = time.time()
    from generate_figures import generate_all_figures
    n_figs = generate_all_figures(str(agg_path))
    t4_elapsed = time.time() - t4
    log.info(f"Phase 4 completed in {t4_elapsed:.1f}s, {n_figs} figures generated")

    # ================================================================
    # Summary
    # ================================================================
    t_total = time.time() - t_total_start

    log.info("\n" + "=" * 70)
    log.info("EXPERIMENT COMPLETE")
    log.info("=" * 70)
    log.info(f"Total time: {t_total:.1f}s ({t_total/60:.1f} min)")
    log.info(f"")
    log.info(f"Key Results:")
    log.info(f"  Avg lap time improvement: {aggregated['average_improvement_pct']:.2f}% "
             f"+/- {aggregated['average_improvement_std']:.2f}%")
    log.info(f"  Fuel savings vs baseline: {aggregated['fuel_savings_pct']['mean']:.2f}% "
             f"+/- {aggregated['fuel_savings_pct']['std']:.2f}%")
    log.info(f"  Gap to DP optimal: {aggregated['dp_comparison']['fuel_gap_pct']['mean']:.2f}% "
             f"+/- {aggregated['dp_comparison']['fuel_gap_pct']['std']:.2f}%")
    log.info(f"  SOC RMSE: {battery_summary['soc_rmse_pct']:.4f}%")
    log.info(f"  SOH RMSE: {battery_summary['soh_rmse_pct']:.4f}%")
    log.info(f"  Wheelie reduction: {aggregated['stability']['wheelie_reduction_pct']:.1f}%")
    log.info(f"")
    log.info(f"Ablation (MotorLand Aragon):")
    for cfg_name, data in aggregated.get("ablation", {}).items():
        log.info(f"  {cfg_name}: lap={data['lap_time_improvement_pct']['mean']:.2f}%, "
                 f"fuel={data['fuel_savings_pct']['mean']:.2f}%, "
                 f"DP gap={data['gap_to_dp_pct']['mean']:.2f}%")
    log.info(f"")
    log.info(f"Results saved to: {agg_path}")
    log.info(f"Log saved to: {log_file}")

    return aggregated, battery_summary


if __name__ == "__main__":
    main()
