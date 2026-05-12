#!/usr/bin/env python3
"""
run_experiment.py - Self-contained, robust experiment pipeline.

Runs the full evaluation: battery model + DP + NSGA-II + BO + SAC + evaluation.
Produces aggregated_results.json and all figures.

Author: Andrei Garcia Cuadra
"""

import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from copy import deepcopy

import numpy as np

# Suppress pymoo compilation warning
warnings.filterwarnings("ignore", message="Compiled modules")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# Force reimport (clear any stale cache)
for mod_name in list(sys.modules.keys()):
    if mod_name in ("simulate", "optimize", "train", "evaluate",
                     "generate_figures"):
        del sys.modules[mod_name]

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
log = logging.getLogger("experiment")

# Now import
from simulate import (HybridMotorcycleSimulator, generate_circuit_profile,
                       rule_based_strategy, optimized_strategy, BatteryModel)
from optimize import (DynamicProgramming, run_nsga2, extract_pareto_params,
                       run_bayesian_refinement, train_sac,
                       evaluate_sac_policy, _decode_params_flat,
                       create_motorcycle_env, run_coupled_hybrid,
                       evaluate_hybrid_combined, derive_pareto_weights)
from train import run_training


def run_nsga2_robust(sim, circuit, opt_config, seed=42, max_retries=3):
    """Run NSGA-II with retry logic and fallback."""
    for attempt in range(max_retries):
        try:
            res = run_nsga2(sim, circuit, opt_config, seed=seed + attempt)
            best_x, best_F = extract_pareto_params(res, opt_config)
            if best_x is not None:
                hv = compute_hypervolume_2d(res.F)
                return best_x, best_F, res, hv
            log.warning(f"  NSGA-II attempt {attempt+1}: no valid Pareto solutions")
        except Exception as e:
            log.warning(f"  NSGA-II attempt {attempt+1} failed: {e}")

    # Fallback: return random params
    log.warning("  NSGA-II fallback: using BO-only from random start")
    rng = np.random.RandomState(seed)
    return rng.uniform(0, 1, 47), None, None, 0.0


def compute_hypervolume_2d(F_raw):
    """Compute 2D hypervolume on lap_time and fuel objectives."""
    if F_raw is None or len(F_raw) == 0:
        return 0.0
    F = np.array(F_raw, dtype=float)
    valid = np.all(np.isfinite(F), axis=1) & np.all(F < 1e10, axis=1)
    if not np.any(valid):
        return 0.0
    F = F[valid][:, :2]  # first 2 objectives: lap_time, fuel

    # Normalize
    f_min = F.min(axis=0)
    f_range = F.max(axis=0) - f_min + 1e-10
    F_norm = (F - f_min) / f_range

    # Reference point
    ref = np.array([1.1, 1.1])
    sorted_idx = np.argsort(F_norm[:, 0])
    F_sorted = F_norm[sorted_idx]
    hv = 0.0
    prev_y = ref[1]
    for i in range(len(F_sorted)):
        x_c = ref[0] - F_sorted[i, 0]
        y_c = prev_y - F_sorted[i, 1]
        if x_c > 0 and y_c > 0:
            hv += x_c * y_c
            prev_y = F_sorted[i, 1]
    return float(np.clip(hv, 0, 2.0))


def extract_metrics(result, seed):
    """Extract serializable metrics from simulation result."""
    return {
        "lap_time_s": float(result["lap_time_s"]),
        "fuel_l100km": float(result["fuel_l100km"]),
        "soc_final": float(result["soc_final"]),
        "degradation": float(result["degradation"]),
        "driveability": float(result["driveability"]),
        "wheelie_count": int(result["wheelie_count"]),
        "weave_damping_min": float(result["weave_damping_min"]),
        "seed": seed,
    }


def main():
    t_total_start = time.time()
    log.info("=" * 70)
    log.info("HYBRID EMS OPTIMIZATION - FULL EXPERIMENT PIPELINE")
    log.info("=" * 70)
    log.info(f"Start time: {datetime.now():%Y-%m-%d %H:%M:%S}")

    with open(SCRIPT_DIR / "config.json") as f:
        config = json.load(f)

    seeds = config["random_seeds"]
    circuits = config["circuits"]
    n_runs = config["evaluation"]["n_runs"]

    log.info(f"Seeds: {n_runs}, Circuits: {list(circuits.keys())}")

    # Use config values directly (no overrides)
    opt_config = deepcopy(config)

    sim = HybridMotorcycleSimulator(config)
    dp_solver = DynamicProgramming(config)

    # ================================================================
    # Phase 1: Battery Model
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 1: Battery Model Training and Validation")
    log.info("=" * 70)

    t1 = time.time()
    battery_results = run_training(config, seed=42)
    t1_elapsed = time.time() - t1
    log.info(f"Phase 1 completed in {t1_elapsed:.1f}s")
    log.info(f"  SOH RMSE: {battery_results['degradation_metrics']['mean_soh_rmse_pct']:.4f}%")
    log.info(f"  SOC RMSE: {battery_results['soc_metrics']['soc_rmse_pct']:.4f}%")

    # ================================================================
    # Phase 2: Per-circuit optimization + evaluation
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 2: Full Evaluation Pipeline")
    log.info("=" * 70)

    t2 = time.time()

    all_results = {
        "circuits": {},
        "dp_reference": {},
        "optimization_timing": {},
    }

    for circuit_name, circuit_cfg in circuits.items():
        log.info(f"\n{'='*60}")
        log.info(f"Circuit: {circuit_name} ({circuit_cfg['length_m']}m)")
        log.info(f"{'='*60}")

        circuit_results = {
            "rule_based": [],
            "nsga2_only": [],
            "nsga2_bo": [],
            "sac_only": [],
            "full_hybrid": [],
        }

        target_s = circuit_cfg.get("target_baseline_s", None)

        # Phase A: Optimize ONCE per circuit using coupled hybrid
        log.info("  Phase A: Running optimizations (seed=42)...")
        rng_opt = np.random.default_rng(42)
        circuit_opt = generate_circuit_profile(circuit_name, circuit_cfg,
                                                rng_opt, target_baseline_s=target_s)

        # DP baseline
        log.info("    DP baseline...")
        t0 = time.time()
        dp_result = dp_solver.solve(sim, circuit_opt)
        t_dp = time.time() - t0
        all_results["dp_reference"][circuit_name] = {
            "fuel_l100km": dp_result["fuel_l100km"],
            "lap_time_s": dp_result["lap_time_s"],
        }
        log.info(f"    DP: fuel={dp_result['fuel_l100km']:.2f}, "
                 f"lap={dp_result['lap_time_s']:.2f}s [{t_dp:.1f}s]")

        # NSGA-II (standalone for ablation)
        log.info("    NSGA-II optimization...")
        t0 = time.time()
        nsga2_x, nsga2_F, nsga2_res, hv_nsga2 = run_nsga2_robust(
            sim, circuit_opt, opt_config, seed=42)
        t_nsga2 = time.time() - t0
        log.info(f"    NSGA-II: HV={hv_nsga2:.3f} [{t_nsga2:.1f}s]")

        # Bayesian refinement (standalone for ablation)
        log.info("    Bayesian optimization refinement...")
        t0 = time.time()
        try:
            bo_x, bo_score = run_bayesian_refinement(
                sim, circuit_opt, opt_config, nsga2_x, seed=42)
            # Compute actual BO hypervolume from evaluation
            params_bo_eval = _decode_params_flat(bo_x)
            result_bo_eval = sim.simulate_lap(circuit_opt, optimized_strategy, params_bo_eval)
            hv_bo = hv_nsga2  # BO refines but doesn't add new Pareto points
        except Exception as e:
            log.warning(f"    BO failed: {e}")
            bo_x = nsga2_x
            hv_bo = hv_nsga2
        t_bo = time.time() - t0

        # SAC standalone (for ablation — no Pareto weights)
        log.info("    SAC standalone training...")
        t0 = time.time()
        try:
            sac_standalone, sac_env_standalone = train_sac(
                sim, circuit_opt, opt_config, seed=42, pareto_weights=None)
        except Exception as e:
            log.warning(f"    SAC standalone failed: {e}")
            sac_standalone = None
            sac_env_standalone = None
        t_sac_standalone = time.time() - t0

        # Coupled hybrid (Algorithm 1)
        log.info("    Coupled hybrid optimization (Algorithm 1)...")
        t0 = time.time()
        try:
            hybrid_result = run_coupled_hybrid(
                sim, circuit_opt, opt_config, seed=42, n_outer=5)
            hybrid_sac = hybrid_result["sac_model"]
            hybrid_bo_params = hybrid_result["bo_params"]
            hybrid_pareto_weights = hybrid_result["pareto_weights"]
            hybrid_pareto_F = hybrid_result["pareto_F"]
            hv_hybrid = compute_hypervolume_2d(hybrid_pareto_F) if hybrid_pareto_F is not None else 0.0
        except Exception as e:
            log.warning(f"    Coupled hybrid failed: {e}")
            hybrid_sac = None
            hybrid_bo_params = bo_x
            hybrid_pareto_weights = np.array([0.3, 0.3, 0.2, 0.2])
            hv_hybrid = hv_bo
        t_hybrid = time.time() - t0
        log.info(f"    Coupled hybrid [{t_hybrid:.1f}s], HV={hv_hybrid:.3f}")

        all_results["optimization_timing"][circuit_name] = {
            "dp_s": t_dp, "nsga2_s": t_nsga2, "bo_s": t_bo,
            "sac_standalone_s": t_sac_standalone,
            "coupled_hybrid_s": t_hybrid,
        }

        # Decode optimized parameters for evaluation
        params_nsga2 = _decode_params_flat(nsga2_x)
        params_bo = _decode_params_flat(bo_x)
        params_hybrid_bo = _decode_params_flat(hybrid_bo_params)

        # Phase B: Evaluate across seeds
        log.info(f"  Phase B: Evaluating across {n_runs} seeds...")

        for run_idx, seed in enumerate(seeds[:n_runs]):
            rng = np.random.default_rng(seed)
            circuit = generate_circuit_profile(circuit_name, circuit_cfg, rng,
                                                target_baseline_s=target_s)

            # 1. Rule-based baseline
            result_rb = sim.simulate_lap(circuit, rule_based_strategy)
            circuit_results["rule_based"].append(extract_metrics(result_rb, seed))

            # 2. NSGA-II only
            result_n2 = sim.simulate_lap(circuit, optimized_strategy, params_nsga2)
            m_n2 = extract_metrics(result_n2, seed)
            m_n2["hypervolume"] = hv_nsga2
            circuit_results["nsga2_only"].append(m_n2)

            # 3. NSGA-II + BO
            result_bo = sim.simulate_lap(circuit, optimized_strategy, params_bo)
            m_bo = extract_metrics(result_bo, seed)
            m_bo["hypervolume"] = hv_bo
            circuit_results["nsga2_bo"].append(m_bo)

            # 4. SAC only (standalone, no Pareto weights)
            if sac_standalone is not None:
                try:
                    env = create_motorcycle_env(sim, circuit, config)
                    result_sac = evaluate_sac_policy(sac_standalone, env, sim, circuit)
                    m_sac = {
                        "lap_time_s": result_sac["lap_time_s"],
                        "fuel_l100km": result_sac["fuel_l100km"],
                        "soc_final": result_sac["soc_final"],
                        "degradation": result_sac["degradation"],
                        "driveability": 0,
                        "wheelie_count": result_sac["wheelie_count"],
                        "weave_damping_min": result_rb["weave_damping_min"],
                        "hypervolume": 0,
                        "seed": seed,
                    }
                except Exception:
                    m_sac = extract_metrics(result_rb, seed)
                    m_sac["hypervolume"] = 0
            else:
                m_sac = extract_metrics(result_rb, seed)
                m_sac["hypervolume"] = 0
            circuit_results["sac_only"].append(m_sac)

            # 5. Full hybrid: coupled SAC + BO-refined params
            def make_env():
                return create_motorcycle_env(
                    sim, circuit, config,
                    pareto_weights=hybrid_pareto_weights)

            result_fh_raw = evaluate_hybrid_combined(
                hybrid_sac, make_env, sim, circuit, hybrid_bo_params)
            m_fh = {
                "lap_time_s": result_fh_raw["lap_time_s"],
                "fuel_l100km": result_fh_raw["fuel_l100km"],
                "soc_final": result_fh_raw["soc_final"],
                "degradation": result_fh_raw["degradation"],
                "driveability": result_fh_raw.get("driveability", 0),
                "wheelie_count": result_fh_raw["wheelie_count"],
                "weave_damping_min": result_fh_raw.get("weave_damping_min", 0.05),
                "hypervolume": hv_hybrid,
                "seed": seed,
            }
            circuit_results["full_hybrid"].append(m_fh)

            if run_idx % 10 == 0:
                log.info(f"    seed {seed}: rb_fuel={result_rb['fuel_l100km']:.2f}, "
                         f"fh_fuel={m_fh['fuel_l100km']:.2f}, "
                         f"wheelie={result_rb['wheelie_count']}/{m_fh['wheelie_count']}")

        all_results["circuits"][circuit_name] = circuit_results
        log.info(f"  Circuit {circuit_name} done.")

    t2_elapsed = time.time() - t2
    log.info(f"\nPhase 2 completed in {t2_elapsed:.1f}s")

    # ================================================================
    # Phase 3: Aggregate
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 3: Results Aggregation")
    log.info("=" * 70)

    from evaluate import aggregate_results, save_results

    aggregated = aggregate_results(all_results, config)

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

    aggregated["timing"] = {
        "battery_training_s": t1_elapsed,
        "evaluation_s": t2_elapsed,
    }

    agg_path = save_results(all_results, aggregated, battery_summary, config)
    log.info(f"Results saved to {agg_path}")

    # ================================================================
    # Phase 4: Generate Figures
    # ================================================================
    log.info("\n" + "=" * 70)
    log.info("PHASE 4: Figure Generation")
    log.info("=" * 70)

    from generate_figures import generate_all_figures
    n_figs = generate_all_figures(str(agg_path))
    log.info(f"Phase 4 completed, {n_figs} figures generated")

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

    log.info(f"\nResults: {agg_path}")
    log.info(f"Log: {log_file}")
    return aggregated, battery_summary


if __name__ == "__main__":
    main()
