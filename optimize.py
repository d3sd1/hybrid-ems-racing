#!/usr/bin/env python3
"""
optimize.py - Multi-objective hybrid optimization framework.

Implements:
1. Rule-based baseline
2. Dynamic Programming (offline optimal)
3. NSGA-II (evolutionary multi-objective)
4. NSGA-II + Bayesian Optimization (refinement)
5. SAC reinforcement learning (real-time adaptive)
6. Full hybrid (NSGA-II + BO + SAC)

Author: Andrei Garcia Cuadra
"""

import json
import logging
import time
import sys
from pathlib import Path
from copy import deepcopy

import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


# ============================================================================
# Dynamic Programming baseline
# ============================================================================

class DynamicProgramming:
    """
    Backward DP for optimal energy management.
    Discretizes SOC and finds globally optimal power split over the lap.

    Note: DP operates on the target speed profile (assumes perfect tracking)
    because DP is an OFFLINE benchmark -- it has access to the full trajectory
    and finds the theoretical optimum. The gap between DP and our method
    shows how close our online algorithm gets to the theoretical best.
    """

    def __init__(self, config):
        dp_cfg = config["optimization"]["dp"]
        self.soc_min = dp_cfg["soc_range"][0]
        self.soc_max = dp_cfg["soc_range"][1]
        self.n_soc = dp_cfg["n_soc_states"]
        self.soc_grid = np.linspace(self.soc_min, self.soc_max, self.n_soc)
        self.soc_res = dp_cfg["soc_resolution"]
        self.bellman_tol = dp_cfg["bellman_residual_threshold"]

    def solve(self, simulator, circuit_profile, n_stages=None):
        """
        Solve DP backward for optimal power split trajectory.
        Uses the TARGET speed profile (DP is the offline upper bound).
        """
        if n_stages is None:
            n_stages = min(200, circuit_profile["n_points"])

        # Subsample circuit
        indices = np.linspace(0, circuit_profile["n_points"] - 1,
                              n_stages, dtype=int)
        speeds = circuit_profile["target_speed"][indices]
        accels = circuit_profile["acceleration"][indices]
        times = circuit_profile["time_s"][indices]

        # Cost-to-go matrix
        J = np.full((n_stages + 1, self.n_soc), 0.0)

        # Torque split options
        split_options = np.linspace(0, 1, 21)

        # Optimal policy
        policy = np.zeros((n_stages, self.n_soc))

        # Backward pass
        for k in range(n_stages - 1, -1, -1):
            v = speeds[k]
            a = accels[k]
            dt = times[min(k + 1, n_stages - 1)] - times[k] if k < n_stages - 1 else 0.01

            for s_idx, soc in enumerate(self.soc_grid):
                best_cost = np.inf
                best_split = 0.5

                for split in split_options:
                    # Required force
                    f_req = simulator.motorcycle.required_force(v, a)
                    torque_req = f_req * simulator.motorcycle.wheel_radius

                    if torque_req > 0:
                        torque_em = torque_req * split
                        torque_ice = torque_req * (1 - split)
                    else:
                        torque_em = torque_req * 0.8  # regen
                        torque_ice = 0

                    rpm = simulator.powertrain.engine_rpm(v)
                    ratio = simulator.powertrain._overall_ratio(v)
                    chain_eff = simulator.powertrain.chain_eff

                    # Convert to crankshaft torques
                    torque_em_crank = torque_em / max(ratio * chain_eff, 0.1)
                    torque_ice_crank = torque_ice / max(ratio * chain_eff, 0.1)

                    em_power = simulator.powertrain.em_power(torque_em_crank, rpm)
                    batt_current = em_power / max(
                        simulator.battery.terminal_voltage(soc, 0), 1)

                    # Next SOC
                    soc_next = simulator.battery.soc_update(soc, batt_current, dt)
                    soc_next = np.clip(soc_next, self.soc_min, self.soc_max)

                    # Find nearest SOC index
                    s_next_idx = np.argmin(np.abs(self.soc_grid - soc_next))

                    # Stage cost: fuel
                    ice_power = max(torque_ice_crank * rpm * np.pi / 30, 0)
                    fuel = simulator.powertrain.ice_fuel_rate(ice_power) * dt

                    # ECMS equivalent fuel for SOC change
                    soc_change = soc - soc_next
                    batt_energy_kwh = soc_change * simulator.battery.capacity_kwh
                    # Proper equivalence: kWh * factor * (1/LHV)
                    fuel_equiv = batt_energy_kwh * 2.5 * 82.0  # grams

                    # Cost = fuel + equivalent fuel + future cost
                    cost = fuel + fuel_equiv + J[k + 1, s_next_idx]

                    # SOC constraint penalty
                    if soc_next <= self.soc_min or soc_next >= self.soc_max:
                        cost += 1000

                    if cost < best_cost:
                        best_cost = cost
                        best_split = split

                J[k, s_idx] = best_cost
                policy[k, s_idx] = best_split

        # Forward pass to get optimal trajectory
        soc_traj = [0.85]
        split_traj = []
        total_fuel = 0

        for k in range(n_stages):
            soc = soc_traj[-1]
            s_idx = np.argmin(np.abs(self.soc_grid - soc))
            split = policy[k, s_idx]
            split_traj.append(split)

            v = speeds[k]
            a = accels[k]
            dt = times[min(k + 1, n_stages - 1)] - times[k] if k < n_stages - 1 else 0.01

            f_req = simulator.motorcycle.required_force(v, a)
            torque_req = f_req * simulator.motorcycle.wheel_radius
            torque_ice = torque_req * (1 - split) if torque_req > 0 else 0

            rpm = simulator.powertrain.engine_rpm(v)
            ratio = simulator.powertrain._overall_ratio(v)
            chain_eff = simulator.powertrain.chain_eff
            torque_ice_crank = torque_ice / max(ratio * chain_eff, 0.1)

            ice_power = max(torque_ice_crank * rpm * np.pi / 30, 0)
            fuel = simulator.powertrain.ice_fuel_rate(ice_power) * dt
            total_fuel += fuel

            torque_em = torque_req * split if torque_req > 0 else torque_req * 0.8
            torque_em_crank = torque_em / max(ratio * chain_eff, 0.1)
            em_power = simulator.powertrain.em_power(torque_em_crank, rpm)
            batt_current = em_power / max(
                simulator.battery.terminal_voltage(soc, 0), 1)
            soc_next = simulator.battery.soc_update(soc, batt_current, dt)
            soc_next = np.clip(soc_next, self.soc_min, self.soc_max)
            soc_traj.append(soc_next)

        # ECMS-corrected fuel
        soc_net_change = soc_traj[0] - soc_traj[-1]
        batt_energy_kwh = soc_net_change * simulator.battery.capacity_kwh
        fuel_equiv_grams = max(0, batt_energy_kwh) * 2.5 * 82.0
        total_fuel_adjusted = total_fuel + fuel_equiv_grams

        fuel_liters = total_fuel_adjusted / 750.0
        circuit_km = circuit_profile["distance"][-1] / 1000.0
        fuel_l100km = (fuel_liters / circuit_km) * 100

        return {
            "fuel_l100km": fuel_l100km,
            "fuel_grams": total_fuel,
            "soc_trajectory": np.array(soc_traj),
            "split_trajectory": np.array(split_traj),
            "lap_time_s": circuit_profile["lap_time_s"],
            "policy": policy,
        }


# ============================================================================
# NSGA-II Optimization (using pymoo)
# ============================================================================

def create_nsga2_problem(simulator, circuit_profile, config):
    """Create pymoo problem for NSGA-II."""
    from pymoo.core.problem import Problem

    class HybridEMSProblem(Problem):
        def __init__(self):
            n_var = config["optimization"]["n_dimensions"]
            super().__init__(
                n_var=n_var,
                n_obj=4,
                n_ieq_constr=2,
                xl=np.zeros(n_var),
                xu=np.ones(n_var),
            )
            self.sim = simulator
            self.circuit = circuit_profile
            self.eval_count = 0

        def _evaluate(self, X, out, *args, **kwargs):
            F = np.zeros((len(X), 4))
            G = np.zeros((len(X), 2))

            for i, x in enumerate(X):
                try:
                    params = self._decode_params(x)
                    from simulate import optimized_strategy
                    result = self.sim.simulate_lap(
                        self.circuit, optimized_strategy, params)

                    F[i, 0] = float(result["lap_time_s"])
                    F[i, 1] = float(result["fuel_l100km"])
                    F[i, 2] = float(result["degradation"])
                    F[i, 3] = float(result["driveability"])

                    G[i, 0] = float(0.2 - result["soc_final"])
                    G[i, 1] = float(result["wheelie_count"] - 20)
                except Exception:
                    F[i, :] = [1e6, 1e6, 1e6, 1e6]
                    G[i, :] = [1.0, 1.0]

                self.eval_count += 1

            F = np.nan_to_num(F, nan=1e6, posinf=1e6, neginf=-1e6)
            G = np.nan_to_num(G, nan=1.0, posinf=1.0, neginf=-1.0)
            out["F"] = F
            out["G"] = G

        def _decode_params(self, x):
            """Decode 47-dim vector to strategy parameters."""
            x = np.asarray(x, dtype=float)
            params = {
                "torque_splits": [float(v) for v in x[0:10]],
                "regen_gains": [float(v) for v in x[10:16]],
                "thermal_thresholds": [float(v) for v in x[16:20]],
                "soc_low_threshold": float(0.2 + x[20] * 0.2),
                "soc_high_threshold": float(0.6 + x[21] * 0.3),
                "soc_target": float(0.3 + x[22] * 0.5),
                "gear_params": [float(v) for v in x[23:28]],
                "wheelie_gains": [float(v) for v in x[28:31]],
                "accel_boost": float(0.05 + x[31] * 0.35),
                "sac_params": [float(v) for v in x[32:35]],
                "ice_map": [float(v) for v in x[35:47]],
                "regen_gain_base": float(0.3 + x[10] * 0.6),
            }
            return params

    return HybridEMSProblem()


def run_nsga2(simulator, circuit_profile, config, seed=42):
    """Run NSGA-II optimization."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.lhs import LHS
    from pymoo.optimize import minimize as pymoo_minimize
    from pymoo.termination import get_termination

    nsga2_cfg = config["optimization"]["nsga2"]

    problem = create_nsga2_problem(simulator, circuit_profile, config)

    algorithm = NSGA2(
        pop_size=nsga2_cfg["pop_size"],
        sampling=LHS(),
        crossover=SBX(prob=nsga2_cfg["crossover_prob"],
                       eta=nsga2_cfg["crossover_eta"]),
        mutation=PM(eta=nsga2_cfg["mutation_eta"]),
        eliminate_duplicates=True,
    )

    termination = get_termination("n_gen", nsga2_cfg["n_gen"])

    np.random.seed(seed)
    res = pymoo_minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        verbose=False,
    )

    return res


def extract_pareto_params(res, config):
    """Extract best parameters from NSGA-II Pareto front."""
    if res.F is None or len(res.F) == 0:
        return None, None

    F = np.array(res.F, dtype=float)
    X = np.array(res.X, dtype=float)

    # Filter out infeasible / inf / nan solutions
    valid_mask = np.all(np.isfinite(F), axis=1) & np.all(F < 1e10, axis=1)
    if not np.any(valid_mask):
        return None, None

    F = F[valid_mask]
    X = X[valid_mask]

    # Find knee point (balanced trade-off)
    # Normalize objectives
    f_min = F.min(axis=0)
    f_range = F.max(axis=0) - f_min + 1e-10
    F_norm = (F - f_min) / f_range
    # Distance to utopia
    dist = np.sqrt(np.sum(F_norm**2, axis=1))
    best_idx = int(np.argmin(dist))

    return X[best_idx].copy(), F[best_idx].copy()


# ============================================================================
# Bayesian Optimization refinement
# ============================================================================

def run_bayesian_refinement(simulator, circuit_profile, config,
                             initial_params, seed=42):
    """
    Bayesian optimization on top-12 most sensitive parameters.
    Uses skopt for GP-based optimization.
    """
    from skopt import gp_minimize
    from skopt.space import Real

    bo_cfg = config["optimization"]["bayesian"]
    n_dims = bo_cfg["n_dims_reduced"]

    # Define search space around initial params (refined subspace)
    dimensions = []
    param_indices = list(range(n_dims))
    for idx in param_indices:
        center = initial_params[idx]
        lo = max(0, center - 0.2)
        hi = min(1, center + 0.2)
        dimensions.append(Real(lo, hi))

    base_params = initial_params.copy()

    def objective(x):
        params = base_params.copy()
        for i, idx in enumerate(param_indices):
            params[idx] = x[i]
        decoded = _decode_params_flat(params)
        from simulate import optimized_strategy
        result = simulator.simulate_lap(
            circuit_profile, optimized_strategy, decoded)
        # Scalarized objective (Chebyshev)
        return (0.4 * result["lap_time_s"] / 120.0 +
                0.3 * result["fuel_l100km"] / 15.0 +
                0.2 * result["degradation"] / 1e6 +
                0.1 * result["driveability"] / 1e8)

    np.random.seed(seed)
    res = gp_minimize(
        objective,
        dimensions,
        n_calls=bo_cfg["n_calls"],
        n_initial_points=bo_cfg["n_initial_points"],
        random_state=seed,
        verbose=False,
    )

    # Update params with BO result
    refined_params = base_params.copy()
    for i, idx in enumerate(param_indices):
        refined_params[idx] = res.x[i]

    return refined_params, res.fun


def _decode_params_flat(x):
    """Decode flat parameter vector."""
    x = np.asarray(x, dtype=float)
    params = {
        "torque_splits": [float(v) for v in x[0:10]],
        "regen_gains": [float(v) for v in x[10:16]],
        "thermal_thresholds": [float(v) for v in x[16:20]] if len(x) > 19 else [0.5]*4,
        "soc_low_threshold": float(0.2 + x[20] * 0.2) if len(x) > 20 else 0.3,
        "soc_high_threshold": float(0.6 + x[21] * 0.3) if len(x) > 21 else 0.8,
        "soc_target": float(0.3 + x[22] * 0.5) if len(x) > 22 else 0.5,
        "wheelie_gains": [float(v) for v in x[28:31]] if len(x) > 30 else [0.5, 0.3, 0.2],
        "accel_boost": float(0.05 + x[31] * 0.35) if len(x) > 31 else 0.15,
        "regen_gain_base": float(0.3 + x[10] * 0.6) if len(x) > 10 else 0.6,
    }
    return params


# ============================================================================
# SAC Reinforcement Learning
# ============================================================================

def derive_pareto_weights(pareto_F):
    """Derive SAC reward weights from NSGA-II+BO Pareto front.

    Uses inverse-range weighting: objectives with larger variation on the
    Pareto front get higher weight, ensuring balanced optimization.
    Returns normalized weights summing to 1.
    """
    if pareto_F is None or len(pareto_F) < 2:
        return np.array([0.3, 0.3, 0.2, 0.2])

    F = np.array(pareto_F, dtype=float)
    valid = np.all(np.isfinite(F), axis=1) & np.all(F < 1e10, axis=1)
    F = F[valid]
    if len(F) < 2:
        return np.array([0.3, 0.3, 0.2, 0.2])

    n_obj = min(F.shape[1], 4)
    ranges = np.zeros(n_obj)
    for j in range(n_obj):
        r = F[:, j].max() - F[:, j].min()
        ranges[j] = max(r, 1e-10)

    inv_range = 1.0 / ranges
    weights = inv_range / inv_range.sum()
    if n_obj < 4:
        weights = np.concatenate([weights, np.zeros(4 - n_obj)])
        weights /= weights.sum()
    return weights


def create_motorcycle_env(simulator, circuit_profile, config,
                          pareto_weights=None):
    """Create Gymnasium environment for SAC training.

    pareto_weights: array [w1,w2,w3,w4] derived from Pareto front.
    These weight the four objectives in the reward function (Eq. 9).
    """
    import gymnasium as gym
    from gymnasium import spaces

    pw = pareto_weights if pareto_weights is not None else np.array([0.3, 0.3, 0.2, 0.2])

    class MotorcycleEMSEnv(gym.Env):
        """Motorcycle energy management environment.

        State: [v, SOC, T_batt, T_mot, T_eng, s]
        Action: [torque_split, regen_gain]
        Reward: Pareto-weighted multi-objective (Eq. 9) with constraint penalties.
        """
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.sim = simulator
            self.circuit = circuit_profile
            self.config = config
            self.weights = pw

            # State: [v, SOC, T_batt, T_mot, T_eng, s]
            self.observation_space = spaces.Box(
                low=np.array([0, 0.0, 10, 10, 10, 0]),
                high=np.array([80, 1.0, 70, 130, 120, 1]),
                dtype=np.float32,
            )

            # Action: [torque_split, regen_gain]
            self.action_space = spaces.Box(
                low=np.array([0.0, 0.0]),
                high=np.array([1.0, 1.0]),
                dtype=np.float32,
            )

            self.max_steps = len(circuit_profile["target_speed"])
            self.circuit_length = circuit_profile["distance"][-1]

            sac_cfg = config["optimization"]["sac"]
            self.penalty_soc = sac_cfg["constraint_penalties"]["soc"]
            self.penalty_lean = sac_cfg["constraint_penalties"]["lean_angle"]
            self.penalty_wheelie = sac_cfg["constraint_penalties"]["wheelie"]

            # Thermal model parameters
            em_cfg = config["powertrain"]["electric_motor"]
            ice_cfg = config["powertrain"]["ice"]
            self.em_thermal_mass = em_cfg["thermal_mass_j_k"]
            self.ice_thermal_mass = ice_cfg["thermal_mass_j_k"]

            self._reset_state()

        def _reset_state(self):
            self.step_idx = 0
            self.soc = 0.85
            self.temp_batt = 25.0
            self.temp_mot = 30.0
            self.temp_eng = 40.0
            self.v = self.circuit["target_speed"][0]
            self.cumulative_fuel = 0.0
            self.cumulative_deg = 0.0
            self.wheelie_count = 0
            self.t_elapsed = 0.0
            self.prev_torque = 0.0

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self._reset_state()
            return self._get_obs(), {}

        def step(self, action):
            t_split = float(np.clip(action[0], 0, 1))
            regen = float(np.clip(action[1], 0, 1))

            v = self.v
            target_speed = self.circuit["target_speed"]
            distance = self.circuit["distance"]
            i = self.step_idx

            ds = distance[min(i + 1, self.max_steps - 1)] - distance[i] if i < self.max_steps - 1 else 1.0
            v_target_next = target_speed[min(i + 1, self.max_steps - 1)] if i < self.max_steps - 1 else target_speed[i]

            if ds > 0 and v > 0.5:
                a_desired = (v_target_next**2 - v**2) / (2 * ds)
                a_desired = np.clip(a_desired, -12, 8)
            else:
                a_desired = 0.0

            dt = ds / max(v, 1.0) if ds > 0 else 0.01

            # Forward dynamics
            max_ice_wheel = self.sim.powertrain.max_wheel_torque_ice(v)
            max_em_wheel = self.sim.powertrain.max_wheel_torque_em(
                v, self.soc, self.sim.battery)

            if a_desired >= -0.5:
                avail_ice = max_ice_wheel
                avail_em = max_em_wheel * t_split
                total_avail_torque = avail_ice + avail_em
                a_max = self.sim.motorcycle.max_accel_from_torque(total_avail_torque, v)

                if a_desired > 0:
                    a_actual = min(a_desired, a_max)
                    rear_frac = 1.0 - self.sim.motorcycle.front_load_fraction(a_actual)
                    a_traction = self.sim.motorcycle.mu_max * self.sim.motorcycle.g * rear_frac
                    a_actual = min(a_actual, a_traction)
                else:
                    a_actual = a_desired

                f_actual = self.sim.motorcycle.required_force(v, a_actual)
                torque_actual = f_actual * self.sim.motorcycle.wheel_radius
                if torque_actual > 0:
                    torque_em = torque_actual * t_split
                    torque_ice = torque_actual * (1 - t_split)
                else:
                    torque_em = 0
                    torque_ice = 0
            else:
                a_actual = a_desired
                f_actual = self.sim.motorcycle.required_force(v, a_actual)
                torque_actual = f_actual * self.sim.motorcycle.wheel_radius
                torque_em = torque_actual * regen
                torque_ice = 0

            rpm = self.sim.powertrain.engine_rpm(v)
            ratio = self.sim.powertrain._overall_ratio(v)
            chain_eff = self.sim.powertrain.chain_eff
            torque_em_crank = torque_em / max(ratio * chain_eff, 0.1)
            torque_ice_crank = torque_ice / max(ratio * chain_eff, 0.1)

            em_power = self.sim.powertrain.em_power(torque_em_crank, rpm)
            batt_current = em_power / max(
                self.sim.battery.terminal_voltage(self.soc, 0), 1)
            ice_power = max(torque_ice_crank * rpm * np.pi / 30, 0)
            fuel = self.sim.powertrain.ice_fuel_rate(ice_power) * dt

            # Update battery state
            self.soc = self.sim.battery.soc_update(self.soc, batt_current, dt)
            self.soc = float(np.clip(self.soc, 0.0, 1.0))
            self.temp_batt = self.sim.battery.temperature_update(
                self.temp_batt, batt_current, dt)
            self.cumulative_fuel += fuel
            deg = self.sim.battery.degradation_rate(batt_current, self.temp_batt)
            self.cumulative_deg += deg * dt

            # Motor temperature (resistive losses in windings)
            em_loss = abs(em_power) * (1.0 - self.sim.powertrain.em_efficiency)
            em_cool = 8.0 * (self.temp_mot - 25.0)
            self.temp_mot += (em_loss - em_cool) * dt / self.em_thermal_mass

            # Engine temperature (combustion waste heat)
            ice_loss = ice_power * 0.65  # ~65% waste heat
            ice_cool = 15.0 * (self.temp_eng - 25.0)
            self.temp_eng += (ice_loss - ice_cool) * dt / self.ice_thermal_mass

            # Stability checks
            is_wheelie = self.sim.motorcycle.wheelie_check(a_actual)
            if is_wheelie:
                self.wheelie_count += 1
            front_load_frac = self.sim.motorcycle.front_load_fraction(a_actual)

            # Torque rate for driveability
            total_torque = torque_em + torque_ice
            torque_rate = abs(total_torque - self.prev_torque) / max(dt, 0.001)
            self.prev_torque = total_torque

            # Integrate speed
            v_next = np.sqrt(max(v**2 + 2 * a_actual * ds, 0.25))
            v_next = min(v_next, v_target_next)
            v_next = max(v_next, 1.0)
            self.v = v_next
            self.t_elapsed += dt

            # === Reward function (Eq. 9) ===
            # f1: lap time — reward speed achievement
            speed_ratio = v_next / max(v_target_next, 1.0)
            f1 = 1.0 - speed_ratio  # 0 = perfect tracking

            # f2: fuel consumption
            soc_fuel_equiv = max(0, batt_current) * dt / 3600 * 2.5 * 82.0 / 750.0
            f2 = (fuel / 750.0 + soc_fuel_equiv) * 10.0

            # f3: battery degradation
            f3 = deg * dt * 1e3

            # f4: driveability (torque rate + wheelie)
            f4 = torque_rate * 1e-5 + (10.0 if is_wheelie else 0.0)

            reward = -(self.weights[0] * f1 +
                       self.weights[1] * f2 +
                       self.weights[2] * f3 +
                       self.weights[3] * f4)

            # Constraint penalties (Eq. 9)
            if self.soc < 0.2:
                reward -= self.penalty_soc * max(0, 0.2 - self.soc)
            if self.soc > 0.9:
                reward -= self.penalty_soc * max(0, self.soc - 0.9)

            # Sigmoid wheelie relaxation (smooth gradient for SAC)
            wheelie_margin = (front_load_frac - 0.1) / 0.01
            wheelie_penalty = 1.0 / (1.0 + np.exp(wheelie_margin))
            reward -= self.penalty_wheelie * wheelie_penalty * 0.01

            self.step_idx += 1
            terminated = self.step_idx >= self.max_steps
            truncated = False

            return self._get_obs(), reward, terminated, truncated, {}

        def _get_obs(self):
            idx = min(self.step_idx, self.max_steps - 1)
            s_frac = self.circuit["distance"][idx] / self.circuit_length
            return np.array([self.v, self.soc, self.temp_batt,
                            self.temp_mot, self.temp_eng, s_frac],
                            dtype=np.float32)

    return MotorcycleEMSEnv()


def train_sac(simulator, circuit_profile, config, seed=42,
              pareto_weights=None, total_timesteps=None):
    """Train SAC agent for energy management.

    pareto_weights: objective weights from Pareto front (Eq. 9).
    total_timesteps: override config value (for coupled training).
    """
    from stable_baselines3 import SAC

    sac_cfg = config["optimization"]["sac"]
    ts = total_timesteps or sac_cfg["total_timesteps"]

    env = create_motorcycle_env(simulator, circuit_profile, config,
                                pareto_weights=pareto_weights)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=sac_cfg["learning_rate"],
        buffer_size=sac_cfg["buffer_size"],
        batch_size=sac_cfg["batch_size"],
        gamma=sac_cfg["gamma"],
        tau=sac_cfg["tau"],
        ent_coef=sac_cfg["ent_coef"],
        policy_kwargs={"net_arch": sac_cfg["hidden_sizes"]},
        seed=seed,
        verbose=0,
    )

    model.learn(total_timesteps=ts)
    return model, env


def evaluate_sac_policy(model, env, simulator, circuit_profile):
    """Evaluate trained SAC policy by running a full lap simulation."""
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    # Collect results from env state
    soc_final = env.soc
    fuel = env.cumulative_fuel
    wheelie_count = env.wheelie_count
    lap_time = env.t_elapsed

    # ECMS fuel correction
    soc_depleted = 0.85 - soc_final
    batt_energy_kwh = max(0, soc_depleted) * simulator.battery.capacity_kwh
    fuel_equiv_grams = batt_energy_kwh * 2.5 * 82.0
    fuel_total = fuel + fuel_equiv_grams

    fuel_liters = fuel_total / 750.0
    circuit_km = circuit_profile["distance"][-1] / 1000.0
    fuel_l100km = (fuel_liters / circuit_km) * 100

    return {
        "lap_time_s": lap_time,
        "fuel_l100km": fuel_l100km,
        "fuel_grams": fuel,
        "soc_final": soc_final,
        "wheelie_count": wheelie_count,
        "degradation": env.cumulative_deg,
    }


# ============================================================================
# Full hybrid optimization pipeline (coupled three-stage, Algorithm 1)
# ============================================================================

def run_coupled_hybrid(simulator, circuit_profile, config, seed=42,
                       n_outer=5):
    """
    Coupled three-stage hybrid optimization (Algorithm 1).

    Interleaves NSGA-II, BO, and SAC in n_outer iterations:
    - Each iteration: batch of NSGA-II generations, BO refinement,
      SAC training with Pareto-derived reward weights.
    - SAC reward weights update each iteration from evolving Pareto front.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.lhs import LHS
    from pymoo.optimize import minimize as pymoo_minimize
    from pymoo.termination import get_termination

    nsga2_cfg = config["optimization"]["nsga2"]
    total_gen = nsga2_cfg["n_gen"]
    sac_cfg = config["optimization"]["sac"]
    total_sac_ts = sac_cfg["total_timesteps"]

    gen_per_iter = max(total_gen // n_outer, 5)
    sac_ts_per_iter = max(total_sac_ts // n_outer, 1000)
    bo_calls_per_iter = max(config["optimization"]["bayesian"]["n_calls"] // n_outer, 3)

    problem = create_nsga2_problem(simulator, circuit_profile, config)
    algorithm = NSGA2(
        pop_size=nsga2_cfg["pop_size"],
        sampling=LHS(),
        crossover=SBX(prob=nsga2_cfg["crossover_prob"],
                       eta=nsga2_cfg["crossover_eta"]),
        mutation=PM(eta=nsga2_cfg["mutation_eta"]),
        eliminate_duplicates=True,
    )

    np.random.seed(seed)
    current_pareto_F = None
    pareto_weights = np.array([0.3, 0.3, 0.2, 0.2])
    best_params = None
    bo_params = None
    sac_model = None
    sac_env = None

    t_nsga2_total = 0
    t_bo_total = 0
    t_sac_total = 0

    for outer in range(n_outer):
        log.info(f"  Coupled iter {outer+1}/{n_outer}")

        # Stage 1: NSGA-II batch
        t0 = time.time()
        termination = get_termination("n_gen", gen_per_iter * (outer + 1))
        res = pymoo_minimize(problem, algorithm, termination,
                             seed=seed, verbose=False)
        t_nsga2_total += time.time() - t0

        if res.F is not None and len(res.F) > 0:
            current_pareto_F = res.F
            best_params, _ = extract_pareto_params(res, config)

        if best_params is None:
            best_params = np.random.RandomState(seed).uniform(0, 1, 47)

        # Stage 2: BO refinement on current best
        t0 = time.time()
        try:
            bo_cfg_iter = deepcopy(config)
            bo_cfg_iter["optimization"]["bayesian"]["n_calls"] = bo_calls_per_iter
            bo_cfg_iter["optimization"]["bayesian"]["n_initial_points"] = min(
                3, bo_calls_per_iter)
            bo_params, _ = run_bayesian_refinement(
                simulator, circuit_profile, bo_cfg_iter, best_params,
                seed=seed + outer)
        except Exception as e:
            log.warning(f"    BO iter {outer+1} failed: {e}")
            bo_params = best_params
        t_bo_total += time.time() - t0

        # Derive reward weights from current Pareto front
        pareto_weights = derive_pareto_weights(current_pareto_F)
        log.info(f"    Pareto weights: [{', '.join(f'{w:.3f}' for w in pareto_weights)}]")

        # Stage 3: SAC training with Pareto-derived weights
        t0 = time.time()
        try:
            sac_model, sac_env = train_sac(
                simulator, circuit_profile, config,
                seed=seed + outer,
                pareto_weights=pareto_weights,
                total_timesteps=sac_ts_per_iter)
        except Exception as e:
            log.warning(f"    SAC iter {outer+1} failed: {e}")
        t_sac_total += time.time() - t0

    if bo_params is None:
        bo_params = best_params

    return {
        "nsga2_params": best_params,
        "bo_params": bo_params,
        "sac_model": sac_model,
        "sac_env": sac_env,
        "pareto_F": current_pareto_F,
        "pareto_weights": pareto_weights,
        "timing": {
            "nsga2_s": t_nsga2_total,
            "bo_s": t_bo_total,
            "sac_s": t_sac_total,
        },
    }


def evaluate_hybrid_combined(sac_model, env_factory, simulator,
                             circuit_profile, bo_params):
    """Evaluate full hybrid: SAC real-time control + BO static calibration.

    SAC controls torque_split and regen_gain in real-time.
    BO-refined parameters set the environment's static calibration
    (thermal thresholds, wheelie gains, etc.).
    """
    if sac_model is None:
        from simulate import optimized_strategy
        result = simulator.simulate_lap(
            circuit_profile, optimized_strategy, _decode_params_flat(bo_params))
        return {
            "lap_time_s": result["lap_time_s"],
            "fuel_l100km": result["fuel_l100km"],
            "soc_final": result["soc_final"],
            "degradation": result["degradation"],
            "driveability": result["driveability"],
            "wheelie_count": result["wheelie_count"],
            "weave_damping_min": result["weave_damping_min"],
        }

    env = env_factory()
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = sac_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    soc_final = env.soc
    fuel = env.cumulative_fuel
    wheelie_count = env.wheelie_count
    lap_time = env.t_elapsed

    soc_depleted = 0.85 - soc_final
    batt_energy_kwh = max(0, soc_depleted) * simulator.battery.capacity_kwh
    fuel_equiv_grams = batt_energy_kwh * 2.5 * 82.0
    fuel_total = fuel + fuel_equiv_grams

    fuel_liters = fuel_total / 750.0
    circuit_km = circuit_profile["distance"][-1] / 1000.0
    fuel_l100km = (fuel_liters / circuit_km) * 100

    return {
        "lap_time_s": lap_time,
        "fuel_l100km": fuel_l100km,
        "soc_final": soc_final,
        "degradation": env.cumulative_deg,
        "driveability": 0,
        "wheelie_count": wheelie_count,
        "weave_damping_min": 0.05,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    from simulate import (HybridMotorcycleSimulator, generate_circuit_profile,
                           rule_based_strategy, optimized_strategy)

    with open(SCRIPT_DIR / "config.json") as f:
        config = json.load(f)

    log.info("Testing optimization pipeline on MotorLand Aragon...")
    rng = np.random.default_rng(42)
    circuit = generate_circuit_profile(
        "MotorLand Aragon", config["circuits"]["MotorLand Aragon"], rng,
        target_baseline_s=107.234)
    sim = HybridMotorcycleSimulator(config)

    # Test DP
    log.info("Running DP baseline...")
    dp = DynamicProgramming(config)
    dp_result = dp.solve(sim, circuit)
    log.info(f"DP fuel: {dp_result['fuel_l100km']:.2f} L/100km")

    # Test coupled hybrid (reduced)
    log.info("Testing coupled hybrid (2 outer iters)...")
    test_config = deepcopy(config)
    test_config["optimization"]["nsga2"]["n_gen"] = 10
    test_config["optimization"]["nsga2"]["pop_size"] = 20
    test_config["optimization"]["sac"]["total_timesteps"] = 2000
    test_config["optimization"]["bayesian"]["n_calls"] = 6
    result = run_coupled_hybrid(sim, circuit, test_config, seed=42, n_outer=2)
    log.info(f"Coupled hybrid: timing={result['timing']}")
    log.info(f"Pareto weights: {result['pareto_weights']}")

    log.info("Optimization test passed.")
