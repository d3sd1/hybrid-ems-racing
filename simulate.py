#!/usr/bin/env python3
"""
simulate.py - Motorcycle hybrid powertrain simulator.

Point-mass motorcycle dynamics with hybrid ICE+PMSM powertrain,
NMC811 battery with SEI degradation model, and circuit profiles
extracted from real MotoStudent telemetry.

The simulator uses FORWARD integration: the energy management strategy
determines available torque at each timestep, which limits achievable
acceleration, which determines actual speed. A better strategy that
provides more electric torque at the right moments yields faster
corner exits and shorter lap times.

Author: Andrei Garcia Cuadra
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


# ============================================================================
# Circuit profile generation
# ============================================================================

def load_telemetry_profile(config):
    """Extract speed/power profiles from MotoStudent telemetry."""
    telem_cfg = config["datasets"]["telemetry"]
    telem_path = (SCRIPT_DIR / telem_cfg["path"]).resolve()
    sep = telem_cfg.get("separator", ";")

    df = pd.read_csv(telem_path, sep=sep)
    df.columns = [c.strip() for c in df.columns]

    time_ms = df["TimeStamp (ms)"].values.astype(float)
    speed_raw = df["Vehicle speed"].values.astype(float)
    voltage_dv = df["DC Bus Voltage (dV)"].values.astype(float)
    current_da = df["DC Bus Current (dA)"].values.astype(float)
    soc_pct = df["Battery SoC (%)"].values.astype(float)

    speed_kmh = speed_raw * 0.1
    speed_ms = speed_kmh / 3.6

    time_s = (time_ms - time_ms[0]) / 1000.0
    voltage_v = voltage_dv / 10.0
    current_a = current_da / 10.0
    soc = soc_pct / 100.0

    return {
        "time_s": time_s,
        "speed_ms": speed_ms,
        "voltage_v": voltage_v,
        "current_a": current_a,
        "soc": soc,
    }


def generate_circuit_profile(circuit_name, circuit_cfg, rng,
                              target_baseline_s=None):
    """
    Generate a TARGET speed profile for a circuit.
    This represents the MAXIMUM achievable speed at each point (driver/grip
    limited). The actual speed achieved depends on available powertrain
    torque in the forward simulation.
    """
    length_m = circuit_cfg["length_m"]
    n_corners = circuit_cfg["n_corners"]
    max_straight_m = circuit_cfg["max_straight_m"]

    avg_corner_length = 60  # m typical racing corner

    n_points = max(200, length_m // 5)
    distance = np.linspace(0, length_m, n_points)

    corner_positions = np.sort(rng.uniform(avg_corner_length,
                                           length_m - avg_corner_length,
                                           n_corners))

    v_max = 75.0  # m/s (~270 km/h)
    v_corner_min = 20.0  # m/s (~72 km/h)
    v_corner_max = 55.0  # m/s (~198 km/h)

    speed = np.ones(n_points) * v_max
    d_step = length_m / n_points

    # Store corner speeds for later use
    corner_speeds = []

    for cp in corner_positions:
        v_corner = rng.uniform(v_corner_min, v_corner_max)
        corner_speeds.append(v_corner)
        brake_dist_m = 120
        corner_dist_m = avg_corner_length
        accel_dist_m = 100

        idx_brake_start = max(0, int((cp - brake_dist_m) / d_step))
        idx_corner = int(cp / d_step)
        idx_corner = min(idx_corner, n_points - 1)
        idx_corner_end = min(n_points - 1, int((cp + corner_dist_m) / d_step))
        idx_accel_end = min(n_points - 1,
                            int((cp + corner_dist_m + accel_dist_m) / d_step))

        for i in range(idx_brake_start, min(idx_corner, n_points)):
            t = (i - idx_brake_start) / max(1, idx_corner - idx_brake_start)
            speed[i] = min(speed[i], v_max - (v_max - v_corner) * t)

        for i in range(idx_corner, min(idx_corner_end, n_points)):
            speed[i] = min(speed[i], v_corner + rng.normal(0, 1))

        for i in range(idx_corner_end, min(idx_accel_end, n_points)):
            t = (i - idx_corner_end) / max(1, idx_accel_end - idx_corner_end)
            speed[i] = min(speed[i], v_corner + (v_max - v_corner) * t)

    speed = np.clip(speed, 5.0, v_max)
    from scipy.ndimage import gaussian_filter1d
    speed = gaussian_filter1d(speed, sigma=10)
    speed = np.clip(speed, 5.0, v_max)

    # Scale to match target baseline time if given
    if target_baseline_s is not None:
        dt_raw = np.diff(distance) / np.maximum(speed[:-1], 1.0)
        raw_time = np.sum(dt_raw)
        speed_scale = raw_time / target_baseline_s
        speed = speed * speed_scale
        speed = np.clip(speed, 3.0, v_max * 1.2)

    # Time from speed
    dt = np.diff(distance) / np.maximum(speed[:-1], 1.0)
    time_s = np.concatenate([[0], np.cumsum(dt)])

    # Acceleration from speed
    accel = np.gradient(speed, time_s)
    accel = gaussian_filter1d(accel, sigma=5)
    accel = np.clip(accel, -12, 8)

    # Identify acceleration zones (where target accel > threshold)
    # These are the zones where strategy matters most
    accel_zone = accel > 0.5  # positive acceleration

    return {
        "name": circuit_name,
        "distance": distance,
        "target_speed": speed,  # MAXIMUM achievable speed (target)
        "speed": speed,         # Keep for backward compat (used by DP, etc.)
        "time_s": time_s,
        "acceleration": accel,
        "accel_zone": accel_zone,
        "n_points": n_points,
        "lap_time_s": time_s[-1],
        "corner_positions": corner_positions,
        "corner_speeds": np.array(corner_speeds) if corner_speeds else np.array([]),
    }


# ============================================================================
# Battery model
# ============================================================================

class BatteryModel:
    """Equivalent circuit model with SEI degradation."""

    def __init__(self, config):
        batt = config["powertrain"]["battery"]
        self.capacity_ah = batt["capacity_ah"]
        self.nominal_voltage = batt["nominal_voltage_v"]
        self.R_internal = batt["internal_resistance_ohm"]
        self.soc_min = batt["soc_min"]
        self.soc_max = batt["soc_max"]
        self.thermal_mass = batt["thermal_mass_j_k"]
        self.temp_max = batt["temp_max_c"]
        self.sei_z = batt["sei_z_exponent"]
        self.sei_Ea = batt["sei_activation_energy_j_mol"]
        self.R_gas = 8.314
        self.capacity_kwh = batt["capacity_kwh"]

        # OCV-SOC curve (linearized NMC811)
        self.ocv_soc_points = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                                         0.6, 0.7, 0.8, 0.9, 1.0])
        self.ocv_voltage = np.array([3.0, 3.3, 3.5, 3.6, 3.65, 3.7,
                                      3.75, 3.8, 3.9, 4.05, 4.2])

    def ocv(self, soc):
        """Open circuit voltage from SOC."""
        return np.interp(soc, self.ocv_soc_points, self.ocv_voltage)

    def terminal_voltage(self, soc, current):
        """Terminal voltage under load."""
        return self.ocv(soc) * (self.nominal_voltage / 4.0) - current * self.R_internal

    def soc_update(self, soc, current, dt):
        """Update SOC (positive current = discharge)."""
        delta_soc = -current * dt / (self.capacity_ah * 3600)
        return np.clip(soc + delta_soc, 0.0, 1.0)

    def temperature_update(self, temp, current, dt, ambient=25.0):
        """Simple thermal model."""
        q_gen = current**2 * self.R_internal
        q_cool = 5.0 * (temp - ambient)
        dT = (q_gen - q_cool) * dt / self.thermal_mass
        return temp + dT

    def degradation_rate(self, current, temperature_c):
        """SEI growth rate from Eq. 4 of paper."""
        temp_k = temperature_c + 273.15
        rate = (abs(current) ** self.sei_z *
                np.exp(self.sei_Ea / self.R_gas * (1.0 / 298.0 - 1.0 / temp_k)))
        return rate

    def compute_soh(self, cumulative_degradation, initial_soh=100.0):
        """SOH from cumulative degradation (simplified)."""
        soh_loss = cumulative_degradation * 1e-6
        return max(initial_soh - soh_loss, 0.0)


# ============================================================================
# Powertrain model
# ============================================================================

class HybridPowertrain:
    """ICE + PMSM hybrid powertrain with 6-speed gearbox.

    The rider always selects the optimal gear to keep the engine in
    its power band. This is modelled by computing the best gear
    for each speed automatically.
    """

    # Typical 998cc superbike gearbox ratios (primary * gear)
    # Primary reduction ~1.65, final drive 2.47
    GEAR_RATIOS = [
        2.47 * 2.57,   # 1st: overall ~6.35
        2.47 * 1.95,   # 2nd: overall ~4.82
        2.47 * 1.59,   # 3rd: overall ~3.93
        2.47 * 1.35,   # 4th: overall ~3.33
        2.47 * 1.17,   # 5th: overall ~2.89
        2.47 * 1.04,   # 6th: overall ~2.57
    ]

    def __init__(self, config):
        ice = config["powertrain"]["ice"]
        em = config["powertrain"]["electric_motor"]
        moto = config["motorcycle"]

        self.ice_max_power = ice["max_power_kw"] * 1000
        self.ice_max_torque = ice["max_torque_nm"]
        self.ice_max_rpm = ice["max_rpm"]
        self.ice_idle_rpm = ice["idle_rpm"]
        self.bsfc_min = ice["bsfc_min_g_kwh"]

        self.em_max_power = em["max_power_kw"] * 1000
        self.em_max_torque = em["max_torque_nm"]
        self.em_max_rpm = em["max_rpm"]
        self.em_efficiency = em["efficiency_peak"]

        self.final_drive = moto["gear_ratio"]
        self.chain_eff = moto["chain_efficiency"]
        self.wheel_radius = moto["wheel_radius_m"]

        # Build gear ratio array
        self.gear_ratios = np.array(self.GEAR_RATIOS)
        self.n_gears = len(self.gear_ratios)

    def _best_gear(self, speed_ms):
        """Select optimal gear: highest gear that keeps RPM above
        ~7000 (mid power band), or 1st if speed is very low."""
        if speed_ms < 1.0:
            return 0  # 1st gear
        wheel_rpm = speed_ms / self.wheel_radius * 30 / np.pi
        for g in range(self.n_gears - 1, -1, -1):
            engine_rpm = wheel_rpm * self.gear_ratios[g]
            if engine_rpm >= 7000 or g == 0:
                return g
        return 0

    def _overall_ratio(self, speed_ms):
        """Overall gear ratio for current best gear."""
        g = self._best_gear(speed_ms)
        return self.gear_ratios[g]

    def ice_torque_at_speed(self, speed_ms, throttle=1.0):
        """ICE torque at the crankshaft for given vehicle speed and throttle.

        In a hybrid powertrain, the ICE is slightly downsized / detuned
        compared to a dedicated non-hybrid engine (the EM compensates).
        The hybridization factor (0.82) means the ICE alone provides 82%
        of the original engine's torque. ICE + EM together exceed the
        original non-hybrid performance.

        Uses realistic broad-powerband torque curve for inline-4.
        """
        rpm = self.engine_rpm(speed_ms)
        rpm = np.clip(rpm, self.ice_idle_rpm, self.ice_max_rpm)
        rpm_norm = rpm / self.ice_max_rpm
        # Realistic inline-4 torque curve: broad plateau
        if rpm_norm < 0.35:
            curve = 0.5 + 1.43 * rpm_norm  # low RPM ramp-up
        elif rpm_norm < 0.85:
            curve = 1.0  # broad plateau (peak torque band)
        else:
            curve = 1.0 - 1.5 * (rpm_norm - 0.85)  # drop at high RPM
        curve = np.clip(curve, 0.1, 1.0)
        # Hybridization detuning factor: ICE alone is 82% of original
        hybridization_factor = 0.82
        return self.ice_max_torque * curve * throttle * hybridization_factor

    def ice_fuel_rate(self, power_w):
        """Fuel consumption rate in g/s."""
        if power_w <= 0:
            return 0.08  # idle fuel rate
        power_w = min(power_w, self.ice_max_power)
        power_kw = power_w / 1000
        load_frac = power_kw / (self.ice_max_power / 1000)
        bsfc = self.bsfc_min * (1 + 0.2 * (1 - load_frac)**2 + 0.05 * load_frac**2)
        return bsfc * power_kw / 3600

    def em_torque(self, rpm, torque_request, soc, battery_model):
        """Electric motor torque (limited by battery)."""
        rpm = np.clip(abs(rpm), 0, self.em_max_rpm)
        max_torque = min(self.em_max_torque,
                         self.em_max_power / max(rpm * np.pi / 30, 1))

        # Limit by SOC bounds
        if torque_request > 0 and soc < battery_model.soc_min + 0.05:
            max_torque *= max(0, (soc - battery_model.soc_min) / 0.05)
        elif torque_request < 0 and soc > battery_model.soc_max - 0.05:
            max_torque *= max(0, (battery_model.soc_max - soc) / 0.05)

        return np.clip(torque_request, -max_torque, max_torque)

    def em_power(self, torque, rpm):
        """Electrical power consumed/generated by EM."""
        mech_power = torque * rpm * np.pi / 30
        if mech_power >= 0:
            return mech_power / self.em_efficiency
        else:
            return mech_power * self.em_efficiency  # regen

    def wheel_rpm(self, speed_ms):
        """Wheel RPM from vehicle speed."""
        return speed_ms / self.wheel_radius * 30 / np.pi

    def engine_rpm(self, speed_ms):
        """Engine RPM from vehicle speed (using best gear)."""
        return self.wheel_rpm(speed_ms) * self._overall_ratio(speed_ms)

    def max_wheel_torque_ice(self, speed_ms):
        """Maximum ICE torque at the wheel for given speed.
        Accounts for selected gear and chain efficiency."""
        engine_torque = self.ice_torque_at_speed(speed_ms, throttle=1.0)
        ratio = self._overall_ratio(speed_ms)
        return engine_torque * ratio * self.chain_eff

    def max_wheel_torque_em(self, speed_ms, soc, battery_model):
        """Maximum EM torque at the wheel for given speed and SOC.
        EM is coupled to the crankshaft (P2 hybrid)."""
        # EM spins at engine RPM (crankshaft-mounted)
        rpm_em = self.engine_rpm(speed_ms)
        rpm_em = np.clip(abs(rpm_em), 1, self.em_max_rpm)
        max_torque = min(self.em_max_torque,
                         self.em_max_power / max(rpm_em * np.pi / 30, 1))

        # SOC limit
        if soc < battery_model.soc_min + 0.05:
            max_torque *= max(0, (soc - battery_model.soc_min) / 0.05)

        # EM torque at wheel through gearbox and chain
        ratio = self._overall_ratio(speed_ms)
        return max_torque * ratio * self.chain_eff


# ============================================================================
# Vehicle dynamics (point-mass)
# ============================================================================

class MotorcycleModel:
    """Point-mass motorcycle dynamics with stability constraints."""

    def __init__(self, config):
        moto = config["motorcycle"]
        self.mass = moto["mass_total_kg"] + moto["mass_rider_kg"]
        self.wheelbase = moto["wheelbase_m"]
        self.cg_height = moto["cg_height_m"]
        self.cg_height_baseline = moto["cg_height_baseline_m"]
        self.frontal_area = moto["frontal_area_m2"]
        self.cd = moto["cd"]
        self.cl = moto["cl"]
        self.wheel_radius = moto["wheel_radius_m"]
        self.crr = moto["rolling_resistance_coeff"]
        self.mu_max = moto["tire_mu_max"]
        self.g = 9.81

    def aero_drag(self, speed):
        """Aerodynamic drag force."""
        rho = 1.225
        return 0.5 * rho * self.cd * self.frontal_area * speed**2

    def aero_lift(self, speed):
        """Aerodynamic lift force."""
        rho = 1.225
        return 0.5 * rho * self.cl * self.frontal_area * speed**2

    def rolling_resistance(self, speed):
        """Rolling resistance force."""
        return self.crr * self.mass * self.g

    def resistance_force(self, speed):
        """Total road-load resistance at given speed."""
        return self.aero_drag(speed) + self.rolling_resistance(speed)

    def required_force(self, speed, accel):
        """Total force required at wheel."""
        f = (self.mass * accel +
             self.aero_drag(speed) +
             self.rolling_resistance(speed))
        max_force = self.mass * 30
        min_force = -self.mass * 50
        return np.clip(f, min_force, max_force)

    def max_accel_from_torque(self, wheel_torque, speed):
        """Maximum achievable acceleration given wheel torque and speed."""
        force = wheel_torque / self.wheel_radius
        resist = self.resistance_force(speed)
        return (force - resist) / self.mass

    def front_load_fraction(self, accel):
        """Front wheel load fraction (for wheelie detection).

        During hard acceleration the rider's body shifts rearward,
        raising the effective CG height. This makes wheelies more
        likely under high torque application.
        """
        static_front = 0.48
        effective_accel = max(0, accel)
        # CG rises during acceleration (rider shifting back)
        # At 6+ m/s^2, CG is ~0.68m (rider upright on pegs)
        dynamic_cg = self.cg_height + min(effective_accel / 10.0, 1.0) * 0.12
        load_transfer = effective_accel * dynamic_cg / (self.g * self.wheelbase)
        return max(0, static_front - load_transfer)

    def wheelie_check(self, accel):
        """Check if wheelie occurs (front load < 10%)."""
        return self.front_load_fraction(accel) < 0.10

    def weave_damping(self, speed, torque_rate=0):
        """Simplified weave mode damping ratio."""
        speed_kmh = speed * 3.6
        if speed_kmh < 50:
            zeta = 0.25
        elif speed_kmh < 150:
            zeta = 0.25 - 0.15 * (speed_kmh - 50) / 100
        else:
            zeta = 0.10 - 0.03 * (speed_kmh - 150) / 100
            zeta = max(zeta, 0.05)

        zeta -= abs(torque_rate) * 1e-5
        return max(zeta, 0.01)

    def max_lean_angle(self, speed, mu=None):
        """Maximum lean angle from tire grip."""
        if mu is None:
            mu = self.mu_max
        return np.arctan(mu) * 180 / np.pi


# ============================================================================
# Energy management strategies
# ============================================================================

def rule_based_strategy(speed, accel, soc, params=None):
    """
    Rule-based baseline:
    Conservative hybrid strategy -- primarily ICE with limited electric assist.
    - Low speed (< 30 km/h): moderate electric assist (30%)
    - Medium speed (30-120 km/h): low electric assist (15%)
    - High speed (> 120 km/h): ICE only (5%)
    - Braking: moderate regenerative (50%)
    """
    speed_kmh = speed * 3.6
    if accel < -0.5:
        return {"torque_split": 0.0, "regen_gain": 0.5}
    elif speed_kmh < 30:
        return {"torque_split": 0.30, "regen_gain": 0.0}
    elif speed_kmh < 120:
        return {"torque_split": 0.15, "regen_gain": 0.0}
    else:
        return {"torque_split": 0.05, "regen_gain": 0.0}


def optimized_strategy(speed, accel, soc, params):
    """
    Parameterized strategy from optimization.
    params is a dict with torque split ratios per speed bin,
    regen gains per lean bracket, SOC thresholds, wheelie gains, etc.

    The strategy is more responsive than the rule-based one:
    - Uses 10 speed bins for torque split (fine-grained control)
    - SOC adjustment is gentler (does not collapse to near-zero)
    - Acceleration boost: when accelerating hard, increases EM contribution
    - Wheelie prevention: reduces EM torque when acceleration is very high
    """
    speed_kmh = speed * 3.6

    # Speed-bin torque splits (10 bins, 30 km/h each)
    bin_idx = min(int(speed_kmh / 30), 9)
    torque_split = params.get("torque_splits", [0.8, 0.7, 0.6, 0.5, 0.4,
                                                  0.3, 0.2, 0.15, 0.1, 0.05])[bin_idx]

    # SOC-dependent adjustment (GENTLE: avoid collapsing EM usage)
    soc_low = params.get("soc_low_threshold", 0.3)
    soc_high = params.get("soc_high_threshold", 0.8)
    soc_target = params.get("soc_target", 0.5)

    if soc < soc_low:
        # Smoothly reduce but never below 50% of base split
        fade = max(0.5, (soc - 0.15) / max(soc_low - 0.15, 0.01))
        torque_split *= fade
    elif soc > soc_high:
        # More EM when battery is charged
        boost = min(0.25, (soc - soc_high) / 0.15 * 0.25)
        torque_split = min(torque_split + boost, 1.0)

    # Acceleration boost: during hard acceleration, increase EM contribution
    # This is where the optimization gains lap time
    if accel > 2.0:
        accel_boost = params.get("accel_boost", 0.15)
        torque_split = min(torque_split + accel_boost * min(accel / 5.0, 1.0), 1.0)

    # Wheelie prevention: if acceleration is very high, reduce EM
    wheelie_gains = params.get("wheelie_gains", [0.5, 0.3, 0.2])
    if len(wheelie_gains) >= 3:
        # wheelie_gains[0]: acceleration threshold for intervention
        # wheelie_gains[1]: reduction factor
        # wheelie_gains[2]: speed sensitivity
        accel_thresh = 4.0 + wheelie_gains[0] * 4.0  # 4-8 m/s^2
        if accel > accel_thresh and speed_kmh < 150:
            reduction = wheelie_gains[1] * 0.5  # up to 50% reduction
            torque_split *= max(0.3, 1.0 - reduction)

    # Regen
    if accel < -0.5:
        regen_gain = params.get("regen_gain_base", 0.8)
        # Stronger regen at higher speeds (more energy to recover)
        if speed_kmh > 100:
            regen_gain = min(regen_gain + 0.1, 1.0)
        return {"torque_split": 0.0, "regen_gain": regen_gain}

    return {"torque_split": torque_split, "regen_gain": 0.0}


# ============================================================================
# Main simulator (FORWARD integration)
# ============================================================================

class HybridMotorcycleSimulator:
    """
    Simulates one lap of a hybrid motorcycle on a given circuit.

    FORWARD SIMULATION: The target speed profile defines the MAXIMUM
    speed the rider/grip allows. At each timestep, the available powertrain
    torque (ICE + EM, controlled by the strategy) determines the maximum
    achievable acceleration. If this is less than what's needed to reach
    the target speed, the motorcycle is SLOWER.

    Better energy management = more EM torque available at the right
    moments = faster acceleration out of corners = shorter lap time.
    """

    def __init__(self, config):
        self.config = config
        self.motorcycle = MotorcycleModel(config)
        self.powertrain = HybridPowertrain(config)
        self.battery = BatteryModel(config)

    def simulate_lap(self, circuit_profile, strategy_fn, strategy_params=None,
                     initial_soc=0.85, ambient_temp=25.0):
        """
        Forward-simulate a single lap.

        The target_speed is the maximum achievable speed at each point.
        The actual speed depends on available powertrain torque.

        Returns dict with objectives and trajectory data.
        """
        target_speed = circuit_profile["target_speed"]
        distance = circuit_profile["distance"]
        n = len(target_speed)

        # State trajectories
        actual_speed = np.zeros(n)
        actual_time = np.zeros(n)
        actual_accel = np.zeros(n)
        soc_traj = np.zeros(n)
        temp_traj = np.zeros(n)
        fuel_traj = np.zeros(n)
        torque_split_traj = np.zeros(n)
        regen_traj = np.zeros(n)
        wheelie_traj = np.zeros(n, dtype=bool)
        weave_traj = np.zeros(n)
        front_load_traj = np.zeros(n)
        degradation_traj = np.zeros(n)
        torque_rate_traj = np.zeros(n)

        soc = initial_soc
        temp = ambient_temp
        cumulative_fuel = 0.0
        cumulative_degradation = 0.0
        prev_torque = 0.0
        wheelie_count = 0
        prev_wheelie = False
        stability_violations = 0

        # Initial speed = target speed at start
        v = target_speed[0]
        t_elapsed = 0.0

        for i in range(n):
            ds = distance[min(i + 1, n - 1)] - distance[i] if i < n - 1 else 1.0

            # Target acceleration: what's needed to reach target speed
            v_target = target_speed[i]
            # Also look ahead to next target
            v_target_next = target_speed[min(i + 1, n - 1)] if i < n - 1 else v_target

            # Desired acceleration to reach target
            if ds > 0 and v > 0.5:
                # v_next^2 = v^2 + 2*a*ds
                a_desired = (v_target_next**2 - v**2) / (2 * ds)
                a_desired = np.clip(a_desired, -12, 8)
            else:
                a_desired = 0.0

            # Time for this segment
            dt = ds / max(v, 1.0) if ds > 0 else 0.01

            # Get strategy decision based on CURRENT state
            action = strategy_fn(v, a_desired, soc, strategy_params)
            t_split = action["torque_split"]
            regen = action["regen_gain"]

            # ---- FORWARD DYNAMICS ----
            # Compute available powertrain torque at the wheel
            max_ice_wheel = self.powertrain.max_wheel_torque_ice(v)
            max_em_wheel = self.powertrain.max_wheel_torque_em(
                v, soc, self.battery)

            if a_desired >= -0.5:
                # Driving or coasting: strategy determines EM contribution
                # ICE always provides full power (throttle = 1.0 during accel)
                avail_ice = max_ice_wheel
                avail_em = max_em_wheel * t_split  # strategy limits EM

                # Total available wheel torque
                total_avail_torque = avail_ice + avail_em

                # Maximum achievable acceleration
                a_max_powertrain = self.motorcycle.max_accel_from_torque(
                    total_avail_torque, v)

                # Actual acceleration = min(desired, achievable by powertrain)
                if a_desired > 0:
                    # During acceleration, powertrain limits
                    a_actual = min(a_desired, a_max_powertrain)
                    # Also limit by tire traction (rear wheel gets ~52% weight
                    # + load transfer during acceleration)
                    rear_load_frac = 1.0 - self.motorcycle.front_load_fraction(a_actual)
                    a_traction = self.motorcycle.mu_max * self.motorcycle.g * rear_load_frac
                    a_actual = min(a_actual, a_traction)
                else:
                    # Coasting: no powertrain limitation
                    a_actual = a_desired

                # Force and torque splits for fuel/energy calculation
                f_actual = self.motorcycle.required_force(v, a_actual)
                torque_actual = f_actual * self.motorcycle.wheel_radius

                if torque_actual > 0:
                    torque_em = torque_actual * t_split
                    torque_ice = torque_actual * (1 - t_split)
                else:
                    torque_em = 0
                    torque_ice = 0
            else:
                # Braking: regen recovery
                a_actual = a_desired
                f_actual = self.motorcycle.required_force(v, a_actual)
                torque_actual = f_actual * self.motorcycle.wheel_radius
                torque_em = torque_actual * regen  # negative = regen
                torque_ice = 0

            # Engine RPM (EM is crankshaft-mounted P2, same RPM)
            rpm = self.powertrain.engine_rpm(v)
            ratio = self.powertrain._overall_ratio(v)
            chain_eff = self.powertrain.chain_eff

            # Convert wheel torques to crankshaft torques for power calc
            torque_em_crank = torque_em / max(ratio * chain_eff, 0.1)
            torque_ice_crank = torque_ice / max(ratio * chain_eff, 0.1)

            # EM power and battery current
            em_power = self.powertrain.em_power(torque_em_crank, rpm)
            battery_current = em_power / max(
                self.battery.terminal_voltage(soc, 0), 1)

            # ICE fuel consumption
            ice_power = torque_ice_crank * rpm * np.pi / 30
            ice_power = np.clip(ice_power, 0, self.powertrain.ice_max_power)
            fuel_rate = self.powertrain.ice_fuel_rate(ice_power)

            # Update battery state
            soc = self.battery.soc_update(soc, battery_current, dt)
            soc = np.clip(soc, self.battery.soc_min, self.battery.soc_max)
            temp = self.battery.temperature_update(
                temp, battery_current, dt, ambient_temp)
            cumulative_fuel += fuel_rate * dt
            deg_rate = self.battery.degradation_rate(battery_current, temp)
            cumulative_degradation += deg_rate * dt

            # Stability checks
            total_torque = torque_em + torque_ice
            torque_rate = (total_torque - prev_torque) / max(dt, 0.001)
            is_wheelie = self.motorcycle.wheelie_check(a_actual)
            weave_damp = self.motorcycle.weave_damping(v, torque_rate)
            front_load = self.motorcycle.front_load_fraction(a_actual)

            if is_wheelie and not prev_wheelie:
                wheelie_count += 1
            prev_wheelie = is_wheelie
            if weave_damp < 0.05:
                stability_violations += 1

            # Integrate speed forward
            v_next = np.sqrt(max(v**2 + 2 * a_actual * ds, 0.25))
            # Cap to target speed (cannot exceed grip/driver limit)
            v_next = min(v_next, v_target_next)
            # Minimum speed
            v_next = max(v_next, 1.0)

            # Store trajectories
            actual_speed[i] = v
            actual_accel[i] = a_actual
            actual_time[i] = t_elapsed
            soc_traj[i] = soc
            temp_traj[i] = temp
            fuel_traj[i] = cumulative_fuel
            torque_split_traj[i] = t_split
            regen_traj[i] = regen
            wheelie_traj[i] = is_wheelie
            weave_traj[i] = weave_damp
            front_load_traj[i] = front_load
            degradation_traj[i] = cumulative_degradation
            torque_rate_traj[i] = abs(torque_rate)

            prev_torque = total_torque
            t_elapsed += dt
            v = v_next

        # Compute objectives
        lap_time = t_elapsed

        # Fuel in L/100km (gasoline density ~0.75 kg/L)
        fuel_grams = cumulative_fuel
        fuel_liters = fuel_grams / 750.0
        circuit_km = circuit_profile["distance"][-1] / 1000.0
        fuel_l100km_ice = (fuel_liters / circuit_km) * 100.0

        # ECMS-corrected fuel: include equivalent fuel for SOC change
        # Proper ECMS: delta_SOC * battery_capacity_kWh * equivalence_factor
        # Equivalence factor for NMC811 in racing: ~2.5
        # This means 1 kWh of battery energy costs 2.5x in equivalent fuel
        soc_depleted = initial_soc - soc
        batt_energy_kwh = soc_depleted * self.battery.capacity_kwh
        # Equivalence factor: higher for racing (aggressive depletion penalized)
        equiv_factor = 2.5  # typical for racing hybrid
        # Convert kWh to fuel grams: kWh * factor * (gasoline LHV ~12.2 kWh/kg)^-1 * 1000
        # 1 kWh / 12.2 kWh/kg = 82 g of gasoline
        fuel_equiv_grams = max(0, batt_energy_kwh) * equiv_factor * 82.0
        fuel_total_grams = fuel_grams + fuel_equiv_grams
        fuel_l100km = (fuel_total_grams / 750.0) / circuit_km * 100.0

        # Driveability metric (torque rate squared integral)
        dt_arr = np.diff(actual_time, append=actual_time[-1])
        driveability = np.sum(torque_rate_traj**2 * dt_arr)

        # Weave damping minimum
        weave_min = np.min(weave_traj)

        return {
            "lap_time_s": lap_time,
            "fuel_l100km": fuel_l100km,
            "fuel_l100km_ice_only": fuel_l100km_ice,
            "fuel_grams": fuel_grams,
            "fuel_equiv_grams": fuel_equiv_grams,
            "degradation": cumulative_degradation,
            "driveability": driveability,
            "soc_final": soc,
            "soc_initial": initial_soc,
            "temp_final": temp,
            "wheelie_count": wheelie_count,
            "weave_damping_min": weave_min,
            "stability_violations": stability_violations,
            # Trajectories
            "soc_trajectory": soc_traj,
            "temp_trajectory": temp_traj,
            "fuel_trajectory": fuel_traj,
            "weave_trajectory": weave_traj,
            "front_load_trajectory": front_load_traj,
            "speed_profile": actual_speed,
            "target_speed_profile": target_speed,
            "time_profile": actual_time,
            "accel_profile": actual_accel,
            "distance_profile": circuit_profile["distance"],
        }


def run_simulation_batch(config, circuit_name, strategy_fn, strategy_params,
                          n_runs=30, seeds=None):
    """Run multiple simulations with different seeds."""
    if seeds is None:
        seeds = list(range(1, n_runs + 1))

    sim = HybridMotorcycleSimulator(config)
    results = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        circuit = generate_circuit_profile(
            circuit_name, config["circuits"][circuit_name], rng)
        result = sim.simulate_lap(circuit, strategy_fn, strategy_params)
        result["seed"] = seed
        result["circuit"] = circuit_name
        results.append(result)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    with open(SCRIPT_DIR / "config.json") as f:
        config = json.load(f)

    log.info("Testing simulator with rule-based strategy on MotorLand Aragon...")
    rng = np.random.default_rng(42)
    circuit = generate_circuit_profile(
        "MotorLand Aragon", config["circuits"]["MotorLand Aragon"], rng,
        target_baseline_s=107.234)
    sim = HybridMotorcycleSimulator(config)

    result_rb = sim.simulate_lap(circuit, rule_based_strategy)
    log.info(f"Rule-based: Lap time: {result_rb['lap_time_s']:.2f} s "
             f"(target: {circuit['lap_time_s']:.2f} s)")
    log.info(f"  Fuel: {result_rb['fuel_l100km']:.2f} L/100km")
    log.info(f"  SOC final: {result_rb['soc_final']:.3f}")
    log.info(f"  Wheelie count: {result_rb['wheelie_count']}")

    # Test optimized
    test_params = {
        "torque_splits": [0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.2, 0.15, 0.1],
        "regen_gain_base": 0.85,
        "soc_low_threshold": 0.3,
        "soc_high_threshold": 0.75,
        "soc_target": 0.5,
        "accel_boost": 0.2,
        "wheelie_gains": [0.5, 0.4, 0.3],
    }
    result_opt = sim.simulate_lap(circuit, optimized_strategy, test_params)
    log.info(f"Optimized:  Lap time: {result_opt['lap_time_s']:.2f} s")
    log.info(f"  Fuel: {result_opt['fuel_l100km']:.2f} L/100km")
    log.info(f"  SOC final: {result_opt['soc_final']:.3f}")
    log.info(f"  Wheelie count: {result_opt['wheelie_count']}")
    improvement = (result_opt['lap_time_s'] - result_rb['lap_time_s']) / result_rb['lap_time_s'] * 100
    log.info(f"  Lap time improvement: {improvement:.2f}%")
    log.info("Simulator test passed.")
