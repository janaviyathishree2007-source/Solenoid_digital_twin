"""
Coupled electromechanical–pneumatic model of a 3/2 NC solenoid valve.

State vector y = [i, x, xdot, P_down]
  i       : coil current           [A]
  x       : plunger position       [m]   (0 = closed, x_max = open)
  xdot    : plunger velocity       [m/s]
  P_down  : downstream pressure    [Pa]

Equations (paper §3.1):
  Electrical : L(x) di/dt = V(t) - R i - i * dL/dx * xdot     (1)
  Mechanical : m xddot = Fmag(i,x) - k(x+x0) - c xdot - Fflow  (2)
  Pneumatic  : orifice mass flow -> capacitance pressure rise
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from scipy.integrate import solve_ivp


@dataclass
class ValveParams:
    R: float = 12.0
    L0: float = 0.08
    L1: float = 0.14
    m: float = 0.015
    k: float = 120.0
    c: float = 1.5
    x0: float = 2.0e-3
    x_max: float = 0.8e-3
    F_mag_max: float = 6.0
    I_nom: float = 0.5            # A, nominal steady-state current
    Cd: float = 0.62
    A_seat: float = 3.14e-6
    P_supply: float = 6.0e5
    P_atm: float = 1.0e5
    T_supply: float = 298.15
    V_chamber: float = 1.0e-5     # m^3
    R_air: float = 287.0
    gamma: float = 1.4

    # Fault knobs (set to nominal by default)
    c_multiplier: float = 1.0
    R_fractional_increase: float = 0.0
    Cd_fractional_decrease: float = 0.0


def L_of_x(x: float, p: ValveParams) -> float:
    # Inductance decreases as plunger moves toward open (air gap closes)
    s = np.clip(x / p.x_max, 0.0, 1.0)
    return p.L1 + (p.L0 - p.L1) * s


def dL_dx(p: ValveParams) -> float:
    return (p.L0 - p.L1) / p.x_max


def Fmag(i: float, x: float, p: ValveParams) -> float:
    # Saturating electromagnetic force, zero at zero current
    s = np.clip(x / p.x_max, 0.0, 1.0)
    return p.F_mag_max * np.tanh(i / p.I_nom) * (1.0 - 0.5 * s)


def Fflow(x: float, P_down: float, p: ValveParams) -> float:
    # Pneumatic force on plunger due to pressure differential across seat
    dP = p.P_supply - P_down
    area = p.A_seat * max(x / p.x_max, 0.0)
    return area * dP * 0.3   # coefficient lumps seat geometry effect


def orifice_mdot(x: float, P_down: float, p: ValveParams) -> float:
    Cd = p.Cd * (1.0 - p.Cd_fractional_decrease)
    A = p.A_seat * max(x / p.x_max, 0.0)
    P_up = p.P_supply
    if P_down >= P_up:
        return 0.0
    # Choked / subsonic isentropic orifice
    r = P_down / P_up
    r_crit = (2.0 / (p.gamma + 1.0)) ** (p.gamma / (p.gamma - 1.0))
    if r <= r_crit:
        flow_fn = np.sqrt(p.gamma / (p.R_air * p.T_supply)) * \
                  (2.0 / (p.gamma + 1.0)) ** ((p.gamma + 1.0) / (2 * (p.gamma - 1.0)))
    else:
        flow_fn = np.sqrt(2 * p.gamma / (p.R_air * p.T_supply * (p.gamma - 1.0)) *
                          (r ** (2 / p.gamma) - r ** ((p.gamma + 1) / p.gamma)))
    return Cd * A * P_up * flow_fn


def voltage_input(t: float, switch_freq: float, v_on: float = 24.0) -> float:
    # PWM at switch_freq, 50% duty
    period = 1.0 / switch_freq
    return v_on if (t % period) < 0.5 * period else 0.0


def rhs(t, y, p: ValveParams, switch_freq: float):
    i, x, xdot, P_d = y
    R_eff = p.R * (1.0 + p.R_fractional_increase)
    c_eff = p.c * p.c_multiplier

    L = L_of_x(x, p)
    dLdx = dL_dx(p)
    V = voltage_input(t, switch_freq)

    di = (V - R_eff * i - i * dLdx * xdot) / L

    # Mechanical: prevent penetration of hard stops
    xdd = (Fmag(i, x, p) - p.k * (x + p.x0) - c_eff * xdot - Fflow(x, P_d, p)) / p.m
    if x <= 0.0 and xdd < 0: xdd = 0.0
    if x >= p.x_max and xdd > 0: xdd = 0.0

    # Pneumatic: chamber capacitance, mass balance
    mdot = orifice_mdot(x, P_d, p)
    # m_dot in -> dP/dt via ideal gas at const T and V
    dP = mdot * p.R_air * p.T_supply / p.V_chamber

    return [di, xdot, xdd, dP]


def simulate_run(p: ValveParams, fs: int, duration: float, switch_freq: float,
                 rng: np.random.Generator) -> dict:
    t_eval = np.arange(0.0, duration, 1.0 / fs)
    y0 = [0.0, 0.0, 0.0, p.P_atm]
    sol = solve_ivp(
        lambda t, y: rhs(t, y, p, switch_freq),
        (0.0, duration), y0, t_eval=t_eval,
        method="RK45", rtol=1e-5, atol=1e-8, max_step=1.0 / (10 * fs),
    )
    i, x, xdot, Pd = sol.y
    # Inject sensor noise
    i_meas = i + rng.normal(0, 0.005, i.shape)
    P_up_meas = np.full_like(i, p.P_supply) + rng.normal(0, 2000, i.shape)
    return {
        "t": t_eval,
        "current": i_meas,
        "pressure_down": Pd,
        "pressure_up": P_up_meas,
        "plunger_pos": x,          # ground truth, validation only
    }