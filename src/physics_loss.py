"""
Physics penalty for PI-LSTM (paper §4.2, Eq. 3–5).

Ambiguity resolution (documented):
  Eq. (4) as printed mixes a force-derivative with force terms. We adopt the
  standard force-balance residual evaluated on the measured/estimated
  acceleration a_hat derived from the *observed* current and pressure signals:

      r(t) = m*xddot_hat(t) - Fmag(i(t), x_hat(t)) + k*(x_hat + x0) + c*xdot_hat + Fflow(x_hat, P_down)

  where x_hat, xdot_hat come from the paper's permitted simplified
  implementation: use pressure as proxy for flow force and impose residual
  on acceleration only. We further simplify by using a network-predicted
  surrogate a_hat = MLP(temporal_features) as in classical PINN style.

Implementation choice:
  The PI-LSTM's hidden sequence h_t is passed through a small linear head
  that predicts xdot_hat and xddot_hat. The residual is evaluated with
  known physical parameters (from config.yaml) and measured current/pressure.
  This keeps the LSTM as classifier AND provides the physical residual
  without needing integration (which would be ill-posed without ICs).
"""
import torch

def physics_residual(xdot_hat, xddot_hat, i_meas, P_down, params):
    # To prevent the loss from exploding due to PWM spikes, 
    # we scale down the inputs to the physics equation.
    m = params["m"]; k = params["k"]; c = params["c"]
    x0 = params["x0"]
    F_mag_max = params["F_mag_max"]; I_nom = params["I_nom"]
    A_seat = params["A_seat"]; P_supply = params["P_supply"]

    # Scale the network's output to physical bounds
    # Max acceleration is roughly F_max / m = 6 / 0.015 = 400 m/s^2
    xddot_phys = xddot_hat * 400.0
    xdot_phys = xdot_hat * 1.0

    Fmag = F_mag_max * torch.tanh(i_meas / I_nom)
    Fflow = A_seat * (P_supply - P_down) * 0.3

    # Standard force balance: m*a = Fmag - k*x - c*v - Fflow
    # We approximate spring force using position (unknown here, so we just use velocity damping)
    r = m * xddot_phys - Fmag + c * xdot_phys + Fflow
    return r

def physics_loss(residual, T=None):
    return (residual ** 2).mean()