"""CasADi models of the vehicle: the shared dynamics (used by the offline NLP and the MPC) and the
two acados models, a kinematic and a dynamic bicycle, both written in Frenet coordinates.

Frenet states: s (progress along the centerline), n (lateral offset, left +), xi (heading error).
Both acados models take the steering angle `delta` and the longitudinal acceleration `ax` as STATES
and their rates [d_delta, jerk] as inputs (like the acados race_cars example), so the commands are
smooth and rate limits are plain box bounds.
"""
import casadi as ca
import numpy as np
from acados_template import AcadosModel


# ----------------------------------------------------------------- shared dynamics
def vehicle_derivative(veh, state, ctrl, smooth=0.0):
    """CasADi twin of DynamicSingleTrackModel.state_derivative.

    state = [x, y, yaw, vx, vy, r], ctrl = [delta, ax]  ->  d/dt of the same 6 states.
    `veh` is a DynamicSingleTrackModel (it provides every parameter).
    smooth > 0 replaces the two kinks of the model by smooth versions, which gradient-based solvers
    need: the throttle/brake switch at ax = 0 (tanh blend of width `smooth` [m/s^2]) and the min() of
    the friction circle. smooth = 0 is exactly the numpy model."""
    yaw, vx, vy, r = state[2], state[3], state[4], state[5]
    delta, ax = ctrl[0], ctrl[1]
    m, lf, lr, L = veh.mass, veh.lf, veh.lr, veh.L

    alpha_f = delta - ca.atan2(vy + lf * r, vx)
    alpha_r = -ca.atan2(vy - lr * r, vx)
    Fyf, Fyr = veh.Cf * alpha_f, veh.Cr * alpha_r
    Fd = 0.5 * veh.rho * vx ** 2 * veh.Cx * veh.S

    # engine power limit on the drive force: F * vx <= power_max
    p_lim = veh.power_max / ca.fmax(vx, 1.0)
    if smooth > 0:
        F_drive = 0.5 * (m * ax + Fd + p_lim - ca.sqrt((m * ax + Fd - p_lim) ** 2 + 1e4))   # smooth min
        w = 0.5 * (1 + ca.tanh(ax / smooth))                       # 1 when driving, 0 when braking
        Fxr = w * F_drive + (1 - w) * (1 - veh.beta) * m * ax
        Fxf = (1 - w) * veh.beta * m * ax
    else:
        driving = ax >= 0
        Fxr = ca.if_else(driving, ca.fmin(m * ax + Fd, p_lim), (1 - veh.beta) * m * ax)
        Fxf = ca.if_else(driving, 0.0, veh.beta * m * ax)

    def friction_limit(Fx, Fy, Fz):
        if smooth > 0:
            ratio = veh.friction_coeff * Fz / ca.sqrt(Fx ** 2 + Fy ** 2 + 1.0)    # F_max / |F|
            scale = 0.5 * (1 + ratio - ca.sqrt((1 - ratio) ** 2 + 1e-3))           # smooth min(1, ratio)
        else:
            scale = ca.fmin(1.0, veh.friction_coeff * Fz / ca.fmax(ca.sqrt(Fx ** 2 + Fy ** 2), 1e-9))
        return Fx * scale, Fy * scale

    F_down = 0.5 * veh.rho * vx ** 2 * veh.Cz * veh.S                       # downforce, split front / rear
    Fxf, Fyf = friction_limit(Fxf, Fyf, m * 9.81 * lr / L + veh.aero_front * F_down)
    Fxr, Fyr = friction_limit(Fxr, Fyr, m * 9.81 * lf / L + (1 - veh.aero_front) * F_down)

    cd, sd = ca.cos(delta), ca.sin(delta)
    dvx = (Fxr - Fd - Fyf * sd + Fxf * cd + m * vy * r) / m
    dvy = (Fyr + Fyf * cd + Fxf * sd - m * vx * r) / m
    dr = (lf * (Fyf * cd + Fxf * sd) - lr * Fyr) / veh.Jz
    dx = vx * ca.cos(yaw) - vy * ca.sin(yaw)
    dy = vx * ca.sin(yaw) + vy * ca.cos(yaw)
    return ca.vertcat(dx, dy, r, dvx, dvy, dr)


def dynamic_frenet_rates(veh, n, xi, vx, vy, r, delta, ax, kappa, smooth=0.0):
    """Time derivatives of the dynamic bicycle in Frenet coordinates.
    Returns (s_dot, n_dot, xi_dot, vx_dot, vy_dot, r_dot)."""
    d = vehicle_derivative(veh, ca.vertcat(0, 0, 0, vx, vy, r), ca.vertcat(delta, ax), smooth)
    s_dot = (vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * kappa)
    return s_dot, vx * ca.sin(xi) + vy * ca.cos(xi), r - kappa * s_dot, d[3], d[4], d[5]


def kinematic_frenet_rates(veh, n, xi, v, delta, ax, kappa):
    """Same for the kinematic bicycle of KinematicSingleTrackModel (no tire slip, v is the speed).
    Returns (s_dot, n_dot, xi_dot, v_dot, yaw_rate)."""
    K = veh.mass / veh.L ** 2 * ((veh.Cr * veh.lr - veh.Cf * veh.lf) / veh.Cf / veh.Cr)   # stability factor
    beta = ca.atan(veh.lr / veh.L * ca.tan(delta))
    yaw_rate = v * ca.tan(delta) / veh.L / (1 + K * v ** 2)
    s_dot = v * ca.cos(xi + beta) / (1 - n * kappa)
    return s_dot, v * ca.sin(xi + beta), yaw_rate - kappa * s_dot, ax, yaw_rate


# ------------------------------------------------------------------- acados models
class _FrenetBicycle:
    """Common part: builds the AcadosModel from the explicit dynamics `f_expl`."""
    name = None
    state_names = ()
    input_names = ("d_delta", "jerk")

    def _finish(self, x, u, f_expl, h=None):
        xdot = ca.SX.sym("xdot", x.size()[0])
        model = AcadosModel()
        model.name = self.name
        model.x, model.xdot, model.u = x, xdot, u
        model.f_expl_expr = f_expl
        model.f_impl_expr = xdot - f_expl
        if h is not None:
            model.con_h_expr = h
        self.model = model
        self.nx, self.nu = x.size()[0], u.size()[0]

    def export_model(self):
        return self.model

    def idx(self, name):
        return self.state_names.index(name)


class DynamicBicycleModel(_FrenetBicycle):
    """x = [s, n, xi, vx, vy, r, delta, ax],  u = [d_delta, jerk].
    The tire forces (linear tires, friction circle, drag, rear drive / brake split) come from
    `vehicle_derivative`, i.e. they are the equations of DynamicSingleTrackModel."""
    name = "dynamic_bicycle"
    state_names = ("s", "n", "xi", "vx", "vy", "r", "delta", "ax")

    def __init__(self, veh, track, smooth=0.2):
        s, n, xi, vx, vy, r, delta, ax = (ca.SX.sym(k) for k in self.state_names)
        u = ca.vertcat(*(ca.SX.sym(k) for k in self.input_names))
        kappa = track.kappa_interpolant()(s)
        s_dot, n_dot, xi_dot, dvx, dvy, dr = dynamic_frenet_rates(veh, n, xi, vx, vy, r, delta, ax, kappa, smooth)
        f = ca.vertcat(s_dot, n_dot, xi_dot, dvx, dvy, dr, u[0], u[1])
        self._finish(ca.vertcat(s, n, xi, vx, vy, r, delta, ax), u, f)


class KinematicBicycleModel(_FrenetBicycle):
    """x = [s, n, xi, v, delta, ax],  u = [d_delta, jerk]. Kinematic bicycle (no tire slip). The friction
    circle on the body accelerations is the nonlinear constraint
        h = ax^2 + a_lat^2 - (f mu (g + c v^2))^2 <= 0 ,   c = 0.5 rho Cz S / m  (the downforce adds grip),
    f = `friction_fraction` (< 1: the kinematic model has no tire dynamics, so stay away from the limit)."""
    name = "kinematic_bicycle"
    state_names = ("s", "n", "xi", "v", "delta", "ax")

    def __init__(self, veh, track, friction_fraction=0.8):
        s, n, xi, v, delta, ax = (ca.SX.sym(k) for k in self.state_names)
        u = ca.vertcat(*(ca.SX.sym(k) for k in self.input_names))
        kappa = track.kappa_interpolant()(s)
        s_dot, n_dot, xi_dot, v_dot, yaw_rate = kinematic_frenet_rates(veh, n, xi, v, delta, ax, kappa)
        f = ca.vertcat(s_dot, n_dot, xi_dot, v_dot, u[0], u[1])
        c = 0.5 * veh.rho * veh.Cz * veh.S / veh.mass
        h = ca.vertcat(ax ** 2 + (v * yaw_rate) ** 2 - (friction_fraction * veh.friction_coeff * (9.81 + c * v ** 2)) ** 2)
        self._finish(ca.vertcat(s, n, xi, v, delta, ax), u, f, h)


def make_model(model_type, veh, track, smooth=0.2, friction_fraction=0.8):
    if model_type == "dynamic":
        return DynamicBicycleModel(veh, track, smooth)
    if model_type == "kinematic":
        return KinematicBicycleModel(veh, track, friction_fraction)
    raise ValueError(f"unknown model_type {model_type!r}")


def plant_to_model_state(model_type, s, n, xi, plant_state, delta, ax):
    """Map the plant state [x, y, yaw, vx, vy, r] (+ Frenet s, n, xi and the applied command) to the
    state vector of the acados model."""
    vx, vy, r = plant_state[3], plant_state[4], plant_state[5]
    if model_type == "dynamic":
        return np.array([s, n, xi, vx, vy, r, delta, ax])
    return np.array([s, n, xi, np.hypot(vx, vy), delta, ax])
