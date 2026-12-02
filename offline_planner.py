"""Offline minimum-time planner: a nonlinear program (CasADi + IPOPT) over the whole lap.
`python offline_planner.py` solves it once and saves the raceline that the MPC (controller.py) tracks.

Formulation
-----------
* Independent variable: the arclength s along the centerline (so lap time is the objective
  and the track bounds are simple box constraints on n).
* States q = [n, xi, vx, vy, r, t]
      n   lateral offset from the centerline (left +)      xi  heading error to the centerline
      vx, vy, r  body velocities and yaw rate (as in DynamicSingleTrackModel)
      t   elapsed time  (so  minimise t(L))
  Controls u = [delta, ax], piecewise constant on every interval (same as the model).
* Dynamics: the DynamicSingleTrackModel equations (linear tires, friction circle, drag,
  rear-wheel drive / brake split), written once in model.py and used here in Frenet form:
      dq/ds = (dq/dt) / s_dot ,  dt/ds = 1 / s_dot
* Transcription: multiple shooting with Radau collocation (3 points, L-stable). The lateral
  tire mode of the model is stiff (~70 1/s), an explicit RK4 step of 5 m (0.4 s) is unstable,
  collocation is not.
* Start: the given state (n = 0, heading error, v0) with a free end, or a periodic "flying lap"
  (state at the end == state at the start).
* The model's two kinks (throttle/brake switch, friction min) are smoothed (set_smoothing);
  the MPC model uses the same smoothing, so raceline and controller are consistent.
"""
import json
import os
import time

import casadi as ca
import numpy as np

from DynamicSingleTrackModel import DynamicSingleTrackModel
from config import Config, PlannerConfig
from helpers import Track
from model import dynamic_frenet_rates, vehicle_derivative


class OfflineRacelineSolver:
    def __init__(self, config: Config, grip_margin=1.0):
        self.config = config
        self.model = DynamicSingleTrackModel(config)     # the parameters come from your model
        # Plan with a fraction of the real grip: a minimum-time raceline rides the friction limit, where the
        # tracking controller has no authority left (more steering only saturates the tires).
        self.grip_margin = grip_margin
        self.model.friction_coeff = config.friction_coeff * grip_margin
        self.m = self.model.mass  # vehicle mass
        self.lf = self.model.lf  # front wheelbase
        self.lr = self.model.lr  # rear wheelbase
        self.L = self.model.L  # total wheelbase
        self.Cx = self.model.Cx  # Drag coefficient
        self.rho = self.model.rho  # air density
        self.S = self.model.S  # Frontal projected area
        self.Cf = self.model.Cf  # front cornering stiffness
        self.Cr = self.model.Cr  # rear cornering stiffness
        self.Jz = self.model.Jz  # yaw moment of inertia
        self.beta = self.model.beta  # distribution factor for braking force
        self.friction_coeff = self.model.friction_coeff  # coefficient of friction (assumed constant for simplicity)

        self._vehicle_exact = self._vehicle_function(smooth=0.0)   # identical to the model
        self.set_smoothing(0.2)

    # ------------------------------------------------------------------ dynamics
    def _vehicle_function(self, smooth):
        state, ctrl = ca.SX.sym("state", 6), ca.SX.sym("ctrl", 2)
        return ca.Function("vehicle", [state, ctrl], [vehicle_derivative(self.model, state, ctrl, smooth)])

    def set_smoothing(self, eps):
        """Dynamics used by the NLP. eps > 0 smooths the two kinks of the model (the throttle/brake switch
        at ax = 0, width eps [m/s^2], and the friction-circle min); eps = 0 is exactly the model."""
        self.smoothing = eps
        q, u, kappa = ca.SX.sym("q", 6), ca.SX.sym("u", 2), ca.SX.sym("kappa")
        s_dot, dn, dxi, dvx, dvy, dr = dynamic_frenet_rates(self.model, q[0], q[1], q[2], q[3], q[4],
                                                            u[0], u[1], kappa, eps)
        dq_dt = ca.vertcat(dn, dxi, dvx, dvy, dr, 1.0)
        self._frenet = ca.Function("frenet", [q, u, kappa], [dq_dt / s_dot])   # dq/ds

    def check_against_model(self, n_samples=200, seed=0):
        """Largest relative difference between the exact CasADi dynamics and DynamicSingleTrackModel.state_derivative."""
        rng = np.random.default_rng(seed)
        err = 0.0
        for _ in range(n_samples):
            s = np.array([0, 0, rng.uniform(-3, 3), rng.uniform(3, 14), rng.uniform(-2, 2), rng.uniform(-1, 1)])
            u = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-8, 4)])
            ref = self.model.state_derivative(s, u)
            err = max(err, float(np.max(np.abs(np.array(self._vehicle_exact(s, u)).ravel() - ref) / (1 + np.abs(ref)))))
        return err

    # --------------------------------------------------------------------- solve
    def solve_offline_raceline(self, s_grid, kappa_grid, w_left, w_right, heading_error0=0.0, v0=6.0,
                               periodic=False, v_max=14.0, v_min=1.5, a_acc=4.0, a_brk=-8.0,
                               delta_max=np.deg2rad(30), margin=1.0, w_delta=1.0, w_ax=0.01, w_ax_abs=1e-6,
                               v_guess=None, guess=None, max_iter=3000, verbose=True):
        """Minimum-time lap on the grid. s_grid: (N,) node arclengths of a CLOSED track (the last interval
        wraps to node 0), kappa_grid / w_left / w_right: (N,) node values.

        Returns dict(n, xi, vx, vy, r, t, delta, ax, time) with the states at the N+1 nodes (node N = node 0
        one lap later) and controls on the N intervals, and the lap time."""
        N = len(s_grid)
        length = s_grid[-1] + (s_grid[-1] - s_grid[0]) / (N - 1)
        ds = np.diff(np.append(s_grid, length))
        kap = np.append(kappa_grid, kappa_grid[0])
        d = 3                                             # Radau collocation points per interval
        tau = np.append(0.0, ca.collocation_points(d, "radau"))
        C, D = np.zeros((d + 1, d + 1)), np.zeros(d + 1)
        for j in range(d + 1):
            p = np.poly1d([1.0])
            for r in range(d + 1):
                if r != j:
                    p *= np.poly1d([1.0, -tau[r]]) / (tau[j] - tau[r])
            D[j] = p(1.0)
            dp = np.polyder(p)
            for r in range(d + 1):
                C[j, r] = dp(tau[r])

        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Xc = [opti.variable(6, d) for _ in range(N)]
        U = opti.variable(2, N)

        for k in range(N):
            Xall = ca.horzcat(X[:, k], Xc[k])
            for j in range(1, d + 1):
                kappa_j = kap[k] + tau[j] * (kap[k + 1] - kap[k])
                f = self._frenet(Xc[k][:, j - 1], U[:, k], kappa_j)
                opti.subject_to(Xall @ C[:, j] == ds[k] * f)
            opti.subject_to(X[:, k + 1] == Xall @ D)

        # --- bounds
        n, xi, vx, vy, r = X[0, :], X[1, :], X[2, :], X[3, :], X[4, :]
        wl, wr = np.append(w_left, w_left[0]) - margin, np.append(w_right, w_right[0]) - margin
        opti.subject_to(opti.bounded(-wr, n.T, wl))
        # keep away from the singularity of the Frenet frame (the centre of curvature): 1 - n kappa >= 0.25
        opti.subject_to(1 - n.T * kap >= 0.25)
        opti.subject_to(opti.bounded(-1.2, xi, 1.2))
        opti.subject_to(opti.bounded(v_min, vx, v_max))
        opti.subject_to(opti.bounded(-3.0, vy, 3.0))
        opti.subject_to(opti.bounded(-2.5, r, 2.5))
        opti.subject_to(opti.bounded(-delta_max, U[0, :], delta_max))
        opti.subject_to(opti.bounded(a_brk, U[1, :], a_acc))
        for k in range(N):                                   # collocation states stay in the same ranges
            opti.subject_to(opti.bounded(v_min, Xc[k][2, :], v_max + 2))
            opti.subject_to(opti.bounded(-1.2, Xc[k][1, :], 1.2))

        # --- start / closure
        opti.subject_to(X[5, 0] == 0.0)
        if periodic:
            opti.subject_to(X[:5, 0] == X[:5, N])
        else:
            opti.subject_to(X[:5, 0] == [0.0, heading_error0, v0, 0.0, 0.0])

        # --- objective: lap time + small control-rate regularisation
        # (the tiny w_ax_abs term removes the flat directions: ax beyond the power / grip limit has no effect)
        reg = (w_delta * ca.sumsqr(U[0, 1:] - U[0, :-1]) + w_ax * ca.sumsqr(U[1, 1:] - U[1, :-1])
               + w_ax_abs * ca.sumsqr(U[1, :]))
        opti.minimize(X[5, N] + reg)

        # --- initial guess: a forward simulation of the model along the centerline (see simulate_guess)
        if guess is None:
            v_init = self._speed_guess(s_grid, kappa_grid, ds, v0, v_max, a_acc, a_brk) if v_guess is None else v_guess
            v_node = np.append(v_init, v_init[0])
            t_node = np.concatenate(([0.0], np.cumsum(ds / (0.5 * (v_node[:-1] + v_node[1:])))))
            gX = np.vstack((np.zeros(N + 1), np.zeros(N + 1), v_node, np.zeros(N + 1), kap * v_node, t_node))
            gU = np.vstack((np.clip(self.L * kap[:-1], -delta_max, delta_max), np.zeros(N)))
        else:
            gX, gU = guess
        opti.set_initial(X, gX)
        for k in range(N):
            # collocation points: node k+1 value blended with node k by tau
            Xk = np.column_stack([gX[:, k] + t * (gX[:, k + 1] - gX[:, k]) for t in tau[1:]])
            opti.set_initial(Xc[k], Xk)
        opti.set_initial(U, gU)

        opti.solver("ipopt", {"ipopt.max_iter": max_iter, "ipopt.tol": 1e-5, "ipopt.acceptable_tol": 1e-3,
                              "ipopt.print_level": 5 if verbose else 0, "print_time": verbose,
                              "ipopt.mu_strategy": "adaptive"})
        converged = True
        try:
            sol = opti.solve()
            get = sol.value
        except RuntimeError:                                   # keep the last iterate if IPOPT stopped early
            converged = False
            if verbose:
                print("IPOPT did not converge; using the last iterate")
            get = opti.debug.value
        Xv, Uv = get(X), get(U)
        return dict(n=Xv[0], xi=Xv[1], vx=Xv[2], vy=Xv[3], r=Xv[4], t=Xv[5], delta=Uv[0], ax=Uv[1],
                    time=float(Xv[5, N]), converged=converged)

    def simulate_guess(self, track, v_profile, v0, heading_error0=0.0, a_acc=4.0, a_brk=-8.0,
                       delta_max=np.deg2rad(30), dt=0.01, Kp=0.3, Kd=1.0, Kv=2.0):
        """Drive the model (RK4) along the centerline with feedforward + PD steering and a P speed
        controller following `v_profile` (per node); returns (X (6,N+1), U (2,N)) at the grid nodes.
        Used only as the starting point of the NLP: it already satisfies the dynamics."""
        s_nodes, N, Ltot = track.s_nodes, track.N, track.length
        sd = np.arange(0.0, Ltot, 1.0)                            # dense 1 m reference of the centerline
        pos, hd, kd = track.center(sd), track.heading_at(sd), track.kappa_at(sd)
        vd = np.interp(sd, s_nodes, np.append(v_profile, v_profile[0]))
        nrm = np.column_stack((-np.sin(hd), np.cos(hd)))
        f = self.model.state_derivative
        x = np.array([*pos[0], hd[0] + heading_error0, v0, 0.0, 0.0])
        i, lap_i, t = 0, 0, 0.0
        rec = []                                                    # s, n, xi, vx, vy, r, t, delta, ax
        while lap_i + i < len(sd) - 1 and t < 1500.0:
            idx = (np.arange(i - 3, i + 12)) % len(sd)
            i = int(idx[np.argmin(np.linalg.norm(pos[idx] - x[:2], axis=1))])
            if rec and i < 5 and rec[-1][0] > Ltot / 2:
                lap_i = len(sd)                                      # crossed the start/finish line
            if lap_i + i >= len(sd) - 1 and lap_i:
                break
            e_n = float(nrm[i] @ (x[:2] - pos[i]))
            e_psi = float((hd[i] - x[2] + np.pi) % (2 * np.pi) - np.pi)
            g = 8.0 / max(x[3], 8.0)                                  # gains scheduled with speed (stability)
            delta = float(np.clip(np.arctan(self.L * kd[i]) - Kp * g * g * e_n + Kd * g * e_psi, -delta_max, delta_max))
            ax = float(np.clip(Kv * (vd[i] - x[3]), a_brk, a_acc))
            u = np.array([delta, ax])
            rec.append((i + lap_i, e_n, -e_psi, x[3], x[4], x[5], t, delta, ax))
            k1 = f(x, u); k2 = f(x + 0.5 * dt * k1, u); k3 = f(x + 0.5 * dt * k2, u); k4 = f(x + dt * k3, u)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        rec = np.array(rec)
        s_sim = np.maximum.accumulate(rec[:, 0].astype(float))
        gX = np.vstack([np.interp(s_nodes, s_sim, rec[:, c]) for c in range(1, 7)])
        gU = np.zeros((2, N))
        for k in range(N):
            sel = (s_sim >= s_nodes[k]) & (s_sim < s_nodes[k + 1])
            gU[:, k] = rec[sel, 7:9].mean(axis=0) if sel.any() else gU[:, max(k - 1, 0)]
        return gX, gU

    def _speed_guess(self, s_grid, kappa_grid, ds, v0, v_max, a_acc, a_brk, safety=0.6):
        """Quasi-steady-state speed profile used as the NLP's starting point: corner speed from the grip
        (friction x (weight + downforce)), then forward / backward passes with the power-limited
        acceleration and the grip-limited braking. `safety` scales every limit down (feasible start)."""
        m = self.model
        mu, g = m.friction_coeff, 9.81
        c = 0.5 * m.rho * m.Cz * m.S / m.mass                   # downforce acceleration per v^2
        k_eff = np.maximum(np.abs(kappa_grid) - safety * mu * c, 1e-9)
        v = np.minimum(v_max, np.sqrt(safety * mu * g / k_eff))
        v[0] = min(v[0], v0)

        def a_forward(vv):                                      # power- and traction-limited acceleration
            a_pow = (m.power_max / np.maximum(vv, 1.0) - 0.5 * m.rho * vv ** 2 * m.Cx * m.S) / m.mass
            return safety * min(a_acc, a_pow, mu * (g + c * vv ** 2) * m.lf / m.L)

        def a_back(vv):                                         # braking: grip-limited deceleration
            return safety * min(-a_brk, mu * (g + c * vv ** 2))

        N = len(kappa_grid)
        for _ in range(2):                                      # two passes handle the lap closure
            for k in range(N):
                j = (k + 1) % N
                v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * max(a_forward(v[k]), 0.0) * ds[k]))
            for k in range(N - 1, -1, -1):
                j = (k + 1) % N
                v[k] = min(v[k], np.sqrt(v[j] ** 2 + 2 * a_back(v[j]) * ds[k]))
        return v


# ------------------------------------------------------------------- raceline file
def plan_raceline(config=None, planner=None, track=None, periodic=False, verbose=True, **kwargs):
    """Solve the lap and return the raceline dict (see save_raceline). If IPOPT does not converge at the
    target speed cap, the cap is raised step by step, every solve warm-started from the previous one."""
    config, planner = config or Config(), planner or PlannerConfig()
    track = track or Track(planner.track_csv, planner.ds)
    solver = OfflineRacelineSolver(config, planner.grip_margin)
    ds_arr = np.diff(track.s_nodes)
    t0 = time.time()

    def solve(v_cap, guess=None, max_iter=3000, quiet=False):
        if guess is None:
            vg = solver._speed_guess(track.s, track.kappa, ds_arr, planner.v0, v_cap, planner.a_acc, planner.a_brk)
            guess = solver.simulate_guess(track, vg, planner.v0, 0.0, planner.a_acc, planner.a_brk, planner.delta_max)
        return solver.solve_offline_raceline(track.s, track.kappa, track.wl, track.wr, heading_error0=0.0,
                                             v0=planner.v0, periodic=periodic, v_max=v_cap, v_min=planner.v_min,
                                             a_acc=planner.a_acc, a_brk=planner.a_brk, delta_max=planner.delta_max,
                                             margin=planner.margin, guess=guess, max_iter=max_iter,
                                             verbose=verbose and not quiet, **kwargs)

    # The NLP is hard to solve cold at a high speed cap, so the cap is raised step by step (continuation):
    # solve at a low cap from the simulated guess, then every solve is warm-started from the previous one.
    # The step grows when a solve is easy and is halved when IPOPT fails.
    def as_guess(sol):
        return (np.vstack((sol["n"], sol["xi"], sol["vx"], sol["vy"], sol["r"], sol["t"])),
                np.vstack((sol["delta"], sol["ax"])))

    cap = min(planner.v_cont_start, planner.v_max)
    sol = solve(cap, None, 1500, quiet=True)
    if not sol["converged"]:
        raise RuntimeError(f"the NLP did not converge at the starting cap of {cap:.0f} m/s")
    if verbose:
        print(f"  v_max = {cap:5.1f} m/s: lap {sol['time']:6.1f} s  ({time.time() - t0:.0f} s elapsed)")
    step = 3.0
    while cap < planner.v_max - 1e-9:
        new_cap = min(cap + step, planner.v_max)
        trial = solve(new_cap, as_guess(sol), 600, quiet=True)
        if trial["converged"]:
            cap, sol, step = new_cap, trial, min(step * 1.3, 8.0)
            if verbose:
                print(f"  v_max = {cap:5.1f} m/s: lap {sol['time']:6.1f} s  ({time.time() - t0:.0f} s elapsed)")
        else:
            step *= 0.5
            if step < 0.2:
                raise RuntimeError(f"the NLP stopped converging at a speed cap of {new_cap:.1f} m/s")

    # controls live on the intervals; give each node the average of its two neighbouring intervals
    def at_nodes(u):
        return np.concatenate(([u[0]], 0.5 * (u[1:] + u[:-1]), [u[-1]]))

    x, y, yaw = track.frenet_to_cartesian(track.s_nodes, sol["n"], sol["xi"])
    return dict(s=track.s_nodes, n=sol["n"], xi=sol["xi"], vx=sol["vx"], vy=sol["vy"], r=sol["r"], t=sol["t"],
                delta=at_nodes(sol["delta"]), ax=at_nodes(sol["ax"]), x=x, y=y, yaw=yaw,
                lap_time=sol["time"], length=track.length, solve_time=time.time() - t0,
                converged=sol["converged"])


def save_raceline(path, raceline, planner=None):
    planner = planner or PlannerConfig()
    cfg = Config()
    meta = dict(track_csv=planner.track_csv, ds=planner.ds, margin=planner.margin, v_max=planner.v_max,
                a_acc=planner.a_acc, a_brk=planner.a_brk, delta_max=planner.delta_max,
                grip_margin=planner.grip_margin, mass=cfg.mass, friction_coeff=cfg.friction_coeff)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, meta=json.dumps(meta), **{k: np.asarray(v) for k, v in raceline.items()})


def load_raceline(path, track=None):
    """Load the saved raceline; raises if it was made for a different track length."""
    data = np.load(path, allow_pickle=False)
    raceline = {k: data[k] for k in data.files if k != "meta"}
    raceline["meta"] = json.loads(str(data["meta"]))
    for k in ("lap_time", "length", "solve_time"):
        raceline[k] = float(raceline[k])
    if track is not None and abs(raceline["length"] - track.length) > 1e-6:
        raise ValueError("the raceline was planned for a different track; run offline_planner.py again")
    return raceline


if __name__ == "__main__":
    planner = PlannerConfig()
    solver = OfflineRacelineSolver(Config(), planner.grip_margin)
    print("CasADi dynamics vs DynamicSingleTrackModel, max relative difference:", solver.check_against_model())
    raceline = plan_raceline(Config(), planner)
    save_raceline(planner.raceline_file, raceline, planner)
    print(f"Raceline saved to {planner.raceline_file}: lap time {raceline['lap_time']:.1f} s, "
          f"speed {raceline['vx'].min():.1f}-{raceline['vx'].max():.1f} m/s, solved in {raceline['solve_time']:.0f} s")
