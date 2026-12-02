"""Model predictive controller (acados) that tracks the saved NLP raceline.

OCP (Frenet frame, like the acados race_cars example, structure like the bipedal-robot MPC):
  * model:   KinematicBicycleModel / DynamicBicycleModel from model.py; delta and ax are states,
             their rates [d_delta, jerk] are the inputs
  * cost:    LINEAR_LS, y = [state; input]. The state reference (s, n, xi, v, ... ) comes from the raceline
             at the times the raceline passes the current progress, so the controller follows the
             planned speed profile and path (progress is re-anchored to the car at every step)
  * limits:  steering / acceleration / speed boxes, input-rate boxes, track edges as soft bounds on n
             (per stage, from the track widths at the reference progress), kinematic model: a soft
             friction-circle constraint
  * solver:  SQP_RTI (one QP per step), HPIPM, Gauss-Newton, ERK integrator
"""
import hashlib
import pathlib
import time

import numpy as np
import scipy.linalg
from acados_template import AcadosOcp, AcadosOcpSolver

from DynamicSingleTrackModel import DynamicSingleTrackModel
from model import make_model


class ModelPredictiveController:
    def __init__(self, mpc_config, vehicle_config, track, raceline):
        self.cfg = mpc_config
        self.vehicle_config = vehicle_config
        self.track = track
        self.horizon = mpc_config.horizon
        self.dt_mpc = mpc_config.dt_mpc
        self.T_horizon = self.horizon * self.dt_mpc
        self.dynamic = mpc_config.model_type == "dynamic"

        # Create model
        veh = DynamicSingleTrackModel(vehicle_config)
        self.model_obj = make_model(mpc_config.model_type, veh, track, mpc_config.smooth,
                                    mpc_config.kin_friction_fraction)
        model = self.model_obj.export_model()
        self.nx, self.nu = self.model_obj.nx, self.model_obj.nu
        self.i_n = self.model_obj.idx("n")
        self.i_v = self.model_obj.idx("vx" if self.dynamic else "v")
        self.i_delta, self.i_ax = self.model_obj.idx("delta"), self.model_obj.idx("ax")

        self._build_reference(raceline)

        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = self.horizon
        ocp.solver_options.tf = self.T_horizon

        # Weights / cost
        Q = np.diag(mpc_config.Q_dynamic if self.dynamic else mpc_config.Q_kinematic)
        R = np.diag(mpc_config.R)
        ocp.cost.cost_type = "LINEAR_LS"
        ocp.cost.cost_type_e = "LINEAR_LS"
        ocp.cost.W = scipy.linalg.block_diag(Q, R)
        ocp.cost.W_e = mpc_config.Q_e_scale * Q
        ocp.cost.Vx = np.vstack((np.eye(self.nx), np.zeros((self.nu, self.nx))))
        ocp.cost.Vu = np.vstack((np.zeros((self.nx, self.nu)), np.eye(self.nu)))
        ocp.cost.Vx_e = np.eye(self.nx)
        ocp.cost.yref = np.zeros(self.nx + self.nu)
        ocp.cost.yref_e = np.zeros(self.nx)

        self.create_constraints(ocp)

        ocp.solver_options.integrator_type = mpc_config.integrator_type
        ocp.solver_options.sim_method_num_stages = mpc_config.sim_method_num_stages
        ocp.solver_options.sim_method_num_steps = mpc_config.sim_method_num_steps
        ocp.solver_options.hessian_approx = mpc_config.hessian_approx
        ocp.solver_options.nlp_solver_type = mpc_config.nlp_solver_type
        ocp.solver_options.qp_solver = mpc_config.qp_solver

        self.ocp = ocp
        code_dir = pathlib.Path(__file__).parent / "c_generated_code" / model.name
        ocp.code_export_directory = str(code_dir)
        json_file = str(code_dir / f"{model.name}_ocp.json")
        # Regenerate + compile only when needed (first run, or the model / config / track changed)
        stamp = code_dir / ".source_hash"
        digest = self._source_hash()
        rebuild = (mpc_config.rebuild or not pathlib.Path(json_file).exists()
                   or not stamp.exists() or stamp.read_text() != digest)
        if rebuild:
            print(f"acados: generating and compiling the {model.name} solver...")
        self.solver = AcadosOcpSolver(ocp, json_file=json_file, build=rebuild, generate=rebuild)
        if rebuild:
            stamp.write_text(digest)
        self._first_call = True
        self._X = self._U = None

    # ------------------------------------------------------------------ setup
    def _source_hash(self):
        root = pathlib.Path(__file__).parent
        h = hashlib.sha1(f"{self.track.ds}|{self.cfg.model_type}".encode())
        for f in ("model.py", "controller.py", "config.py", "helpers.py", self.track.csv_file):
            h.update((root / f).read_bytes())
        return h.hexdigest()

    def create_constraints(self, ocp):
        """Boxes on [n, v, delta, ax] (n is soft: the track edges), boxes on the input rates and, for the
        kinematic model, the friction circle  ax^2 + a_lat^2 <= (f mu g)^2  as a soft nonlinear constraint."""
        cfg = self.cfg
        big = 100.0
        idxbx = np.array([self.i_n, self.i_v, self.i_delta, self.i_ax])
        lbx = np.array([-big, cfg.v_min, -cfg.delta_max, cfg.ax_min])
        ubx = np.array([big, cfg.v_max, cfg.delta_max, cfg.ax_max])
        ocp.constraints.x0 = np.zeros(self.nx)
        ocp.constraints.idxbx, ocp.constraints.lbx, ocp.constraints.ubx = idxbx, lbx, ubx
        ocp.constraints.idxbx_e, ocp.constraints.lbx_e, ocp.constraints.ubx_e = idxbx, lbx, ubx
        ocp.constraints.idxbu = np.arange(self.nu)
        ocp.constraints.lbu = np.array([-cfg.ddelta_max, -cfg.jerk_max])
        ocp.constraints.ubu = np.array([cfg.ddelta_max, cfg.jerk_max])

        # soft track edges: slack on the first bound (n)
        ocp.constraints.idxsbx = np.array([0])
        ocp.constraints.idxsbx_e = np.array([0])
        zl, Zl = [cfg.z_track[0]], [cfg.z_track[1]]
        if not self.dynamic:
            ocp.constraints.lh = np.array([-1e6])      # h = a^2 - (f mu (g + c v^2))^2 <= 0 (see model.py)
            ocp.constraints.uh = np.array([0.0])
            ocp.constraints.idxsh = np.array([0])
            zl.append(cfg.z_friction[0])
            Zl.append(cfg.z_friction[1])
        ocp.cost.zl, ocp.cost.zu = np.array(zl), np.array(zl)
        ocp.cost.Zl, ocp.cost.Zu = np.array(Zl), np.array(Zl)
        ocp.cost.zl_e, ocp.cost.zu_e = np.array(zl[:1]), np.array(zl[:1])
        ocp.cost.Zl_e, ocp.cost.Zu_e = np.array(Zl[:1]), np.array(Zl[:1])

    def _build_reference(self, raceline):
        """Raceline -> arrays over two laps (so the horizon can run over the finish line)."""
        rl, L = raceline, self.track.length
        T = float(rl["t"][-1])
        names = self.model_obj.state_names
        src = {"n": "n", "xi": "xi", "vx": "vx", "v": "vx", "vy": "vy", "r": "r", "delta": "delta", "ax": "ax"}
        cols = [None if k == "s" else np.asarray(rl[src[k]]) for k in names]
        self.ref_s = np.concatenate((rl["s"], rl["s"][1:] + L))
        self.ref_t = np.concatenate((rl["t"], rl["t"][1:] + T))
        self.ref_cols = [None if c is None else np.concatenate((c, c[1:])) for c in cols]
        self.lap_time = T

    # ------------------------------------------------------------- reference
    def reference(self, s_now):
        """State reference at the N+1 stages, for progress s_now: times are anchored where the raceline
        passes s_now, then advance by dt_mpc per stage. Returns (Xref (N+1, nx), s_ref (N+1,))."""
        t0 = np.interp(s_now, self.ref_s, self.ref_t)
        s_ref = np.interp(t0 + self.dt_mpc * np.arange(self.horizon + 1), self.ref_t, self.ref_s)
        X = np.empty((self.horizon + 1, self.nx))
        for k, col in enumerate(self.ref_cols):
            X[:, k] = s_ref if col is None else np.interp(s_ref, self.ref_s, col)
        return X, s_ref

    # --------------------------------------------------------------- control
    def compute_control(self, state):
        """state: model state vector (see model.plant_to_model_state). Returns a dict with the commands
        `delta`, `ax` (the values reached after one stage), the predicted trajectory and solver info."""
        N, cfg = self.horizon, self.cfg
        Xref, s_ref = self.reference(state[0])

        # references
        for j in range(N):
            self.solver.set(j, "yref", np.concatenate((Xref[j], np.zeros(self.nu))))
        self.solver.set(N, "yref", Xref[N])

        # per-stage track edges on n:  -(w_right - margin) <= n <= w_left - margin
        wl, wr = self.track.widths_at(s_ref)
        for j in range(1, N + 1):
            self.solver.set(j, "lbx", np.array([-(wr[j] - cfg.margin), cfg.v_min, -cfg.delta_max, cfg.ax_min]))
            self.solver.set(j, "ubx", np.array([wl[j] - cfg.margin, cfg.v_max, cfg.delta_max, cfg.ax_max]))

        # initial state
        self.solver.set(0, "lbx", state)
        self.solver.set(0, "ubx", state)

        # warm start: the raceline the first time, then the previous solution shifted by one stage
        if self._first_call:
            for j in range(N + 1):
                self.solver.set(j, "x", Xref[j])
            for j in range(N):
                self.solver.set(j, "u", np.zeros(self.nu))
        elif self._X is not None:
            for j in range(N):
                self.solver.set(j, "x", self._X[j + 1])
            self.solver.set(N, "x", self._X[N])
            for j in range(N - 1):
                self.solver.set(j, "u", self._U[j + 1])
            self.solver.set(N - 1, "u", self._U[N - 1])

        t_wall = time.perf_counter()
        # RTI = one linearisation + QP per call; several calls on the same data make it a (cheap) SQP
        n_iter = cfg.init_iterations if self._first_call else cfg.rti_iterations
        for _ in range(n_iter):
            status = self.solver.solve()
        self._first_call = False
        solve_ms = (time.perf_counter() - t_wall) * 1000.0

        self._X = np.array([self.solver.get(j, "x") for j in range(N + 1)])
        self._U = np.array([self.solver.get(j, "u") for j in range(N)])
        x1 = self._X[1]
        return dict(delta=float(x1[self.i_delta]), ax=float(x1[self.i_ax]), X_pred=self._X, U_pred=self._U,
                    X_ref=Xref, status=status, solve_ms=solve_ms)
