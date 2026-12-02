"""Closed-loop simulation: the acados MPC (controller.py) tracks the saved NLP raceline.

    .venv/bin/python offline_planner.py                 # once: solve the lap, save the raceline
    .venv/bin/python simulate.py --model dynamic        # or: kinematic

The plant is always the numpy DynamicSingleTrackModel (RK4); the commands [delta, ax] are held
constant over every MPC step (zero-order hold).
"""
import argparse
import ast
import os

import matplotlib.pyplot as plt
import numpy as np

from DynamicSingleTrackModel import DynamicSingleTrackModel
from config import Config, MPCConfig, PlannerConfig
from controller import ModelPredictiveController
from helpers import Track
from model import plant_to_model_state
from offline_planner import load_raceline

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["dynamic", "kinematic"], default=MPCConfig().model_type,
                    help="prediction model of the MPC")
parser.add_argument("--rebuild", action="store_true", help="regenerate and recompile the acados solver")
parser.add_argument("--no-show", action="store_true", help="do not open the plot windows")
parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override an MPCConfig field, e.g. --set 'R=[5, 0.005]' (repeatable)")
parser.add_argument("--max-time", type=float, default=None, help="stop after this many seconds (default: one lap)")
args = parser.parse_args()

cfg, mpc_cfg, planner_cfg = Config(), MPCConfig(), PlannerConfig()
mpc_cfg.model_type = args.model
mpc_cfg.rebuild = args.rebuild
for item in args.set:
    name, value = item.split("=", 1)
    setattr(mpc_cfg, name.strip(), ast.literal_eval(value))
plant = DynamicSingleTrackModel(cfg)

track = Track(planner_cfg.track_csv, planner_cfg.ds)
if not os.path.exists(planner_cfg.raceline_file):
    raise SystemExit(f"{planner_cfg.raceline_file} not found: run  .venv/bin/python offline_planner.py  first")
raceline = load_raceline(planner_cfg.raceline_file, track)
controller = ModelPredictiveController(mpc_cfg, cfg, track, raceline)


def rk4_step(state, control_input, dt):
    k1 = plant.state_derivative(state, control_input)
    k2 = plant.state_derivative(state + 0.5 * dt * k1, control_input)
    k3 = plant.state_derivative(state + 0.5 * dt * k2, control_input)
    k4 = plant.state_derivative(state + dt * k3, control_input)
    return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


# Initial state: where the raceline starts (on the centerline, aligned, at its start speed)
x0, y0, yaw0 = track.frenet_to_cartesian(0.0, raceline["n"][0], raceline["xi"][0])
state = np.array([x0, y0, yaw0, raceline["vx"][0], 0.0, 0.0])        # [x, y, yaw, vx, vy, r]
cmd = np.array([raceline["delta"][0], raceline["ax"][0]])             # last applied [delta, ax]

n_sub = int(round(mpc_cfg.dt_mpc / mpc_cfg.dt_sim))
max_steps = int((args.max_time or 1.5 * raceline["lap_time"]) / mpc_cfg.dt_mpc)
log = {k: [] for k in ("t", "state", "frenet", "cmd", "v_ref", "n_ref", "solve_ms", "status", "pred")}
s_prev, failures, t = 0.0, 0, 0.0

print(f"MPC ({args.model} model), N={mpc_cfg.horizon}, dt={mpc_cfg.dt_mpc} s; raceline lap time {raceline['lap_time']:.1f} s")
for step in range(max_steps):
    s, n, xi = track.cartesian_to_frenet(state[0], state[1], state[2], s_prev)
    if s >= track.length:
        break
    s_prev = s
    out = controller.compute_control(plant_to_model_state(args.model, s, n, xi, state, cmd[0], cmd[1]))
    if out["status"] != 0:
        failures += 1
        if failures > 20:
            print(f"\nsolver failed (status {out['status']}) at s = {s:.0f} m, t = {t:.1f} s: stopping")
            break
    else:
        failures = 0
    cmd = np.array([out["delta"], out["ax"]])

    log["t"].append(t)
    log["state"].append(state.copy())
    log["frenet"].append((s, n, xi))
    log["cmd"].append(cmd.copy())
    log["v_ref"].append(out["X_ref"][0, controller.i_v])
    log["n_ref"].append(out["X_ref"][0, controller.i_n])
    log["solve_ms"].append(out["solve_ms"])
    log["status"].append(out["status"])
    log["pred"].append(out["X_pred"][:, :2].copy())

    for _ in range(n_sub):
        state = rk4_step(state, cmd, mpc_cfg.dt_sim)
    t += mpc_cfg.dt_mpc
    if step % 100 == 0:
        print(f"  t = {t:6.1f} s  s = {s:6.0f}/{track.length:.0f} m  v = {state[3]:5.2f} m/s  n = {n:5.2f} m  "
              f"solve {out['solve_ms']:.1f} ms", end="\r")
print()

t_arr = np.array(log["t"])
S = np.array(log["state"])
F = np.array(log["frenet"])
C = np.array(log["cmd"])
v_ref, n_ref, solve_ms = np.array(log["v_ref"]), np.array(log["n_ref"]), np.array(log["solve_ms"])
inside = track.inside(S[:, :2])
lap_done = F[-1, 0] >= track.length - 5.0

print(f"{'Finished the lap' if lap_done else 'Stopped early'} in {t:.1f} s (raceline: {raceline['lap_time']:.1f} s) | "
      f"speed error: RMS {np.sqrt(np.mean((S[:, 3] - v_ref) ** 2)):.2f} m/s | "
      f"lateral error to the raceline: max {np.abs(F[:, 1] - n_ref).max():.2f} m, RMS {np.sqrt(np.mean((F[:, 1] - n_ref) ** 2)):.2f} m")
print(f"inside the track: {100 * inside.mean():.1f}% of the steps | solve time: mean {solve_ms.mean():.1f} ms, "
      f"max {solve_ms.max():.1f} ms | solver failures: {int(np.sum(np.array(log['status']) != 0))}")

# ------------------------------------------------------------------------- plots
f, ax = plt.subplots(1, 1, figsize=(10, 8))
ax.plot(track.left_bound[:, 0], track.left_bound[:, 1], "k-", linewidth=1.2)
ax.plot(track.right_bound[:, 0], track.right_bound[:, 1], "k-", linewidth=1.2)
# ax.plot(raceline["x"], raceline["y"], "--", color="green", linewidth=1.5, label="NLP raceline")
sc = ax.scatter(S[:, 0], S[:, 1], c=S[:, 3], s=3, cmap="viridis", label="Vehicle path")
plt.colorbar(sc, ax=ax, label="vx (m/s)", shrink=0.7)
ax.set_aspect("equal", adjustable="box")
ax.legend()
ax.set_title(f"MPC ({args.model} model)")

f, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
axs[0].plot(t_arr, v_ref, "--", color="gray", label="raceline")
axs[0].plot(t_arr, S[:, 3], label="vx")
axs[0].plot(t_arr, S[:, 4], label="vy")
axs[0].set_ylabel("Velocity (m/s)")
axs[0].legend()
axs[1].plot(t_arr, n_ref, "--", color="gray", label="raceline")
axs[1].plot(t_arr, F[:, 1], label="n")
axs[1].plot(t_arr, track.widths_at(F[:, 0])[0] - mpc_cfg.margin, "k:", linewidth=0.8)
axs[1].plot(t_arr, -(track.widths_at(F[:, 0])[1] - mpc_cfg.margin), "k:", linewidth=0.8)
axs[1].set_ylabel("Lateral offset n (m)")
axs[1].legend()
axs[2].plot(t_arr, np.rad2deg(C[:, 0]))
axs[2].set_ylabel("Steering (deg)")
axs[3].plot(t_arr, C[:, 1])
axs[3].set_ylabel("ax (m/s^2)")
axs[3].set_xlabel("Time (s)")

f, ax = plt.subplots(1, 1, figsize=(6, 4))
ax.hist(solve_ms, bins=50)
ax.set_xlabel("MPC solve time (ms)")

if not args.no_show:
    plt.show()
