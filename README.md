# Vehicle dynamics: offline NLP raceline + acados MPC

Two stages on the Yas Marina track (`racetrack-database/`):

1. **`offline_planner.py`**: minimum-time lap as a nonlinear program (CasADi + IPOPT, Radau collocation, Frenet
   coordinates) with your `DynamicSingleTrackModel` equations. Saves `references/yas_marina_raceline.npz`.
2. **`simulate.py`**: closed loop; an acados MPC (`controller.py`) tracks the raceline, the plant is the numpy
   `DynamicSingleTrackModel` (RK4).

| file | content |
|---|---|
| `config.py` | `Config` (vehicle), `PlannerConfig` (NLP + limits), `MPCConfig` (horizon, weights, solver options) |
| `helpers.py` | `Track`: arclength spline, curvature, widths, Frenet <-> Cartesian; `wrap_angle` |
| `model.py` | CasADi vehicle dynamics (twin of `DynamicSingleTrackModel`) + acados `DynamicBicycleModel` / `KinematicBicycleModel` |
| `offline_planner.py` | NLP, `save_raceline` / `load_raceline` |
| `controller.py` | `ModelPredictiveController` (acados OCP, SQP_RTI) |
| `simulate.py` | closed-loop simulation and plots |
| `DynamicSingleTrackModel.py`, `KinematicSingleTrackModel.py` | numpy models (the plant; the kinematic one is the reference for `model.py`) |

## Run
```
export ACADOS_SOURCE_DIR=...   # acados checkout; its lib/ must be on DYLD_LIBRARY_PATH (macOS) / LD_LIBRARY_PATH
.venv/bin/python offline_planner.py                 # ~20 s, once (or after changing limits / the track)
.venv/bin/python simulate.py --model dynamic        # or --model kinematic;  --rebuild forces code generation
```
The acados solver is generated and compiled into `c_generated_code/` on the first run and whenever
`model.py`, `controller.py`, `config.py`, `helpers.py` or the track change.
