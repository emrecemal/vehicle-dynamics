

class Config:
    def __init__(self):
        self.mass = 750  # kg
        self.lf = 1.7  # m, front_wheelbase
        self.lr = 1.3  # m, rear_wheelbase
        self.Cf = 84647  # N/rad, front cornering stiffness
        self.Cr = 210620  # N/rad, rear cornering stiffness
        self.rho = 1.158  # kg/m^3, air density in Abu Dhabi at 30 degrees

        self.Jz = 700  # kg*m^2, yaw moment of inertia
        self.Cx = 1.2  # Drag coefficient
        self.Cz = 3.9  # Downforce coefficient
        self.S = 1.0  # m^2, Frontal projected area
        self.Jr = 2.5  # kg*m^2, powertrain reduced inertia
        self.Rl = 0.3  # m, wheel loaded radius
        self.beta = 0.6  # distribution factor for braking force (0.5 = equal front/rear, 1.0 = all front, 0.0 = all rear)
        self.friction_coeff = 1.7  # coefficient of friction (assumed constant for simplicity)

        # --- A2RL EAV24 (modified Dallara SF23). Source status of the parameters above and below:
        #   power_max           550 hp: sourced (A2RL / Motorsport.com / TUM paper arXiv:2602.08571)
        #   mass 750, lf, lr, Cf, Cr, Jz, Cx, Cz, S, friction_coeff: NOT public for the EAV24, kept as given
        #   (the SF23 chassis alone is quoted at 650 kg; the autonomy stack adds weight)
        self.power_max = 550 * 745.7  # W (550 hp = 410 kW), engine power at the rear wheels (no drivetrain loss)
        self.aero_front = None  # share of the downforce on the front axle (None: same as the static weight share lr/L)


class PlannerConfig:
    """Offline minimum-time NLP (offline_planner.py). The MPC uses the same limits."""

    def __init__(self):
        self.track_csv = "racetrack-database/tracks/YasMarina.csv"
        self.ds = 5.0                       # m, grid spacing of the NLP / reference
        self.margin = 1.0                   # m, clearance to the track edges
        self.grip_margin = 0.9              # the NLP plans with this fraction of the friction coefficient, so the
                                            #   MPC has grip left to correct errors (1.0: raceline on the grip limit)
        self.v0 = 5.56                      # m/s, start speed (start on the centerline, aligned)
        self.v_max = 75.0                   # m/s
        self.v_min = 1.5                    # m/s
        self.v_cont_start = 14.0            # m/s, the NLP starts at this speed cap and raises it step by step
        self.a_acc = 4.0                    # m/s^2, max acceleration
        self.a_brk = -8.0                   # m/s^2, max braking
        self.delta_max = 0.5236             # rad (30 deg)
        self.raceline_file = "references/yas_marina_raceline.npz"


class MPCConfig:
    """Model predictive controller (controller.py). acados OCP with SQP_RTI."""

    def __init__(self):
        self.model_type = "dynamic"         # "dynamic" or "kinematic" bicycle
        self.horizon = 40                   # N stages
        self.dt_mpc = 0.05                  # s per stage (2 s horizon)
        self.dt_sim = 0.01                  # s, plant integration step (dt_mpc / dt_sim must be an integer)

        # Limits (the planner's by default)
        planner = PlannerConfig()
        self.margin = planner.margin
        self.v_min = 3.0
        self.v_max = planner.v_max + 3.0
        self.delta_max = planner.delta_max
        self.ax_min, self.ax_max = planner.a_brk, planner.a_acc
        self.ddelta_max = 2.0               # rad/s, steering rate
        self.jerk_max = 200.0               # m/s^3

        # Cost weights: diag(Q) on the states, diag(R) on the inputs [d_delta, jerk]
        #                 s     n     xi    vx    vy    r     delta  ax
        self.Q_dynamic = [1.0, 2.0, 5.0, 1.0, 1.0, 1.0, 0.1, 0.01]
        #                 s     n     xi    v     delta ax
        self.Q_kinematic = [1.0, 2.0, 5.0, 1.0, 0.1, 0.01]
        self.R = [0.5, 0.005]
        self.Q_e_scale = 5.0                # terminal weight = Q_e_scale * Q

        # Soft constraints (track edges; kinematic friction circle)
        self.z_track = [100.0, 1.0]         # linear, quadratic penalty of the slack
        self.z_friction = [100.0, 1.0]
        self.kin_friction_fraction = 0.8    # kinematic model: |a| <= fraction * mu * g

        # Dynamic model smoothing (same as the NLP that made the raceline)
        self.smooth = 0.2

        # acados options
        self.integrator_type = "ERK"
        self.sim_method_num_stages = 4
        self.sim_method_num_steps = 4       # RK4 substep 12.5 ms: stable for the stiff lateral mode
        self.nlp_solver_type = "SQP_RTI"
        self.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        self.hessian_approx = "GAUSS_NEWTON"
        self.init_iterations = 10           # solver iterations at the first call (to converge the warm start)
        self.rti_iterations = 1             # solver iterations per control step (1 = plain RTI)
        self.rebuild = False                # force code generation + compilation
