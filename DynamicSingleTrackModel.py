import numpy as np


class DynamicSingleTrackModel:
    def __init__(self, config):
        self.config = config
        self.mass = self.config.mass  # vehicle mass
        self.lf = self.config.lf  # front wheelbase
        self.lr = self.config.lr  # rear wheelbase
        self.L = self.lf + self.lr  # total wheelbase
        self.Cx = self.config.Cx  # Drag coefficient
        self.rho = self.config.rho  # air density
        self.S = self.config.S  # Frontal projected area
        self.Cf = self.config.Cf  # front cornering stiffness
        self.Cr = self.config.Cr  # rear cornering stiffness
        self.Jz = self.config.Jz  # yaw moment of inertia
        self.beta = self.config.beta  # distribution factor for braking force
        self.friction_coeff = self.config.friction_coeff  # coefficient of friction (assumed constant for simplicity)
        self.Cz = self.config.Cz  # Downforce coefficient
        self.power_max = self.config.power_max  # engine power at the wheels [W]
        self.aero_front = self.config.aero_front if self.config.aero_front is not None else self.lr / self.L
        
    def state_derivative(self, state, control_input):
        """state = [x, y, yaw, vx, vy, r] (world pose + body-frame velocities),
        control_input = [delta, ax] (steering angle, longitudinal acceleration).

        Works on a single state of shape (6,) or on a batch of shape (N, 6) with
        control_input (N, 2); the result has the same leading shape as `state`."""
        state = np.asarray(state, dtype=float)
        control_input = np.asarray(control_input, dtype=float)
        yaw = state[..., 2]
        vx, vy, vyaw = state[..., 3], state[..., 4], state[..., 5]  # long. vel., lat. vel., yaw rate
        ax = control_input[..., 1]  # the longitudinal acceleration
        delta = control_input[..., 0]  # the steering angle
        
        # Radial and lateral forces on tire
        alpha_f, alpha_r = self.tire_dynamics(state[..., 3:], control_input)
        Fyf, Fyr = self.linear_tire_model(alpha_f, alpha_r)
        
        # Aerodynamic drag force
        Fd = 0.5 * self.rho * vx ** 2 * self.Cx * self.S

        # Longitudinal tire forces: rear-wheel drive, braking split by beta.
        # Drag is compensated when driving so that ax is the commanded acceleration.
        # The engine power limits the drive force: F * vx <= power_max.
        driving = ax >= 0
        F_drive = np.minimum(self.mass * ax + Fd, self.power_max / np.maximum(vx, 1.0))
        Fxr = np.where(driving, F_drive, (1 - self.beta) * self.mass * ax)  # rear tire
        Fxf = np.where(driving, 0.0, self.beta * self.mass * ax)  # front tire

        # Friction circle: limit the combined force of each axle to mu * Fz
        # Normal loads: static weight share + downforce 0.5 rho Cz S vx^2 split front / rear
        F_down = 0.5 * self.rho * vx ** 2 * self.Cz * self.S
        Fzf = self.mass * 9.81 * self.lr / self.L + self.aero_front * F_down  # front tire normal force
        Fzr = self.mass * 9.81 * self.lf / self.L + (1 - self.aero_front) * F_down  # rear tire normal force
        Fxf, Fyf = self.friction_limit(Fxf, Fyf, Fzf)
        Fxr, Fyr = self.friction_limit(Fxr, Fyr, Fzr)

        dvx = 1 / self.mass * (Fxr - Fd - Fyf * np.sin(delta) + Fxf * np.cos(delta) + self.mass * vy * vyaw)
        dvy = 1 / self.mass * (Fyr + Fyf * np.cos(delta) + Fxf * np.sin(delta) - self.mass * vx * vyaw)
        dvyaw = 1 / self.Jz * (self.lf * (Fyf * np.cos(delta) + Fxf * np.sin(delta)) - self.lr * Fyr)

        # Pose kinematics: body-frame velocities rotated into the world frame
        dx = vx * np.cos(yaw) - vy * np.sin(yaw)
        dy = vx * np.sin(yaw) + vy * np.cos(yaw)

        return np.stack([dx, dy, vyaw, dvx, dvy, dvyaw], axis=-1)

    def friction_limit(self, Fx, Fy, Fz):
        """Scale (Fx, Fy) down onto the friction circle if it exceeds mu * Fz."""
        F_max = self.friction_coeff * Fz
        F = np.hypot(Fx, Fy)
        scale = np.minimum(1.0, F_max / np.maximum(F, 1e-9))
        return Fx * scale, Fy * scale

    def tire_dynamics(self, state, control_input):
        vx, vy, vyaw = state[..., 0], state[..., 1], state[..., 2]  # long. vel., lat. vel., yaw rate
        delta = control_input[..., 0]  # the steering angle
        
        # Slip angles for front and rear tires
        alpha_f = delta - np.arctan2(vy + self.lf * vyaw, vx)
        alpha_r = -np.arctan2(vy - self.lr * vyaw, vx)
        
        return alpha_f, alpha_r
    
    def linear_tire_model(self, alpha_f, alpha_r):
        # Linear tire model: F = C * alpha
        Fyf = self.Cf * alpha_f
        Fyr = self.Cr * alpha_r
        
        return Fyf, Fyr