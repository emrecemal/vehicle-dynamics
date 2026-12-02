import numpy as np


class KinematicSingleTrackModel:
    def __init__(self, config):
        self.config = config
        self.mass = self.config.mass  # vehicle mass
        self.lf = self.config.lf  # front wheelbase
        self.lr = self.config.lr  # rear wheelbase
        self.L = self.lf + self.lr  # total wheelbase
        self.Cf = self.config.Cf  # front cornering stiffness
        self.Cr = self.config.Cr  # rear cornering stiffness
        
        # Stability factor
        self.K = self.mass / self.L ** 2 * ((self.Cr * self.lr - self.Cf * self.lf) / self.Cf / self.Cr)

    def state_derivative(self, state, control_input):
        x, y, yaw = state  # longitudinal position, lateral position, yaw angle
        vx = control_input[1]  # the longitudinal velocity
        delta = control_input[0]  # the steering angle
        
        # Kinematic slip angle
        beta = np.arctan((self.lr / self.L) * np.tan(delta))

        dx = vx * np.cos(yaw + beta)
        dy = vx * np.sin(yaw + beta)
        dyaw = vx * np.tan(delta) / self.L / (1 + self.K * vx ** 2)

        return np.array([dx, dy, dyaw])