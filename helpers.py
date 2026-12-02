import casadi as ca
import numpy as np
from scipy.interpolate import CubicSpline


def wrap_angle(angle):
    """
    Wraps an angle in radians to the range [-pi, pi].

    Parameters:
        angle (float): The angle in radians to be wrapped.

    Returns:
        float: The wrapped angle in the range [-pi, pi].
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Track:
    """Closed race track (TUMFTM racetrack-database format: x_m, y_m, w_tr_right_m, w_tr_left_m).

    The centerline is a periodic cubic spline parametrised by its true arclength s, so
    |c'(s)| = 1 and the usual Frenet formulas hold:
        heading psi(s), curvature kappa(s) (left turn > 0), widths w_left(s), w_right(s).
    Frenet coordinates of the car: s (progress), n (lateral offset, left +), xi = yaw - psi(s).
    `s` is "unwrapped" (it keeps growing over laps); every method takes it modulo the lap length.
    """

    def __init__(self, csv_file="racetrack-database/tracks/YasMarina.csv", ds=5.0):
        data = np.loadtxt(csv_file, delimiter=",", comments="#")
        centerline = data[:, :2]
        w_right, w_left = data[:, 2], data[:, 3]
        self.csv_file, self.ds = csv_file, ds

        # 1) spline through the points, 2) re-parametrise it by arclength (resample every 1 m, refit)
        pts = np.vstack((centerline, centerline[:1]))
        chord = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
        first = CubicSpline(chord, pts, bc_type="periodic")
        u = np.linspace(0.0, chord[-1], 20 * len(pts))
        arc = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(first(u), axis=0).T))))
        self.length = float(arc[-1])
        n1 = int(round(self.length))
        s1 = np.linspace(0.0, self.length, n1 + 1)
        pts1 = first(np.interp(s1, arc, u))
        pts1[-1] = pts1[0]
        self.spline = CubicSpline(s1, pts1, bc_type="periodic")

        # widths versus arclength (the original points are ~ evenly spaced along the same curve)
        s_orig = np.interp(chord, u, arc)
        self._wl = (s_orig, np.append(w_left, w_left[0]))
        self._wr = (s_orig, np.append(w_right, w_right[0]))

        # grid used by the planner / MPC (N intervals, node N == node 0)
        self.N = int(round(self.length / ds))
        self.s = np.arange(self.N) * (self.length / self.N)
        self.s_nodes = np.append(self.s, self.length)
        self.xy = self.spline(self.s)
        self.heading = self.heading_at(self.s)
        self.kappa = self.kappa_at(self.s)
        self.wl, self.wr = self.widths_at(self.s)
        # edges (for plots / inside tests), evaluated at the original csv points
        s_pts = s_orig[:len(centerline)]
        self.centerline = self.center(s_pts)
        nrm = self.normal_at(s_pts)
        self.left_bound = self.centerline + nrm * w_left[:, None]
        self.right_bound = self.centerline - nrm * w_right[:, None]

    # ------------------------------------------------------------ geometry at s
    def _m(self, s):
        return np.mod(s, self.length)

    def center(self, s):
        return self.spline(self._m(s))

    def heading_at(self, s):
        d1 = self.spline(self._m(s), 1)
        return np.arctan2(d1[..., 1], d1[..., 0])

    def kappa_at(self, s):
        sm = self._m(s)
        d1, d2 = self.spline(sm, 1), self.spline(sm, 2)
        return (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.hypot(d1[..., 0], d1[..., 1]) ** 3

    def widths_at(self, s):
        sm = self._m(s)
        return np.interp(sm, *self._wl), np.interp(sm, *self._wr)

    def normal_at(self, s):
        h = self.heading_at(s)
        return np.stack((-np.sin(h), np.cos(h)), axis=-1)

    # ------------------------------------------------------ Frenet <-> Cartesian
    def frenet_to_cartesian(self, s, n, xi):
        """(s, n, xi) -> (x, y, yaw)."""
        c = self.center(s)
        nrm = self.normal_at(s)
        p = c + nrm * np.asarray(n)[..., None]
        return p[..., 0], p[..., 1], self.heading_at(s) + xi

    def cartesian_to_frenet(self, x, y, yaw, s_guess):
        """(x, y, yaw) -> (s, n, xi). `s_guess` (unwrapped, e.g. the previous s) makes the search local
        and keeps the returned s continuous across the start line."""
        p = np.array([x, y])
        cand = s_guess + np.arange(-5.0, 15.0, 0.5)
        s = cand[np.argmin(np.linalg.norm(self.center(cand) - p, axis=1))]
        for _ in range(4):                                   # Newton on d/ds |p - c(s)|^2 = 0
            c = self.center(s)
            t = np.array([np.cos(self.heading_at(s)), np.sin(self.heading_at(s))])
            nrm = np.array([-t[1], t[0]])
            n = float(nrm @ (p - c))
            s += float(t @ (p - c)) / (1.0 - n * float(self.kappa_at(s)))
        c = self.center(s)
        n = float(self.normal_at(s) @ (p - c))
        return float(s), n, float(wrap_angle(yaw - self.heading_at(s)))

    # ---------------------------------------------------------------- for CasADi
    def kappa_interpolant(self, s_min=-100.0, laps=2):
        """CasADi B-spline of the curvature on an extended, periodic s range (like the acados race_cars
        example) so that a prediction horizon can run over the start/finish line."""
        s_ext = np.arange(s_min, laps * self.length + 100.0, self.ds)
        return ca.interpolant("kappa_ref", "bspline", [s_ext], self.kappa_at(s_ext))

    def inside(self, xy, margin=0.0):
        """True where the points (K, 2) are inside the track (offset by `margin` from the edges)."""
        from matplotlib.path import Path
        poly = Path(np.vstack((self.left_bound, self.right_bound[::-1])))
        return poly.contains_points(xy, radius=-margin)
