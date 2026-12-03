"""Nonlinear quadrotor simulation for comparing the Euler and quaternion
controllers (controller_ae483.c, controller_quat.c) with the motor fault
detector (motor_fdi.c, mirrored by fdi_model.py).

Dynamics are the quaternion equations of motion (quat_controller.ipynb):

    p_dot = R(q) v
    q_dot = 1/2 q (x) [0, w]
    v_dot = v x w + R(q)^T [0, 0, -g] + [0, 0, f_z / m]
    w_dot = J^-1 (tau - w x J w)

with a first-order lag (T_F) from each motor command to that motor's thrust,
the drag torque proportional to thrust (k_M / k_F), per-motor thrust
coefficients, an optional loss of effectiveness eta on one motor, optional
aerodynamic yaw damping (unknown on the real drone, 0 by default = worst case
for spin-up), and gyro saturation at +/- 2000 deg/s (the BMI088 range the
firmware uses). The controllers see the true position, attitude and velocity
(as from a perfect observer) and a noisy gyro; the detector sees the commands
and a noisy IMU.

The control laws below are line-for-line copies of the firmware.
"""

import numpy as np
from ae483.impairment.fdi_model import MotorFDI, MIX_TAU_XY, MIX_TAU_Z, MIX_F_Z, SX, SY, SZ

# Model parameters (controller_tuning.ipynb)
M = 0.0340
J = np.array([2.82e-4, 2.52e-4, 3.66e-4])
G = 9.81
K_F = 1.49e-6
K_M = 4.99e-9
L_ARM = 0.0325
T_F = 0.036
DT = 0.002

# Thrust per unit command for each motor, chosen so that the hover commands
# match the lab08 hover flights (about 44k, 55k, 45.5k, 47.5k): the real drone
# makes ~20% more thrust per command than the model, and motor 2 less than the
# others (or the CG is offset toward it).
K_F_LAB08 = M * G / 4.0 / np.array([44000., 55000., 45500., 47500.])


def quat_mult(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return np.array([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ])


def rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def euler_zyx(q):
    """(psi, theta, phi) as the Kalman filter reports them (psi wrapped to +/- pi)."""
    w, x, y, z = q
    psi = np.arctan2(2 * (x * y + w * z), w * w + x * x - y * y - z * z)
    theta = np.arcsin(np.clip(-2 * (x * z - w * y), -1, 1))
    phi = np.arctan2(2 * (y * z + w * x), w * w - x * x - y * y + z * z)
    return psi, theta, phi


def limit_uint16(x):
    return np.clip(np.trunc(x), 0, 65535)


def mix(tau_x, tau_y, tau_z, f_z):
    return SX * MIX_TAU_XY * tau_x + SY * MIX_TAU_XY * tau_y + SZ * MIX_TAU_Z * tau_z + MIX_F_Z * f_z


class EulerController:
    """controller_ae483.c with the default observer (state from the Kalman filter)."""
    name = 'Euler'

    def __init__(self, gains):
        self.k = gains
        self.w_old = np.zeros(2)
        self.e = np.zeros(3)

    def __call__(self, p, q, v_body, w, p_des, psi_des=0.0):
        k = self.k
        psi, theta, phi = euler_zyx(q)
        tau_x = J[0] * (w[0] - self.w_old[0]) / DT
        tau_y = J[1] * (w[1] - self.w_old[1]) / DT
        self.w_old = w[:2].copy()
        v_x, v_y, v_z = v_body
        tau_x_cmd = k['eq_tau_x_cmd'] - (k['k_tau_x_cmd_p_y'] * (p[1] - p_des[1]) + k['k_tau_x_cmd_phi'] * phi + k['k_tau_x_cmd_v_y'] * v_y
                                        + k['k_tau_x_cmd_w_x'] * w[0] + k['k_tau_x_cmd_tau_x'] * tau_x + k['k_tau_x_cmd_e_y'] * self.e[1])
        tau_y_cmd = k['eq_tau_y_cmd'] - (k['k_tau_y_cmd_p_x'] * (p[0] - p_des[0]) + k['k_tau_y_cmd_theta'] * theta + k['k_tau_y_cmd_v_x'] * v_x
                                        + k['k_tau_y_cmd_w_y'] * w[1] + k['k_tau_y_cmd_tau_y'] * tau_y + k['k_tau_y_cmd_e_x'] * self.e[0])
        tau_z = k['eq_tau_z'] - (k['k_tau_z_psi'] * psi + k['k_tau_z_w_z'] * w[2])
        f_z = k['eq_f_z'] - (k['k_f_z_p_z'] * (p[2] - p_des[2]) + k['k_f_z_v_z'] * v_z + k['k_f_z_e_z'] * self.e[2])
        self.e += DT * (p - p_des)
        return mix(tau_x_cmd, tau_y_cmd, tau_z, f_z), {'psi': psi}


def allocate_yaw_last(tau_x, tau_y, tau_z, f_z, U):
    """allocateYawLast() in controller_quat.c: clip tau_z to what the motor
    limits U leave after roll/pitch torque and thrust. Returns (m, tau_z used)."""
    a = SX * MIX_TAU_XY * tau_x + SY * MIX_TAU_XY * tau_y + MIX_F_Z * f_z
    l = -a / (SZ * MIX_TAU_Z)
    h = (U - a) / (SZ * MIX_TAU_Z)
    lo = np.max(np.minimum(l, h))
    hi = np.min(np.maximum(l, h))
    tz = np.clip(tau_z, lo, hi) if lo <= hi else 0.5 * (lo + hi)
    return a + SZ * MIX_TAU_Z * tz, tz


class QuatController:
    """controller_quat.c with the default observer. yaw_last, dob and lag_rot
    are the ae483qp parameters of the same names (all on in the firmware).
    comp_factor() gives motorFdiCompFactor() for the four motors."""
    name = 'quaternion'

    def __init__(self, gains, yaw_err_max=30.0, tilt_comp=True, yaw_last=True, dob=True,
                 tau_d=0.1, mot_lag=0.036, lag_rot=1.0):
        self.k = gains
        self.yaw_err_max = yaw_err_max
        self.tilt_comp = tilt_comp
        self.yaw_last = yaw_last
        self.dob = dob
        self.tau_d = tau_d
        self.mot_lag = mot_lag
        self.lag_rot = lag_rot
        self.comp_factor = lambda: np.ones(4)
        self.w_old = np.zeros(2)
        self.e_w = np.zeros(3)
        self.d_hat = np.zeros(2)
        self.tau_mod = np.zeros(2)

    def __call__(self, p, q, v_body, w, p_des, psi_des=0.0):
        k = self.k
        q_w, q_x, q_y, q_z = q / np.linalg.norm(q)
        tau_x = J[0] * (w[0] - self.w_old[0]) / DT
        tau_y = J[1] * (w[1] - self.w_old[1]) / DT
        self.w_old = w[:2].copy()
        psi = np.arctan2(2 * (q_w * q_z + q_x * q_y), 1 - 2 * (q_y * q_y + q_z * q_z))
        psi_ref = psi if self.yaw_last else psi_des
        c, s = np.cos(0.5 * psi_ref), np.sin(0.5 * psi_ref)
        qe = np.array([c * q_w + s * q_z, c * q_x + s * q_y, c * q_y - s * q_x, c * q_z - s * q_w])
        if qe[0] < 0:
            qe = -qe
        qe_z_max = np.sin(0.5 * np.radians(self.yaw_err_max))
        if self.yaw_last:
            qe[3] = np.sin(0.5 * ((psi - psi_des + np.pi) % (2 * np.pi) - np.pi))
        qe[3] = np.clip(qe[3], -qe_z_max, qe_z_max)
        cp, sp = np.cos(psi), np.sin(psi)
        d = p - p_des
        ep_x, ep_y = cp * d[0] + sp * d[1], -sp * d[0] + cp * d[1]
        e_x, e_y = cp * self.e_w[0] + sp * self.e_w[1], -sp * self.e_w[0] + cp * self.e_w[1]
        v_x, v_y, v_z = v_body
        tau_x_cmd = k['eq_tau_x_cmd'] - (k['k_tau_x_cmd_p_y'] * ep_y + k['k_tau_x_cmd_q_x'] * qe[1] + k['k_tau_x_cmd_v_y'] * v_y
                                        + k['k_tau_x_cmd_w_x'] * w[0] + k['k_tau_x_cmd_tau_x'] * tau_x + k['k_tau_x_cmd_e_y'] * e_y)
        tau_y_cmd = k['eq_tau_y_cmd'] - (k['k_tau_y_cmd_p_x'] * ep_x + k['k_tau_y_cmd_q_y'] * qe[2] + k['k_tau_y_cmd_v_x'] * v_x
                                        + k['k_tau_y_cmd_w_y'] * w[1] + k['k_tau_y_cmd_tau_y'] * tau_y + k['k_tau_y_cmd_e_x'] * e_x)
        tau_z = k['eq_tau_z'] - (k['k_tau_z_q_z'] * qe[3] + k['k_tau_z_w_z'] * w[2])
        f_z = k['eq_f_z'] - (k['k_f_z_p_z'] * d[2] + k['k_f_z_v_z'] * v_z + k['k_f_z_e_z'] * self.e_w[2])
        if self.tilt_comp:
            f_z /= max(1 - 2 * (q_x * q_x + q_y * q_y), 0.7)
        self.e_w += DT * d
        tx, ty = tau_x_cmd, tau_y_cmd
        if self.dob:
            tau_meas = np.array([tau_x + (J[2] - J[1]) * w[1] * w[2], tau_y + (J[0] - J[2]) * w[2] * w[0]])
            self.d_hat += DT / (self.tau_d + DT) * ((self.tau_mod - tau_meas) - self.d_hat)
            tx, ty = tx + self.d_hat[0], ty + self.d_hat[1]
        if self.lag_rot:
            ang = -self.lag_rot * w[2] * self.mot_lag
            ca, sa = np.cos(ang), np.sin(ang)
            tx, ty = ca * tx - sa * ty, sa * tx + ca * ty
        cf = self.comp_factor()
        if self.yaw_last:
            m, tz_used = allocate_yaw_last(tx, ty, tau_z, f_z, 65535.0 * cf)
        else:
            m, tz_used = mix(tx, ty, tau_z, f_z), tau_z
        # Torque the clipped commands should produce (compensation undone), after the motor lag
        c_eff = limit_uint16(m / cf) * cf
        tau_c = np.array([SX @ c_eff, SY @ c_eff]) / (4.0 * MIX_TAU_XY)
        self.tau_mod += DT / max(self.mot_lag, DT) * (tau_c - self.tau_mod)
        return m, {'psi': psi, 'tau_z_alloc': tz_used, 'd_hat': self.d_hat.copy()}


YAW_DAMPING = [0.0]   # N m s / rad, set by simulate(yaw_damping=...)


def _derivative(x, f_cmd):
    p, q, v, w, f = x[0:3], x[3:7], x[7:10], x[10:13], x[13:17]
    R = rot(q)
    tau = np.array([L_ARM * SX @ f, L_ARM * SY @ f, (K_M / K_F) * SZ @ f - YAW_DAMPING[0] * x[12]])
    f_z = np.sum(f)
    p_dot = R @ v
    q_dot = 0.5 * quat_mult(q, np.array([0.0, *w]))
    v_dot = np.cross(v, w) + R.T @ np.array([0.0, 0.0, -G]) + np.array([0.0, 0.0, f_z / M])
    w_dot = (tau - np.cross(w, J * w)) / J
    f_dot = (f_cmd - f) / T_F
    return np.concatenate([p_dot, q_dot, v_dot, w_dot, f_dot])


def simulate(controller, t_end=12.0, p_des=(0.0, 0.0, 0.4), psi_des=0.0, psi0=0.0,
             fault=None, k_f=K_F_LAB08, fdi_params=None, calibrate_at=1.0,
             use_comp=False, gyro_noise=0.01, acc_noise=0.01, seed=0,
             disturbance=None, yaw_damping=0.0, gyro_max=np.radians(2000.0)):
    """
    Hover at p_des, starting there (already flying). fault = (motor, eta, t).
    disturbance(t) -> body torque (3,) added to the dynamics (N m), or None.
    With use_comp, commands to a flagged motor are divided by its eta_hat
    (motorFdiCompensate). yaw_damping (N m s/rad) adds -yaw_damping * w_z to
    the yaw torque; the measured gyro saturates at gyro_max. Returns a dict of
    arrays.
    """
    YAW_DAMPING[0] = yaw_damping
    rng = np.random.default_rng(seed)
    p_des = np.asarray(p_des, dtype=float)
    hover_f = M * G / 4.0
    q0 = np.array([np.cos(psi0 / 2), 0.0, 0.0, np.sin(psi0 / 2)])
    x = np.concatenate([p_des, q0, np.zeros(3), np.zeros(3), np.full(4, hover_f)])
    fdi = MotorFDI(**(fdi_params or {}))
    if use_comp and hasattr(controller, 'comp_factor'):
        controller.comp_factor = lambda: np.where(fdi.impaired, np.clip(fdi.eta_rel, 0.3, 1.0), 1.0)
    n = int(round(t_end / DT))
    out = {k: np.zeros(n) for k in ('t', 'psi', 'tilt', 'imp_motor')}
    out.update({k: np.zeros((n, 3)) for k in ('p', 'w')})
    out.update({k: np.zeros((n, 4)) for k in ('m', 'diff', 'eta_rel')})
    eta = np.ones(4)
    w_meas = np.zeros(3)
    for k in range(n):
        t = k * DT
        if calibrate_at is not None and fdi.cal_state == 0 and t >= calibrate_at:
            fdi.start_calibration()
        if fault is not None and t >= fault[2]:
            eta = np.ones(4)
            eta[fault[0] - 1] = fault[1]
        p, q, v, w = x[0:3], x[3:7], x[7:10], x[10:13]
        w_meas = np.clip(w + gyro_noise * rng.standard_normal(3), -gyro_max, gyro_max)
        m_raw, info = controller(p, q, v, w_meas, p_des, psi_des)
        if use_comp:
            m_raw = m_raw / np.where(fdi.impaired, np.clip(fdi.eta_rel, 0.3, 1.0), 1.0)
        m = limit_uint16(m_raw)
        # The detector sees the commands, not the fault; the IMU sees the result
        f_z_true = np.sum(x[13:17])
        acc_z = f_z_true / (M * G) + acc_noise * rng.standard_normal()
        fdi.step(m, w_meas, acc_z, M * G, p[2], True, DT)
        f_cmd = k_f * eta * m
        # RK4 with the command held over the step
        if disturbance is None:
            k1 = _derivative(x, f_cmd)
            k2 = _derivative(x + 0.5 * DT * k1, f_cmd)
            k3 = _derivative(x + 0.5 * DT * k2, f_cmd)
            k4 = _derivative(x + DT * k3, f_cmd)
            x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            dist = np.asarray(disturbance(t), dtype=float)
            def deriv(xx):
                d = _derivative(xx, f_cmd)
                d[10:13] += dist / J
                return d
            k1 = deriv(x); k2 = deriv(x + 0.5 * DT * k1); k3 = deriv(x + 0.5 * DT * k2); k4 = deriv(x + DT * k3)
            x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[3:7] /= np.linalg.norm(x[3:7])
        out['t'][k] = t
        out['p'][k] = p
        out['w'][k] = w
        out['psi'][k] = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        out['tilt'][k] = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
        out['m'][k] = m
        out['diff'][k] = fdi.diff
        out['eta_rel'][k] = fdi.eta_rel
        out['imp_motor'][k] = fdi.imp_motor
        if p[2] < 0.0 or out['tilt'][k] > 90:
            for key in out:
                out[key] = out[key][:k + 1]
            out['crashed'] = t
            break
    out.setdefault('crashed', None)
    out['psi_unwrapped'] = np.unwrap(out['psi'])
    return out


def summarize(result, fault):
    """Detection delay, flagged motor, and worst deviations after the fault."""
    t = result['t']
    after = t >= fault[2]
    flagged = np.where((result['imp_motor'] > 0) & after)[0]
    before = np.where((result['imp_motor'] > 0) & ~after)[0]
    delay = t[flagged[0]] - fault[2] if len(flagged) else None
    return {
        'false alarm before fault': bool(len(before)),
        'flagged motor': int(result['imp_motor'][flagged[0]]) if len(flagged) else 0,
        'detection delay (s)': None if delay is None else round(float(delay), 3),
        'eta_hat at end': round(float(result['eta_rel'][-1][fault[0] - 1]), 3),
        'max position error (m)': round(float(np.max(np.linalg.norm(result['p'][after] - result['p'][0], axis=1))), 3) if after.any() else None,
        'max tilt (deg)': round(float(np.max(result['tilt'][after])), 1) if after.any() else None,
        'yaw change (deg)': round(float(np.degrees(result['psi_unwrapped'][-1] - result['psi_unwrapped'][0])), 1),
        'crashed at (s)': result['crashed'],
    }
