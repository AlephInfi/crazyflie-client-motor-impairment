"""Python mirror of the residual-based motor fault detector in motor_fdi.c.

MotorFDI.step() does what motorFdiUpdate() does on the drone, step for step,
so the detector can be tuned offline - on logged flights (replay()) or in
simulation (quad_sim.py) - with the same numbers that will fly.

Residual, per motor i, in units of motor command (B = wrench-from-commands,
M = B^-1 = the power distribution used by the controllers):

    m_lag    first-order lag of the command, time constant tau_m (motor spin-up)
    w_meas   [J dw/dt + w x Jw ; m g acc_z]               wrench from the IMU
    w_used   w_meas, except its yaw torque is blended with the commanded one:
             tau_z = yaw_res * tau_z_meas + (1 - yaw_res) * tau_z_cmd
    r        = LPF(m_lag) - M LPF(w_used)                  (r = B^-1 (B f - w))
    e_i      = 1 - r_i / m_i            effectiveness under the nominal model
    eta_i    = e_i / e0_i               relative to this motor's healthy baseline
    loss_i   = 1 - eta_i                ~ (1 - eta_i) for an impaired motor
    diff_i   = (loss_i - mean(loss_j, j != i, j healthy)) / g
    eta_rel  = 1 - diff_i               reported effectiveness (eta_hat in the paper)

g = 1 - (1 - yaw_res) / 3 undoes the attenuation from leaving out the yaw
residual: with yaw_res = 0 a loss (1 - eta) on one motor appears as
(2/3)(1 - eta) in its raw difference, (0) for both neighbours and -(2/3)(1 - eta)
for the motor diagonally opposite, so isolation still works.

That gain is exact only when all four commands are equal. With iso = 1 (the
default) diff_i is instead the least-squares fit of the loss vector to

    loss = c * alpha + delta_i * beta_i  (+ delta_w * beta_w for a flagged motor w)

    alpha_j  = (P m)_j / m_j          common-mode loss c (mass, k_F, battery)
    beta_i,j = m_i (P e_i)_j / m_j    a loss delta_i on motor i alone
    P        = I - (1 - yaw_res) s s^T,  s = sz / 2   (what removing yaw does)

and diff_i = delta_i / (1 - c). With equal commands and no flagged motor this
is identical to the formula above. With unequal commands - a motor 20% above
the others, or the yaw-last allocation of a spinning drone - it removes the
bias the fixed gain leaves (eta_hat 0.25-0.4 for a true 0.6 under spin).

e0_i is measured in flight while all motors are healthy (start_calibration()).
"""

import numpy as np

# Power distribution (must match FDI_MIX_* in motor_fdi.h and controller_*.c)
MIX_TAU_XY = 5162622.6
MIX_TAU_Z = 50100200.4
MIX_F_Z = 167785.2
SX = np.array([-1., -1., 1., 1.])
SY = np.array([-1., 1., 1., -1.])
SZ = np.array([-1., 1., -1., 1.])
M_MIN = 1000.0
M_MAX = 65535.0

# Revised defaults (see README.md, "Detector revisions"). Every key is also an
# "fdi.<key>" parameter on the drone, with the same default.
DEFAULTS = dict(
    thres=0.15,      # fault size (1 - eta) above the healthy motors that flags a motor
    persist=0.7,     # s that diff must stay above thres (mode 0) / for a fault of size thres (mode 1)
    tau_f=0.5,       # s, low-pass on both sides of the residual
    tau_m=0.036,     # s, motor lag applied to the commands (0 = off, as originally)
    settle=1.0,      # s after becoming active before calibration/detection
    z_min=0.15,      # m
    mode=0,          # 0 = consecutive-sample persistence (as in the paper), 1 = CUSUM
    calib_t=2.0,     # s of healthy hover averaged by start_calibration()
    need_cal=1,      # 1 = do not flag anything until a calibration has finished
    yaw_res=0.0,     # weight of the measured yaw torque (1 = original, 0 = ignore)
    iso=1,           # 0 = healthy-average difference / fixed gain, 1 = least-squares fit
    J_x=2.82e-4, J_y=2.52e-4, J_z=3.66e-4,
)

# The detector exactly as it was before the revisions (for comparison)
ORIGINAL = dict(DEFAULTS, thres=0.10, persist=1.0, tau_m=0.0, mode=0, need_cal=0, yaw_res=1.0, J_z=5.34e-4, iso=0)


class MotorFDI:
    def __init__(self, **params):
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        self.p = dict(DEFAULTS, **params)
        self.w_old = np.zeros(3)
        self.m_lag = None
        self.was_active = False
        self.active_time = 0.0
        self.e0 = np.ones(4)
        self.cal_state = 0          # 0 = not calibrated, 1 = collecting, 2 = done
        self.cal_sum = np.zeros(4)
        self.cal_steps = 0
        self.clear()

    def clear(self):
        self.impaired = np.zeros(4, dtype=bool)
        self.count = np.zeros(4, dtype=int)
        self.cusum = np.zeros(4)
        self.diff = np.zeros(4)
        self.loss = np.zeros(4)
        self.eta = np.ones(4)
        self.eta_rel = np.ones(4)
        self.e = np.ones(4)
        self.imp_motor = 0
        self.eta_est = 100.0
        self.active = False

    def start_calibration(self):
        self.cal_state = 1
        self.cal_sum[:] = 0.0
        self.cal_steps = 0
        self.e0[:] = 1.0
        self.clear()

    def step(self, m_cmd, w, acc_z, f_hover, p_z, active, dt):
        """m_cmd: 4 commands sent to the motors (before any simulated fault);
        w: gyro (rad/s, body); acc_z: specific force along z_B (g)."""
        p = self.p
        m_cmd = np.asarray(m_cmd, dtype=float)
        w = np.asarray(w, dtype=float)

        # Wrench from the IMU
        wd = (w - self.w_old) / dt
        tau = np.array([
            p['J_x'] * wd[0] + (p['J_z'] - p['J_y']) * w[1] * w[2],
            p['J_y'] * wd[1] + (p['J_x'] - p['J_z']) * w[2] * w[0],
            p['J_z'] * wd[2] + (p['J_y'] - p['J_x']) * w[0] * w[1],
        ])
        f_z = f_hover * acc_z
        self.w_old = w.copy()
        self.wrench_meas = np.array([*tau, f_z])

        # Motor lag: the wrench responds to a command only after the motor spins up
        if self.m_lag is None or p['tau_m'] <= 0.0:
            self.m_lag = m_cmd.copy()
        else:
            self.m_lag += dt / (p['tau_m'] + dt) * (m_cmd - self.m_lag)

        run = active and (p_z > p['z_min']) and np.all(m_cmd >= M_MIN)
        self.active = run
        if not run:
            self.was_active = False
            self.active_time = 0.0
            self.count[:] = 0
            self.cusum[:] = 0.0
            return

        wr = self.wrench_meas
        if not self.was_active:
            self.m_f = self.m_lag.copy()
            self.wr_f = wr.copy()
            self.was_active = True
        else:
            a = dt / (p['tau_f'] + dt)
            self.m_f += a * (self.m_lag - self.m_f)
            self.wr_f += a * (wr - self.wr_f)
        self.active_time += dt

        # Yaw torque commanded by the (filtered) motor commands: sz . m = 4 MIX_TAU_Z tau_z
        tau_z_cmd = np.dot(SZ, self.m_f) / (4.0 * MIX_TAU_Z)
        tau_z_used = p['yaw_res'] * self.wr_f[2] + (1.0 - p['yaw_res']) * tau_z_cmd
        u = SX * MIX_TAU_XY * self.wr_f[0] + SY * MIX_TAU_XY * self.wr_f[1] \
            + SZ * MIX_TAU_Z * tau_z_used + MIX_F_Z * self.wr_f[3]
        rho = (self.m_f - u) / np.maximum(self.m_f, M_MIN)
        self.e = 1.0 - rho
        self.eta = self.e / self.e0
        self.loss = 1.0 - self.eta

        if p['iso'] == 0:
            gain = 1.0 - (1.0 - p['yaw_res']) / 3.0
            for i in range(4):
                others = [j for j in range(4) if j != i and not self.impaired[j]]
                loss_avg = np.mean(self.loss[others]) if others else 0.0
                self.diff[i] = (self.loss[i] - loss_avg) / gain
        else:
            self.diff[:] = isolate_lsq(self.loss, self.m_f, p['yaw_res'], self.imp_motor)
        self.eta_rel[:] = 1.0 - self.diff

        if self.active_time < p['settle']:
            return

        if self.cal_state == 1:
            self.cal_sum += self.e
            self.cal_steps += 1
            if self.cal_steps >= max(1, round(p['calib_t'] / dt)):
                self.e0 = np.clip(self.cal_sum / self.cal_steps, 0.2, 5.0)
                self.cal_state = 2
            return
        if p['need_cal'] and self.cal_state != 2:
            return

        if p['mode'] == 0:
            steps_needed = max(1, int(round(p['persist'] / dt)))
            for i in range(4):
                if self.impaired[i]:
                    continue
                if self.diff[i] > p['thres']:
                    self.count[i] += 1
                    if self.count[i] >= steps_needed:
                        self.impaired[i] = True
                else:
                    self.count[i] = 0
        else:
            # CUSUM: integrate how far diff is above thres/2. A fault of exactly
            # thres takes persist s to flag; a fault of 2 thres takes persist/3.
            k = 0.5 * p['thres']
            h = 0.5 * p['thres'] * p['persist']
            for i in range(4):
                if self.impaired[i]:
                    continue
                self.cusum[i] = max(0.0, self.cusum[i] + (self.diff[i] - k) * dt)
                if self.cusum[i] >= h:
                    self.impaired[i] = True

        self.imp_motor = 0
        eta_min = 2.0
        for i in range(4):
            if self.impaired[i] and self.eta_rel[i] < eta_min:
                eta_min = self.eta_rel[i]
                self.imp_motor = i + 1
        self.eta_est = 100.0 * eta_min if self.imp_motor else 100.0


def _solve_sym(A, b):
    """Solve a 2x2 or 3x3 system by Cramer's rule, as motor_fdi.c does."""
    det = np.linalg.det(A)
    if abs(det) < 1e-12:
        return None
    x = np.empty(len(b))
    for k in range(len(b)):
        Ak = A.copy()
        Ak[:, k] = b
        x[k] = np.linalg.det(Ak) / det
    return x


def isolate_lsq(loss, m_f, yaw_res, imp_motor=0):
    """diff_i for each motor by the least-squares fit described at the top."""
    m = np.maximum(np.asarray(m_f, dtype=float), M_MIN)
    s = SZ / 2.0
    P = np.eye(4) - (1.0 - yaw_res) * np.outer(s, s)
    alpha = (P @ m) / m
    beta = [m[i] * P[:, i] / m for i in range(4)]
    w = imp_motor - 1
    diff = np.zeros(4)
    for i in range(4):
        regs = [alpha] + ([beta[w]] if w >= 0 and w != i else []) + [beta[i]]
        X = np.array(regs)
        x = _solve_sym(X @ X.T, X @ loss)
        if x is None and len(regs) == 3:
            x = _solve_sym((X @ X.T)[::2, ::2], (X @ loss)[::2])
        if x is None:
            continue
        c, delta = x[0], x[-1]
        diff[i] = delta / max(1.0 - c, 0.5)
    return diff


def replay(data_drone, f_hover, params=None, calibrate_at=None, fault=None, z_name='ae483log.p_z'):
    """
    Run the detector over a logged flight (resampled with resample_data_drone).

    calibrate_at: time (s) at which to call start_calibration(), or None.
    fault: (motor, eta, t_fault) to apply a steady-state-equivalent fault to the
        log - from t_fault on, the logged command to that motor is divided by
        eta, which is what the controller must send to get the same wrench from
        a motor that only delivers the fraction eta. The IMU data are unchanged.
        This does not reproduce the transient right after the fault.

    Logs are 100 Hz while the drone runs the detector at 500 Hz, so this is an
    approximation (the gyro finite difference in particular is coarser).
    """
    t = np.asarray(data_drone['time'])
    dt = float(t[1] - t[0])
    m = np.array([data_drone[f'ae483log.m_{i}'] for i in range(1, 5)], dtype=float)
    w = np.array([data_drone['ae483log.w_x'], data_drone['ae483log.w_y'], data_drone['ae483log.w_z']])
    acc_z = np.asarray(data_drone['ae483log.a_z']) / 9.81
    p_z = np.asarray(data_drone[z_name])
    if fault is not None:
        motor, eta, t_fault = fault
        after = t >= t_fault
        m[motor - 1, after] = np.minimum(m[motor - 1, after] / eta, M_MAX)

    fdi = MotorFDI(**(params or {}))
    out = {k: np.zeros((4, len(t))) for k in ('diff', 'loss', 'eta_rel', 'cusum')}
    out['impaired'] = np.zeros((4, len(t)), dtype=bool)
    out['imp_motor'] = np.zeros(len(t), dtype=int)
    out['active'] = np.zeros(len(t), dtype=bool)
    out['calibrated_at'] = None
    for k in range(len(t)):
        if calibrate_at is not None and fdi.cal_state == 0 and t[k] >= calibrate_at:
            fdi.start_calibration()
        fdi.step(m[:, k], w[:, k], acc_z[k], f_hover, p_z[k], True, dt)
        if fdi.cal_state == 2 and out['calibrated_at'] is None:
            out['calibrated_at'] = t[k]
        out['diff'][:, k] = fdi.diff
        out['loss'][:, k] = fdi.loss
        out['eta_rel'][:, k] = fdi.eta_rel
        out['cusum'][:, k] = fdi.cusum
        out['impaired'][:, k] = fdi.impaired
        out['imp_motor'][k] = fdi.imp_motor
        out['active'][k] = fdi.active
    out['time'] = t
    out['e0'] = fdi.e0.copy()
    return out


def first_detection(result, t_from=-np.inf):
    """(time, motor) of the first motor flagged at or after t_from, or (None, 0)."""
    t = result['time']
    for k in np.where(t >= t_from)[0]:
        if result['imp_motor'][k]:
            return t[k], int(result['imp_motor'][k])
    return None, 0
