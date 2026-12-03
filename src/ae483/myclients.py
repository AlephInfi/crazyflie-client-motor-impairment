"""Client code that you write."""

import time
import numpy as np
from scipy.spatial.transform import Rotation
from ae483.clients import CrazyflieClient


class MocapOrigin:
    """
    Use as the motion capture callback in place of drone_client.send_pose
    (from labs/lab07/flight_obs.py, Lab 9).

    The first `num_samples` poses (taken while the drone sits on the ground) are
    not sent to the drone. They are averaged to find where the drone starts
    (x, y) and which way it faces (yaw). Every pose after that is sent to the
    drone in a frame whose origin is directly below the start position (z is not
    changed) and whose x axis points the way the drone faced at the start. So the
    drone can start anywhere, facing any direction, and both the default observer
    (which fuses the poses) and the mocap observer start at (0, 0) with yaw 0.
    """
    def __init__(self, send_pose, num_samples=50):
        self.send_pose = send_pose
        self.num_samples = num_samples
        self.samples = []
        self.origin = None      # (x, y, yaw) of the start, in mocap coordinates

    def __call__(self, pose):
        x, y, z, qx, qy, qz, qw = pose
        q = Rotation.from_quat([qx, qy, qz, qw])
        if self.origin is None:
            self.samples.append((x, y, q.as_euler('ZYX')[0]))
            if len(self.samples) >= self.num_samples:
                xs, ys, yaws = np.array(self.samples).T
                yaw0 = np.arctan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))
                self.origin = (float(np.mean(xs)), float(np.mean(ys)), float(yaw0))
                self._rotation = Rotation.from_euler('z', -yaw0)
            return
        x0, y0, yaw0 = self.origin
        dx, dy = x - x0, y - y0
        x_new = np.cos(yaw0) * dx + np.sin(yaw0) * dy
        y_new = -np.sin(yaw0) * dx + np.cos(yaw0) * dy
        qx, qy, qz, qw = (self._rotation * q).as_quat()
        self.send_pose([x_new, y_new, z, qx, qy, qz, qw])

    def wait(self, timeout=3.0):
        """Wait until the start pose has been found. Returns it, or None."""
        start_time = time.time()
        while self.origin is None and time.time() - start_time < timeout:
            time.sleep(0.1)
        return self.origin


class MyCrazyflieClient(CrazyflieClient):
    #
    # Choice of custom controller: "euler" is controller_ae483.c (gains in
    # parameter group ae483g, log group ae483log), "quat" is controller_quat.c
    # (ae483q, ae483qlog). Both use the same observer flag, fault injection
    # and fault detector.
    #
    CONTROLLERS = {
        'euler': {'id': 6, 'gain_group': 'ae483g', 'log_group': 'ae483log'},
        'quat': {'id': 7, 'gain_group': 'ae483q', 'log_group': 'ae483qlog'},
    }

    # Custom observer, used when use_observer = True: 'flow' is the flow-deck
    # observer of the selected controller (gains with the controller gains),
    # 'mocap' is observer_mocap.c (parameter group ae483m, gains_mocap.json),
    # which needs motion capture poses sent to the drone.
    OBSERVERS = ('flow', 'mocap')
    MOCAP_GAIN_GROUP = 'ae483m'

    def __init__(self, uri, controller='euler', observer='flow', **kwargs):
        if controller not in self.CONTROLLERS:
            raise ValueError(f'controller must be one of {list(self.CONTROLLERS)} (got {controller!r})')
        if observer not in self.OBSERVERS:
            raise ValueError(f'observer must be one of {list(self.OBSERVERS)} (got {observer!r})')
        # Set before connecting: _fully_connected runs in a callback thread
        self.controller = controller
        self.observer = observer
        super().__init__(uri, **kwargs)

    def _fully_connected(self, uri):
        super()._fully_connected(uri)
        # The base class selects controller 6 (controller_ae483.c); switch if
        # the quaternion controller was asked for. Parameter writes are
        # applied in order, so this one wins.
        if self.use_controller and self.controller != 'euler':
            controller_id = self.CONTROLLERS[self.controller]['id']
            self.cf.param.set_value('stabilizer.controller', controller_id)
            print(f'MyCrazyflieClient: Using the {self.controller} controller (stabilizer.controller = {controller_id})')
        # Which custom observer (only matters with use_observer)
        self.cf.param.set_value('ae483par.obs_mocap', 1 if self.observer == 'mocap' else 0)
        if self.use_observer:
            print(f'MyCrazyflieClient: Using the {self.observer} observer')

    def set_gains(self, gains, **kwargs):
        kwargs.setdefault('group', self.CONTROLLERS[self.controller]['gain_group'])
        super().set_gains(gains, **kwargs)

    def set_mocap_observer_gains(self, gains, **kwargs):
        """Send the mocap observer's gains (gains_mocap.json, group ae483m)."""
        kwargs.setdefault('group', self.MOCAP_GAIN_GROUP)
        controller_gains = self.gains      # set_gains overwrites self.gains; keep the controller's there
        super().set_gains(gains, **kwargs)
        self.gains = controller_gains
        self.mocap_gains = dict(gains)

    def move_smooth(self, p_inW_1, p_inW_2, yaw, v):
        print(f'Move smoothly from {p_inW_1} to {p_inW_2} at {v} meters / second')

        p_inW_1 = np.array(p_inW_1)
        p_inW_2 = np.array(p_inW_2)

        d = np.linalg.norm(p_inW_2 - p_inW_1)               # FIXME (A) — distance from p_inW_1 to p_inW_2
        dt = d/v              # FIXME (B) — time to travel that distance at speed v

        start_time = time.time()
        while True:
            t = time.time()

            while True:
                if (t < start_time): 
                    s = 0.
                    break
                elif (start_time <= t <= start_time + float(dt)):
                    s = (t - start_time)/dt
                    break
                else:
                    s = 1
                    break

            p_inW_des = (1-s)*p_inW_1 + s*p_inW_2   # FIXME (D) — desired position at time t

            self.cf.commander.send_position_setpoint(
                p_inW_des[0], p_inW_des[1], p_inW_des[2], yaw
            )

            if s >= 1:
                return
            else:
                time.sleep(0.1)

    #
    # Motor fault injection and residual-based fault detection (firmware
    # module motor_fdi.c, parameter and log group "fdi")
    #

    # Must match FDI_MIX_F_Z in motor_fdi.h and the motor command limit
    FDI_MIX_F_Z = 167785.2
    MOTOR_COMMAND_MAX = 65535

    # Log variables the detector produces. FDI_VARIABLES is what flight.py logs
    # by default; FDI_VARIABLES_ALL adds the absolute effectiveness estimates,
    # the per-motor differences from the healthy average, and the wrench
    # reconstructed from the IMU (more radio traffic).
    FDI_VARIABLES = [
        'fdi.active',
        'fdi.cal',
        'fdi.imp_motor',
        'fdi.imp_bits',
        'fdi.eta_est',
        'fdi.diff_1', 'fdi.diff_2', 'fdi.diff_3', 'fdi.diff_4',
        'fdi.etar_1', 'fdi.etar_2', 'fdi.etar_3', 'fdi.etar_4',
    ]
    FDI_VARIABLES_ALL = FDI_VARIABLES + [
        'fdi.r_1', 'fdi.r_2', 'fdi.r_3', 'fdi.r_4',
        'fdi.eta_1', 'fdi.eta_2', 'fdi.eta_3', 'fdi.eta_4',
        'fdi.e0_1', 'fdi.e0_2', 'fdi.e0_3', 'fdi.e0_4',
        'fdi.tau_x_meas', 'fdi.tau_y_meas', 'fdi.tau_z_meas', 'fdi.f_z_meas',
    ]

    @classmethod
    def eta_floor(cls, gains):
        """
        Smallest effectiveness at which a motor can still hold hover, from the
        model: eta < T_h / T_max means full attitude authority is lost. The
        model overestimates hover commands (about 56k vs 44k-55k measured on
        the lab08 flights), so prefer eta_floor_measured(). Returns None if the
        hover thrust is not known.
        """
        if gains is None or 'eq_f_z' not in gains:
            return None
        m_hover = cls.FDI_MIX_F_Z * float(gains['eq_f_z'])
        return m_hover / cls.MOTOR_COMMAND_MAX

    @staticmethod
    def eta_floor_spin(floors):
        """
        Per-motor limit when yaw is given up (controller_quat.c with
        ae483qp.yaw_last = 1), from the hover limits `floors` (hover command /
        65535, e.g. from eta_floor_measured()). With yaw free, roll/pitch torque
        and thrust only require the two diagonal pairs (1, 3) and (2, 4) to stay
        balanced, so a weak motor's pair can be turned down while the other
        pair is turned up - until one motor of the other pair reaches 65535.
        Assumes equal thrust per motor at hover (the per-motor thrust
        coefficients of quad_sim.K_F_LAB08). Physical limit, not a safe one:
        in simulation the controller needs about 0.05-0.10 more.
        """
        h = np.asarray(floors, dtype=float)
        pair = {0: (1, 3), 1: (0, 2), 2: (1, 3), 3: (0, 2)}   # the motors of the other pair
        out = []
        for i in range(4):
            sigma = min(1.0 / h[j] - 1.0 for j in pair[i])
            out.append(float(h[i] * (1.0 - sigma)))
        return out

    def set_fault_tolerance(self, yaw_last=1, dob=1, lag_rot=1.0, **params):
        """
        Fault-tolerant extensions of controller_quat.c (parameter group
        ae483qp): yaw-last allocation, torque disturbance observer, lag
        rotation; other ae483qp parameters (tau_d, mot_lag, yaw_err_max, ...)
        by keyword. Only the quaternion controller has them.
        """
        if self.controller != 'quat':
            print(f'MyCrazyflieClient: WARNING - the {self.controller} controller has no fault-tolerant '
                  f'extensions; use controller = "quat"')
            return False
        for name, value in dict(yaw_last=yaw_last, dob=dob, lag_rot=lag_rot, **params).items():
            self.cf.param.set_value(f'ae483qp.{name}', value)
            print(f'MyCrazyflieClient: ae483qp.{name} = {value}')
        return True

    def yaw_rate_variable(self):
        return f'{self.CONTROLLERS[self.controller]["log_group"]}.w_z'

    def motor_variables(self):
        """Names of the logged motor commands for the selected controller."""
        group = self.CONTROLLERS[self.controller]['log_group']
        return [f'{group}.m_{i}' for i in range(1, 5)]

    def eta_floor_measured(self, window=1.5):
        """
        Per-motor control-authority limit eta_i = m_i,hover / 65535, from the
        motor commands logged over the last `window` seconds (which should be
        healthy hover). A motor with less effectiveness than this would have to
        be commanded above 65535 to hold hover. Returns a list of 4 floats, or
        None if the motor commands are not being logged.
        """
        floors = []
        for name in self.motor_variables():
            d = self.data.get(name)
            if d is None or len(d['data']) == 0:
                return None
            t = np.asarray(d['time'], dtype=float)
            m = np.asarray(d['data'], dtype=float)
            recent = m[t >= t[-1] - window]   # log times are in s (see CrazyflieClient._log_data)
            floors.append(float(np.mean(recent)) / self.MOTOR_COMMAND_MAX)
        return floors

    def calibrate_fdi(self, x, y, z, yaw, timeout=5.0):
        """
        Measure each motor's healthy effectiveness (fdi.calib_t seconds of
        hover; the detector flags nothing until this has been done). Call in
        steady hover with all motors healthy. Hovers at (x, y, z, yaw) while
        waiting and returns True when the drone reports fdi.cal = 2.
        """
        self.cf.param.set_value('fdi.calib', 1)
        print('MyCrazyflieClient: Calibrating the motor fault detector (hold hover)')
        start_time = time.time()
        while time.time() - start_time < timeout:
            # Keep sending the last setpoint so the commander does not time out
            self.cf.commander.send_position_setpoint(x, y, z, yaw)
            if time.time() - start_time > 0.3 and int(self._latest('fdi.cal', 0)) == 2:
                e0 = [self._latest(f'fdi.e0_{i}') for i in range(1, 5)]
                e0_str = '' if None in e0 else ' (e0 = ' + ', '.join(f'{x:.3f}' for x in e0) + ')'
                print(f'MyCrazyflieClient: Calibration done{e0_str}')
                return True
            time.sleep(0.1)
        print('MyCrazyflieClient: WARNING - calibration did not finish. Is fdi.cal being logged, '
              'and is the drone flying above fdi.z_min?')
        return False

    def set_fdi_params(self, **params):
        """Set detector parameters, e.g. set_fdi_params(thres=0.1, persist=1.0)."""
        for name, value in params.items():
            self.cf.param.set_value(f'fdi.{name}', value)
            print(f'MyCrazyflieClient: fdi.{name} = {value}')

    def inject_motor_fault(self, motor, eta):
        """Make motor (1-4) produce only the fraction eta of its commanded thrust."""
        if motor not in (1, 2, 3, 4):
            raise ValueError(f'motor must be 1, 2, 3, or 4 (got {motor})')
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f'eta must be between 0 and 1 (got {eta})')
        # Set eta first so that the motor never sees a stale value
        self.cf.param.set_value('fdi.inj_eta', float(eta))
        time.sleep(0.05)
        self.cf.param.set_value('fdi.inj_motor', int(motor))
        print(f'MyCrazyflieClient: INJECTED fault - motor {motor} at {100 * eta:.1f}% thrust')

    def clear_motor_fault(self):
        self.cf.param.set_value('fdi.inj_motor', 0)
        self.cf.param.set_value('fdi.inj_eta', 1.0)
        print('MyCrazyflieClient: Cleared injected motor fault')

    def reset_fdi(self):
        """Clear all motor detections on the drone."""
        self.cf.param.set_value('fdi.reset', 1)

    def _latest(self, name, default=None):
        d = self.data.get(name)
        if d is None or len(d['data']) == 0:
            return default
        return d['data'][-1]

    def fdi_prediction(self):
        """Latest prediction from the drone: (impaired motor or 0, % thrust left, relative etas)."""
        motor = int(self._latest('fdi.imp_motor', 0))
        eta_est = self._latest('fdi.eta_est', 100.0)
        etar = [self._latest(f'fdi.etar_{i}') for i in range(1, 5)]
        return motor, eta_est, etar

    def hover_and_monitor(self, x, y, z, yaw, dt, print_every=0.5, max_yaw_rate=None):
        """
        Like move(), but prints the detector's prediction while hovering. With
        max_yaw_rate (deg/s), returns early - False - as soon as the logged yaw
        rate exceeds it (a drone that has given up yaw keeps spinning up, and
        the gyro saturates at 2000 deg/s). Returns True otherwise.
        """
        print(f'MyCrazyflieClient: Hover at {x}, {y}, {z} for {dt} seconds (monitoring motors)')
        start_time = time.time()
        next_print = start_time
        while time.time() - start_time < dt:
            self.cf.commander.send_position_setpoint(x, y, z, yaw)
            w_z = self._latest(self.yaw_rate_variable())
            r_dps = None if w_z is None else float(np.degrees(w_z))
            if max_yaw_rate is not None and r_dps is not None and abs(r_dps) > max_yaw_rate:
                print(f'MyCrazyflieClient: yaw rate {r_dps:.0f} deg/s exceeds {max_yaw_rate:.0f} deg/s - '
                      f'ending the hover early')
                return False
            if time.time() >= next_print:
                motor, eta_est, etar = self.fdi_prediction()
                active = int(self._latest('fdi.active', 0))
                cal = int(self._latest('fdi.cal', 0))
                etar_str = ', '.join('--' if e is None else f'{100 * e:5.1f}%' for e in etar)
                status = f'motor {motor} impaired, {eta_est:5.1f}% thrust left' if motor else 'no impaired motor'
                spin = '' if r_dps is None else f'  yaw rate {r_dps:6.0f} deg/s'
                print(f'  t={time.time() - start_time:5.1f}s  active={active} cal={cal}  '
                      f'relative thrust [{etar_str}]  -> {status}{spin}')
                next_print += print_every
            time.sleep(0.1)
        return True
