###################################
# IMPORTS

import json
import os
import time
from pathlib import Path
import numpy as np
from ae483.clients import QualisysClient
from ae483.myclients import MyCrazyflieClient, MocapOrigin
from ae483.design import read_gains

# Gains files and flight data live next to this script
HERE = Path(__file__).resolve().parent


###################################
# PARAMETERS

# -- PROBABLY THE SAME FOR EVERY FLIGHT IN LABS 1-10 --

# Specify the uri of the drone to which you want to connect (if your radio
# channel is X, the uri should be 'radio://0/X/2M/E7E7E7E7E7')
uri = 'radio://0/18/2M/E7E7E7E7E7'

# Specify the name of the rigid body that corresponds to your active marker
# deck in the motion capture system. If your marker deck number is X, this name
# should be 'marker_deck_X'.
marker_deck_name = 'marker_deck_70'     # deck used in the Lab 9 mocap flights with this drone

# Specify the marker IDs that correspond to your active marker deck in the
# motion capture system. If your marker deck number is X, these IDs should be
# [X + 1, X + 2, X + 3, X + 4]. They are listed in clockwise order (viewed
# top-down), starting from the front.
marker_deck_ids = [71, 72, 73, 74]

# -- MAY CHANGE FROM FLIGHT TO FLIGHT --

# Specify whether or not to use the motion capture system. With it, every pose
# is sent to the drone (in a frame with its origin at the start position and
# its x axis along the start heading, see MocapOrigin), where the default
# observer (Kalman filter) fuses it, and the mocap observer uses it if chosen.
use_mocap = False

# Specify whether or not to use a custom controller
use_controller = True

# Specify which custom controller (and custom observer) to use:
#   'euler' - controller_ae483.c, gains from gains.json
#             (controller_tuning.ipynb + observer_tuning.ipynb)
#   'quat'  - controller_quat.c, gains from gains_quat.json
#             (quat_controller.ipynb + quat_observer.ipynb)
controller = 'quat'     # the fault-tolerant extensions below exist only in controller_quat.c

# Specify whether or not to use a custom observer, and which one:
#   'flow'  - optical flow + range, built into the controller (gains in the
#             controller's gains file: observer_tuning.ipynb for 'euler',
#             quat_observer.ipynb for 'quat')
#   'mocap' - motion capture pose (observer_mocap.c, works with either
#             controller; gains_mocap.json from observer_mocap_tuning.ipynb).
#             Needs use_mocap = True.
use_observer = False
observer = 'flow'
if use_observer and observer == 'mocap' and not use_mocap:
    raise ValueError("observer = 'mocap' needs use_mocap = True")

# Specify the name of the file in which to save flight data
data_filename = HERE / 'hardware_data.json'

# Specify the name of the file from which to read control and observer gains,
# or None if this flight does not use a custom controller. The notebooks write
# it; every gain the firmware declares must be in it, observer gains included.
gains_filename = (HERE / ('gains.json' if controller == 'euler' else 'gains_quat.json')) if use_controller else None

# -- MOTOR FAULT INJECTION AND DETECTION --

# Whether to weaken a random motor mid-flight
inject_fault = True

# Range from which the remaining thrust fraction (eta) of the weakened motor is
# drawn. For each motor it is raised to that motor's control-authority limit
# (its hover command / 65535, measured during the healthy hover) plus
# eta_margin, and only motors with room left are chosen. On the lab08 flights
# the limits were about 0.67, 0.84, 0.69, 0.73 for motors 1-4. The upper end is
# below 1 - thres, so that every injected fault is one the detector should find.
eta_range = (0.68, 0.82)
eta_margin = 0.05

# -- FAULT-TOLERANT CONTROL (controller_quat.c only, parameter group ae483qp) --

# With fault_tolerant, the controller gives up yaw when a motor is too weak to
# hold it (yaw-last allocation), cancels the weak motor's body torque deficit
# (disturbance observer), and corrects for the body turning during the motor
# lag. The drone then holds its tilt and position and spins up about z instead
# of crashing, which lowers each motor's limit from hover command / 65535
# (about 0.67, 0.84, 0.69, 0.73) to about 0.54, 0.47, 0.56, 0.41
# (MyCrazyflieClient.eta_floor_spin). In simulation the controller needs about
# 0.05-0.10 above that, hence spin_margin. With fault_tolerant = False the
# extensions are switched off and the hover limit + eta_margin is used.
fault_tolerant = True
ft_params = {'yaw_last': 1, 'dob': 1, 'lag_rot': 1.0}
spin_margin = 0.10

# The spin keeps accelerating (about 20-60 deg/s per second near the limit, in
# simulation) because nothing but aerodynamic damping opposes it, and the gyro
# saturates at 2000 deg/s. The fault hover ends early, and the drone lands,
# if the yaw rate exceeds this.
max_yaw_rate = 1000.0

# Seed for the random choice (None for a different fault every flight)
fault_seed = None

# Hover height (m) and durations (s)
hover_z = 0.4
takeoff_time = 3.0      # climb and settle with all motors healthy
baseline_time = 2.0     # hover with all motors healthy after calibration (detector should stay quiet)
fault_time = 8.0        # hover with the weakened motor

# Detector tuning (fdi.* parameters in motor_fdi.c; the values below are the
# firmware defaults, chosen by replaying lab08 flights in fdi_replay.ipynb).
# thres is the amount by which one motor's loss 1 - eta_i (relative to its own
# calibrated healthy value) must exceed the average of the healthy motors,
# continuously for persist seconds, to mark it impaired.
fdi_params = {
    'thres': 0.15,
    'persist': 0.7,
    'tau_f': 0.5,
    'tau_m': 0.036,     # motor lag applied to the commands
    'settle': 1.0,
    'z_min': 0.15,
    'mode': 0,          # 0 = persistence (as in the paper), 1 = CUSUM (faster, more false alarms)
    'yaw_res': 0.0,     # 0 = leave out the yaw-torque residual (dominated by unmodeled rotor torque)
    'calib_t': 2.0,     # s of healthy hover averaged by calibrate_fdi()
    'need_cal': 1,      # flag nothing until calibrated
    'use_comp': 0,      # 1 = feedforward correction f = (B Lambda_hat)^-1 [F; tau]
    'iso': 1,           # 1 = least-squares isolation (unbiased eta_hat with unequal commands / spin)
}

# Specify the variables you want to log at 100 Hz from the drone
variables = [
    'stateEstimate.x',
    'stateEstimate.y',
    'stateEstimate.z',
    'stateEstimate.yaw',
    'stateEstimate.pitch',
    'stateEstimate.roll',
] + [f'{MyCrazyflieClient.CONTROLLERS[controller]["log_group"]}.m_{i}' for i in range(1, 5)] \
  + [f'{MyCrazyflieClient.CONTROLLERS[controller]["log_group"]}.w_z'] \
  + MyCrazyflieClient.FDI_VARIABLES + ['fdi.e0_1', 'fdi.e0_2', 'fdi.e0_3', 'fdi.e0_4']

# With the mocap observer, also log its estimates and the poses it receives
if use_observer and observer == 'mocap':
    variables += [f'ae483mlog.{name}' for name in (
        'p_x', 'p_y', 'p_z', 'psi', 'theta', 'phi', 'v_x', 'v_y', 'v_z', 'b_x', 'b_y', 'd_x', 'd_y',
        'p_x_mocap', 'p_y_mocap', 'p_z_mocap', 'psi_mocap', 'num_mocap', 'mocap_init')]


###################################
# FLIGHT CODE

# Read control gains, if this flight uses a custom controller. The date is
# printed so that you notice if you are about to fly with gains from an
# earlier design that you forgot to export.
gains = None
gains_created = None
if gains_filename is not None:
    gains, gains_created = read_gains(gains_filename)
    print(f'Using {len(gains)} gains from {gains_filename.name} ({controller} controller), written {gains_created}')

# Mocap observer gains (sent to a separate parameter group, ae483m)
mocap_gains = None
mocap_gains_created = None
if use_controller and use_observer and observer == 'mocap':
    mocap_gains, mocap_gains_created = read_gains(HERE / 'gains_mocap.json')
    print(f'Using {len(mocap_gains)} mocap observer gains from gains_mocap.json, written {mocap_gains_created}')

# The fault (motor and remaining thrust fraction) is chosen after the healthy
# hover, when each motor's control-authority limit has been measured
rng = np.random.default_rng(fault_seed)
fault_motor = 0
fault_eta = 1.0
eta_floor = None
eta_floor_hover = None
fault_injected_at = None
calibrated = False
ft_active = False
spin_abort = False

# Create and start the client that will connect to the drone
drone_client = MyCrazyflieClient(
    uri,
    controller=controller,
    observer=observer,
    use_controller=use_controller,
    use_observer=use_observer,
    marker_deck_ids=marker_deck_ids if use_mocap else None,
    variables=variables,
)

# Create this now so that it always exists, even if we never get far enough to
# connect to the motion capture system
mocap_client = None
mocap_origin = None

# Everything from here until "finally" is what happens during your flight. If
# anything goes wrong - including if you press Ctrl-C - the code in the
# "finally" block still runs, stopping the motors, disarming the drone, and
# disconnecting.
try:
    # Wait until the client is fully connected to the drone and until the state
    # estimate has had time to converge
    drone_client.wait_until_ready()

    # Send the control gains to the drone and confirm they arrived. This does
    # nothing if gains is None. It happens before the motion capture system is
    # started so that as little time as possible passes between the start of
    # motion capture data and the start of flight - the smaller that gap, the
    # easier it is to align the two sets of data afterward.
    drone_client.set_gains(gains)
    if mocap_gains is not None:
        drone_client.set_mocap_observer_gains(mocap_gains)

    # Create and start the client that will connect to the motion capture system.
    # MocapOrigin finds the start pose from the first poses (drone on the ground),
    # then sends every pose to the drone relative to it.
    if use_mocap:
        mocap_origin = MocapOrigin(drone_client.send_pose)
        mocap_client = QualisysClient([{'name': marker_deck_name, 'callback': mocap_origin}])

    # Arm the drone. Brushless drones will not spin their motors until they are
    # armed. Brushed drones do not need to be armed, but arming them does no
    # harm, so the same flight code works for both.
    drone_client.arm()

    # Pause before takeoff
    drone_client.stop(1.0)

    # Pre-flight check: no takeoff until the start pose was found from motion
    # capture (poses are only sent to the drone after that)
    if use_mocap:
        if mocap_origin.wait(timeout=3.0) is None:
            raise RuntimeError(f'No motion capture data for {marker_deck_name} - not taking off')
        x_origin, y_origin, yaw_origin = mocap_origin.origin
        print(f'Mocap origin: drone started at ({x_origin:.2f}, {y_origin:.2f}) with yaw '
              f'{np.degrees(yaw_origin):.1f} deg (mocap coordinates) - flying relative to that')
        # Give the observers a moment with the poses before takeoff
        drone_client.stop(1.0)

    # Configure the detector and make sure no fault is left from a previous flight
    drone_client.clear_motor_fault()
    drone_client.set_fdi_params(**fdi_params)
    drone_client.reset_fdi()
    if controller == 'quat':
        if fault_tolerant:
            ft_active = drone_client.set_fault_tolerance(**ft_params)
        else:
            drone_client.set_fault_tolerance(yaw_last=0, dob=0, lag_rot=0.0)
    elif fault_tolerant:
        print('WARNING: fault_tolerant needs controller = "quat"; flying without it')

    # Take off and hover with all motors healthy
    drone_client.move(0.0, 0.0, 0.2, 0.0, 1.0)
    drone_client.move(0.0, 0.0, hover_z, 0.0, takeoff_time)

    # Measure each motor's healthy effectiveness, then check that nothing is
    # flagged while all motors are still healthy
    calibrated = drone_client.calibrate_fdi(0.0, 0.0, hover_z, 0.0,
                                            timeout=fdi_params['calib_t'] + 3.0)
    drone_client.hover_and_monitor(0.0, 0.0, hover_z, 0.0, baseline_time)
    baseline_prediction = drone_client.fdi_prediction()
    if baseline_prediction[0] != 0:
        print(f'WARNING: motor {baseline_prediction[0]} was flagged before any fault was injected '
              f'(false alarm, or a real weak motor). Consider raising fdi thres.')

    # Choose a motor with room to lose thrust, and how much it loses
    eta_floor_hover = drone_client.eta_floor_measured()
    if eta_floor_hover is None:
        eta_floor_hover = [MyCrazyflieClient.eta_floor(gains) or 0.0] * 4
        print('WARNING: motor commands not logged; using the model-based authority limit')
    print('Control-authority limit per motor (hover command / 65535): '
          + ', '.join(f'm{i + 1} {e:.2f}' for i, e in enumerate(eta_floor_hover)))
    if ft_active:
        eta_floor = MyCrazyflieClient.eta_floor_spin(eta_floor_hover)
        margin = spin_margin
        print('Limit with yaw given up (drone spins):                 '
              + ', '.join(f'm{i + 1} {e:.2f}' for i, e in enumerate(eta_floor)))
    else:
        eta_floor = eta_floor_hover
        margin = eta_margin
    eta_low, eta_high = eta_range
    lows = [max(eta_low, e + margin) for e in eta_floor]
    candidates = [i + 1 for i in range(4) if lows[i] <= eta_high]
    if inject_fault and candidates:
        fault_motor = int(rng.choice(candidates))
        fault_eta = float(rng.uniform(lows[fault_motor - 1], eta_high))
    elif inject_fault:
        print(f'WARNING: no motor can lose thrust within eta_range = {eta_range} and stay controllable; '
              f'not injecting a fault')

    # Weaken that motor and see whether the detector finds it
    if inject_fault and fault_motor:
        drone_client.inject_motor_fault(fault_motor, fault_eta)
        fault_injected_at = time.time()
    spin_abort = not drone_client.hover_and_monitor(0.0, 0.0, hover_z, 0.0, fault_time,
                                                    max_yaw_rate=max_yaw_rate if ft_active else None)

    # Land
    drone_client.move(0.0, 0.0, 0.2, 0.0, 1.0)
    drone_client.move(0.0, 0.0, 0.1, 0.0, 1.0)

    # Pause after landing
    drone_client.stop(1.0)

except KeyboardInterrupt:
    print('\nInterrupted - stopping the motors and saving whatever data were collected.')

finally:
    # Stop the motors, disarm, and disconnect from the drone. Each step is
    # guarded so that a failure in one of them cannot prevent the others - and,
    # in particular, cannot prevent your flight data from being saved.
    # Read the final prediction while the data are still coming in, then
    # remove the simulated fault so it cannot carry over to the next flight
    predicted_motor, predicted_eta, predicted_etar = drone_client.fdi_prediction()
    try:
        drone_client.clear_motor_fault()
    except Exception as e:
        print(f'Error while clearing the injected motor fault: {e}')

    try:
        drone_client.close()
    except Exception as e:
        print(f'Error while closing the connection to the drone: {e}')

    # Disconnect from the motion capture system
    if mocap_client is not None:
        try:
            mocap_client.close()
        except Exception as e:
            print(f'Error while closing the connection to the motion capture system: {e}')

    # Assemble flight data from both clients. The gains are saved along with the
    # data, so that every flight says for itself which controller flew it.
    data = {}
    data['gains'] = drone_client.gains
    data['gains_created'] = gains_created if drone_client.gains is not None else None
    data['use_controller'] = use_controller
    data['controller'] = controller
    data['use_observer'] = use_observer
    data['observer'] = observer if use_observer else 'default'
    data['use_mocap'] = use_mocap
    data['mocap_origin'] = (dict(zip(('x', 'y', 'yaw'), mocap_origin.origin))
                            if mocap_origin is not None and mocap_origin.origin is not None else None)
    data['mocap_gains'] = getattr(drone_client, 'mocap_gains', None)
    data['mocap_gains_created'] = mocap_gains_created
    data['drone'] = drone_client.data
    data['mocap'] = mocap_client.data.get(marker_deck_name, {}) if use_mocap and mocap_client is not None else {}
    data['bodies'] = mocap_client.data if use_mocap and mocap_client is not None else {}
    data['fdi'] = {
        'params': fdi_params,
        'calibrated': calibrated,
        'fault_tolerant': ft_active,
        'ft_params': ft_params if ft_active else None,
        'spin_abort': spin_abort,
        'injected': {
            'enabled': inject_fault and fault_motor != 0,
            'motor': fault_motor,
            'eta': fault_eta,
            'unix_time': fault_injected_at,
            'eta_floor': eta_floor,
            'eta_floor_hover': eta_floor_hover,
        },
        'predicted': {
            'motor': predicted_motor,
            'eta_percent': predicted_eta,
            'relative_eta': predicted_etar,
        },
    }

    # Compare the prediction with the truth
    print('Motor fault detection summary:')
    if fault_motor:
        print(f'  injected : motor {fault_motor}, {100 * fault_eta:.1f}% thrust left '
              f'({100 * (1 - fault_eta):.1f}% loss)')
    else:
        print('  injected : none')
    if predicted_motor:
        print(f'  predicted: motor {predicted_motor}, {predicted_eta:.1f}% thrust left '
              f'({100 - predicted_eta:.1f}% loss)')
    else:
        print('  predicted: no impaired motor')
    if fault_motor and predicted_motor == fault_motor:
        print(f'  -> correct motor, thrust estimate off by {predicted_eta - 100 * fault_eta:+.1f} points')
    elif fault_motor or predicted_motor:
        print('  -> prediction does not match the injected fault')

    # Write flight data to a file. We write to a temporary file first and then
    # rename it, which is an operation the operating system does all at once.
    # That way, if anything interrupts the writing, you are left with your
    # previous data file rather than with a half-written one that cannot be
    # read at all.
    temporary_filename = str(data_filename) + '.partial'
    with open(temporary_filename, 'w') as outfile:
        json.dump(data, outfile, sort_keys=False)
    os.replace(temporary_filename, data_filename)
    print(f'Wrote flight data to {data_filename}')
