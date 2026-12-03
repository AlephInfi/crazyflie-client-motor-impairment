import json
import numpy as np
from ae483.tools import load_hardware_data, resample_data_drone

MIX_F_Z = 167785.2      # FDI_MIX_F_Z in motor_fdi.h: commands per N of f_z


def hover_command(filename):
    """
    Mean motor command (average of the four motors) in steady, healthy hover.

    For flights logged by impairment/flight.py, this is the detector's
    calibration window (fdi.cal == 1), which is always healthy hover. For older
    logs, it is the time above 0.3 m, from 2 s after reaching it to 1 s before
    leaving it.

    Returns None if the log has no motor commands from a custom controller
    (default-controller flights log zeros there).
    """
    raw = json.load(open(filename))
    group = 'ae483qlog' if 'ae483qlog.m_1' in raw['drone'] else 'ae483log'
    raw_data_drone, _, _ = load_hardware_data(filename)
    # Drop variables that were never logged (a log block that failed to start)
    raw_data_drone = {k: v for k, v in raw_data_drone.items() if len(v['data']) > 0}
    if f'{group}.m_1' not in raw_data_drone:
        return None
    d = resample_data_drone(raw_data_drone, t_min_offset=0., t_max_offset=0.)
    t = d['time']
    m = np.array([d[f'{group}.m_{i}'] for i in range(1, 5)], dtype=float)
    if 'fdi.cal' in d and np.any(d['fdi.cal'] == 1):
        sel = d['fdi.cal'] == 1
    else:
        z = d['stateEstimate.z'] if 'stateEstimate.z' in d else d[f'{group}.p_z']
        up = np.where(z > 0.3)[0]
        sel = (t >= t[up[0]] + 2.0) & (t <= t[up[-1]] - 1.0)
    m_hover = float(m[:, sel].mean()) if np.any(sel) else 0.0
    return m_hover if m_hover > 10000 else None


def hover_feedforward(filenames, verbose=True):
    """eq_f_z (in the units of the power distribution) for the median hover
    command over the given flights."""
    commands, skipped = {}, []
    for filename in filenames:
        value = hover_command(filename)
        if value is None:
            skipped.append(str(filename))
        else:
            commands[str(filename)] = value
    m_hover = float(np.median(list(commands.values())))
    if verbose:
        for name, value in commands.items():
            print(f'  {value:8.0f}  {name.split("/")[-1]}')
        for name in skipped:
            print(f'  (skipped {name.split("/")[-1]}: no custom-controller motor commands)')
        print(f'median hover command {m_hover:.0f} -> eq_f_z = {m_hover / MIX_F_Z:.5f} '
              f'(the model, m g = 0.33354, would hover at {0.0340 * 9.81 * MIX_F_Z:.0f})')
    return m_hover / MIX_F_Z, commands
