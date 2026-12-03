"""Tools for exporting a control design to the drone.

The idea is that one thing - the *structure* of the controller - determines
everything else:

  * the names of the gains,
  * the C code that declares them and makes them parameters,
  * the C code that computes the inputs from the gains,
  * the JSON file of gain values that flight.py sends to the drone.

The structure comes from the model (which states are coupled to which inputs),
not from your choice of Q and R. Q and R only change the numbers.
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


# The name of the parameter group that holds gains. Everything in this group is
# a gain, which is what lets flight.py ask the drone which gains it expects.
GAIN_GROUP = 'ae483g'

# A parameter is sent as the group and the name, each null-terminated, in the
# 30 bytes of a CRTP packet - of which 4 are already used by the command, the
# id, and the type. That leaves 26 bytes for both strings and both terminators,
# so the group and the name together can be no longer than this. (Note that the
# dot you see in "group.name" is added by the client and is not transmitted.)
MAX_TOTAL_LENGTH = 24
MAX_NAME_LENGTH = MAX_TOTAL_LENGTH - len(GAIN_GROUP)


def gain_structure(A, B, s, i, tol=1e-12):
    """
    Return a dict that says which states each input's gains multiply.

    A, B are the matrices of the linearized model. s and i are lists of symbolic
    states and inputs. The result is derived from which states and inputs are
    coupled in the model - so it does not depend on Q and R, and it does not
    depend on which gains happen to come out near zero for a particular design.

    For the usual AE483 model this returns the four decoupled subsystems:

        tau_x -> p_y, phi, v_y, w_x
        tau_y -> p_x, theta, v_x, w_y
        tau_z -> psi, w_z
        f_z   -> p_z, v_z
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n, m = len(s), len(i)

    # Build a graph whose nodes are the states and the inputs, with an edge
    # wherever the model couples two of them, then find connected components.
    M = np.zeros((n + m, n + m), dtype=bool)
    M[:n, :n] = np.abs(A) > tol
    M[:n, n:] = np.abs(B) > tol
    M |= M.T
    _, label = connected_components(csr_matrix(M), directed=False)

    return {
        _name_of(i[k]): [_name_of(s[j]) for j in range(n) if label[j] == label[n + k]]
        for k in range(m)
    }


def gain_name(input_name, state_name):
    """The name of the gain that multiplies a state in an input's equation."""
    return f'k_{input_name}_{state_name}'


def equilibrium_name(input_name):
    """The name of the equilibrium value of an input."""
    return f'eq_{input_name}'


def gain_names(structure):
    """Every parameter name implied by a structure, in a fixed order."""
    names = []
    for input_name, state_names in structure.items():
        names.append(equilibrium_name(input_name))
        for state_name in state_names:
            names.append(gain_name(input_name, state_name))
    _check_name_lengths(names)
    return names


def export_declarations(structure, names=None):
    """Print the C code that declares each gain. Paste this into
    controller_ae483.c, near the top, with the other variables.

    Pass names (e.g. observer_gain_names(...)) instead of a controller
    structure to declare some other list of gains."""
    print('// Gains (these are set by flight.py - do not edit the values here)')
    for name in (gain_names(structure) if names is None else names):
        print(f'static float {name} = 0.0f;')


def export_parameter_block(structure, group=GAIN_GROUP, names=None):
    """Print the C code that makes each gain a parameter. Paste this into
    controller_ae483.c, at the bottom, with the other parameter groups.

    The layout matches the parameter and log groups that are already in that
    file. The group name, and the ruler comments above it, start just after
    "PARAM_GROUP_START(". Each parameter name lines up with the word "name" in
    the second ruler comment, and each pointer sits 25 characters after that.

    group is the parameter group ("ae483g" for controller_ae483.c, "ae483q"
    for controller_quat.c). names replaces the names implied by structure.
    """
    names = gain_names(structure) if names is None else names
    _check_name_lengths(names, group)
    group_column = len('PARAM_GROUP_START(')
    name_column = group_column + len(group) + 1   # just past "group."
    pointer_column = name_column + 25
    ruler = ''.join(str((n + 1) % 10) for n in range(MAX_TOTAL_LENGTH + 1))

    print(f'//{" " * (group_column - 2)}{ruler} <-- max total length')
    print(f'//{" " * (group_column - 2)}group{" " * max(1, len(group) - len("group"))}.name')
    print(f'PARAM_GROUP_START({group})')
    for name in names:
        print(f'{"PARAM_ADD(PARAM_FLOAT,":<{name_column}}'
              f'{name + ",":<{pointer_column - name_column}}&{name})')
    print(f'PARAM_GROUP_STOP({group})')


def export_controller(structure, s_with_des):
    """
    Print the C code that computes each input from the gains. Paste this into
    controller_ae483.c, inside controllerAE483().

    The gains are named rather than written out as numbers, so this code does
    not change when you redesign your controller - only the numbers sent by
    flight.py change. You only need to paste this again if the *structure*
    changes, e.g., when you add a model of time delay or integral action.
    """
    s_with_des = [_name_of(x) for x in s_with_des]
    for input_name, state_names in structure.items():
        terms = []
        for state_name in state_names:
            if state_name in s_with_des:
                error = f'({state_name} - {state_name}_des)'
            else:
                error = state_name
            terms.append(f'{gain_name(input_name, state_name)} * {error}')
        body = ' + '.join(terms)
        print(f'{input_name} = {equilibrium_name(input_name)} - ({body});')


def export_gains(K, structure, s, i, i_eq, filename='gains.json', verbose=True,
                 section='controller', group=GAIN_GROUP):
    """
    Write the gain values to a JSON file for flight.py to send to the drone.

    Every gain in the structure is written, including those that came out at or
    near zero. That matters: if a gain were left out, the drone would keep
    whatever value it had from your previous flight.

    One file can hold the gains of several designs - for example the
    controller (section='controller', from this function) and the observer
    (section='observer', from export_observer_gains) - because the drone
    expects all of them in the same parameter group. Writing a section
    replaces every gain that section wrote before and keeps the others.
    """
    K = np.asarray(K, dtype=float)
    s_name = [_name_of(x) for x in s]
    i_name = [_name_of(x) for x in i]

    gains = {}
    for input_name, state_names in structure.items():
        row = i_name.index(input_name)
        gains[equilibrium_name(input_name)] = float(i_eq[row])
        for state_name in state_names:
            col = s_name.index(state_name)
            gains[gain_name(input_name, state_name)] = float(K[row, col])

    _write_gains_section(filename, section, gains, structure, group, verbose)


def observer_structure(A_obs, C_obs, s_obs, o):
    """
    Return a dict that says which states each output's observer gains correct,
    e.g. {'n_x': ['theta', 'v_x'], 'n_y': ['phi', 'v_y'], 'r': ['p_z', 'v_z']}.

    This is gain_structure() applied to the dual system (A^T, C^T): like the
    controller structure, it comes from the model, not from the weights.
    """
    return gain_structure(np.asarray(A_obs).T, np.asarray(C_obs).T, s_obs, o)


def observer_gain_name(state_name, output_name):
    """The name of the observer gain that corrects a state with an output error."""
    return f'l_{state_name}_{output_name}'


def observer_gain_names(structure):
    names = []
    for output_name, state_names in structure.items():
        for state_name in state_names:
            names.append(observer_gain_name(state_name, output_name))
    return names


def export_observer_gains(L, structure, s_obs, o, filename='gains.json', verbose=True,
                          section='observer', group=GAIN_GROUP, tol=1e-6):
    """
    Write the observer gain matrix L to the gains file (in its own section), so
    that flight.py sends it to the drone along with the control gains.

    The observer on the drone updates each state as

        x += dt * (f(x, u) - sum over outputs of l_<x>_<output> * <output>_err)

    where <output>_err = (C x + D u - y) for that output. Entries of L outside
    the structure must be (numerically) zero - otherwise the firmware, which
    only has the gains in the structure, would be implementing a different L.
    """
    L = np.asarray(L, dtype=float)
    s_name = [_name_of(x) for x in s_obs]
    o_name = [_name_of(x) for x in o]
    gains = {}
    used = np.zeros(L.shape, dtype=bool)
    for output_name, state_names in structure.items():
        col = o_name.index(output_name)
        for state_name in state_names:
            row = s_name.index(state_name)
            gains[observer_gain_name(state_name, output_name)] = float(L[row, col])
            used[row, col] = True
    scale = max(1.0, float(np.abs(L).max()))
    if np.any(np.abs(L[~used]) > tol * scale):
        raise ValueError(f'L has nonzero entries outside the observer structure:\n{L}')
    _write_gains_section(filename, section, gains, structure, group, verbose)


def _write_gains_section(filename, section, gains, structure, group, verbose):
    _check_name_lengths(list(gains.keys()), group)
    created = datetime.now().isoformat(timespec='seconds')

    # Start from what is already in the file, minus whatever this section wrote
    # last time. A file from before sections existed belongs to 'controller'.
    path = Path(filename)
    contents = {}
    if path.exists():
        with open(path, 'r') as f:
            contents = json.load(f)
    sections = contents.get('sections')
    if sections is None:
        old = contents.get('gains', {})
        sections = {'controller': {'created': contents.get('created'),
                                   'names': list(old.keys()),
                                   'structure': contents.get('structure', {})}} if old else {}
    if contents.get('group', group) != group:
        raise ValueError(f'{filename} holds gains for parameter group "{contents["group"]}", not "{group}"')
    previous = set(sections.get(section, {}).get('names', []))
    all_gains = {k: v for k, v in contents.get('gains', {}).items() if k not in previous}
    clash = sorted(set(all_gains) & set(gains))
    if clash:
        raise ValueError(f'These gains already belong to another section of {filename}: {clash}')
    all_gains.update(gains)
    sections[section] = {
        'created': created,
        'names': list(gains.keys()),
        'structure': {k: list(v) for k, v in structure.items()},
    }

    contents = {
        'created': created,
        'group': group,
        # Kept at the top level for code that reads the controller structure
        'structure': sections.get('controller', {}).get('structure', {}),
        'gains': all_gains,
        'sections': sections,
    }
    temporary = path.with_name(path.name + '.partial')
    with open(temporary, 'w') as f:
        json.dump(contents, f, indent=2, sort_keys=False)
    temporary.replace(path)

    if verbose:
        print(f'Wrote {len(gains)} {section} gains to {filename} at {created} '
              f'(file now has {len(all_gains)} gains: '
              + ', '.join(f'{k} {v["created"]}' for k, v in sections.items()) + ')')
        width = max(len(name) for name in gains)
        for name, value in gains.items():
            print(f'  {name:{width}s} = {value: .8f}')


def read_gains(filename):
    """Read a gains file. Returns (gains, created), where created describes
    when each section was written, e.g. 'controller 2026-11-22T10:00:00, ...'."""
    with open(filename, 'r') as f:
        contents = json.load(f)
    sections = contents.get('sections')
    if sections:
        created = ', '.join(f'{k} {v["created"]}' for k, v in sections.items())
    else:
        created = contents.get('created')
    return contents['gains'], created


def gains_as_text(gains, decimals=4):
    """
    Format control gains compactly, one line per input, in the same order they
    appear in the equations of your controller.
    """
    # Observer gains (l_<state>_<output>) go on a line of their own, after the
    # control gains.
    observer = {k: v for k, v in gains.items() if k.startswith('l_')}
    gains = {k: v for k, v in gains.items() if not k.startswith('l_')}
    text = _control_gains_as_text(gains, decimals) if gains else ''
    if observer:
        line = '  '.join(f'{k[len("l_"):]} {v:{decimals + 4}.{decimals}f}' for k, v in observer.items())
        text += ('\n' if text else '') + f'observer:  {line}'
    return text


def _control_gains_as_text(gains, decimals):
    # Work out the labels and column widths first, so that every line lines up.
    # Each gain is named k_<input>_<state>, and the name of the input is known
    # from the eq_<input> entry that comes just before its gains - so there is
    # no need to guess where the name of the input ends and the state begins.
    labels = {}
    name_of_input = None
    for name in gains:
        if name.startswith('eq_'):
            name_of_input = name[len('eq_'):]
            labels[name] = 'eq'
        else:
            prefix = f'k_{name_of_input}_'
            labels[name] = name[len(prefix):] if name.startswith(prefix) else name
    label_width = max(len(x) for x in labels.values())
    input_width = max(len(n[len('eq_'):]) for n in gains if n.startswith('eq_'))

    lines, parts, name_of_input = [], [], None
    for name, value in gains.items():
        if name.startswith('eq_'):
            if name_of_input is not None:
                lines.append(f'{name_of_input:>{input_width}s}:  ' + '  '.join(parts))
            name_of_input = name[len('eq_'):]
            parts = []
        parts.append(f'{labels[name]:>{label_width}s} {value:{decimals + 4}.{decimals}f}')
    if name_of_input is not None:
        lines.append(f'{name_of_input:>{input_width}s}:  ' + '  '.join(parts))
    return '\n'.join(lines)


def show_gains(filename, decimals=4):
    """
    Print the control gains that were used for a flight.
    """
    with open(Path(filename), 'r') as f:
        data = json.load(f)
    gains = data.get('gains', None)
    created = data.get('gains_created', None)

    if gains:
        print(f'Control gains, designed {created}:' if created else 'Control gains:')
        print(gains_as_text(gains, decimals=decimals))
    elif data.get('use_controller', False):
        print('WARNING: This flight was set up to use your controller, but no gains')
        print('were recorded. That means the gains never reached the drone, so it')
        print('would not have flown. Check the output of flight.py for an error.')
    else:
        print('This flight used the default controller, so there were no gains.')


def show_controller(K, s, i, s_with_des, i_eq,
                    decimals=8,
                    suffix='',
                    line_ending=''):
    """
    Print the control law with its gains written out as numbers.

    This is for reading and for your report - it shows what your design
    actually is, and which gains are small enough to ignore. It is NOT what you
    paste into controller_ae483.c: that code uses named gains and comes from
    export_controller(), and the numbers themselves are sent by flight.py.

    K is a gain matrix, of size m x n
    s is a list of states as symbolic variables, of length n
    i is a list of inputs as symbolic variables, of length m
    s_with_des is a list of states that have desired values, as
        symbolic variables - if there are no such states, then
        this should be an empty list []
    i_eq is a list of equilibrium values of inputs, of length m
    decimals is the number of decimals to include when printing
        each value
    suffix is the character (if any) to print after each number,
        for example 'f' to indicate a "float" when exporting to C
    line_ending is the character (if any) to print after each
        line, for example ';' when exporting to C
    """
    s_name = [_name_of(scur) for scur in s]
    i_name = [_name_of(icur) for icur in i]
    des_name = [_name_of(x) for x in s_with_des]
    for row in range(len(i_name)):
        input_string = ''
        for col in range(len(s_name)):
            k = K[row, col]
            if not np.isclose(k, 0.):
                if (k < 0) and input_string:
                    input_string += ' +'
                if s_name[col] in des_name:
                    n = f'({s_name[col]} - {s_name[col]}_des)'
                else:
                    n = s_name[col]
                input_string += f' {-k:.{decimals}f}{suffix} * {n}'
        if not np.isclose(i_eq[row], 0.):
            if (i_eq[row] > 0) and input_string:
                input_string += ' +'
            input_string += f' {i_eq[row]:.{decimals}f}{suffix}'
        print(f'{i_name[row]} ={input_string}{line_ending}')


def export_power_distribution(Pinv,
                              i=None,
                              m=None,
                              limiter='limitUint16',
                              decimals=1,
                              suffix='',
                              line_ending=''):
    """
    Print the C code that maps inputs to motor power commands.

    Pinv is a 4 x 4 matrix that maps inputs to motor power commands
    i is a list of inputs as symbolic variables or strings (by default,
        this list is ['tau_x', 'tau_y', 'tau_z', 'f_z'])
    m is a list of motor power commands as symbolic variables or strings
        (by default, this list is ['m_1', 'm_2', 'm_3', 'm_4'])
    limiter is the name of the function to apply that ensures each
        motor power command is valid (i.e., an integer within bounds),
        for example "limitUint16" when exporting to C
    decimals is the number of decimals to include when printing
        each value
    suffix is the character (if any) to print after each number,
        for example 'f' to indicate a "float" when exporting to C
    line_ending is the character (if any) to print after each
        line, for example ';' when exporting to C
    """
    if i is None:
        i = ['tau_x', 'tau_y', 'tau_z', 'f_z']
    if m is None:
        m = ['m_1', 'm_2', 'm_3', 'm_4']
    i_name = [_name_of(icur) for icur in i]
    m_name = [_name_of(mcur) for mcur in m]
    for row in range(len(m_name)):
        input_string = ''
        for col in range(len(i_name)):
            k = Pinv[row, col]
            if not np.isclose(k, 0.):
                if (k > 0) and input_string:
                    input_string += ' +'
                n = i_name[col]
                input_string += f' {k:.{decimals}f}{suffix} * {n}'
        print(f'{m_name[row]} = {limiter}({input_string} ){line_ending}')


def _name_of(symbol):
    """Accept either a sympy symbol or a plain string."""
    return symbol.name if hasattr(symbol, 'name') else str(symbol)


def _check_name_lengths(names, group=GAIN_GROUP):
    max_name_length = MAX_TOTAL_LENGTH - len(group)
    too_long = [name for name in names if len(name) > max_name_length]
    if too_long:
        raise ValueError(
            f'These parameter names are longer than {max_name_length} characters, '
            f'which is the most that fits in "{group}.<name>": {too_long}'
        )
