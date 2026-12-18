"""quat processing, artifact removal, signal prep"""

import numpy as np
from scipy.spatial.transform import Rotation as R



def v_from_quat(quats):
    """deg angular displacement between consecutive quats"""
    dot_prod = np.abs(np.sum(quats[:-1] * quats[1:], axis=1))
    dot_prod = np.clip(dot_prod, -1.0, 1.0)
    delta_degs = np.degrees(2 * np.arccos(dot_prod))
    
    return np.pad(delta_degs, (1, 0), 'constant', constant_values=0)


def remove_quat_artifacts(quats, v_threshold, pad=4, skip_mask=None):
    """NaN-out quat samples near v spikes.

    skip_mask: optional bool array; True indices are excluded from
    artifact detection (e.g. event-masked regions already interpolated).
    """
    q = quats.copy()
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1
    vel = v_from_quat(q)
    if skip_mask is not None:
        vel[skip_mask] = 0
    bads = np.where(vel > v_threshold)[0]
    mask = np.zeros(len(q), dtype=bool)
    for i in bads:
        mask[max(0,i-pad):i+pad+1] = True
    q[mask] = np.nan

    return q


def interp_quats(q):
    """Linearly interpolate NaN quat samples component-wise, then renormalize.

    NaN samples are identified from the first component. Returns unit quats.
    """
    mask = np.isnan(q[:, 0])
    if mask.any():
        x = np.arange(len(q))
        for i in range(4):
            q[:, i] = np.interp(x, x[~mask], q[~mask, i])
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    
    return q


def euler_velocity(quats, fs, euler_order='YXZ'):
    """Quat array -> yaw and pitch velocity in deg/s via euler differentiation.

    Returns (v_yaw, v_pitch) each shape (n,).
    Yaw is unwrapped to handle +-180 wrapping; pitch stays in [-90,90].
    """
    euler = R.from_quat(quats).as_euler(euler_order, degrees=True)
    v_yaw = np.gradient(euler[:, 0], 1.0 / fs)
    v_pitch = np.gradient(euler[:, 1], 1.0 / fs)
    return v_yaw, v_pitch


def euler_to_quat(euler_deg, euler_order='YXZ'):
    """Euler angles (deg) -> quats [x,y,z,w] with configurable rotation order."""
    return R.from_euler(euler_order, euler_deg, degrees=True).as_quat()


def prep_signal(raw_data, fmt, v_threshold, pad=4, euler_order='YXZ', event_mask=None):
    """Raw signal to cleaned (quat, euler) pair.

    fmt='quat': artifact removal + interp, then euler.
    fmt='euler': convert to quat, clean, back to euler.
    event_mask: optional bool array; True indices are interpolated at
    the quaternion level before artifact removal, preventing turn/teleport
    jumps from being smeared by the artifact interpolation pipeline.
    """
    if fmt == 'quat':
        raw_data = raw_data[:, [1, 2, 3, 0]]  # reindex tracker axes to match pitch/yaw elsewhere
        quat = raw_data.copy()
    else:
        # Unity stores euler as [X,Y,Z]... reorder to match euler_order 'YXZ' -> [Y,X,Z]
        raw_data = raw_data[:, [1, 0, 2]]
        quat = euler_to_quat(raw_data, euler_order)

    # interpolate quats over event-masked regions before artifact removal
    if event_mask is not None and event_mask.any():
        quat[event_mask] = np.nan
        quat = interp_quats(quat)

    quat = remove_quat_artifacts(quat, v_threshold, pad, skip_mask=event_mask)
    quat = interp_quats(quat)
    euler = R.from_quat(quat).as_euler(euler_order, degrees=True)

    return quat, euler
