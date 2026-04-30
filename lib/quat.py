"""Quaternion processing, artifact removal, and signal preparation"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def v_from_quat(quats):
    """Angular displacement between consecutive quats (deg)."""
    dot_prod = np.abs(np.sum(quats[:-1] * quats[1:], axis=1))
    dot_prod = np.clip(dot_prod, -1.0, 1.0)
    delta_degs = np.degrees(2 * np.arccos(dot_prod))
    return np.pad(delta_degs, (1, 0), 'constant', constant_values=0)


def remove_quat_artifacts(quats, v_threshold, pad=4):
    """NaN-out quat samples near velocity spikes."""
    q = quats.copy()
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1
    vel = v_from_quat(q)
    bads = np.where(vel > v_threshold)[0]
    mask = np.zeros(len(q), dtype=bool)
    for i in bads:
        mask[max(0, i - pad): i + pad + 1] = True
    q[mask] = np.nan
    return q


def interp_quats(q):
    """Interp NaN quats and renormalize."""
    mask = np.isnan(q[:, 0])
    if mask.any():
        x = np.arange(len(q))
        for i in range(4):
            q[:, i] = np.interp(x, x[~mask], q[~mask, i])
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return q


def euler_to_quat(euler_deg, euler_order='YXZ'):
    """Convert Euler (deg) to quats."""
    return R.from_euler(euler_order, euler_deg, degrees=True).as_quat()


def prep_signal(raw_data, fmt, v_threshold, pad=4, euler_order='YXZ'):
    """Raw signal to cleaned (quat, euler) pair.

    fmt='quat': artifact removal + interp, then euler.
    fmt='euler': convert to quat, clean, back to euler.
    """
    if fmt == 'quat':
        raw_data = raw_data[:, [1, 2, 3, 0]]  # reindex tracker axes to match pitch/yaw elsewhere
        quat = remove_quat_artifacts(raw_data.copy(), v_threshold, pad)
        quat = interp_quats(quat)
        euler = R.from_quat(quat).as_euler(euler_order, degrees=True)
    else:
        # Unity stores euler as [X, Y, Z]; reorder to match euler_order 'YXZ' -> [Y, X, Z]
        raw_data = raw_data[:, [1, 0, 2]]
        quat = euler_to_quat(raw_data, euler_order)
        quat = remove_quat_artifacts(quat, v_threshold, pad)
        quat = interp_quats(quat)
        euler = R.from_quat(quat).as_euler(euler_order, degrees=True)

    return quat, euler
