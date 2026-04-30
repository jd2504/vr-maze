"""Processing pipeline: config loading, artifact masking, dataset processing."""

import json

import numpy as np
import naplib as nl

from lib.quat import prep_signal, interp_quats
from lib.svt import detect_movements, extract_movement_features



def load_config(path='cfg/kinematics.json'):
    with open(path) as f:
        return json.load(f)


def mask_event_artifacts(quats, experiment, event_fields, pad):
    """NaN-out quaternion samples around turn/teleport events."""
    n = len(quats)
    mask = np.zeros(n, dtype=bool)
    for field in event_fields:
        events = np.where(experiment[field].astype(bool))[0]
        for idx in events:
            mask[max(0, idx - pad): min(n, idx + pad + 1)] = True
    n_masked = mask.sum()
    n_events = sum(experiment[f].astype(bool).sum() for f in event_fields)
    if n_masked > 0:
        quats[mask] = np.nan
        print(f"    masked {n_masked} samples around {n_events} turn/teleport events")
    return quats


def process_signal_from_quats(quats_list, signal_name, fs, cfg, amp_ceiling=None):
    """Run SVT + feature extraction on quat array list (one/exp)."""
    all_amp, all_vel, all_dir = [], [], []

    for i, quat in enumerate(quats_list):
        n = quat.shape[0]
        t = np.linspace(0, n / fs, n)

        onsets, offsets, vel_filtered = detect_movements(quat, t, cfg)
        print(f"  exp {i}: {len(onsets)} {signal_name} movements")

        if len(onsets) == 0:
            continue

        amp, vel, dirs = extract_movement_features(
            quat, onsets, offsets, vel_filtered
        )
        all_amp.append(amp)
        all_vel.append(vel)
        all_dir.append(dirs)

    if not all_amp:
        return np.array([]), np.array([]), np.array([])

    amp = np.concatenate(all_amp)
    vel = np.concatenate(all_vel)
    dirs = np.concatenate(all_dir)

    if amp_ceiling is not None:
        mask = amp <= amp_ceiling
        n_before = len(amp)
        amp, vel, dirs = amp[mask], vel[mask], dirs[mask]
        n_removed = n_before - len(amp)
        if n_removed > 0:
            print(f"  {signal_name}: removed {n_removed} events exceeding {amp_ceiling} deg ceiling")

    return amp, vel, dirs


def process_dataset(data_path, config):
    """Load data.p, extract HIS/EIH/EIS quats, run SVT feature extraction.

    Returns dict: {signal_name: {'amplitudes', 'velocities', 'directions'}}.
    """
    x = nl.io.load(data_path)
    print(f"Loaded {len(x)} experiments from {data_path}")

    fs = config['fs']
    v_thresh = config['v_artifact_threshold']
    pad = config['artifact_pad']
    signals = config['signals']
    svt_cfg = config['svt']
    euler_order = config.get('euler_order', 'YXZ')
    event_fields = config.get('event_artifact_fields', [])
    event_pad = config.get('event_artifact_pad', 50)

    sig_quats = {name: [] for name in signals}

    for i in range(len(x)):
        for name, sig_cfg in signals.items():
            q, _ = prep_signal(x[i][sig_cfg['field']].copy(),
                               sig_cfg['fmt'], v_thresh, pad,
                               euler_order=euler_order)
            if sig_cfg.get('mask_events') and event_fields:
                q = mask_event_artifacts(q, x[i], event_fields, event_pad)
                q = interp_quats(q)
            sig_quats[name].append(q)

    amp_ceilings = config.get('amplitude_ceiling', {})

    results = {}
    for sig_name, qlist in sig_quats.items():
        print(f"\n--- {sig_name} ---")
        ceiling = amp_ceilings.get(sig_name)
        amp, vel, dirs = process_signal_from_quats(qlist, sig_name, fs, svt_cfg, ceiling)
        results[sig_name] = {'amplitudes': amp, 'velocities': vel, 'directions': dirs}
        print(f"  Total {sig_name} movements: {len(amp)}")

    return results
