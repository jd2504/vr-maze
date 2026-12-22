"""processing pipeline: config load, artifact mask, dataset processing"""

import json
from pathlib import Path

import numpy as np
import naplib as nl

from lib.quat import prep_signal, euler_velocity
from lib.svt import detect_movements, extract_movement_features

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    """Load JSON config; defaults to cfg/config.json at the project root."""
    if path is None:
        path = _PROJECT_ROOT / 'cfg' / 'config.json'
    with open(path) as f:
        return json.load(f)


def check_tracking_quality(trial, field, max_dropout=0.10):
    """Detects eye/head tracker dropout by counting consecutive identical
    quaternion samples (stuck values).

    Returns True if the trial passes quality check, False otherwise.
    """
    q = trial[field]
    if len(q) < 2:
        return False
    stuck = np.all(np.abs(np.diff(q, axis=0)) < 1e-10, axis=1)
    return stuck.mean() <= max_dropout


def get_valid_trials(data, quality_fields=('eye_rotation_q',)):
    """Uses the maze_valid field to filter out practice/calibration runs,
    then checks quaternion tracking quality for each specified field.
    """
    valid = np.where(np.array(data['maze_valid']) == True)[0]
    if quality_fields:
        valid = [i for i in valid if all(check_tracking_quality(data[i], f) for f in quality_fields)]
    return np.array(valid)


    
# turns/teleports mask
def build_event_mask(experiment, event_fields, pad, n):
    """Boolean mask (length n) marking samples near turn/teleport markers.

    Each single-sample event in the given event_fields is padded by `pad`
    samples on both sides.
    """
    mask = np.zeros(n, dtype=bool)
    for field in event_fields:
        events = np.where(experiment[field].astype(bool))[0]
        for idx in events:
            mask[max(0, idx - pad): min(n, idx + pad + 1)] = True
    return mask


def process_signal_from_quats(quats_list, signal_name, fs, cfg, amp_ceiling=None, event_masks=None):
    """runs svt + feature extraction on quats
    event_masks: opt list of bools; v interp at True indices before svt
    """
    all_amp, all_vel, all_dir = [], [], []

    for i, quat in enumerate(quats_list):
        n = quat.shape[0]
        t = np.linspace(0, n / fs, n)

        mask = event_masks[i] if event_masks is not None else None
        onsets, offsets, vel_filtered = detect_movements(quat, t, cfg,
                                                         event_mask=mask)
        print(f"  exp {i}: {len(onsets)} {signal_name} movements")

        if len(onsets) == 0:
            continue

        amp, vel, dirs = extract_movement_features(
            quat, onsets, offsets, vel_filtered,
            fs=fs, integrated_amplitude=cfg.get('integrated_amplitude', True)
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
    """Load data.p, extract HIS/EIH/EIS quats, run SVT feature extraction

    Returns dict: {signal_name: {'amplitudes', 'velocities', 'directions'}}
    """
    x = nl.io.load(data_path)
    valid_trials = get_valid_trials(x)
    print(f"Loaded {len(x)} experiments from {data_path} ({len(valid_trials)} valid)")

    fs = config['fs']
    v_thresh = config['v_artifact_threshold']
    pad = config['artifact_pad']
    signals = config['signals']
    svt_base = config['svt']
    euler_order = config.get('euler_order', 'YXZ')
    event_fields = config.get('event_artifact_fields', [])
    event_pad = config.get('event_artifact_pad', 50)

    sig_quats = {name: [] for name in signals}
    sig_masks = {name: [] for name in signals}

    for i in valid_trials:
        for name, sig_cfg in signals.items():
            mask = None
            if sig_cfg.get('mask_events') and event_fields:
                n_raw = len(x[i][sig_cfg['field']])
                mask = build_event_mask(x[i], event_fields, event_pad, n_raw)
                n_masked = mask.sum()
                if n_masked > 0:
                    n_events = sum(x[i][f].astype(bool).sum() for f in event_fields)
                    print(f"    masked {n_masked} samples for {n_events} turn/teleports")
            q, _ = prep_signal(x[i][sig_cfg['field']].copy(), sig_cfg['fmt'],
                               v_thresh, pad, euler_order=euler_order,
                               event_mask=mask)
            sig_masks[name].append(mask)
            sig_quats[name].append(q)

    amp_ceilings = config.get('amplitude_ceiling', {})

    results = {}
    for sig_name, qlist in sig_quats.items():
        print(f"\n--- {sig_name} ---")
        ceiling = amp_ceilings.get(sig_name)
        masks = sig_masks[sig_name]
        has_masks = any(m is not None for m in masks)
        svt_cfg = svt_base.copy()
        svt_cfg['velThresh'] = signals[sig_name]['velThresh']
        amp, vel, dirs = process_signal_from_quats(
            qlist, sig_name, fs, svt_cfg, ceiling,
            event_masks=masks if has_masks else None
        )
        results[sig_name] = {'amplitudes': amp, 'velocities': vel, 'directions': dirs}
        print(f"  Total {sig_name} movements: {len(amp)}")

    return results


def epoch_vel(vel, onsets, pre, post):
    """Extract time-locked epochs from velocity trace

    Args:
        vel: 1-d velocity array (n_samples,)
        onsets: array of event onset indices
        pre: samples before onset (positive int)
        post: samples after onset (positive int)

    Returns:
        epochs: (n_events, pre+post) array, NaN-padded for boundary events
    """
    n_samples = pre + post
    epochs = []
    for on in onsets:
        start = on - pre
        end = on + post
        if start < 0 or end > len(vel):
            continue
        epochs.append(vel[start:end])
    if not epochs:
        return np.empty((0, n_samples))
    return np.stack(epochs)


def compute_vor_gain(head_v_epoch, eye_v_epoch):
    """Per-movement VOR gain = -(eye peak v) / (head peak v).

    Uses the sample of peak |head velocity| and reads eye velocity at that
    same sample.  Returns array of gains (one per epoch).
    """
    peak_idx = np.argmax(np.abs(head_v_epoch), axis=1)
    head_peak = head_v_epoch[np.arange(len(peak_idx)), peak_idx]
    eye_at_peak = eye_v_epoch[np.arange(len(peak_idx)), peak_idx]
    with np.errstate(divide='ignore', invalid='ignore'):
        gain = -eye_at_peak / head_peak
    return gain


def process_vor(data_path, config, pre_ms=200, post_ms=500, eis_thresh=10.0):
    """Load data, compute event-locked head & EIH yaw velocity epochs.

    EIH computed as HIS^-1 * EIS (head-relative eye).
    Classifies each epoch as VOR (peak |EIS| < eis_thresh) or gaze shift.
    Splits into left/right based on peak head yaw velocity sign.

    Returns dict with 'vor' and 'gaze' sub-dicts, each containing
    head_L/R, eye_L/R, gains_L/R, plus shared 'tax'.
    """
    from scipy.spatial.transform import Rotation as R

    x = nl.io.load(data_path)
    valid_trials = get_valid_trials(x)
    fs = config['fs']
    v_thresh = config['v_artifact_threshold']
    art_pad = config['artifact_pad']
    euler_order = config.get('euler_order', 'YXZ')
    event_fields = config.get('event_artifact_fields', [])
    event_pad = config.get('event_artifact_pad', 50)
    svt_cfg = config['svt'].copy()
    svt_cfg['velThresh'] = config['signals']['HIS']['velThresh']

    pre = int(pre_ms * fs / 1000)
    post = int(post_ms * fs / 1000)
    tax = np.linspace(-pre_ms, post_ms, pre + post) / 1000.0

    keys = ('head_L', 'eye_L', 'head_R', 'eye_R')
    acc_vor = {k: [] for k in keys}
    acc_gaze = {k: [] for k in keys}

    for i in valid_trials:
        exp = x[i]
        n_raw = len(exp['quat'])
        emask = build_event_mask(exp, event_fields, event_pad, n_raw) if event_fields else None
        head_q, _ = prep_signal(exp['quat'].copy(), 'quat',
                                v_thresh, art_pad, euler_order, event_mask=None)
        gaze_q, _ = prep_signal(exp['gaze_target_rotation_q'].copy(), 'quat',
                                v_thresh, art_pad, euler_order, event_mask=emask)

        # compute EIH = HIS^-1 * EIS
        eih_q = (R.from_quat(head_q).inv() * R.from_quat(gaze_q)).as_quat()

        head_vyaw, _ = euler_velocity(head_q, fs, euler_order)
        eih_vyaw, _ = euler_velocity(eih_q, fs, euler_order)
        eis_vyaw, _ = euler_velocity(gaze_q, fs, euler_order)

        # clip euler wrap-point spikes
        v_clip = 500.0
        for v in (head_vyaw, eih_vyaw, eis_vyaw):
            np.clip(v, -v_clip, v_clip, out=v)

        # detect head movements for epoching
        n = len(head_q)
        t = np.linspace(0, n / fs, n)
        mask = build_event_mask(exp, event_fields, event_pad, n) if event_fields else None
        onsets, offsets, _ = detect_movements(head_q, t, svt_cfg,
                                              event_mask=mask)

        if len(onsets) == 0:
            continue

        h_ep = epoch_vel(head_vyaw, onsets, pre, post)
        e_ep = epoch_vel(eih_vyaw, onsets, pre, post)
        eis_ep = epoch_vel(eis_vyaw, onsets, pre, post)

        if len(h_ep) == 0:
            continue

        # classify: peak |EIS| in post-onset window
        peak_eis = np.max(np.abs(eis_ep[:, pre:]), axis=1)
        is_vor = peak_eis < eis_thresh
        is_gaze = ~is_vor

        # split left / right by peak head yaw velocity sign
        peak_idx = np.argmax(np.abs(h_ep), axis=1)
        peak_val = h_ep[np.arange(len(peak_idx)), peak_idx]
        left = peak_val < 0
        right = peak_val > 0

        for label, sel, acc in [('vor', is_vor, acc_vor), ('gaze', is_gaze, acc_gaze)]:
            l = sel & left
            r = sel & right
            if l.any():
                acc['head_L'].append(h_ep[l])
                acc['eye_L'].append(e_ep[l])
            if r.any():
                acc['head_R'].append(h_ep[r])
                acc['eye_R'].append(e_ep[r])

    empty = np.empty((0, pre + post))

    def _build_result(acc):
        res = {}
        for k in keys:
            res[k] = np.concatenate(acc[k]) if acc[k] else empty
        res['gains_L'] = compute_vor_gain(res['head_L'], res['eye_L']) \
            if len(res['head_L']) > 0 else np.array([])
        res['gains_R'] = compute_vor_gain(res['head_R'], res['eye_R']) \
            if len(res['head_R']) > 0 else np.array([])
        res['tax'] = tax
        return res

    return {'vor': _build_result(acc_vor), 'gaze': _build_result(acc_gaze)}
