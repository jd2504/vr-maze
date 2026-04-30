"""SVT mvmt detection and feature extraction."""

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation as R

from lib.quat import v_from_quat


def _get_event_onset(vel_amp, start_idx):
    if start_idx <= 1:
        return np.nan
    i = start_idx - 1
    while i > 0:
        if vel_amp[i - 1] >= vel_amp[i] and vel_amp[i] < vel_amp[i + 1]:
            return i
        i -= 1
    return np.nan


def _get_event_offset(vel_amp, start_idx):
    if start_idx >= len(vel_amp) - 2:
        return np.nan
    i = start_idx + 1
    while i < len(vel_amp) - 1:
        if vel_amp[i - 1] >= vel_amp[i] and vel_amp[i] < vel_amp[i + 1]:
            return i
        i += 1
    return np.nan


def get_velocity_events(vel_mag, times, cfg):
    above = vel_mag >= cfg['velThresh']
    diff_above = np.diff(above.astype(int))
    onset_init = np.where(diff_above == 1)[0] + 1
    offset_init = np.where(diff_above == -1)[0] + 1

    if len(offset_init) > 0 and (len(onset_init) == 0 or offset_init[0] < onset_init[0]):
        offset_init = offset_init[1:]
    if len(onset_init) > 0 and (len(offset_init) == 0 or onset_init[-1] > offset_init[-1]):
        onset_init = onset_init[:-1]
    if len(onset_init) == 0:
        return np.array([]), np.array([])

    onsets, offsets = [], []
    for i in range(len(onset_init)):
        on = _get_event_onset(vel_mag, onset_init[i])
        off = _get_event_offset(vel_mag, offset_init[i])
        if not (np.isnan(on) or np.isnan(off)):
            on, off = int(on), int(off)
            dur = times[off] - times[on]
            if cfg['minEventDuration'] <= dur <= cfg['maxEventDuration']:
                onsets.append(on)
                offsets.append(off)
    return np.array(onsets), np.array(offsets)


def detect_movements(quats, t, cfg):
    """Run SVT on quat ts -- returns onsets, offsets, filtered velocity"""
    fs = 1.0 / np.mean(np.diff(t))
    vel_mag = v_from_quat(quats) * fs

    if cfg.get('applyLPF'):
        nyquist = 0.5 * fs
        if cfg['lpfCutoff'] < nyquist:
            b, a = signal.butter(cfg['lpfOrder'], cfg['lpfCutoff'] / nyquist, btype='low')
            vel_mag = signal.filtfilt(b, a, vel_mag)

    if cfg.get('applySG'):
        sg_window = int(2 * np.floor((cfg['sgLength'] * fs) / 2) + 1)
        if sg_window > len(vel_mag):
            sg_window = len(vel_mag) - 1 if len(vel_mag) % 2 == 0 else len(vel_mag)
        if sg_window > 2:
            vel_mag = signal.savgol_filter(vel_mag, window_length=sg_window, polyorder=2)

    onsets, offsets = get_velocity_events(vel_mag, t, cfg)
    return onsets, offsets, vel_mag


def extract_movement_features(quats, onsets, offsets, vel_filtered):
    """Extract amplitude, peak v, and direction for each detected movement"""
    amplitudes = []
    peak_velocities = []
    directions = []

    for on, off in zip(onsets, offsets):
        q_start = quats[on]
        q_end = quats[off]
        dot = np.abs(np.dot(q_start, q_end))
        dot = np.clip(dot, -1.0, 1.0)
        amp_deg = np.degrees(2 * np.arccos(dot))

        seg_vel = vel_filtered[on:off]
        peak_v = np.max(seg_vel) if len(seg_vel) > 0 else 0.0

        q_rel = R.from_quat(q_start).inv() * R.from_quat(q_end)
        rotvec = q_rel.as_rotvec()
        direction = np.degrees(np.arctan2(rotvec[0], rotvec[1]))

        amplitudes.append(amp_deg)
        peak_velocities.append(peak_v)
        directions.append(direction)

    return np.array(amplitudes), np.array(peak_velocities), np.array(directions)
