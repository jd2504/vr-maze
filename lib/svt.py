"""Movement detection and feature extraction: SVT & EMA"""

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation as R

from lib.quat import v_from_quat, euler_velocity


#
# SVT
#
def _get_event_onset(vel_amp, start_idx):
    """Walk backward from a threshold crossing to the local velocity minimum.

    Returns the refined onset index, or NaN if no minimum is found before
    the start of the trace.
    """
    if start_idx <= 1:
        return np.nan
    i = start_idx - 1
    while i > 0:
        if vel_amp[i - 1] >= vel_amp[i] and vel_amp[i] < vel_amp[i + 1]:
            return i
        i -= 1
    return np.nan

def _get_event_offset(vel_amp, start_idx):
    """Walk forward from a threshold crossing to the local velocity minimum.

    Returns the refined offset index, or NaN if no minimum is found before
    the end of the trace.
    """
    if start_idx >= len(vel_amp) - 2:
        return np.nan
    i = start_idx + 1
    while i < len(vel_amp) - 1:
        if vel_amp[i - 1] >= vel_amp[i] and vel_amp[i] < vel_amp[i + 1]:
            return i
        i += 1
    return np.nan



def get_velocity_events(vel_mag, times, cfg):
    """Find threshold crossings in velocity magnitude and pair onsets/offsets.

    Crossings of cfg['velThresh'] are refined to local velocity minima via
    _get_event_onset/_get_event_offset, then filtered by duration
    (cfg['minEventDuration'] to cfg['maxEventDuration'], seconds).

    Returns (onsets, offsets) as index arrays.
    """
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


def detect_movements(quats, t, cfg, event_mask=None):
    """SVT on quat ts -- returns onsets, offsets, filtered velocity
    event_mask: opt bool array; interp v at True idx before filt/threshold detection
    """
    fs = 1.0 / np.mean(np.diff(t))
    vel_mag = v_from_quat(quats) * fs

    if event_mask is not None and event_mask.any():
        x = np.arange(len(vel_mag))
        good = ~event_mask
        vel_mag[event_mask] = np.interp(x[event_mask], x[good], vel_mag[good])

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


def extract_movement_features(quats, onsets, offsets, vel_filtered,
                               fs=100, integrated_amplitude=True):
    """Extract amplitude, peak v, and direction for each detected movement

    integrated_amplitude: if True, amplitude = integrated velocity (path length,
        robust to discontinuities spanned by velocity interpolation). If False,
        amplitude = quaternion geodesic distance (start-to-end displacement).
    """
    amplitudes = []
    peak_velocities = []
    directions = []

    for on, off in zip(onsets, offsets):
        if integrated_amplitude:
            amp_deg = np.sum(vel_filtered[on:off]) / fs
        else:
            q_start = quats[on]
            q_end = quats[off]
            dot = np.abs(np.dot(q_start, q_end))
            dot = np.clip(dot, -1.0, 1.0)
            amp_deg = np.degrees(2 * np.arccos(dot))

        seg_vel = vel_filtered[on:off]
        peak_v = np.max(seg_vel) if len(seg_vel) > 0 else 0.0

        q_start = quats[on]
        q_end = quats[off]
        q_rel = R.from_quat(q_start).inv() * R.from_quat(q_end)
        rotvec = q_rel.as_rotvec()
        direction = np.degrees(np.arctan2(rotvec[0], rotvec[1]))

        amplitudes.append(amp_deg)
        peak_velocities.append(peak_v)
        directions.append(direction)

    return np.array(amplitudes), np.array(peak_velocities), np.array(directions)


#
# EMA (Engbert & Mergenthaler 2006)
#
def _ema_velocity(x, dt):
    """v from position via EMA kernel
    v_n = (x_{n+2} + x_{n+1} - x_{n-1} - x_{n-2}) / (6*dt)

    input: position (degrees)
    output: velocity (deg/s)
    """
    n = len(x)
    v_n = np.zeros(n)
    for i in range(2, n-2):
        v_n[i] = (x[i+2] + x[i+1] - x[i-1] - x[i-2]) / (6.0 * dt)

    # edge samples: copy nearest valid
    v_n[:2] = v_n[2]
    v_n[-2:] = v_n[-3]
    return v_n


def _ema_threshold(v):
    """Median-based noise estimator (p.7196, inline)"""
    sigma =  np.sqrt(np.maximum(np.median((v - np.median(v))**2), 0.0))
    return sigma


def ema_detect(quats, t, cfg, eta=6.0, euler_order='YXZ', event_mask=None):
    """Saccade detection using full config dict.

    cfg: full config dict (with 'svt' and 'ema' keys)
    returns: onsets, offsets, vel_mag, thresholds
    """
    svt_cfg = cfg['svt']
    ema_cfg = cfg.get('ema', {})
    fs = 1.0 / np.mean(np.diff(t))
    dt = 1.0 / fs

    # euler angle position (degrees) from quats
    euler = R.from_quat(quats).as_euler(euler_order, degrees=True)
    pos_yaw = np.unwrap(np.radians(euler[:,0]))
    pos_yaw = np.degrees(pos_yaw)
    pos_pitch = euler[:,1]

    # interp position over artifact-masked regions
    if event_mask is not None and event_mask.any():
        x = np.arange(len(pos_yaw))
        good = ~event_mask
        pos_yaw[event_mask] = np.interp(x[event_mask], x[good], pos_yaw[good])
        pos_pitch[event_mask] = np.interp(x[event_mask], x[good], pos_pitch[good])

    # optional LPF on position (remove tracker jitter before velocity)
    if ema_cfg.get('positionLPF'):
        nyquist = 0.5 * fs
        cutoff = ema_cfg['positionLPFCutoff']
        if cutoff < nyquist:
            b, a = signal.butter(ema_cfg['positionLPFOrder'], cutoff / nyquist, btype='low')
            pos_yaw = signal.filtfilt(b, a, pos_yaw)
            pos_pitch = signal.filtfilt(b, a, pos_pitch)

    # EMA kernel: pos -> v
    v_yaw_s = _ema_velocity(pos_yaw, dt)
    v_pitch_s = _ema_velocity(pos_pitch, dt)

    # optional LPF on velocity (removes high-freq noise before threshold)
    if ema_cfg.get('applyLPF'):
        nyquist = 0.5 * fs
        if ema_cfg['lpfCutoff'] < nyquist:
            b, a = signal.butter(ema_cfg['lpfOrder'], ema_cfg['lpfCutoff'] / nyquist, btype='low')
            v_yaw_s = signal.filtfilt(b, a, v_yaw_s)
            v_pitch_s = signal.filtfilt(b, a, v_pitch_s)

    # adaptive threshold
    sigma_yaw = _ema_threshold(v_yaw_s)
    sigma_pitch = _ema_threshold(v_pitch_s)

    thresh_yaw = eta*sigma_yaw
    thresh_pitch = eta*sigma_pitch

    # elliptic criterion
    if thresh_yaw > 0 and thresh_pitch > 0:
        test_stat = (v_yaw_s / thresh_yaw) ** 2 + (v_pitch_s / thresh_pitch) ** 2
    else:
        test_stat = np.zeros(len(v_yaw_s))

    above = test_stat > 1.0

    # find threshold crossings
    diff_above = np.diff(above.astype(int))
    onset_init = np.where(diff_above == 1)[0] + 1
    offset_init = np.where(diff_above == -1)[0] + 1

    # onset/offset pairs
    if len(offset_init) > 0 and (len(onset_init) == 0 or offset_init[0] < onset_init[0]):
        offset_init = offset_init[1:]
    if len(onset_init) > 0 and (len(offset_init) == 0 or onset_init[-1] > offset_init[-1]):
        onset_init = onset_init[:-1]

    vel_mag = np.sqrt(v_yaw_s**2 + v_pitch_s**2)

    if len(onset_init) == 0:
        return (np.array([], dtype=int), np.array([], dtype=int), vel_mag,
                {'yaw': thresh_yaw, 'pitch': thresh_pitch})

    # refine onsets/offsets, apply duration criteria
    onsets, offsets = [], []

    for i in range(len(onset_init)):
        on = _get_event_onset(vel_mag, onset_init[i])
        off = _get_event_offset(vel_mag, offset_init[i])
        if not (np.isnan(on) or np.isnan(off)):
            on, off = int(on), int(off)
            dur = t[off] - t[on]
            if svt_cfg['minEventDuration'] <= dur <= svt_cfg['maxEventDuration']:
                onsets.append(on)
                offsets.append(off)

                
    return (
        np.array(onsets, dtype=int),
        np.array(offsets, dtype=int),
        vel_mag,
        {
            'yaw': thresh_yaw,
            'pitch': thresh_pitch
        }
    )
