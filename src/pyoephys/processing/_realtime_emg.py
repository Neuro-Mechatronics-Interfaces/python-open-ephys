"""Windowed EMG activation and differential control."""

import numpy as np

from ._features import compute_rms
from ._filters import bandpass_filter, notch_filter


def filtered_window_rms(window, fs, *, notch_freq=60.0, bandpass=(10.0, 500.0)):
    """Return per-channel RMS after filtering along the sample axis."""
    data = np.atleast_2d(np.asarray(window, dtype=float))
    if data.ndim != 2 or not data.shape[-1] or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a nonempty channel-by-sample window and a positive sample rate.")
    if notch_freq is not None and 0 < notch_freq < fs / 2:
        data = notch_filter(data, fs=fs, f0=notch_freq, Q=30.0, axis=-1)
    if bandpass is not None:
        low, high = bandpass
        high = min(high, 0.49 * fs)
        if not 0 < low < high:
            raise ValueError("Sample rate is too low for the requested bandpass.")
        data = bandpass_filter(data, lowcut=low, highcut=high, fs=fs, axis=-1)
    return compute_rms(data)


def split_channel_groups(rms, flexion_channels=None, extension_channels=None):
    """Average activation in two groups, defaulting to the two halves of the stream."""
    rms = np.asarray(rms)
    if rms.ndim != 1 or rms.size < 2:
        raise ValueError("Differential control requires at least two channels.")
    split = rms.size // 2
    flex = range(split) if flexion_channels is None else flexion_channels
    extend = range(split, rms.size) if extension_channels is None else extension_channels
    for group in (flex, extend):
        if len(group) == 0 or min(group) < 0 or max(group) >= rms.size:
            raise ValueError("Channel groups must contain valid zero-based indices.")
    return float(rms[list(flex)].mean()), float(rms[list(extend)].mean())


def differential_rms_control(flexion, extension, *, gain=1.0, bias=0.0, output_range=None):
    """Map flexion minus extension activation to a scalar control value."""
    value = (flexion - extension) * gain + bias
    if output_range is not None:
        value = np.clip(value, *output_range)
    return float(value)
