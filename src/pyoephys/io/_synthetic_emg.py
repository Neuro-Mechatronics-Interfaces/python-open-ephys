"""Generate a labeled recording for the gesture-classifier example."""

import csv
from pathlib import Path

import numpy as np


def create_synthetic_gesture_recording(
    output_dir: str | Path,
    *,
    fs: float = 2000.0,
    segment_sec: float = 1.5,
    n_channels: int = 8,
    seed: int = 1,
) -> tuple[Path, Path]:
    """Write a repeatable EMG NPZ and transition labels for rest, fist, and open hand."""
    if not np.isfinite(fs) or fs <= 290 or not np.isfinite(segment_sec) or segment_sec <= 0:
        raise ValueError("Sample rate must exceed 290 Hz and segment duration must be positive.")
    n_samples = round(segment_sec * fs)
    if n_channels < 2 or n_samples < 10:
        raise ValueError("Use at least two channels and ten samples per gesture segment.")

    labels = ("rest", "fist", "rest", "open_hand", "rest", "fist", "open_hand")
    split = n_channels // 2
    groups = {"fist": slice(0, split), "open_hand": slice(split, n_channels)}
    rng = np.random.default_rng(seed)
    emg = rng.normal(0, 5, (n_channels, n_samples * len(labels))).astype(np.float32)
    t = np.arange(n_samples) / fs
    envelope = 0.7 + 0.3 * np.sin(2 * np.pi * 1.2 * t)
    carrier = np.sin(2 * np.pi * 90 * t) + 0.35 * np.sin(2 * np.pi * 145 * t)
    burst = (55 * envelope * carrier).astype(np.float32)
    for index, label in enumerate(labels):
        if label in groups:
            start = index * n_samples
            emg[groups[label], start:start + n_samples] += burst

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    recording = destination / "synthetic_gestures.npz"
    events = destination / "emg.txt"
    np.savez(recording, emg=emg, timestamps=np.arange(emg.shape[1]) / fs, fs_hz=fs)
    with events.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Sample Index", "Label"))
        writer.writerows((index * n_samples, label) for index, label in enumerate(labels))
    return recording, events
