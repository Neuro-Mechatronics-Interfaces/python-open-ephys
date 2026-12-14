from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ._file_utils import find_oebin_files


@dataclass
class SessionData:
    amplifier_data: np.ndarray  # shape (C, S), float32 (microvolts by default)
    t_amplifier: np.ndarray  # shape (S,), float64 seconds
    sample_rate: float
    channel_names: List[str]


def load_open_ephys_session(path: str | os.PathLike) -> Dict[str, Any]:
    """
    Load an Open Ephys session (or a simple NPZ dump) into memory.

    Supported inputs:
      - .npz with keys {emg, timestamps, fs_hz} (preferred quick path)
      - legacy .npz with keys {amplifier_data, t_amplifier, sample_rate}
      - CSV with a ``timestamp`` column and one column per channel
      - folder/file with .oebin (+ binary 'continuous.dat' and 'timestamps.npy')
      - folder containing 'amplifier_data.npy' and 'timestamps.npy' and 'sample_rate.txt'

    Returns dict(SessionData.__dict__).

    Notes
    -----
    - For Open Ephys Binary Format, we parse `.oebin` for meta (channel count, names, fs)
      and read 'continuous.dat' (int16, little-endian, interleaved by channel). Data are
      scaled to microvolts using per-channel bitVolts if available, else 0.195 µV/count.
    - If per-sample timestamps aren't available, we synthesize a strictly monotonic vector.
    """
    p = Path(path)

    # Case 0: CSV with a timestamp column
    if p.is_file() and p.suffix.lower() == ".csv":
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "pandas is required to load CSV files: pip install pandas"
            )
        df = pd.read_csv(p)
        if "timestamp" in df.columns:
            t = df["timestamp"].to_numpy(dtype=np.float64)
            ch_cols = [c for c in df.columns if c != "timestamp"]
        else:
            t = df.iloc[:, 0].to_numpy(dtype=np.float64)
            ch_cols = list(df.columns[1:])
        y = df[ch_cols].to_numpy(dtype=np.float32).T  # (C, S)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / 200.0
        fs = round(1.0 / dt) if dt > 0 else 200.0
        return SessionData(y, t, fs, ch_cols).__dict__

    # Case 1: NPZ exports from LSL or Open Ephys/ZMQ capture
    if p.is_file() and p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            for data_key, time_key, rate_key in (
                ("emg", "timestamps", "fs_hz"),
                ("amplifier_data", "t_amplifier", "sample_rate"),
            ):
                if {data_key, time_key, rate_key}.issubset(z.files):
                    y = np.asarray(z[data_key], dtype=np.float32)
                    t = np.asarray(z[time_key], dtype=np.float64)
                    fs = float(z[rate_key])
                    break
            else:
                raise ValueError(f"{p} does not contain a recognized set of NPZ recording fields.")
            if y.ndim != 2 or t.shape != (y.shape[1],):
                raise ValueError(f"{p} must contain channels by samples and one timestamp per sample.")
            names = [f"ch{i}" for i in range(y.shape[0])]
            if "channel_names" in z.files:
                try:
                    labels = z["channel_names"]
                except ValueError as exc:
                    # Older exports stored Python objects. Keep the numeric data usable.
                    if "Object arrays cannot be loaded" not in str(exc):
                        raise
                else:
                    if labels.shape == (y.shape[0],) and labels.dtype.kind in "SU":
                        names = labels.astype(str).tolist()
        return SessionData(y, t, fs, names).__dict__

    # Case 2: 'simple' folder with pre-extracted arrays
    if p.is_dir():
        ad = p / "amplifier_data.npy"
        ts = p / "timestamps.npy"
        fs_txt = p / "sample_rate.txt"
        if ad.exists() and ts.exists() and fs_txt.exists():
            y = np.load(ad).astype(np.float32)
            t = np.load(ts).astype(np.float64)
            fs = float(fs_txt.read_text().strip())
            ch = [f"ch{i}" for i in range(y.shape[0])]
            return SessionData(y, t, fs, ch).__dict__

    # Case 3: OEBin
    if p.is_file() and p.suffix.lower() == ".oebin":
        oebin = p
    elif p.is_dir() and (oebins := sorted(find_oebin_files(p))):
        oebin = oebins[0]
    else:
        raise FileNotFoundError(
            f"Could not find a supported session at: {p}. "
            "Provide a .npz (emg/timestamps/fs_hz) or a folder with .oebin + binary files."
        )
    meta = _load_oebin_meta(oebin)

    stream = _pick_continuous_stream(meta)
    if stream is None:
        raise RuntimeError("No continuous stream found in .oebin metadata.")

    fs = float(
        stream.get("sample_rate")
        or stream.get("sampleRate")
        or stream.get("rate")
        or meta.get("sample_rate", 0.0)
    )
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"Invalid sample rate in {oebin}: {fs}")
    channels_meta = stream.get("channels") or stream.get("source_channels") or []
    channel_names = [
        c.get("channel_name") or c.get("name") or f"ch{i}"
        for i, c in enumerate(channels_meta)
    ]
    declared_channels = int(
        stream.get("num_channels") or stream.get("channel_count") or 0
    )
    listed_channels = len(channel_names)
    if declared_channels == 0 and listed_channels == 0:
        raise RuntimeError("Cannot determine number of channels from .oebin")

    # Locate binary files for the selected continuous stream.
    root = oebin.parent
    stream_root = _resolve_stream_root(root, stream)
    dat = stream_root / "continuous.dat"
    ts = stream_root / "timestamps.npy"

    if not dat.exists():
        raise FileNotFoundError("continuous.dat not found under session directory.")
    if dat.stat().st_size % np.dtype("<i2").itemsize:
        raise ValueError(f"{dat} ends with an incomplete int16 sample.")
    t = None
    if ts.exists():
        t = np.load(ts)
        if t.ndim == 2 and 1 in t.shape:
            t = t.reshape(-1)
        if t.ndim != 1:
            raise ValueError(f"{ts} must contain a one-dimensional timestamp vector.")

    # Read int16 interleaved -> (S, C) -> transpose to (C, S)
    raw = np.fromfile(dat, dtype="<i2")
    n_channels = _resolve_channel_count(raw.size, listed_channels, declared_channels, None if t is None else t.size)
    samples = raw.size // n_channels
    y_i16 = raw.reshape(samples, n_channels)
    # Scale to microvolts using bitVolts if available, else 0.195 µV/count
    bitvolts = _extract_bitvolts(channels_meta, n_channels, default_uv_per_count=0.195)
    y = (y_i16 * bitvolts[None, :]).astype(np.float32)  # (S, C)
    y = y.T  # (C, S)

    if t is not None:
        if t.size != samples:
            raise ValueError(f"{ts} has {t.size} timestamps for {samples} samples.")
        t = _normalize_timestamps(t, fs)
    else:
        # Synthesize strictly monotonic timestamps
        t0 = 0.0
        t = t0 + np.arange(samples, dtype=np.float64) / fs

    channel_names = channel_names[:n_channels]
    channel_names.extend(f"ch{i}" for i in range(len(channel_names), n_channels))

    return SessionData(y, t, fs, channel_names).__dict__


def _resolve_channel_count(
    total_samples: int, listed_channels: int, declared_channels: int, timestamp_count: int | None
) -> int:
    """
    Determine how many interleaved channels are in continuous.dat.

    The per-channel ``channels`` array in the .oebin is the authoritative
    description of what is interleaved in continuous.dat, so its length is
    preferred over the redundant ``num_channels``/``channel_count`` field, which
    is occasionally off by a channel (e.g. it counts an aux/sync channel that was
    not actually written to disk). Candidates are validated against the real file
    size, using the timestamp count to break ties when available.
    """
    candidates: List[int] = []
    for c in (listed_channels, declared_channels):
        if c and c > 0 and c not in candidates:
            candidates.append(c)

    if timestamp_count:
        for c in candidates:
            if timestamp_count * c == total_samples:
                return c

    for c in candidates:
        if total_samples % c == 0:
            return c

    tried = ", ".join(str(c) for c in candidates) or "<none>"
    raise ValueError(
        f"continuous.dat size {total_samples} (int16 samples) is not divisible by "
        f"any known channel count (tried: {tried}). The .oebin metadata likely "
        f"disagrees with the recorded data, or continuous.dat is truncated/corrupt."
    )


def _load_oebin_meta(oebin_path: Path) -> dict:
    with open(oebin_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_continuous_stream(meta: dict) -> Optional[dict]:
    """
    Traverse common .oebin shapes and return the first 'continuous' stream dict.

    Handles all known Open Ephys GUI v0.5/v0.6/v1.x layout variants:
      - meta["continuous"][0]                           (GUI ≥ 1.0, top-level)
      - meta["recordings"][0]["continuous"][0]
      - meta["recordings"][0]["streams"]["continuous"][0]
      - meta["streams"]["continuous"][0]
    """

    def _listify(x):
        if isinstance(x, list):
            return x
        if isinstance(x, dict):
            return list(x.values())
        return []

    # Top-level "continuous" (GUI >= 1.0 .oebin format)
    if "continuous" in meta:
        items = _listify(meta["continuous"])
        if items:
            return items[0]

    candidates: list[dict] = []
    if "recordings" in meta:
        for rec in _listify(meta["recordings"]):
            streams = rec.get("streams") or rec
            if "continuous" in streams:
                candidates.extend(_listify(streams["continuous"]))
    if "streams" in meta and "continuous" in meta["streams"]:
        candidates.extend(_listify(meta["streams"]["continuous"]))

    return candidates[0] if candidates else None


def _find_first(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        return p
    return None


def _resolve_stream_root(root: Path, stream: dict) -> Path:
    candidates = sorted({path.parent for path in root.rglob("continuous.dat")})
    if not candidates:
        return root
    if len(candidates) == 1:
        return candidates[0]

    for hint in _stream_path_hints(stream):
        direct = (root / hint).resolve()
        if (direct / "continuous.dat").exists():
            return direct

        hint_norm = hint.replace("\\", "/").strip("/").lower()
        hint_name = Path(hint_norm).name
        for candidate in candidates:
            rel = candidate.relative_to(root).as_posix().lower()
            if (
                rel == hint_norm
                or rel.endswith(f"/{hint_norm}")
                or candidate.name.lower() == hint_name
            ):
                return candidate

    return root


def _stream_path_hints(stream: dict) -> List[str]:
    hints: List[str] = []
    for key in (
        "folder_name",
        "folderName",
        "folder",
        "path",
        "recording_path",
        "recordingPath",
        "source_processor_name",
        "sourceProcessorName",
        "stream_name",
        "streamName",
        "name",
    ):
        value = stream.get(key)
        if isinstance(value, str) and value.strip():
            hints.append(value.strip())
    return hints


def _normalize_timestamps(timestamps: np.ndarray, fs: float) -> np.ndarray:
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if t.size < 2 or fs <= 0:
        return t

    diffs = np.diff(t)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return t

    median_diff = float(np.median(diffs))
    if np.isclose(median_diff * fs, 1.0, rtol=0.05, atol=1e-9):
        return t

    if np.allclose(diffs, np.round(diffs), rtol=0.0, atol=1e-6):
        return t / fs

    return t


def _extract_bitvolts(
    channels_meta: List[dict], n_channels: int, default_uv_per_count: float = 0.195
) -> np.ndarray:
    uv = np.full(n_channels, default_uv_per_count, dtype=np.float32)
    for i, ch in enumerate(channels_meta[:n_channels]):
        bv = ch.get("bit_volts") or ch.get("bitVolts") or None
        if bv is not None:
            # bit_volts is in µV/count when units=="uV", otherwise assume V/count
            units = (ch.get("units") or "").strip().lower()
            if units in ("uv", "µv", "microvolts"):
                uv[i] = float(bv)  # already µV/count
            else:
                uv[i] = float(bv) * 1e6  # convert V/count → µV/count
    return uv


# import os
# from open_ephys.analysis.session import Session
#
#
# def load_session(path: str) -> Session:
#     """
#     Load an Open Ephys session from the specified directory.
#     Raises informative errors if loading fails.
#     """
#     if not os.path.isdir(path):
#         raise FileNotFoundError(f"Path '{path}' is not a valid directory.")
#
#     try:
#         session = Session(path)
#         print(f"[Loaded] Session from {path}")
#         print(f"[Info] {len(session.recordnodes)} record node(s) found.")
#         return session
#     except Exception as e:
#         raise RuntimeError(f"Failed to load session from {path}: {e}")
