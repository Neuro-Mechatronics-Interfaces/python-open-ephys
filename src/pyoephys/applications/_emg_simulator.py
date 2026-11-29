"""Publish a repeatable synthetic EMG stream for LSL demos."""

import argparse
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticEMGConfig:
    channels: int = 16
    fs: float = 1000.0
    chunk_size: int = 25
    mode: str = "cycle"
    cycle_sec: float = 9.0
    seed: int = 1

    def __post_init__(self):
        if self.channels < 2 or self.chunk_size < 1:
            raise ValueError("Use at least two channels and a positive chunk size.")
        if not np.isfinite(self.fs) or self.fs <= 170 or not np.isfinite(self.cycle_sec) or self.cycle_sec <= 0:
            raise ValueError("Sample rate must exceed 170 Hz and cycle duration must be positive.")
        if self.mode not in {"cycle", "rest", "flex", "extend"}:
            raise ValueError("Mode must be cycle, rest, flex, or extend.")


class SyntheticEMG:
    def __init__(self, config):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.sample_index = 0

    def next_chunk(self):
        """Return samples × channels and relative sample times."""
        cfg = self.config
        t = (self.sample_index + np.arange(cfg.chunk_size)) / cfg.fs
        self.sample_index += cfg.chunk_size
        chunk = self.rng.normal(0, 6, (cfg.chunk_size, cfg.channels)).astype(np.float32)
        if cfg.mode == "cycle":
            phase = np.floor(3 * (t % cfg.cycle_sec) / cfg.cycle_sec)
            flex, extend = phase == 1, phase == 2
        else:
            flex, extend = cfg.mode == "flex", cfg.mode == "extend"
        burst = (45 * (0.65 + 0.35 * np.sin(2 * np.pi * 0.8 * t)) * np.sin(2 * np.pi * 85 * t)).astype(np.float32)
        split = cfg.channels // 2
        chunk[:, :split] += (burst * flex)[:, None]
        chunk[:, split:] += (burst * extend)[:, None]
        return chunk, t


def main(argv=None):
    defaults = SyntheticEMGConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream_name", default="SimulatedForearmEMG")
    parser.add_argument("--stream_type", default="EMG")
    parser.add_argument("--source_id", default="pyoephys-sim-emg")
    parser.add_argument("--channels", type=int, default=defaults.channels)
    parser.add_argument("--fs", type=float, default=defaults.fs)
    parser.add_argument("--chunk_size", type=int, default=defaults.chunk_size)
    parser.add_argument("--mode", choices=("cycle", "rest", "flex", "extend"), default=defaults.mode)
    parser.add_argument("--cycle_sec", type=float, default=defaults.cycle_sec)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args(argv)
    try:
        cfg = SyntheticEMGConfig(args.channels, args.fs, args.chunk_size, args.mode, args.cycle_sec, args.seed)
        simulator = SyntheticEMG(cfg)
    except ValueError as exc:
        parser.error(str(exc))

    from pylsl import StreamInfo, StreamOutlet, local_clock

    info = StreamInfo(args.stream_name, args.stream_type, cfg.channels, cfg.fs, "float32", args.source_id)
    outlet = StreamOutlet(info, chunk_size=cfg.chunk_size)
    print(f"Streaming {args.stream_name} at {cfg.fs:g} Hz. Press Ctrl+C to stop.", flush=True)
    start = local_clock()
    phase = None
    try:
        while True:
            chunk, timestamps = simulator.next_chunk()
            stamp = start + timestamps[-1]
            time.sleep(max(0, stamp - local_clock()))
            outlet.push_chunk(chunk, float(stamp))
            if cfg.mode == "cycle":
                current = int(3 * (timestamps[-1] % cfg.cycle_sec) / cfg.cycle_sec)
                if current != phase:
                    phase = current
                    print(("Rest", "Flex", "Extend")[phase], flush=True)
    except KeyboardInterrupt:
        return
