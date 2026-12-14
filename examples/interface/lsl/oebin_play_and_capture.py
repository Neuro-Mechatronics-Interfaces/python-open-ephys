#!/usr/bin/env python3
"""Replay a recording over LSL and save the received samples to an NPZ file.

Run from the repository root:
    python examples/interface/lsl/oebin_play_and_capture.py --path SESSION --out capture.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from pylsl import resolve_byprop

from pyoephys.interface import LSLClient, LSLNotReadyError, OEBinPlaybackClient
from pyoephys.logging import configure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay an .oebin over LSL and capture every sample to NPZ.")
    parser.add_argument("--path", required=True, help="Path to a .oebin file or recording folder")
    parser.add_argument("--stream_name", default="EMG", help="LSL stream name")
    block = parser.add_mutually_exclusive_group()
    block.add_argument("--block_size", type=int, help="Samples per push")
    block.add_argument("--block_ms", type=float, default=32.0, help="Chunk duration in ms (default: 32)")
    parser.add_argument("--recorded_ts", action="store_true", help="Publish recorded timestamps from file")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed factor")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if not np.isfinite(args.block_ms) or args.block_ms <= 0:
        parser.error("--block_ms must be positive and finite")
    configure("INFO" if args.verbose else "WARNING")

    try:
        playback = OEBinPlaybackClient(
            oebin_path=args.path,
            stream_name=args.stream_name,
            block_size=128 if args.block_size is None else args.block_size,
            use_recorded_timestamps=args.recorded_ts,
            speed_factor=args.speed,
            verbose=args.verbose,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    try:
        if args.block_size is None:
            playback.block_size = max(1, round(args.block_ms * playback.fs / 1000))
        sample_count = playback.n_samples
        lsl_rate = playback.fs if args.recorded_ts else playback.fs * args.speed
        capture = LSLClient(
            stream_name=args.stream_name,
            buffer_seconds=sample_count / lsl_rate + 5.0,
            verbose=args.verbose,
        )
        try:
            streams = resolve_byprop("uid", playback.lsl_stream_uid, timeout=5.0)
            if not streams:
                raise TimeoutError("The recorder could not discover its playback stream.")
            capture.start(stream_info=streams[0])
            if not playback.wait_for_receivers(timeout=5.0):
                raise TimeoutError("The recorder did not subscribe to the playback stream.")
            playback.start()
            playback.wait()

            deadline = time.monotonic() + 5.0
            received = 0
            while time.monotonic() < deadline:
                try:
                    samples, timestamps = capture.get_latest(sample_count)
                    received = samples.shape[1]
                    if received == sample_count:
                        break
                except LSLNotReadyError:
                    pass
                time.sleep(0.02)
            else:
                raise TimeoutError(f"Captured {received} of {sample_count} samples.")
        finally:
            capture.stop()
    except (RuntimeError, TimeoutError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        playback.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        emg=samples,
        timestamps=timestamps,
        fs_hz=lsl_rate,
        channel_names=np.asarray(playback.channel_names, dtype=str),
        source_oebin=str(playback.oebin_file),
        stream_name=args.stream_name,
    )
    print(f"Saved {received} samples across {samples.shape[0]} channels to {args.out}")


if __name__ == "__main__":
    main()
