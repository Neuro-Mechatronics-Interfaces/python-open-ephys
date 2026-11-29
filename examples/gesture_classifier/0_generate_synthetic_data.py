"""Generate a small labeled EMG recording for an offline pipeline smoke test."""

import argparse
from pathlib import Path

from pyoephys.io import create_synthetic_gesture_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, default=Path(__file__).parent / "data" / "synthetic_gestures")
    parser.add_argument("--fs", type=float, default=2000)
    parser.add_argument("--segment_sec", type=float, default=1.5)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    try:
        recording, labels = create_synthetic_gesture_recording(
            args.out_dir, fs=args.fs, segment_sec=args.segment_sec, n_channels=args.channels, seed=args.seed
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Recording: {recording}\nLabels: {labels}")


if __name__ == "__main__":
    main()
