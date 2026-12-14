from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np

from pyoephys.interface import LSLClient, LSLNotReadyError
from pyoephys.logging import configure


def lsl2npz_cli(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Capture from an LSL stream to an .npz file.")
    ap.add_argument("--name", default=None, help="Exact LSL stream name")
    ap.add_argument("--type", default="EMG", help="LSL stream type (default: EMG)")
    ap.add_argument("--duration", type=float, default=10.0, help="Seconds to record")
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--timeout", type=float, default=5.0, help="Resolve timeout")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0:
        ap.error("--duration must be positive and finite")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be positive and finite")

    configure("INFO" if args.verbose else "WARNING")

    client = LSLClient(
        stream_name=args.name,
        stream_type=args.type,
        timeout_s=args.timeout,
        buffer_seconds=max(args.duration * 1.2, 10.0),
        verbose=args.verbose,
    )
    try:
        client.start()
        if not client.ready_event.wait(timeout=args.timeout):
            raise SystemExit("No data received from LSL stream.")
        time.sleep(args.duration)
        # pull everything we have
        y, t = client.get_window(args.duration + 1.0)
    except LSLNotReadyError:
        raise SystemExit("No data received from LSL stream.")
    except TimeoutError as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        client.stop()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, emg=y, timestamps=t, fs_hz=client.fs_hz, stream_name=args.name, stream_type=args.type)
    print(f"Saved {y.shape[1]} samples x {y.shape[0]} channels to {out}")


if __name__ == "__main__":
    lsl2npz_cli()
