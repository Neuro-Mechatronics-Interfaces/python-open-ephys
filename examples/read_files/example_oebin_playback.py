import argparse
import time

from pyoephys.interface import OEBinPlaybackClient
from pyoephys.io._examples import get_example_oebin_path


def main():
    parser = argparse.ArgumentParser(description="Playback OEBin file and stream via LSL.")
    parser.add_argument("--file_path", help="Path to a .oebin file or recording directory")
    parser.add_argument("--channels", type=int, nargs="+", help="Zero-based channels in output order")
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--stream_name", default="OEBinData")
    parser.add_argument("--stream_type", default="EMG")
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--enable_lsl", action="store_true", help="Publish the replay over LSL")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    file_path = args.file_path or get_example_oebin_path("gestures", strict=False)
    if file_path is None:
        parser.error("No bundled example recording found. Pass --file_path to a local recording.")

    client = OEBinPlaybackClient(
        oebin_path=file_path,
        channels=args.channels,
        block_size=args.block_size,
        stream_name=args.stream_name,
        stream_type=args.stream_type,
        loopback=args.loopback,
        enable_lsl=args.enable_lsl,
        verbose=args.verbose
    )
    try:
        client.start()
        while client.is_running():
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        client.stop()


if __name__ == "__main__":
    main()
