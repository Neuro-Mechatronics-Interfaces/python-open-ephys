from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from operator import index
from typing import Optional, Sequence

import numpy as np

from pylsl import StreamInfo, StreamOutlet, local_clock
from pyoephys.io import load_open_ephys_session, find_oebin_files


log = logging.getLogger(__name__)


class OEBinPlaybackClient:
    """
    Realtime playback of Open Ephys .oebin recordings with clean LSL timestamps.

    Publishes chunks as (n_samples, n_channels) using recorded or LSL clock timestamps.

    Parameters
    ----------
    oebin_path : str
        Path to a single .oebin file or a directory containing one.
    stream_name : str
        LSL stream name to publish.
    block_size : int
        Samples per chunk (controls latency).
    loopback : bool
        If True, after the last sample is sent, restart from the beginning.
    enable_lsl : bool
        Whether to publish over LSL. If False, only loop internally (for tests).
    use_recorded_timestamps : bool
        If True, publish file timestamps instead of the LSL playback clock. File
        timestamps repeat on each loop. LSL's reserved values are nudged by one
        floating-point step before transmission.
    speed_factor : float
        1.0 = real time. >1.0 faster, <1.0 slower (wall-time playback).
    verbose : bool
        If True, emit INFO logs from this client.
    channels : sequence of int or None
        Zero-based channel indices in output order. None plays all channels.
    stream_type : str
        LSL stream type to publish.
    """

    def __init__(
        self,
        oebin_path: str,
        stream_name: str = "EMG",
        block_size: int = 128,
        loopback: bool = False,
        enable_lsl: bool = True,
        use_recorded_timestamps: bool = True,
        speed_factor: float = 1.0,
        verbose: bool = False,
        *,
        channels: Sequence[int] | None = None,
        stream_type: str = "EMG",
    ) -> None:
        self.stream_name = str(stream_name)
        self.verbose = bool(verbose)
        self.loopback = bool(loopback)
        self.block_size = int(block_size)
        self.enable_lsl = bool(enable_lsl)
        self.use_recorded_timestamps = bool(use_recorded_timestamps)
        self.speed_factor = float(speed_factor)
        if self.block_size < 1 or not np.isfinite(self.speed_factor) or self.speed_factor <= 0:
            raise ValueError("Playback requires a positive block size and a positive finite speed.")

        # Resolve .oebin path (file or directory)
        if os.path.isdir(oebin_path):
            if self.verbose:
                log.info("Searching for OEBIN files in: %s", oebin_path)
            oebin_files = sorted(find_oebin_files(oebin_path))
            if not oebin_files:
                raise FileNotFoundError(f"No .oebin in {oebin_path}")
            oebin_file = oebin_files[0]
        else:
            oebin_file = oebin_path
        if not os.path.isfile(oebin_file):
            raise FileNotFoundError(oebin_file)
        self.oebin_file = oebin_file

        # Threading
        self._thread: Optional[threading.Thread] = None
        self._worker_error: Optional[Exception] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        # Load entire session to memory (defer to your IO util)
        data = load_open_ephys_session(oebin_file)
        # Expecting keys: 'amplifier_data' -> (n_channels, n_samples), 't_amplifier', 'sample_rate', etc.
        self._y = np.asarray(data["amplifier_data"])  # (C, S)
        self._t = np.asarray(data["t_amplifier"])     # (S,)
        self.fs = float(data["sample_rate"])
        self.channel_names = list(data["channel_names"])  # list of channel names
        if channels is not None:
            indices = [index(channel) for channel in channels]
            if not indices or min(indices) < 0 or max(indices) >= self._y.shape[0]:
                raise ValueError("Select one or more channels within the recording's channel range.")
            self._y = self._y[indices]
            self.channel_names = [self.channel_names[index] for index in indices]

        # Maintain compatibility for some older scripts
        self.sampling_rate = self.fs
        self.n_channels, self.n_samples = self._y.shape
        self.t_file = self._t

        if not self.n_channels or not self.n_samples:
            raise ValueError("Playback requires at least one channel and one sample.")
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("Playback requires a positive finite sample rate.")
        if self.use_recorded_timestamps and (
            self._t.shape != (self.n_samples,) or not np.all(np.isfinite(self._t))
            or np.any(np.diff(self._t) <= 0)
        ):
            raise ValueError("Playback requires one finite, strictly increasing timestamp per sample.")
        self.total_samples = 0
        self.current_index = 0

        if self.verbose:
            log.info(
                "Loaded %s: channels=%d, samples=%d, fs=%.2f Hz",
                os.path.basename(oebin_file),
                self._y.shape[0],
                self._y.shape[1],
                self.fs,
            )

        # Prepare LSL outlet if enabled
        self._outlet: Optional[StreamOutlet] = None
        if self.enable_lsl:
            n_channels = int(self._y.shape[0])
            info = StreamInfo(
                name=self.stream_name,
                type=stream_type,
                channel_count=n_channels,
                nominal_srate=self.fs if self.use_recorded_timestamps else self.fs * self.speed_factor,
                channel_format="float32",
                source_id=f"pyoephys.playback.{os.path.basename(oebin_file)}",
            )
            self._outlet = StreamOutlet(info)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._worker_error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_worker, name="OEBinPlayback", daemon=True)
        self._thread.start()
        if self.verbose:
            log.info("Playback started.")

    def stop(self, timeout: Optional[float] = 2.0) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self.verbose:
            log.info("Playback stopped.")

    def close(self) -> None:
        """Stop playback and release resources."""
        self.stop(timeout=None)
        self._thread = None
        self._outlet = None
        if self.verbose:
            log.info("Playback client closed.")

    def is_done(self) -> bool:
        """Check if playback has reached the end of the recording, and not loopback."""
        return self._stop.is_set() or (not self.loopback) and (self.current_index >= self.n_samples)

    def wait(self) -> None:
        """Wait for playback to finish and surface any worker failure to the caller."""
        thread = self._thread
        if thread is not None:
            while thread.is_alive():
                thread.join(timeout=0.1)
        if self._worker_error is not None:
            raise RuntimeError(f"Playback failed: {self._worker_error}") from self._worker_error

    def wait_for_receivers(self, timeout: float) -> bool:
        """Wait for an LSL receiver before starting playback."""
        return self._outlet is not None and self._outlet.wait_for_consumers(timeout)

    @property
    def lsl_stream_uid(self) -> str | None:
        """Unique LSL instance ID for matching this outlet during discovery."""
        return self._outlet.get_info().uid() if self._outlet is not None else None

    def _run_worker(self) -> None:
        try:
            self._run_loop()
        except Exception as exc:
            self._worker_error = exc
            log.exception("Playback worker failed.")

    def _run_loop(self) -> None:
        i0 = self.current_index
        start_index = min(i0, self.n_samples - 1)
        start_wall = time.perf_counter()
        start_lsl = local_clock() if self._outlet is not None and not self.use_recorded_timestamps else 0.0
        while not self._stop.is_set():
            if i0 >= self.n_samples:
                if not self.loopback:
                    if self.verbose:
                        log.info("Reached end of recording.")
                    break
                if self.use_recorded_timestamps:
                    duration = (self._t[-1] - self._t[start_index] + 1 / self.fs) / self.speed_factor
                else:
                    duration = (self.n_samples - start_index) / (self.fs * self.speed_factor)
                start_wall += duration
                start_lsl += duration
                i0 = start_index = 0

            i1 = min(i0 + self.block_size, self.n_samples)
            if self.use_recorded_timestamps:
                elapsed = self._t[i0] - self._t[start_index]
            else:
                elapsed = (i0 - start_index) / self.fs
            delay = start_wall + elapsed / self.speed_factor - time.perf_counter()
            if self._stop.wait(max(0.0, delay)):
                break

            if self._outlet is not None:
                chunk = self._y[:, i0:i1]
                if self.use_recorded_timestamps:
                    recorded = self._t[i0:i1].copy()
                    # liblsl reserves 0 for its current clock and -1 for inferred time.
                    for reserved in (0.0, -1.0):
                        recorded[recorded == reserved] = np.nextafter(reserved, np.inf)
                    timestamp = recorded.tolist()
                else:
                    # For regular-rate streams LSL derives the earlier timestamps
                    # in a chunk from the timestamp of its final sample.
                    timestamp = start_lsl + (i1 - start_index - 1) / (self.fs * self.speed_factor)
                chunk_sc = np.ascontiguousarray(chunk.T, dtype=np.float32)  # shape (B, C), C-order
                self._outlet.push_chunk(chunk_sc, timestamp)

            with self._lock:
                self.total_samples = self.current_index = i1
            i0 = i1

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_latest_window(self, window_ms: int = 500) -> np.ndarray:
        """
        Return the most recent played window as (C, Nwin).
        """
        nwin = int(max(1, round(window_ms / 1000.0 * self.fs)))
        with self._lock:
            end = self.total_samples
            beg = max(0, end - nwin)
            return self._y[:, beg:end].astype(np.float32, copy=True)


def playback_cli(argv: Optional[Sequence[str]] = None) -> None:
    from pyoephys.logging import configure

    ap = argparse.ArgumentParser(description="Play back .oebin over LSL")
    ap.add_argument("--oebin", "--file_path", dest="oebin", required=True,
                    help="Path to a local .oebin file or recording folder")
    ap.add_argument("--stream_name", default="EMG", help="LSL stream name")
    ap.add_argument("--stream_type", default="EMG", help="LSL stream type")
    ap.add_argument("--channels", type=int, nargs="+", help="Zero-based channels in output order")
    ap.add_argument("--block_size", type=int, default=128, help="Samples per push")
    ap.add_argument("--loop", "--loopback", action="store_true", help="Loop playback when the end is reached")
    lsl = ap.add_mutually_exclusive_group()
    lsl.add_argument("--no_lsl", dest="enable_lsl", action="store_false", help="Disable LSL publishing (dry run)")
    lsl.add_argument("--enable_lsl", action="store_true", help="Publish over LSL (default)")
    ap.add_argument("--recorded_ts", action="store_true", help="Publish recorded timestamps")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed factor (1.0 = realtime)")
    ap.add_argument("--verbose", action="store_true", help="Enable INFO logs for playback")
    args = ap.parse_args(argv)

    configure("INFO" if args.verbose else "WARNING")

    try:
        client = OEBinPlaybackClient(
            oebin_path=args.oebin,
            stream_name=args.stream_name,
            block_size=args.block_size,
            loopback=args.loop,
            enable_lsl=args.enable_lsl,
            use_recorded_timestamps=args.recorded_ts,
            speed_factor=args.speed,
            verbose=args.verbose,
            channels=args.channels,
            stream_type=args.stream_type,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        ap.error(str(exc))

    try:
        client.start()
        client.wait()
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        ap.exit(1, f"{ap.prog}: {exc}\n")
    finally:
        client.close()
