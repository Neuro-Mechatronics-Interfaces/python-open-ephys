from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from threading import Event

import numpy as np
import pytest

from pyoephys.interface import _playback_client
from pyoephys.io import create_synthetic_gesture_recording, load_open_ephys_session


ROOT = Path(__file__).resolve().parents[1]
PLAYBACK_EXAMPLE = ROOT / "examples/read_files/example_oebin_playback.py"


@pytest.fixture
def recording(tmp_path):
    path, _ = create_synthetic_gesture_recording(tmp_path / "recording with spaces", n_channels=3, fs=1000, segment_sec=0.01)
    return path


@pytest.mark.parametrize("entry, path_flag", [
    (["-c", "from importlib.metadata import distribution; "
            "next(ep for ep in distribution('python-oephys').entry_points "
            "if ep.name == 'pyoephys-playback').load()()"], "--oebin"),
    ([str(PLAYBACK_EXAMPLE)], "--oebin"),
    ([str(PLAYBACK_EXAMPLE)], "--file_path"),
])
def test_playback_entry_points_from_outside_checkout(tmp_path, recording, entry, path_flag):
    result = subprocess.run(
        [sys.executable, *entry, path_flag, str(recording), "--no_lsl", "--channels", "2", "0",
         "--speed", "10", "--verbose"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "channels=2, samples=70" in result.stderr
    assert "Reached end of recording" in result.stderr


def test_playback_example_requires_local_recording(tmp_path):
    result = subprocess.run([sys.executable, str(PLAYBACK_EXAMPLE)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert "required" in result.stderr and "--oebin" in result.stderr


def test_playback_cli_reports_worker_failure(recording, monkeypatch, capsys):
    def fail(self):
        raise OSError("LSL transport failed")

    monkeypatch.setattr(_playback_client.OEBinPlaybackClient, "_run_loop", fail)
    with pytest.raises(SystemExit) as error:
        _playback_client.playback_cli(["--oebin", str(recording), "--no_lsl"])
    assert error.value.code == 1
    assert "Playback failed: LSL transport failed" in capsys.readouterr().err


@pytest.mark.parametrize("recorded_ts", [False, True])
def test_playback_timestamps_and_sample_rate(recording, monkeypatch, recorded_ts):
    chunks = []

    class Outlet:
        def __init__(self, info):
            self.fs = info.nominal_srate()

        def push_chunk(self, chunk, timestamp):
            if np.isscalar(timestamp):
                timestamp = timestamp - np.arange(len(chunk) - 1, -1, -1) / self.fs
            chunks.append(timestamp)

    monkeypatch.setattr(_playback_client, "StreamOutlet", Outlet)
    monkeypatch.setattr(_playback_client, "local_clock", lambda: 42.0)
    client = _playback_client.OEBinPlaybackClient(
        recording, block_size=32, use_recorded_timestamps=recorded_ts, speed_factor=2,
    )
    client.start()
    client.wait()
    client.close()

    timestamps = np.concatenate(chunks)
    assert len(timestamps) == 70
    assert timestamps[0] > 0
    if recorded_ts:
        np.testing.assert_allclose(timestamps, load_open_ephys_session(recording)["t_amplifier"], atol=1e-15)
    else:
        np.testing.assert_allclose(timestamps, 42.0 + np.arange(70) / 2000)


def test_capture_subscribes_before_playing(tmp_path, recording, monkeypatch):
    script = ROOT / "examples/interface/lsl/oebin_play_and_capture.py"
    spec = spec_from_file_location("oebin_play_and_capture", script)
    example = module_from_spec(spec)
    spec.loader.exec_module(example)
    session = load_open_ephys_session(recording)
    events = []

    class Playback:
        fs = session["sample_rate"]
        n_samples = session["amplifier_data"].shape[1]
        channel_names = session["channel_names"]
        oebin_file = recording
        lsl_stream_uid = "playback-stream"

        def __init__(self, **options):
            pass

        def wait_for_receivers(self, timeout):
            assert events == ["capture started"]
            events.append("subscribed")
            return True

        def start(self):
            assert events[-1] == "subscribed"
            events.append("playback started")

        def wait(self):
            events.append("playback finished")

        def close(self):
            events.append("playback closed")

    class Capture:
        def __init__(self, **options):
            pass

        def start(self, *, stream_info):
            assert stream_info is resolved_info
            events.append("capture started")

        def get_latest(self, n):
            assert events[-1] == "playback finished"
            return session["amplifier_data"][:, :n], session["t_amplifier"][:n]

        def stop(self):
            events.append("capture stopped")

    resolved_info = object()

    def resolve(prop, value, timeout):
        assert (prop, value) == ("uid", Playback.lsl_stream_uid)
        return [resolved_info]

    monkeypatch.setattr(example, "resolve_byprop", resolve)
    monkeypatch.setattr(example, "OEBinPlaybackClient", Playback)
    monkeypatch.setattr(example, "LSLClient", Capture)
    output = tmp_path / "capture.npz"
    example.main(["--path", str(recording), "--out", str(output)])
    assert events[-2:] == ["capture stopped", "playback closed"]
    with np.load(output, allow_pickle=False) as converted:
        np.testing.assert_array_equal(converted["emg"], session["amplifier_data"])
        np.testing.assert_array_equal(converted["channel_names"], session["channel_names"])


def test_lsl2npz_reports_no_data_and_stops(tmp_path, monkeypatch):
    from pyoephys.applications import lsl2npz

    class Capture:
        def __init__(self):
            self.stopped = False
            self.ready_event = Event()

        def start(self):
            self.ready_event.set()

        def get_window(self, seconds):
            raise lsl2npz.LSLNotReadyError("empty")

        def stop(self):
            self.stopped = True

    capture = Capture()
    monkeypatch.setattr(lsl2npz, "LSLClient", lambda **options: capture)
    output = tmp_path / "empty.npz"
    with pytest.raises(SystemExit, match="No data received"):
        lsl2npz.lsl2npz_cli(["--out", str(output), "--duration", "0.001"])
    assert capture.stopped
    assert not output.exists()


@pytest.mark.parametrize("entry", [
    ["-m", "pyoephys.applications._realtime_viewer"],
    [str(ROOT / "examples/interface/zmq/zmq_rms_to_pico.py")],
    [str(ROOT / "examples/interface/hardware/rms_to_pico_serial_binary.py")],
])
def test_cli_help_starts_in_a_fresh_interpreter(tmp_path, entry):
    result = subprocess.run([sys.executable, *entry, "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
