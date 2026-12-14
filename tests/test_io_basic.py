import json
from pathlib import Path

import numpy as np
import pytest
from pyoephys.io import load_open_ephys_session
from pyoephys.io._file_utils import discover_and_group_files, find_oebin_files


@pytest.fixture
def mock_fs(tmp_path):
    # Setup: root/session_1/structure.oebin
    s1 = tmp_path / "session_1"
    s1.mkdir()
    (s1 / "structure.oebin").touch()

    # Setup: root/session_2/foo/bar/structure.oebin
    s2 = tmp_path / "session_2" / "foo" / "bar"
    s2.mkdir(parents=True)
    (s2 / "structure.oebin").touch()

    # Setup: root/ignore_me/README.txt
    s3 = tmp_path / "ignore_me"
    s3.mkdir()
    (s3 / "README.txt").touch()

    return tmp_path


def test_find_oebin_files(mock_fs):
    oebins = find_oebin_files(mock_fs)
    assert len(oebins) == 2
    names = sorted([f.name for f in oebins])
    assert names == ["structure.oebin", "structure.oebin"]
    parent_names = sorted([f.parent.name for f in oebins])
    assert "session_1" in parent_names or "bar" in parent_names
    # Logic depends on where oebin sits (bar, session_1)


def test_discover_files(mock_fs):
    # Discovery usually for .rhd, let's test mocking .rhd
    (mock_fs / "data1.rhd").touch()
    (mock_fs / "data2_210101.rhd").touch()

    groups = discover_and_group_files(str(mock_fs), file_type="rhd")
    assert "data1" in groups
    assert "data2" in groups  # timestamp stripped


def _write_oebin_session(root: Path, meta: dict) -> Path:
    oebin = root / "structure.oebin"
    oebin.write_text(json.dumps(meta), encoding="utf-8")
    return oebin


def _write_continuous_block(
    folder: Path, samples: np.ndarray, timestamps: np.ndarray
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.asarray(samples, dtype="<i2").tofile(folder / "continuous.dat")
    np.save(folder / "timestamps.npy", np.asarray(timestamps, dtype=np.float64))


def test_playback_preserves_positional_options_and_selects_channels(tmp_path, monkeypatch):
    from pyoephys.interface import OEBinPlaybackClient
    from pyoephys.interface import _playback_client

    source = _write_oebin_session(tmp_path, {
        "continuous": [{
            "sample_rate": 1000,
            "num_channels": 3,
            "channels": [{"channel_name": name, "bit_volts": 1, "units": "uV"} for name in ("A", "B", "C")],
        }],
    })
    samples = np.arange(12).reshape(4, 3)
    _write_continuous_block(tmp_path, samples, np.arange(4))
    client = OEBinPlaybackClient(source, "Existing name", 2, False, False, False, 100, channels=[2, 0])

    assert client.stream_name == "Existing name"
    assert client.channel_names == ["C", "A"]
    assert client.get_latest_window().shape == (2, 0)
    client.start()
    client._thread.join(timeout=2)
    assert client.is_done()
    np.testing.assert_array_equal(client.get_latest_window(2), samples[-2:, [2, 0]].T)

    chunks = []
    metadata = {}

    class Outlet:
        def __init__(self, info):
            metadata.update(type=info.type(), channels=info.channel_count())

        def push_chunk(self, chunk, timestamp):
            chunks.append((chunk.copy(), timestamp))

    monkeypatch.setattr(_playback_client, "StreamOutlet", Outlet)
    monkeypatch.setattr(_playback_client, "local_clock", lambda: 42.0)
    publisher = OEBinPlaybackClient(
        source, block_size=4, use_recorded_timestamps=False, channels=[2, 0], stream_type="Custom"
    )
    publisher._run_loop()
    assert metadata == {"type": "Custom", "channels": 2}
    chunk, timestamp = chunks[0]
    assert timestamp == pytest.approx(42.003)
    np.testing.assert_array_equal(chunk, samples[:, [2, 0]])


def test_synthetic_gesture_recording_uses_session_and_label_formats(tmp_path):
    from pyoephys.io import create_synthetic_gesture_recording, parse_event_file

    recording, events = create_synthetic_gesture_recording(tmp_path, n_channels=3, fs=2000, segment_sec=0.5)
    session = load_open_ephys_session(recording)
    assert session["amplifier_data"].shape == (3, 7000)
    assert session["sample_rate"] == 2000
    parsed = parse_event_file(events)
    assert set(parsed["label"]) == {"rest", "fist", "open_hand"}
    np.testing.assert_array_equal(parsed["sample_index"], np.arange(7) * 1000)


def test_load_session_converts_sample_counter_timestamps(tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    meta = {
        "continuous": [
            {
                "sample_rate": 2000.0,
                "num_channels": 2,
                "channels": [
                    {"channel_name": "CH1", "bit_volts": 0.195, "units": "uV"},
                    {"channel_name": "CH2", "bit_volts": 0.195, "units": "uV"},
                ],
            }
        ]
    }
    oebin = _write_oebin_session(session_dir, meta)
    samples = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int16)
    _write_continuous_block(session_dir, samples, np.array([100, 101, 102]))

    session = load_open_ephys_session(oebin)

    np.testing.assert_allclose(session["t_amplifier"], np.array([0.05, 0.0505, 0.051]))
    assert session["amplifier_data"].shape == (2, 3)
    assert session["channel_names"] == ["CH1", "CH2"]


def test_load_session_prefers_stream_local_files(tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    meta = {
        "continuous": [
            {
                "sample_rate": 1000.0,
                "num_channels": 1,
                "folder_name": "stream_b",
                "channels": [
                    {"channel_name": "CH1", "bit_volts": 1.0, "units": "uV"},
                ],
            }
        ]
    }
    oebin = _write_oebin_session(session_dir, meta)

    _write_continuous_block(
        session_dir, np.array([[11], [22]], dtype=np.int16), np.array([0.0, 0.001])
    )
    _write_continuous_block(
        session_dir / "stream_b",
        np.array([[101], [202]], dtype=np.int16),
        np.array([10, 11]),
    )

    session = load_open_ephys_session(oebin)

    np.testing.assert_allclose(
        session["amplifier_data"], np.array([[101.0, 202.0]], dtype=np.float32)
    )
    np.testing.assert_allclose(session["t_amplifier"], np.array([0.01, 0.011]))


def test_load_session_uses_explicit_metadata_file(tmp_path):
    metadata = {"sample_rate": 1000, "num_channels": 1}
    _write_oebin_session(tmp_path, {"continuous": [metadata]})
    requested = tmp_path / "other.oebin"
    requested.write_text(json.dumps({"continuous": [{**metadata, "sample_rate": 2000}]}), encoding="utf-8")
    np.array([1, 2], dtype="<i2").tofile(tmp_path / "continuous.dat")

    session = load_open_ephys_session(requested)
    assert session["sample_rate"] == 2000
    np.testing.assert_allclose(session["t_amplifier"], [0, 0.0005])
    with pytest.raises(FileNotFoundError, match="missing.oebin"):
        load_open_ephys_session(tmp_path / "missing.oebin")


def test_load_session_uses_timestamps_to_disambiguate_partial_channel_metadata(tmp_path):
    oebin = _write_oebin_session(tmp_path, {"continuous": [{
        "sample_rate": 1000,
        "num_channels": 3,
        "channels": [
            {"channel_name": "A", "bit_volts": 1, "units": "uV"},
            {"channel_name": "B", "bit_volts": 2, "units": "uV"},
        ],
    }]})
    _write_continuous_block(tmp_path, [[3, 4, 5], [6, 7, 8]], [0, 0.001])

    session = load_open_ephys_session(oebin)
    assert session["channel_names"] == ["A", "B", "ch2"]
    np.testing.assert_allclose(session["amplifier_data"], [[3, 6], [8, 14], [0.975, 1.56]])


@pytest.mark.parametrize("name_dtype", [str, object])
def test_load_session_reopens_legacy_npz_exports(tmp_path, name_dtype):
    path = tmp_path / "export.npz"
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    timestamps = np.arange(3) / 1000
    np.savez(path, amplifier_data=data, t_amplifier=timestamps, sample_rate=1000,
             channel_names=np.array(["EMG A", "EMG B"], dtype=name_dtype))

    session = load_open_ephys_session(path)
    assert session["sample_rate"] == 1000
    np.testing.assert_array_equal(session["amplifier_data"], data)
    np.testing.assert_array_equal(session["t_amplifier"], timestamps)
    assert session["channel_names"] == (["EMG A", "EMG B"] if name_dtype is str else ["ch0", "ch1"])


def test_load_session_recovers_from_off_by_one_num_channels(tmp_path):
    # Regression: .oebin declares num_channels that disagrees with the actual
    # `channels` array and recorded data (e.g. 136 declared vs 135 written).
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    n_real = 3
    meta = {
        "continuous": [
            {
                "sample_rate": 1000.0,
                "num_channels": n_real + 1,  # wrong / off-by-one
                "channels": [
                    {"channel_name": f"CH{i}", "bit_volts": 1.0, "units": "uV"}
                    for i in range(n_real)
                ],
            }
        ]
    }
    oebin = _write_oebin_session(session_dir, meta)
    samples = np.arange(n_real * 4, dtype=np.int16).reshape(4, n_real)
    _write_continuous_block(session_dir, samples, np.arange(4))

    session = load_open_ephys_session(oebin)

    assert session["amplifier_data"].shape == (n_real, 4)
    assert session["channel_names"] == ["CH0", "CH1", "CH2"]


def test_load_session_raises_clear_error_when_truncated(tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    meta = {
        "continuous": [
            {
                "sample_rate": 1000.0,
                "num_channels": 4,
                "channels": [
                    {"channel_name": f"CH{i}", "bit_volts": 1.0, "units": "uV"}
                    for i in range(4)
                ],
            }
        ]
    }
    oebin = _write_oebin_session(session_dir, meta)
    # 9 int16 samples: divisible by neither 4 nor anything else sensible.
    (session_dir / "continuous.dat").write_bytes(
        np.arange(9, dtype="<i2").tobytes()
    )

    with pytest.raises(ValueError, match="not divisible by any known channel count"):
        load_open_ephys_session(oebin)
