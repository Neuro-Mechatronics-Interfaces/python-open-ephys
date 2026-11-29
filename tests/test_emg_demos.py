import numpy as np

from pyoephys.applications._emg_calibration import LatentCalibration, activation_features
from pyoephys.applications._emg_simulator import SyntheticEMG, SyntheticEMGConfig
from pyoephys.interface import LSLClient
from pyoephys.processing import differential_rms_control, filtered_window_rms, split_channel_groups


def test_simulator_crosses_each_activation_phase_with_contiguous_timestamps():
    config = SyntheticEMGConfig(channels=8, chunk_size=450, cycle_sec=0.9)
    simulator = SyntheticEMG(config)
    first, t1 = simulator.next_chunk()
    second, t2 = simulator.next_chunk()
    np.testing.assert_allclose(np.diff(np.r_[t1, t2]), 1 / config.fs)
    assert first[300:, :4].std() > first[300:, 4:].std() * 2
    assert second[150:, 4:].std() > second[150:, :4].std() * 2


def test_calibration_and_filtered_rms_move_in_flexion_and_extension_directions():
    t = np.arange(400) / 1000
    tone = np.sin(2 * np.pi * 85 * t)
    windows = {
        "rest": np.array([tone, tone]),
        "flex": np.array([10 * tone, tone]),
        "extend": np.array([tone, 10 * tone]),
    }
    features = {label: activation_features(window) for label, window in windows.items()}
    fitted = LatentCalibration.fit({label: [value, value] for label, value in features.items()})
    for label, expected in (("flex", 1), ("extend", -1)):
        np.testing.assert_allclose(fitted.control(fitted.project(features[label])), expected)
        levels = filtered_window_rms(windows[label], 1000)
        assert differential_rms_control(*split_channel_groups(levels), output_range=(-1, 1)) == expected


def test_lsl_client_can_read_recent_samples_after_chunk_larger_than_its_buffer():
    client = LSLClient()
    client._buf_y = np.zeros((2, 4))
    client._buf_t = np.zeros(4)
    samples = np.arange(18).reshape(2, 9)
    timestamps = np.arange(9, dtype=float)
    client._append_chunk(samples[:, :3], timestamps[:3])
    client._append_chunk(samples[:, 3:], timestamps[3:])
    client.ready_event.set()
    got_samples, got_timestamps = client.get_latest(4)
    np.testing.assert_array_equal(got_samples, samples[:, -4:])
    np.testing.assert_array_equal(got_timestamps, timestamps[-4:])
