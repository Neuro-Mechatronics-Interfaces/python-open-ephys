"""PCA projection and flexion-extension calibration for EMG demos."""

from dataclasses import dataclass

import numpy as np

from pyoephys.processing import compute_rms

CALIBRATION_LABELS = ("rest", "flex", "extend")


def activation_features(window):
    """Compute log RMS from a channel-by-sample EMG window."""
    return np.log(np.maximum(compute_rms(window), 1e-6))


@dataclass(frozen=True)
class LatentCalibration:
    mean: np.ndarray
    components: np.ndarray
    midpoint: np.ndarray
    direction: np.ndarray

    @classmethod
    def fit(cls, samples):
        missing = [label for label in CALIBRATION_LABELS if len(samples[label]) < 2]
        if missing:
            raise ValueError(f"Record at least two windows for {', '.join(missing)}.")
        features = np.vstack([samples[label] for label in CALIBRATION_LABELS])
        if features.shape[1] < 2 or not np.isfinite(features).all():
            raise ValueError("Calibration requires at least two channels with finite features.")
        mean = features.mean(axis=0)
        components = np.linalg.svd(features - mean, full_matrices=False)[2][:2]
        flex, extend = ((np.mean(samples[label], axis=0) - mean) @ components.T for label in ("flex", "extend"))
        axis = flex - extend
        scale = axis @ axis
        if scale <= 1e-12:
            raise ValueError("Flexion and extension overlap. Record more distinct calibration windows.")
        return cls(mean, components, (flex + extend) / 2, 2 * axis / scale)

    def project(self, features):
        return (np.asarray(features) - self.mean) @ self.components.T

    def control(self, point):
        return float((point - self.midpoint) @ self.direction)
