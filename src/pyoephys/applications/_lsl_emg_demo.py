"""Shared LSL viewer and line-following demo for forearm EMG."""

import argparse
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import yaml
from PyQt5 import QtCore, QtWidgets
from pylsl import resolve_streams

from pyoephys.interface import LSLClient
from pyoephys.processing import differential_rms_control, filtered_window_rms, split_channel_groups

from ._emg_calibration import CALIBRATION_LABELS, LatentCalibration, activation_features

COLORS = {"rest": "#5da5da", "flex": "#55c68a", "extend": "#e78b57"}


class EMGDemo(QtWidgets.QWidget):
    def __init__(self, args, mode, config):
        super().__init__()
        self.args = args
        self.mode = mode
        self.groups = (config.get("flexion_channels"), config.get("extension_channels"))
        control, line = config.get("control") or {}, config.get("line_game") or {}
        self.use_rms = mode == "line" and control.get("mode") == "rms"
        self.gain = float(control.get("gain", 0.04 if self.use_rms else 1.0))
        self.width = float(line.get("line_width", 0.25))
        self.speed = float(line.get("speed", 1.0))
        if control.get("mode", "latent") not in {"latent", "rms"}:
            raise ValueError("Control mode must be latent or rms.")
        if min(self.gain, self.width, self.speed) <= 0 or not np.isfinite([self.gain, self.width, self.speed]).all():
            raise ValueError("Control gain, line width, and speed must be positive and finite.")

        self.client = None
        self.streams = []
        self.samples = {label: deque(maxlen=200) for label in CALIBRATION_LABELS}
        self.calibration = None
        self.recording = None
        self.last_t = -np.inf
        self.record_after = -np.inf
        self.plot_points = {}
        self.record_buttons = {}
        self.setWindowTitle("LSL EMG Latent Viewer" if mode == "latent" else "LSL EMG Line Game")
        self.resize(900, 520)

        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.stream_menu = QtWidgets.QComboBox()
        scan = QtWidgets.QPushButton("Scan")
        self.connect_button = QtWidgets.QPushButton("Connect")
        self.connect_button.setEnabled(False)
        row.addWidget(scan)
        row.addWidget(self.stream_menu, 1)
        row.addWidget(self.connect_button)
        layout.addLayout(row)
        scan.clicked.connect(self.scan)
        self.connect_button.clicked.connect(self.toggle_connection)

        if not self.use_rms:
            controls = QtWidgets.QHBoxLayout()
            for label in CALIBRATION_LABELS:
                button = QtWidgets.QPushButton()
                button.setCheckable(True)
                button.clicked.connect(partial(self.record, label))
                self.record_buttons[label] = button
                controls.addWidget(button)
            fit = QtWidgets.QPushButton("Fit calibration")
            reset = QtWidgets.QPushButton("Reset")
            fit.clicked.connect(self.fit_calibration)
            reset.clicked.connect(self.reset_calibration)
            controls.addWidget(fit)
            controls.addWidget(reset)
            layout.addLayout(controls)

        self.plot = pg.PlotWidget()
        self.cursor = self.plot.plot(pen=None, symbol="o", symbolBrush="w", symbolSize=12)
        self.cursor.setZValue(10)
        if mode == "latent":
            self.plot.setLabel("bottom", "PC1")
            self.plot.setLabel("left", "PC2")
            self.plot.addLegend()
            for label in CALIBRATION_LABELS:
                self.plot_points[label] = self.plot.plot(
                    pen=None, symbol="o", symbolBrush=COLORS[label], symbolSize=6, name=label
                )
        else:
            self.offsets = np.linspace(-2, 4, 151)
            self.target_index = self.offsets.searchsorted(0)
            self.plot.setRange(xRange=(-2, 4), yRange=(-1.1, 1.1), padding=0)
            self.plot.setLabel("bottom", "Time relative to cursor", units="s")
            self.plot.setLabel("left", "Control")
            self.plot.addItem(pg.InfiniteLine(pos=0, pen=pg.mkPen("#777777")))
            self.target = self.plot.plot(pen=pg.mkPen("#5da5da", width=2))
            self.upper = self.plot.plot(pen=None)
            self.lower = self.plot.plot(pen=None)
            self.plot.addItem(pg.FillBetweenItem(self.upper, self.lower, brush=(93, 165, 218, 65)))
        layout.addWidget(self.plot, 1)
        self.status = QtWidgets.QLabel("Scan for an EMG stream.")
        layout.addWidget(self.status)
        self.update_counts()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(50)

    def scan(self):
        if self.client is not None:
            return
        self.stream_menu.clear()
        self.streams = [info for info in resolve_streams(0.35) if info.type() == self.args.stream_type]
        for info in self.streams:
            source = info.source_id() or info.hostname()
            self.stream_menu.addItem(f"{info.name()} | {info.channel_count()} ch | {info.nominal_srate():g} Hz | {source}")
        preferred = next((i for i, info in enumerate(self.streams) if info.name() == self.args.stream_name), 0)
        self.stream_menu.setCurrentIndex(preferred)
        self.connect_button.setEnabled(bool(self.streams))
        self.status.setText("Select a stream and connect." if self.streams else "No matching LSL stream found.")

    def toggle_connection(self):
        if self.client is not None:
            self.client.stop()
            self.client = None
            self.stream_menu.setEnabled(True)
            self.connect_button.setText("Connect")
            self.reset_calibration()
            self.status.setText("Disconnected.")
            return
        info = self.streams[self.stream_menu.currentIndex()]
        groups = self.groups if self.use_rms else (self.args.channels,)
        for group in groups:
            if group is not None and (not group or min(group) < 0 or max(group) >= info.channel_count()):
                self.status.setText("Channel mapping contains indices outside the selected stream.")
                return
        self.window_samples = round(info.nominal_srate() * self.args.window_ms / 1000)
        selected_channels = info.channel_count()
        if not self.use_rms and self.args.channels is not None:
            selected_channels = len(self.args.channels)
        if self.window_samples < 2 or selected_channels < 2:
            self.status.setText("Select at least two channels from a regular-rate EMG stream.")
            return
        client = LSLClient(info.name(), info.type(), buffer_seconds=max(2, self.args.window_ms / 500))
        try:
            client.start(stream_info=info)
        except RuntimeError as exc:
            self.status.setText(str(exc))
            return
        self.client = client
        self.stream_menu.setEnabled(False)
        self.connect_button.setText("Disconnect")
        self.status.setText("Waiting for samples…")
        self.started = time.monotonic()

    def record(self, label, checked):
        enabled = checked and self.client is not None
        self.recording = label if enabled else None
        self.record_after = self.last_t + self.args.window_ms / 1000
        for name, button in self.record_buttons.items():
            button.setChecked(enabled and name == label)
        if enabled:
            self.status.setText(f"Recording {label}. Click the same button to stop.")

    def update_counts(self):
        for label, button in self.record_buttons.items():
            button.setText(f"{label.capitalize()} ({len(self.samples[label])})")

    def reset_calibration(self):
        self.calibration = None
        self.last_t = -np.inf
        self.record(CALIBRATION_LABELS[0], False)
        for points in self.samples.values():
            points.clear()
        for curve in self.plot_points.values():
            curve.clear()
        self.cursor.clear()
        self.update_counts()

    def fit_calibration(self):
        try:
            calibration = LatentCalibration.fit(self.samples)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.calibration = calibration
        self.record(CALIBRATION_LABELS[0], False)
        for label, curve in self.plot_points.items():
            points = calibration.project(self.samples[label])
            curve.setData(*points.T)
        self.started = time.monotonic()
        self.status.setText("Calibrated.")

    def update_plot(self):
        client = self.client
        if client is None or not client.ready_event.is_set():
            return
        window, timestamps = client.get_latest(self.window_samples)
        if len(timestamps) < self.window_samples or timestamps[-1] <= self.last_t:
            return
        self.last_t = timestamps[-1]
        if self.use_rms:
            try:
                rms = filtered_window_rms(window, client.fs_hz)
                flex, extend = split_channel_groups(rms, *self.groups)
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self.draw_line(differential_rms_control(flex, extend, gain=self.gain, output_range=(-1, 1)))
            return
        if self.args.channels is not None:
            window = window[self.args.channels]
        features = activation_features(window)
        if not np.isfinite(features).all():
            return
        if self.recording and self.last_t >= self.record_after:
            self.samples[self.recording].append(features)
            self.record_after = self.last_t + self.args.window_ms / 1000
            self.update_counts()
        if self.calibration is None:
            if self.status.text() == "Waiting for samples…":
                self.status.setText("Record several windows each of rest, flex, and extend, then fit.")
            return
        point = self.calibration.project(features)
        if self.mode == "latent":
            self.cursor.setData([point[0]], [point[1]])
        else:
            self.draw_line(float(np.clip(self.gain * self.calibration.control(point), -1, 1)))

    def draw_line(self, control):
        phase = (time.monotonic() - self.started) * self.speed + self.offsets
        target = 0.7 * np.sin(2 * np.pi * 0.08 * phase)
        self.target.setData(self.offsets, target)
        self.upper.setData(self.offsets, target + self.width / 2)
        self.lower.setData(self.offsets, target - self.width / 2)
        self.cursor.setData([0], [control])
        error = control - target[self.target_index]
        state = "In target" if abs(error) <= self.width / 2 else "Outside target"
        self.status.setText(f"{state}  |  Error {error:+.2f}")

    def closeEvent(self, event):
        self.timer.stop()
        if self.client is not None:
            self.client.stop()
        super().closeEvent(event)


def main(argv=None, *, mode="latent"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional YAML channel and control settings")
    parser.add_argument("--stream_name", help="Preferred stream name in the scan results")
    parser.add_argument("--stream_type", help="LSL stream type to discover (default: EMG)")
    parser.add_argument("--window_ms", type=int, help="Analysis window in milliseconds (default: 200)")
    parser.add_argument("--channels", type=int, nargs="+", help="Zero-based channels for PCA (default: all)")
    args = parser.parse_args(argv)
    try:
        config = (yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}) if args.config else {}
        if not isinstance(config, dict):
            raise ValueError("The YAML config must contain a mapping.")
        for name, default in (("stream_name", None), ("stream_type", "EMG"), ("window_ms", 200), ("channels", None)):
            if getattr(args, name) is None:
                setattr(args, name, config.get(name, default))
        if not isinstance(args.window_ms, int) or args.window_ms <= 0:
            raise ValueError("Window length must be a positive integer in milliseconds.")
        for group in (args.channels, config.get("flexion_channels"), config.get("extension_channels")):
            if group is not None and (
                not isinstance(group, list) or not group or any(type(channel) is not int for channel in group)
                or len(set(group)) != len(group)
            ):
                raise ValueError("Channel mappings must be nonempty lists of distinct integer indices.")
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        viewer = EMGDemo(args, mode, config)
    except (AttributeError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    viewer.show()
    return app.exec_()
