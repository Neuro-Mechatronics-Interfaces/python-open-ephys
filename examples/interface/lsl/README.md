# LSL EMG demos

Start the simulator from the repository root:

```bash
python examples/interface/lsl/simulated_emg_stream.py
```

The simulator publishes `SimulatedForearmEMG` and prints the current rest,
flex, or extend phase. Start one of these viewers in a second terminal:

```bash
python examples/interface/lsl/lsl_emg_latent_viewer.py
python examples/interface/lsl/lsl_emg_line_game.py
```

Click **Scan**, select the stream, then click **Connect**. For each phase, click
the matching calibration button when the phase starts and click it again
before the next phase. Capture at least two windows per phase, then click
**Fit calibration**. The latent viewer shows the first two principal
components. The line game uses the calibrated flexion-extension axis to move
the cursor vertically.

Pass `--config examples/interface/lsl/emg_control_mapping.example.yaml` to
either viewer to customize the channel mapping and window length. The line
game also supports filtered RMS control using the flexion and extension
channel groups. Set `control.mode` to `rms` to start that mode without
calibration.
