"""
Hardware interfaces for ZMQ, LSL, and Open Ephys GUI.
"""
from ._gui_client import GUIClient
from ._gui_events import Event, Spike
from ._device import OpenEphysDevice
from ._zmq_client import ZMQClient, NotReadyError
from ._playback_client import OEBinPlaybackClient, playback_cli
from ._lsl_client import LSLClient, NotReadyError as LSLNotReadyError

__all__ = [
    "GUIClient",
    "Event",
    "Spike",
    "ZMQClient",
    "NotReadyError",
    "OEBinPlaybackClient",
    "playback_cli",
    "LSLClient",
    "LSLNotReadyError",
]
