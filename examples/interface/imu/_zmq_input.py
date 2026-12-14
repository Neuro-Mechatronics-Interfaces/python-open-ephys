"""Load the example ZMQ receiver used by the Sleeve IMU tools."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_path = Path(__file__).resolve().parents[1] / "zmq" / "zmq_client.py"
_spec = spec_from_file_location("_sleeve_zmq_client", _path)
_module = module_from_spec(_spec)
_spec.loader.exec_module(_module)
ZMQClient = _module.ZMQClient
