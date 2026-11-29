"""Viewer exports, loaded when requested so standalone applications stay lightweight."""

from importlib import import_module

_VIEWERS = {
    "EMGViewer": "._emg_viewer",
    "EMGTrialSelector": "._emg_trial_selector",
    "RealTimeEMGViewer": "._realtime_viewer",
}
__all__ = list(_VIEWERS)


def __getattr__(name):
    if name not in _VIEWERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    viewer = getattr(import_module(_VIEWERS[name], __name__), name)
    globals()[name] = viewer
    return viewer


def __dir__():
    return sorted(set(globals()) | set(__all__))
