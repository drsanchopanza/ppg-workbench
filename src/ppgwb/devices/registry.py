"""Registry of device readers.

Built-in readers use the :func:`register` decorator. External packages can add readers
without changing this repository via the entry-point group ``ppgwb.devices``::

    [project.entry-points."ppgwb.devices"]
    my_device = "my_package.reader:MyDeviceReader"
"""

from __future__ import annotations

from importlib.metadata import entry_points

from ppgwb.devices.base import DeviceReader

_READERS: dict[str, type[DeviceReader]] = {}


def register(cls: type[DeviceReader]) -> type[DeviceReader]:
    if cls.name in _READERS and _READERS[cls.name] is not cls:
        raise ValueError(f"device reader {cls.name!r} already registered")
    _READERS[cls.name] = cls
    return cls


def _load_entry_points() -> None:
    for ep in entry_points(group="ppgwb.devices"):
        if ep.name not in _READERS:
            register(ep.load())


def available() -> dict[str, type[DeviceReader]]:
    _load_entry_points()
    return dict(sorted(_READERS.items()))


def get(name: str) -> type[DeviceReader]:
    readers = available()
    try:
        return readers[name]
    except KeyError:
        raise KeyError(f"unknown device {name!r}; available: {', '.join(readers)}") from None
