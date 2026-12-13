"""Bring device-specific raw data into the common :class:`~ppgwb.PPGRecord` format."""

from ppgwb.standardize.adapters import to_record
from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord

__all__ = ["ChannelInfo", "DeviceInfo", "PPGRecord", "to_record"]
