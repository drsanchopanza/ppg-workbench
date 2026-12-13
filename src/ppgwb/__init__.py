"""ppg-workbench: building blocks for technical experiments with PPG signals.

Not a medical device. See DISCLAIMER.md.
"""

from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord

__all__ = ["ChannelInfo", "DeviceInfo", "PPGRecord", "__version__"]
__version__ = "0.0.1"

DISCLAIMER_SHORT = (
    "ppg-workbench is research software for technical PPG experiments. "
    "Not a medical device; not for diagnosis or any medical purpose."
)
