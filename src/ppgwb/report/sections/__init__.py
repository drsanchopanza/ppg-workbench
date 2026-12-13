"""Registry of report sections, in their default order."""

from __future__ import annotations

from ppgwb.report.sections.models import models_section
from ppgwb.report.sections.predictions import predictions_section
from ppgwb.report.sections.recordings import recordings_section

SECTIONS = {
    "recordings": recordings_section,
    "predictions": predictions_section,
    "models": models_section,  # model comparison (retrains, cross-validates): opt-in
}
DEFAULT_SECTIONS = ["recordings", "predictions"]
