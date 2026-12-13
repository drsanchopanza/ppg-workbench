"""PDF reports: one document made of sections, each section optional.

A technical report for inspecting data and models - not a measurement report. Every page
carries the disclaimer; model outputs are labelled as experimental and never classified
against clinical ranges.

Usage::

    from ppgwb.report import build_report
    build_report("report.pdf", store, sections=["recordings"], recordings=recs)

Sections are registered in :data:`SECTIONS`; adding one means writing a function
``section(ctx: ReportContext) -> None`` that adds pages via ``ctx.new_page()``.
"""

from __future__ import annotations

from ppgwb.report.base import ReportContext, build_report
from ppgwb.report.sections import DEFAULT_SECTIONS, SECTIONS

__all__ = ["DEFAULT_SECTIONS", "SECTIONS", "ReportContext", "build_report"]
