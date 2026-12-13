"""Report frame: document, cover page, page footer, section dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ppgwb import DISCLAIMER_SHORT

A4_PORTRAIT = (8.27, 11.69)  # inches


@dataclass
class ReportContext:
    """Everything a section needs: the open PDF, the data, and page bookkeeping."""

    pdf: Any  # matplotlib PdfPages
    store: Any = None  # RawStore, if the report reads from one
    recordings: Sequence[Any] = ()  # RawRecording objects for the 'recordings' section
    options: dict[str, Any] = field(default_factory=dict)
    page: int = 0
    toc: list[tuple[str, int]] = field(default_factory=list)

    def new_page(self, title: str | None = None):
        """A fresh A4 figure with title and footer; call :meth:`save` when it is drawn."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=A4_PORTRAIT)
        if title:
            fig.text(0.06, 0.965, title, fontsize=13, weight="bold", va="top")
        return fig

    def save(self, fig) -> None:
        import matplotlib.pyplot as plt

        self.page += 1
        fig.text(0.06, 0.015, DISCLAIMER_SHORT, fontsize=6.5, color="0.35", va="bottom")
        fig.text(0.94, 0.015, str(self.page), fontsize=7, color="0.35", ha="right", va="bottom")
        self.pdf.savefig(fig)
        plt.close(fig)

    def start_section(self, name: str) -> None:
        self.toc.append((name, self.page + 1))


Section = Callable[[ReportContext], None]


def _cover(ctx: ReportContext, sections: Sequence[str], subtitle: str | None) -> None:
    fig = ctx.new_page()
    fig.text(0.5, 0.72, "PPG workbench report", ha="center", fontsize=22, weight="bold")
    fig.text(
        0.5,
        0.675,
        subtitle or "technical report on recordings, features and models",
        ha="center",
        fontsize=11,
        color="0.3",
    )
    fig.text(
        0.5,
        0.63,
        f"generated {datetime.now():%Y-%m-%d %H:%M}",
        ha="center",
        fontsize=9,
        color="0.4",
    )
    fig.text(0.5, 0.52, "Sections: " + ", ".join(sections), ha="center", fontsize=10)
    fig.text(
        0.5,
        0.40,
        "Research software for technical PPG experiments.\n"
        "Not a medical device. Nothing in this report is a measurement result,\n"
        "a diagnosis or a basis for any medical decision. Model outputs are\n"
        "experimental and shown only together with their error.",
        ha="center",
        va="top",
        fontsize=9,
        color="0.25",
        linespacing=1.6,
    )
    ctx.save(fig)


def build_report(
    path: str | Path,
    store: Any = None,
    sections: Sequence[str] = (),
    recordings: Sequence[Any] = (),
    subtitle: str | None = None,
    **options: Any,
) -> Path:
    """Write a PDF with a cover page followed by the requested sections, in order."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages

    from ppgwb.report.sections import SECTIONS

    unknown = [s for s in sections if s not in SECTIONS]
    if unknown:
        raise ValueError(f"unknown section(s) {unknown}; available: {list(SECTIONS)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        ctx = ReportContext(pdf=pdf, store=store, recordings=recordings, options=options)
        _cover(ctx, sections, subtitle)
        for name in sections:
            ctx.start_section(name)
            SECTIONS[name](ctx)
        meta = pdf.infodict()
        meta["Title"] = "PPG workbench report"
        meta["Subject"] = "Technical report - not a medical device"
    return path
