"""Two-tab Excel deliverable: Dashboard + Raw Data.

Dashboard  key results, model comparison, test-window predictions, history/forecast
           chart and the AI executive summary of the latest filing (when one was made).
Raw Data   every source record behind the numbers, with its SEC filing (form, filing
           date, accession number, XBRL tag and a link to the filing on EDGAR).

The model-comparison metrics are live Excel formulas over the prediction table, so a
reviewer can see exactly how MAE / RMSE / MAPE were computed and recheck them in Excel.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from fin_engine.pipeline import EngineResult

NAVY = "1F3864"
LIGHT = "D9E2F3"
BEST = "E2EFDA"
GREY = "7F7F7F"
WARN = "C00000"

TITLE = Font(name="Calibri", size=18, bold=True, color=NAVY)
SUBTITLE = Font(name="Calibri", size=10, color=GREY)
SECTION = Font(name="Calibri", size=12, bold=True, color=NAVY)
HEADER = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor=NAVY)
KPI_LABEL = Font(name="Calibri", size=10, color=GREY)
KPI_VALUE = Font(name="Calibri", size=14, bold=True, color=NAVY)
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
DATE_FMT = "yyyy-mm-dd"

HISTORY_QUARTERS = 16
RATIO_TARGETS = {"operating_margin", "net_margin", "fcf_margin"}


def value_format(result: EngineResult) -> tuple[str, str]:
    """Excel number format for the target, plus a unit label for headers."""
    if result.config.target in RATIO_TARGETS:
        return "0.0%", "%"
    scale = float(np.nanmax(np.abs(result.features["y"].to_numpy(dtype=float))))
    if scale >= 1e9:
        return '$#,##0.00,,,"B";-$#,##0.00,,,"B"', "USD bn"
    if scale >= 1e6:
        return '$#,##0.0,,"M";-$#,##0.0,,"M"', "USD m"
    return "$#,##0;-$#,##0", "USD"


def export_workbook(result: EngineResult, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    dash = wb.active
    dash.title = "Dashboard"
    raw = wb.create_sheet("Raw Data")
    _dashboard(dash, result)
    _raw_data(raw, result)
    wb.save(path)
    return path


# --------------------------------------------------------------------------- Dashboard


def _dashboard(ws: Worksheet, r: EngineResult) -> None:
    cfg = r.config
    fmt, unit = value_format(r)
    target_label = cfg.target.replace("_", " ").title()
    ws.sheet_view.showGridLines = False

    ws["A1"] = f"{cfg.ticker.upper()}: {target_label} forecast"
    ws["A1"].font = TITLE
    test_start, test_end = r.predictions["period_end"].min(), r.predictions["period_end"].max()
    ws["A2"] = (
        f"Source: {'SEC EDGAR XBRL + Yahoo Finance' if cfg.source == 'live' else 'synthetic sample'}"
        f"  |  Out-of-sample test: {cfg.test_size} quarters ({test_start:%b %Y} to {test_end:%b %Y})"
        f"  |  One-quarter-ahead walk-forward  |  Generated {date.today():%Y-%m-%d}"
    )
    ws["A2"].font = SUBTITLE
    row = 3
    for note in r.notes:
        ws.cell(row, 1, f"NOTE: {note}").font = Font(size=10, bold=True, color=WARN)
        row += 1

    model_order = list(r.metrics["model"])
    best = model_order[0]

    # Row plan: KPIs, then model table, then predictions (metrics formulas point at it).
    kpi_top = row + 1
    metrics_top = kpi_top + 9
    metrics_hdr = metrics_top + 1
    metrics_first = metrics_hdr + 1
    metrics_last = metrics_first + len(model_order) - 1
    preds_top = metrics_last + 3
    preds_hdr = preds_top + 1
    wide = (
        r.predictions.pivot(index="period_end", columns="model", values="predicted")[model_order]
        .join(r.predictions.drop_duplicates("period_end").set_index("period_end")["actual"])
        .sort_index()
    )
    preds_first = preds_hdr + 1
    preds_last = preds_first + len(wide) - 1

    # --- Model comparison (formulas over the prediction table below) ---
    _section(ws, metrics_top, f"Model comparison: out-of-sample error on the last {cfg.test_size} quarters")
    _headers(ws, metrics_hdr, ["Model", f"MAE ({unit})", f"RMSE ({unit})", "MAPE", "RMSE vs naive", "Rank"])
    act = f"$B${preds_first}:$B${preds_last}"
    naive_row = metrics_first + model_order.index("naive") if "naive" in model_order else None
    for i, model in enumerate(model_order):
        rr = metrics_first + i
        col = get_column_letter(3 + i)
        pred = f"${col}${preds_first}:${col}${preds_last}"
        ws.cell(rr, 1, model)
        ws.cell(rr, 2, f"=SUMPRODUCT(ABS({act}-{pred}))/COUNT({act})").number_format = fmt
        ws.cell(rr, 3, f"=SQRT(SUMXMY2({act},{pred})/COUNT({act}))").number_format = fmt
        ws.cell(rr, 4, f"=SUMPRODUCT(ABS(({act}-{pred})/{act}))/COUNT({act})").number_format = "0.0%"
        if naive_row:
            ws.cell(rr, 5, f"=C{rr}/C${naive_row}").number_format = "0.00x"
        ws.cell(rr, 6, f"=RANK(C{rr},C${metrics_first}:C${metrics_last},1)")
        for c in range(1, 7):
            ws.cell(rr, c).border = THIN
    ws.conditional_formatting.add(
        f"A{metrics_first}:F{metrics_last}",
        FormulaRule(formula=[f"$F{metrics_first}=1"], fill=PatternFill("solid", fgColor=BEST), font=Font(bold=True)),
    )
    ws.cell(metrics_last + 1, 1, "RMSE vs naive below 1.00x means the model beats 'same as last quarter'.").font = SUBTITLE
    ens = [m for m in model_order if m.startswith("ensemble")]
    if ens:
        members = ", ".join(r.ensemble_members) or "the best base models"
        ws.cell(
            metrics_last + 2,
            1,
            f"{ens[0]}: average of the 3 models with the lowest past one-step error, re-chosen before each "
            f"quarter. Latest members: {members}.",
        ).font = SUBTITLE

    # --- Test-window predictions ---
    _section(ws, preds_top, "Test-window predictions (each made using only data available before that quarter)")
    _headers(ws, preds_hdr, ["Quarter end", "Actual", *model_order])
    for i, (period, rec) in enumerate(wide.iterrows()):
        rr = preds_first + i
        ws.cell(rr, 1, period.to_pydatetime()).number_format = DATE_FMT
        ws.cell(rr, 2, float(rec["actual"])).number_format = fmt
        for j, model in enumerate(model_order):
            ws.cell(rr, 3 + j, float(rec[model])).number_format = fmt
        for c in range(1, 3 + len(model_order)):
            ws.cell(rr, c).border = THIN

    # --- KPIs (written last so they can reference the tables) ---
    _section(ws, kpi_top, "Key results")
    last_period = r.features.index[-1]
    nq = r.next_quarter
    kpis = [
        ("Best model (lowest test RMSE)", f"=A{metrics_first}", None),
        (f"Best model test RMSE ({unit})", f"=C{metrics_first}", fmt),
        (f"Best model test MAE ({unit})", f"=B{metrics_first}", fmt),
        ("Best model RMSE vs naive", f"=E{metrics_first}" if naive_row else "n/a", "0.00x"),
        (f"Last reported quarter ({last_period:%Y-%m-%d})", float(r.features["y"].iloc[-1]), fmt),
        (
            f"Next-quarter forecast ({nq.get('fiscal_label', nq['period_end'])})" if nq else "Next-quarter forecast",
            float(nq["forecast"]) if nq else "n/a",
            fmt,
        ),
        ("Forecast vs last quarter", f"=B{kpi_top + 6}/B{kpi_top + 5}-1" if nq else "n/a", "+0.0%;-0.0%"),
    ]
    for i, (label, value, nf) in enumerate(kpis):
        rr = kpi_top + 1 + i
        ws.cell(rr, 1, label).font = KPI_LABEL
        c = ws.cell(rr, 2, value)
        c.font = KPI_VALUE
        c.alignment = Alignment(horizontal="right")
        if nf:
            c.number_format = nf
        ws.cell(rr, 1).border = ws.cell(rr, 2).border = THIN

    # --- History & forecast table + chart ---
    hist_top = preds_last + 3
    _section(ws, hist_top, f"History and forecast ({best})")
    _headers(ws, hist_top + 1, ["Quarter end", "Actual", f"Forecast: {best}"])
    hist = r.features["y"].tail(HISTORY_QUARTERS)
    best_preds = r.predictions[r.predictions["model"] == best].set_index("period_end")["predicted"]
    rows = [(p, float(v), best_preds.get(p)) for p, v in hist.items()]
    if nq:
        rows.append((pd.Timestamp(nq["period_end"]), None, float(nq["forecast"])))
    first = hist_top + 2
    for i, (p, a, f) in enumerate(rows):
        rr = first + i
        ws.cell(rr, 1, p.to_pydatetime()).number_format = DATE_FMT
        if a is not None:
            ws.cell(rr, 2, a).number_format = fmt
        if f is not None and not pd.isna(f):
            ws.cell(rr, 3, float(f)).number_format = fmt
        for c in range(1, 4):
            ws.cell(rr, c).border = THIN
    last = first + len(rows) - 1

    chart = LineChart()
    chart.title = f"{target_label}: actual vs {best} forecast"
    chart.height, chart.width = 9, 20
    chart.y_axis.number_format = fmt
    chart.x_axis.number_format = "mmm yy"
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.legend.position = "b"
    chart.add_data(Reference(ws, min_col=2, max_col=3, min_row=hist_top + 1, max_row=last), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=first, max_row=last))
    values = [v for _, a, f in rows for v in (a, f) if v is not None and not pd.isna(v)]
    lo, hi = min(values), max(values)
    if lo > 0 and fmt != "0.0%":  # zoom in on the range instead of starting at zero
        chart.y_axis.scaling.min = lo - 0.1 * (hi - lo)
    for s in chart.series:
        s.smooth = False
    chart.series[0].graphicalProperties.line.solidFill = NAVY
    chart.series[0].graphicalProperties.line.width = 28000
    chart.series[1].graphicalProperties.line.solidFill = "ED7D31"
    chart.series[1].graphicalProperties.line.dashStyle = "dash"
    chart.series[1].marker.symbol = "circle"
    ws.add_chart(chart, f"I{kpi_top}")

    # --- LLM executive summary ---
    llm_top = last + 3
    _section(ws, llm_top, "Executive summary (LLM filing analysis)")
    summary = getattr(r, "llm_summary", None)
    box_rows = 6 if not summary else min(40, max(8, len(summary) // 110 + summary.count("\n") + 2))
    ws.merge_cells(start_row=llm_top + 1, start_column=1, end_row=llm_top + box_rows, end_column=7)
    box = ws.cell(
        llm_top + 1,
        1,
        summary
        or "No AI summary yet. In the web app open Filing analysis and press Summarize, "
        "or run: fin-engine TICKER --analyze (needs an Anthropic API key).",
    )
    box.alignment = Alignment(wrap_text=True, vertical="top")
    box.font = Font(italic=not summary, color="000000" if summary else GREY, size=10)
    box.fill = PatternFill("solid", fgColor="F2F2F2")

    row = llm_top + box_rows + 2
    row = _year_block(ws, r, row, fmt, unit)
    _comparison_block(ws, r, row, fmt, unit)

    widths = {"A": 38, "B": 18}
    for i in range(len(model_order) + 2):
        col = get_column_letter(i + 1)
        ws.column_dimensions[col].width = widths.get(col, 17)
    ws.freeze_panes = "A3"
    _print_setup(ws, fit_height=1)


def _year_block(ws: Worksheet, r: EngineResult, row: int, fmt: str, unit: str) -> int:
    """Horizon 'year': forecast per quarter to the end of next fiscal year, and full-year totals."""
    path, years = getattr(r, "forecast_path", pd.DataFrame()), getattr(r, "fiscal_years", pd.DataFrame())
    if path is None or path.empty:
        return row
    model = path["model"].iloc[0] if "model" in path else ""
    _section(ws, row, f"Next year forecast, quarter by quarter ({model}: lowest 4-quarter-total backtest error)")
    _headers(ws, row + 1, ["Quarter", f"Forecast ({unit})"])
    for i, rec in enumerate(path.itertuples(index=False)):
        rr = row + 2 + i
        ws.cell(rr, 1, rec.fiscal_label)
        ws.cell(rr, 2, float(rec.forecast)).number_format = fmt
        ws.cell(rr, 1).border = ws.cell(rr, 2).border = THIN
    row += 2 + len(path) + 1
    if years is not None and not years.empty and fmt != "0.0%":
        _headers(ws, row, ["Fiscal year", "Reported so far", "Forecast", "Full year"])
        for i, y in enumerate(years.itertuples(index=False)):
            rr = row + 1 + i
            ws.cell(rr, 1, f"{y.label} ({y.reported_quarters} reported + {y.forecast_quarters} forecast quarters)")
            for c, v in ((2, y.reported), (3, y.forecast)):
                ws.cell(rr, c, float(v)).number_format = fmt
            ws.cell(rr, 4, f"=B{rr}+C{rr}").number_format = fmt
            for c in range(1, 5):
                ws.cell(rr, c).border = THIN
        row += 1 + len(years) + 1
    ya = getattr(r, "year_ahead", {}) or {}
    if ya:
        ws.cell(row, 1, f"Backtest: 4-quarter totals missed the reported total by {ya['MAPE_%']:.1f}% on average ({ya['origins']} tests).").font = SUBTITLE
        row += 1
    return row + 1


def _comparison_block(ws: Worksheet, r: EngineResult, row: int, fmt: str, unit: str) -> int:
    """Our forecast next to management guidance and the Wall Street consensus (revenue only)."""
    comp = getattr(r, "comparison", pd.DataFrame())
    if comp is None or comp.empty:
        return row
    _section(ws, row, "Forecast vs company guidance and Wall Street consensus (Yahoo Finance)")
    _headers(ws, row + 1, ["Period", f"Our forecast ({unit})", "Guidance low", "Guidance high", "Consensus (avg)", "Analysts", "Ours vs consensus"])
    for i, rec in enumerate(comp.itertuples(index=False)):
        rr = row + 2 + i
        ws.cell(rr, 1, rec.period)
        ws.cell(rr, 2, float(rec.ours)).number_format = fmt
        for c, v in ((3, rec.guidance_low), (4, rec.guidance_high), (5, rec.consensus)):
            if v is not None and not pd.isna(v):
                ws.cell(rr, c, float(v)).number_format = fmt
        if rec.analysts is not None and not pd.isna(rec.analysts):
            ws.cell(rr, 6, int(rec.analysts))
        if rec.consensus is not None and not pd.isna(rec.consensus):
            ws.cell(rr, 7, f"=B{rr}/E{rr}-1").number_format = "+0.0%;-0.0%"
        for c in range(1, 8):
            ws.cell(rr, c).border = THIN
    return row + 2 + len(comp) + 1


# --------------------------------------------------------------------------- Raw Data


RAW_COLUMNS = [
    ("metric", "Metric", 20, None),
    ("period_end", "Quarter end", 13, DATE_FMT),
    ("value", "Value (USD)", 18, "#,##0"),
    ("derived", "Derived?", 10, None),
    ("source_form", "Form", 9, None),
    ("filed", "Filed", 12, DATE_FMT),
    ("accn", "Accession no.", 22, None),
    ("tag", "XBRL tag", 48, None),
    ("link", "EDGAR filing", 14, None),
]


def _edgar_link(cik, accn) -> str | None:
    if cik is None or pd.isna(cik) or not accn or accn == "synthetic":
        return None
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn.replace('-', '')}/{accn}-index.htm"


def _raw_data(ws: Worksheet, r: EngineResult) -> None:
    ws["A1"] = f"{r.config.ticker.upper()}: source records"
    ws["A1"].font = TITLE
    ws["A2"] = (
        "One row per metric and quarter, exactly as used by the engine. 'Derived' = computed by subtracting "
        "cumulative filings (e.g. Q4 = full year minus nine months). Market data used as model inputs is to the right."
    )
    ws["A2"].font = SUBTITLE
    hdr = 4
    _headers(ws, hdr, [h for _, h, _, _ in RAW_COLUMNS])

    data = r.raw_fundamentals.sort_values(["metric", "period_end"]).reset_index(drop=True)
    cik = data["cik"] if "cik" in data else pd.Series([None] * len(data))
    for i, rec in data.iterrows():
        rr = hdr + 1 + i
        for j, (key, _, _, nf) in enumerate(RAW_COLUMNS, start=1):
            if key == "link":
                url = _edgar_link(cik.iloc[i], rec.get("accn"))
                if url:
                    c = ws.cell(rr, j, "Open filing")
                    c.hyperlink = url
                    c.font = Font(color="0563C1", underline="single")
                continue
            v = rec.get(key)
            if isinstance(v, pd.Timestamp):
                v = v.to_pydatetime()
            elif key == "derived":
                v = "yes" if bool(v) else "no"
            elif isinstance(v, (np.floating, np.integer)):
                v = v.item()
            c = ws.cell(rr, j, v)
            if key in ("derived", "source_form"):
                c.alignment = Alignment(horizontal="center")
            if nf:
                c.number_format = nf
    last = hdr + len(data)
    ws.auto_filter.ref = f"A{hdr}:{get_column_letter(len(RAW_COLUMNS))}{max(last, hdr + 1)}"
    ws.freeze_panes = ws.cell(hdr + 1, 1)
    ws.print_title_rows = f"{hdr}:{hdr}"
    _print_setup(ws, fit_height=0)
    for j, (_, _, w, _) in enumerate(RAW_COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w

    # Market context (quarter-end price features used as model inputs).
    mkt_cols = [c for c in ("px_close", "px_return_q", "px_volatility_q") if c in r.panel]
    if mkt_cols:
        start = len(RAW_COLUMNS) + 2
        src = "Yahoo Finance" if r.config.source == "live" else "synthetic"
        ws.cell(hdr - 1, start, f"Market data at quarter end ({src})").font = SECTION
        _headers(ws, hdr, ["Quarter end", "Close", "Return (63d)", "Volatility (ann.)"], start_col=start)
        fmts = {"px_close": "#,##0.00", "px_return_q": "+0.0%;-0.0%", "px_volatility_q": "0.0%"}
        for i, (p, rec) in enumerate(r.panel[mkt_cols].iterrows()):
            rr = hdr + 1 + i
            ws.cell(rr, start, p.to_pydatetime()).number_format = DATE_FMT
            for k, col in enumerate(mkt_cols, start=1):
                v = rec[col]
                if not pd.isna(v):
                    ws.cell(rr, start + k, float(v)).number_format = fmts[col]
        for k in range(4):
            ws.column_dimensions[get_column_letter(start + k)].width = 15


# --------------------------------------------------------------------------- helpers


def _print_setup(ws: Worksheet, fit_height: int) -> None:
    """Landscape, one page wide (fit_height=0 lets long tables run onto more pages)."""
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = fit_height
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def _section(ws: Worksheet, row: int, text: str) -> None:
    ws.cell(row, 1, text).font = SECTION


def _headers(ws: Worksheet, row: int, labels: list[str], start_col: int = 1) -> None:
    for j, label in enumerate(labels):
        c = ws.cell(row, start_col + j, label)
        c.font = HEADER
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 28
