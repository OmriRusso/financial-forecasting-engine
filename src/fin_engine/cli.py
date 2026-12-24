"""Command line entry point: `fin-engine AAPL --target revenue`."""

from __future__ import annotations

import argparse
import getpass
import logging
import sys

import pandas as pd

from fin_engine.config import RunConfig, save_env_value, save_sec_contact
from fin_engine.data import sec_edgar
from fin_engine.data.sec_edgar import DataAccessError
from fin_engine.data.cache import DataCache
from fin_engine.pipeline import run, save
from fin_engine.report.excel import export_workbook

TARGETS = [
    "revenue",
    "net_income",
    "operating_income",
    "operating_cash_flow",
    "free_cash_flow",
    "operating_margin",
    "net_margin",
    "fcf_margin",
]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Forecast a company's quarterly fundamentals and score the models.")
    p.add_argument("ticker", nargs="?", help="Stock ticker, e.g. AAPL")
    p.add_argument("--set-contact", metavar='"NAME EMAIL"', help="Save the contact the SEC requires (stored in .env) and exit")
    p.add_argument("--set-api-key", action="store_true", help="Save your Anthropic API key (stored in .env, asked without showing it) and exit")
    p.add_argument("--set-owner-password", action="store_true", help="Save the password that opens the owner panel in the web app (stored in .env) and exit")
    p.add_argument("--set-budget", type=float, metavar="DOLLARS", help="Set the AI spending limit in USD (default 5) and exit")
    p.add_argument("--spending", action="store_true", help="Show how much the AI requests have cost so far and exit")
    p.add_argument("--analyze", action="store_true", help="AI summary of the latest 10-Q/10-K, printed and added to the Excel report (needs an API key)")
    p.add_argument("--ask", metavar='"QUESTION"', help="Ask the AI a question about the latest 10-Q/10-K (needs an API key)")
    p.add_argument("--show-filing", action="store_true", help="Show which sections were found in the latest 10-Q/10-K and exit (no API key needed)")
    p.add_argument("--show-guidance", action="store_true", help="Show the revenue guidance found in the latest earnings press releases and exit")
    p.add_argument("--target", default="revenue", choices=TARGETS)
    p.add_argument("--horizon", default="quarter", choices=["quarter", "year"], help="'quarter': next quarter; 'year': every quarter to the end of next fiscal year, with full-year totals")
    p.add_argument("--test-size", type=int, default=8, help="Quarters held out for testing (default 8)")
    p.add_argument("--source", default="live", choices=["live", "sample"], help="'sample' runs offline on synthetic data")
    p.add_argument("--no-refit", action="store_true", help="Fit once on the training window instead of walk-forward refits")
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-excel", action="store_true", help="Skip the two-tab Excel report")
    p.add_argument("--refresh", action="store_true", help="Ignore cached downloads and fetch fresh SEC and price data")
    p.add_argument("--clear-cache", action="store_true", help="Delete all cached downloads before running")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if a.set_contact is not None:
        if "@" not in a.set_contact:
            sys.exit('Please give a name and an email, e.g. fin-engine --set-contact "Jane Doe jane@example.com"')
        path = save_sec_contact(a.set_contact)
        print(f"Saved. The SEC contact is stored in {path} and will be used for every run.")
        return
    if a.set_api_key:
        print("Paste your Anthropic API key (it starts with sk-ant-). Nothing will show while you paste; press Enter.")
        key = getpass.getpass("API key: ").strip()
        if not key.startswith("sk-ant-"):
            sys.exit("That doesn't look like an Anthropic API key (it should start with sk-ant-). Nothing was saved.")
        path = save_env_value("ANTHROPIC_API_KEY", key)
        print(f"Saved. The API key is stored in {path} (private to you, never uploaded to GitHub).")
        return
    if a.set_owner_password:
        print("Choose a password for the owner panel of the web app (at least 8 characters).")
        print("Nothing will show while you type; press Enter after it.")
        pw = getpass.getpass("Password: ").strip()
        if len(pw) < 8:
            sys.exit("The password needs at least 8 characters. Nothing was saved.")
        if getpass.getpass("Type it again: ").strip() != pw:
            sys.exit("The two passwords were different. Nothing was saved.")
        path = save_env_value("OWNER_PASSWORD", pw)
        print(f"Saved in {path}. Open the app with ?owner at the end of the address to use it.")
        return
    if a.set_budget is not None:
        if a.set_budget <= 0:
            sys.exit("Please give a positive amount, e.g. fin-engine --set-budget 10")
        save_env_value("AI_BUDGET_USD", f"{a.set_budget:g}")
        print(f"Saved. AI requests stop once ${a.set_budget:.2f} has been spent in total.")
        print(_spending_line())
        return
    if a.spending:
        print(_spending_line())
        return
    if not a.ticker:
        p.error("please give a ticker, e.g. fin-engine AAPL")
    if a.source == "live" and "@" not in sec_edgar.SEC_USER_AGENT and sys.stdin.isatty():
        # First live run: ask once and remember the answer.
        print("The SEC asks every program that downloads filings for a contact name and email.")
        contact = input("Type your name and email (e.g. Jane Doe jane@example.com): ").strip()
        if "@" in contact:
            print(f"Saved to {save_sec_contact(contact)}; you won't be asked again.\n")
            sec_edgar.SEC_USER_AGENT = contact
    if a.show_filing:
        _show_filing(a.ticker)
        return
    if a.show_guidance:
        _show_guidance(a.ticker)
        return
    if a.clear_cache:
        print(f"Cleared {DataCache().clear()} cached files.")
    cfg = RunConfig(
        ticker=a.ticker,
        target=a.target,
        test_size=a.test_size,
        source=a.source,
        refit=not a.no_refit,
        refresh=a.refresh,
        output_dir=a.out,
        horizon=a.horizon,
    )
    try:
        result = run(cfg)
    except (DataAccessError, ValueError) as e:
        sys.exit(f"\nCould not run {cfg.ticker.upper()}:\n{e}")
    except KeyError as e:  # the company's filings don't report the inputs this target needs
        sys.exit(f"\nCould not run {cfg.ticker.upper()}: its SEC filings have no data for {cfg.target}.\n{e}")
    out = save(result)

    pd.set_option("display.float_format", lambda v: f"{v:,.4g}")
    print(f"\n{cfg.ticker.upper()} | target: {cfg.target} | test quarters: {cfg.test_size} | source: {cfg.source}")
    for n in result.notes:
        print(f"NOTE: {n}")
    for d in result.data_sources:
        print(f"DATA: {d}")
    print("\nOut-of-sample error by model (lower is better):")
    print(result.metrics.to_string(index=False))
    if result.next_quarter:
        nq = result.next_quarter
        print(f"\nNext quarter, {nq.get('fiscal_label', nq['period_end'])}, forecast by {nq['model']}: {nq['forecast']:,.4g}")
        if nq.get("members"):
            print("  average of: " + ", ".join(f"{m} {v:,.4g}" for m, v in nq["members"].items()))
    if result.ensemble_members:
        print(f"Ensemble currently averages: {', '.join(result.ensemble_members)}")
    if not result.forecast_path.empty:
        print(f"\nNext year, quarter by quarter ({result.forecast_path['model'].iloc[0]}):")
        for rec in result.forecast_path.itertuples(index=False):
            print(f"  {rec.fiscal_label:<32} {rec.forecast:,.4g}")
        for y in result.fiscal_years.itertuples(index=False):
            print(f"  {y.label} full year: {y.total:,.4g} ({y.reported_quarters} reported + {y.forecast_quarters} forecast quarters)")
        if result.year_ahead:
            print(f"  backtest: 4-quarter totals missed by {result.year_ahead['MAPE_%']:.1f}% on average")
    if not result.comparison.empty:
        print("\nOur forecast vs company guidance and Wall Street consensus:")
        for rec in result.comparison.itertuples(index=False):
            line = f"  {rec.period:<32} ours {rec.ours / 1e9:,.2f}B"
            if rec.guidance_low is not None and not pd.isna(rec.guidance_low):
                line += f" | guidance {rec.guidance_low / 1e9:,.2f}-{rec.guidance_high / 1e9:,.2f}B"
            if rec.consensus is not None and not pd.isna(rec.consensus):
                line += f" | consensus {rec.consensus / 1e9:,.2f}B ({(rec.ours / rec.consensus - 1) * 100:+.1f}%)"
            else:
                line += " | consensus n/a"
            print(line)
    if (a.analyze or a.ask) and cfg.source == "live":
        _run_llm(a, result)
    elif a.analyze or a.ask:
        print("\nThe AI filing analysis needs live data (demo data has no filings).")
    if not a.no_excel:
        xlsx = export_workbook(result, out / f"{cfg.ticker.upper()}_{cfg.target}_report.xlsx")
        print(f"\nExcel report: {xlsx}")
    print(f"Artifacts written to {out}/")


def _show_guidance(ticker: str) -> None:
    """--show-guidance: check that the earnings releases are found and their outlook is read."""
    from fin_engine.data.guidance import earnings_releases, fetch_guidance

    cache = DataCache()
    try:
        releases = earnings_releases(ticker, cache)
        found = fetch_guidance(ticker, cache)
    except (DataAccessError, ValueError) as e:
        sys.exit(f"\nCould not read the earnings releases of {ticker.upper()}:\n{e}")
    print(f"\n{ticker.upper()}: {len(releases)} earnings releases (8-K Item 2.02) checked, revenue guidance found in {len(found)}.")
    for g in found:
        print(f"  filed {g.filed}: {g.low / 1e9:,.2f}B to {g.high / 1e9:,.2f}B  <- \"{g.sentence[:110]}\"")
    if not found:
        print("  None found. Some companies (e.g. Apple, Microsoft) give guidance only on the earnings call.")


def _show_filing(ticker: str) -> None:
    """--show-filing: check the filing download and section finder without using the AI."""
    from fin_engine.data.filings import SECTION_TITLES, latest_filing, load_sections, previous_filing

    cache = DataCache()
    try:
        for form in ("10-K", "10-Q"):
            f = load_sections(latest_filing(ticker, form, cache), cache)
            prev = previous_filing(f, cache)
            print(f"\n{f.label} (filed {f.filing_date})\n{f.url}")
            for key, text in f.sections.items():
                first = text.splitlines()[0][:70]
                print(f"  {SECTION_TITLES[key]:<46} {len(text):>8,} characters  starts: {first}")
            print(f"  previous {form}: {prev.label if prev else 'none found'}")
    except (DataAccessError, ValueError) as e:
        sys.exit(f"\nCould not read the filings of {ticker.upper()}:\n{e}")


def _run_llm(a: argparse.Namespace, result) -> None:
    """--analyze / --ask: AI reading of the latest filing, with numbered quotes."""
    from fin_engine.analysis.llm import FilingAnalyst, LLMError, engine_context
    from fin_engine.data.filings import latest_filing, load_sections
    from fin_engine.data.reported import reported_figures

    cache = DataCache(refresh=a.refresh)
    try:
        filing = load_sections(latest_filing(result.config.ticker, cache=cache), cache)
        analyst = FilingAnalyst(cache=cache)
        answers = []
        if a.analyze:
            summary = analyst.summarize(filing, engine_context(result), reported_figures(filing, cache))
            result.llm_summary = summary.plain_text()
            answers.append(summary)
        if a.ask:
            answers.append(analyst.ask(filing, a.ask))
    except (LLMError, DataAccessError, ValueError) as e:
        print(f"\nAI filing analysis skipped: {e}")
        return
    print(f"\nFiling: {filing.label}\n{filing.url}")
    for ans in answers:
        print(f"\n=== {ans.title} ===\n{ans.text}")
        for i, q in enumerate(ans.quotes, 1):
            print(f'  [{i}] "{q.text}" ({q.source})')
        cost = "saved answer, no cost" if ans.from_cache else f"about ${ans.cost_usd:.2f}"
        print(f"({ans.model}, {cost})")
    print("\n" + _spending_line())


def _spending_line() -> str:
    from fin_engine.analysis.spending import SpendingTracker

    st = SpendingTracker().status()
    line = f"AI spending: {st.describe()}."
    if st.level == "warn":
        line += f" WARNING: {st.share:.0%} of your limit is used."
    elif st.level == "blocked":
        line += " Limit reached: AI requests are paused. Raise it with: fin-engine --set-budget 10"
    return line


if __name__ == "__main__":
    main()
