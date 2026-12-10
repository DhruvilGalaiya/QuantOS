import pandas as pd

from quantos_platform import jobs


def test_prices_job_skips_when_nse_is_closed(monkeypatch):
    monkeypatch.setattr(jobs.calendar, "now_ist", lambda: pd.Timestamp("2026-12-12 11:15", tz="Asia/Kolkata"))  # Saturday
    assert jobs.job_prices() == {"skipped": "NSE closed"}


def test_prices_job_writes_quotes_in_session(monkeypatch, tmp_path):
    import quantos_platform.data.daily as daily
    from quantos_platform.core import settings

    monkeypatch.setattr(settings, "ANALYTICS_DIR", tmp_path)
    monkeypatch.setattr(jobs.calendar, "now_ist", lambda: pd.Timestamp("2026-12-10 11:15", tz="Asia/Kolkata"))
    monkeypatch.setattr(jobs.calendar, "is_session", lambda d: True)
    monkeypatch.setattr(jobs.status, "set_freshness", lambda *a: None)
    monkeypatch.setattr(daily, "fetch_live_quotes", lambda syms: {"NIFTY_50": {"ltp": 26000.0, "prev_close": 25900.0}})
    out = jobs.job_prices()
    assert out["quotes"] == 1
    assert '"NIFTY_50"' in (tmp_path / "live_prices.json").read_text()
