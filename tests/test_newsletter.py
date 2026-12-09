"""QuantOS Brief: numbers, rendering and the send loop, with a fake Gmail server and a fake Apps Script API."""

from __future__ import annotations

import datetime as dt
import smtplib

import pandas as pd
import pytest

from quantos_platform.newsletter import numbers, render, send

NUMS = {
    "as_of": "2026-12-06",
    "india": [{"name": "NIFTY 50", "last": 25607.2, "prev": 25800.0, "change": -0.0075}],
    "sectors": [{"name": "IT", "last": 32207.5, "prev": 31322.6, "change": 0.0283}],
    "vix": {"last": 17.67, "prev": 17.32, "change": 0.0202},
    "global": [{"name": "S&P 500", "ticker": "^GSPC", "last": 7297.5, "prev": 6910.4, "change": 0.056}],
    "assets": [{"name": "US 10-year yield", "ticker": "^TNX", "last": 4.25, "prev": 4.10, "change": 0.0366}],
    "quant": {"realized_vol": 0.159, "realized_vol_pct": 0.6, "regime": "Bull", "regime_streak": 12, "drawdown": -0.031,
              "var95": 0.019, "close": 25607.2},
    "next_week": [{"date": "2026-12-09", "title": "US CPI m/m", "country": "US", "why": ""}],
}


def test_weekly_change_uses_last_close_of_previous_week():
    idx = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-02", "2026-12-04"])  # Fri | Mon Wed Fri
    w = numbers.weekly_change(pd.Series([100.0, 101.0, 99.0, 103.0], index=idx), dt.date(2026, 12, 6))
    assert w["prev"] == 100.0 and w["last"] == 103.0 and w["as_of"] == "2026-12-04"
    assert w["change"] == pytest.approx(0.03)
    assert numbers.weekly_change(pd.Series([1.0], index=idx[:1]), dt.date(2026, 12, 6)) is None


def test_render_has_owner_text_numbers_and_unsubscribe():
    html, text = render.render("NIFTY slips, US tech rallies", "<p>My <strong>notes</strong></p>", NUMS, "https://x/exec?a=unsub&t=abc")
    assert "My <strong>notes</strong>" in html
    assert "NIFTY 50" in html and "-0.75%" in html and "+5.60%" in html
    assert "+15 bp" in html  # bond yields in basis points, not percent
    assert "a=unsub&amp;t=abc" in html and "Unsubscribe" in html
    assert "not investment advice" in html
    assert "My notes" in text and "Unsubscribe: https://x/exec?a=unsub&t=abc" in text


class FakeSMTP:
    instances: list[FakeSMTP] = []

    def __init__(self, refuse: set[str] | None = None):
        self.sent, self.refuse = [], refuse or set()
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, password):
        assert user == "owner@gmail.com" and password == "app-pass"

    def send_message(self, m):
        if m["To"] in self.refuse:
            raise smtplib.SMTPRecipientsRefused({m["To"]: (550, b"no")})
        self.sent.append(m)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("NEWSLETTER_API_URL", "https://script.example/exec")
    monkeypatch.setenv("NEWSLETTER_TOKEN", "k")
    monkeypatch.setenv("GMAIL_USER", "owner@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-pass")
    monkeypatch.setattr(send, "PAUSE_S", 0)
    monkeypatch.setattr(send.numbers_mod, "build", lambda: NUMS)
    calls = []
    issue = {"ok": True, "subject": "NIFTY slips", "html": "<p>notes</p>", "hash": "h2", "last_sent_hash": "h1",
             "subscribers": [{"email": "a@x.com", "token": "ta"}, {"email": "b@x.com", "token": "tb"}]}

    def fake_api(action, **extra):
        calls.append((action, extra))
        return issue if action == "issue" else {"ok": True}

    monkeypatch.setattr(send, "api", fake_api)
    FakeSMTP.instances.clear()
    return issue, calls


def test_send_goes_to_each_subscriber_with_their_own_unsubscribe_link(env, capsys):
    issue, calls = env
    assert send.run("send", smtp_factory=FakeSMTP) == 0
    msgs = FakeSMTP.instances[0].sent
    assert [m["To"] for m in msgs] == ["a@x.com", "b@x.com"]
    assert msgs[0]["From"] == "QuantOS Brief <owner@gmail.com>" and msgs[0]["Subject"] == "NIFTY slips"
    assert "t=ta" in msgs[0]["List-Unsubscribe"] and "t=tb" in msgs[1]["List-Unsubscribe"]
    assert ("sent", {"hash": "h2"}) in calls  # Doc archived only after a real send
    assert "a@x.com" not in capsys.readouterr().out  # addresses never in the logs


def test_one_refused_address_does_not_stop_the_rest(env):
    _, calls = env
    assert send.run("send", smtp_factory=lambda: FakeSMTP(refuse={"a@x.com"})) == 1
    assert [m["To"] for m in FakeSMTP.instances[0].sent] == ["b@x.com"]
    assert ("sent", {"hash": "h2"}) in calls


def test_preview_goes_to_owner_only(env):
    _, calls = env
    send.run("preview", smtp_factory=FakeSMTP)
    msgs = FakeSMTP.instances[0].sent
    assert len(msgs) == 1 and msgs[0]["To"] == "owner@gmail.com" and msgs[0]["Subject"].startswith("[Preview, goes to 2 subscribers]")
    assert not any(a == "sent" for a, _ in calls)


@pytest.mark.parametrize("change", [{"subject": "Subject line goes here"}, {"html": ""}, {"hash": "h1"}])
def test_blank_or_already_sent_issue_sends_nothing_on_sunday(env, change):
    issue, calls = env
    issue.update(change)
    assert send.run("send", smtp_factory=FakeSMTP) == 0
    assert FakeSMTP.instances == []  # no subscriber mail and no reminder: backup runs stay quiet
    assert not any(a == "sent" for a, _ in calls)


def test_blank_issue_preview_reminds_the_owner(env):
    issue, _ = env
    issue.update({"subject": "Subject line goes here"})
    send.run("preview", smtp_factory=FakeSMTP)
    msgs = FakeSMTP.instances[0].sent
    assert len(msgs) == 1 and msgs[0]["To"] == "owner@gmail.com" and msgs[0]["Subject"].startswith("Reminder")


def test_test_mode_with_to_sends_one_plain_email_and_archives_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(send, "api", lambda action, **kw: calls.append(action) or {"ok": True, "subject": "", "html": "", "subscribers": [{"email": "a@x.example", "token": "t"}]})
    monkeypatch.setattr(send.numbers_mod, "build", lambda: {})
    monkeypatch.setenv("GMAIL_USER", "owner@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-pass")
    smtp = FakeSMTP()
    assert send.run("test", smtp_factory=lambda: smtp, to="me@x.example") == 0
    assert [m["To"] for m in smtp.sent] == ["me@x.example"]
    assert smtp.sent[0]["Subject"] == "Test run"
    assert calls == ["issue"]
