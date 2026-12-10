import pandas as pd

from quantos_platform.services import system

IST = "Asia/Kolkata"


def _runs(rows):
    return pd.DataFrame(rows, columns=["job", "started", "finished", "ok", "message"])


def test_updates_mark_on_time_late_missed_and_upcoming(monkeypatch):
    monkeypatch.setattr(system.calendar, "is_session", lambda d: True)
    now = pd.Timestamp("2026-12-11 14:00", tz=IST)
    runs = _runs([
        ("prices", "2026-12-11T09:16:40+05:30", "2026-12-11T09:17:00+05:30", 1, ""),   # on time
        ("prices", "2026-12-11T11:52:00+05:30", "2026-12-11T11:53:00+05:30", 1, ""),   # 37 min late
    ])                                                                                   # 13:15: missed
    india = {u["at_ist"]: u for u in system._updates(now, runs) if u["market"] == "india"}
    assert india["09:16"]["state"] == "on time"
    assert india["11:15"]["state"] == "late" and india["11:15"]["delay_min"] == 37
    assert india["13:15"]["state"] == "missed"
    assert india["15:15"]["state"] == "upcoming"


def test_backup_not_needed_when_the_close_worked(monkeypatch):
    monkeypatch.setattr(system.calendar, "is_session", lambda d: True)
    now = pd.Timestamp("2026-12-11 19:00", tz=IST)
    runs = _runs([("india", "2026-12-11T15:50:30+05:30", "2026-12-11T15:55:00+05:30", 1, "")])
    india = {u["at_ist"]: u for u in system._updates(now, runs) if u["market"] == "india"}
    assert india["15:50"]["state"] == "on time"
    assert india["18:00"]["state"] == "not needed"


def test_no_india_updates_on_a_holiday(monkeypatch):
    monkeypatch.setattr(system.calendar, "is_session", lambda d: False)
    now = pd.Timestamp("2026-12-11 12:00", tz=IST)
    assert not [u for u in system._updates(now, _runs([])) if u["market"] == "india"]
