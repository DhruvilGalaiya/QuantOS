"""System status: when each job last ran, whether it worked, and how fresh each dataset is (the Data status page)."""

from __future__ import annotations

import json

import pandas as pd

from quantos_platform.core import calendar, settings, status
from quantos_platform.services.common import freshness

# what each job does and when it runs (scheduler/schedule.json, started on time by the Cloudflare Worker), in plain words
JOBS = {
    "prices": ("Index prices during market hours", "Weekdays 09:16, 11:15, 13:15, 15:15 IST"),
    "india": ("Closing prices and regime models", "Weekdays 15:50 IST (backup 18:00)"),
    "vol": ("Option chain and volatility surfaces", "Weekdays 15:15 IST"),
    "analytics": ("Volatility, events, states, risk and the Today brief", "After the close and option runs"),
    "us_prices": ("US stock prices", "10:30 and 16:15 New York time"),
    "us_equities": ("US prices and weekly fundamentals", "Tuesday to Saturday, 07:00 IST"),
}
SCHEDULE = settings.ROOT / "scheduler" / "schedule.json"
ZONES = {"india": settings.IST, "us": "America/New_York"}
ON_TIME_MIN = 10      # a run that starts within this many minutes of its slot is on time
MISSED_MIN = 30       # no run this long after the slot: missed
# local research jobs: named in the run history, but not scheduled in the cloud, so not listed as datasets
LOCAL_ONLY = {"playbook": "Expiry playbook (local research)"}


def _label(job: str) -> str:
    return JOBS[job][0] if job in JOBS else LOCAL_ONLY.get(job, job)


def _duration(started, finished) -> float | None:
    if not started or not finished:
        return None
    return round((pd.Timestamp(finished) - pd.Timestamp(started)).total_seconds(), 1)


def _message(msg: str | None) -> str:
    # first line only: tracebacks and file paths stay in the logs, not on a public page
    return (msg or "").splitlines()[0][:160] if msg else ""


def _updates(now: pd.Timestamp, runs: pd.DataFrame) -> list[dict]:
    """Today's planned updates (scheduler/schedule.json) against the runs recorded in the status DB: upcoming, on
    time, late, missed, failed, or not needed (the backup, when the close run worked). India uses today's NSE
    session; the US uses today's New York weekday."""
    try:
        slots = json.loads(SCHEDULE.read_text())["slots"]
    except (OSError, ValueError, KeyError):
        return []
    starts = pd.DataFrame(columns=["job", "started", "ok"])
    if len(runs):
        starts = runs.assign(started=pd.to_datetime(runs["started"], utc=True, format="ISO8601"))
    out = []
    for k, s in enumerate(slots):
        zone = ZONES.get(s["market"], settings.IST)
        local_day = now.tz_convert(zone).normalize()
        if s["market"] == "india" and not calendar.is_session(now.tz_convert(settings.IST)):
            continue
        if s["market"] == "us" and local_day.dayofweek >= 5:
            continue
        at = local_day + pd.Timedelta(hours=int(s["at"][:2]), minutes=int(s["at"][3:5]))
        job = s["jobs"].split()[0]
        # this slot's run: the first run of its job between the slot and the next slot of the same job
        later = [local_day + pd.Timedelta(hours=int(o["at"][:2]), minutes=int(o["at"][3:5]))
                 for o in slots[k + 1:] if o["market"] == s["market"] and o["jobs"].split()[0] == job]
        until = min(later) if later else at + pd.Timedelta(hours=6)
        mine = starts[(starts["job"] == job) & (starts["started"] >= at - pd.Timedelta(minutes=5))
                      & (starts["started"] < until)].sort_values("started")
        row = {"market": s["market"], "at": at.isoformat(), "at_ist": at.tz_convert(settings.IST).strftime("%H:%M"),
               "label": s.get("label") or s["mode"], "state": "upcoming", "started": None, "delay_min": None}
        if s.get("after"):
            done = [o for o in out if o["market"] == s["market"] and o["mode"] == s["after"]]
            if done and done[-1]["state"] in ("on time", "late"):
                out.append({**row, "mode": s["mode"], "state": "not needed"})
                continue
        if len(mine):
            r = mine.iloc[0]
            delay = max(0.0, (r["started"] - at.tz_convert("UTC")).total_seconds() / 60)
            ok = None if pd.isna(r["ok"]) else bool(r["ok"])
            state = "failed" if ok is False else "running" if ok is None else "on time" if delay <= ON_TIME_MIN else "late"
            row.update(state=state, started=r["started"].tz_convert(settings.IST).isoformat(), delay_min=round(delay))
        elif now > at + pd.Timedelta(minutes=MISSED_MIN):
            row["state"] = "missed"
        out.append({**row, "mode": s["mode"]})
    return sorted(out, key=lambda r: r["at"])


def build(limit: int = 30) -> dict:
    runs = status.recent_runs(limit) if settings.STATUS_DB.exists() else pd.DataFrame()
    recent = [
        {"job": r.job, "label": _label(r.job), "started": r.started, "finished": r.finished,
         "ok": None if pd.isna(r.ok) else bool(r.ok), "duration_s": _duration(r.started, r.finished),
         "message": _message(r.message)}
        for r in runs.itertuples()
    ]
    jobs = []
    for key, (label, schedule) in JOBS.items():
        last = status.last_run(key) if settings.STATUS_DB.exists() else None
        good = status.last_run(key, ok_only=True) if settings.STATUS_DB.exists() else None
        jobs.append({"job": key, "label": label, "schedule": schedule,
                     "last_run": last["started"] if last else None,
                     "last_ok": None if not last else last["ok"],
                     "last_success": good["started"] if good else None,
                     "message": _message(last["message"]) if last else ""})
    fresh = [f for f in freshness() if f["dataset"] not in LOCAL_ONLY]
    now = calendar.now_ist()
    all_runs = status.recent_runs(300) if settings.STATUS_DB.exists() else pd.DataFrame()
    return {"now": now.isoformat(), "jobs": jobs, "freshness": fresh, "runs": recent, "updates": _updates(now, all_runs)}
