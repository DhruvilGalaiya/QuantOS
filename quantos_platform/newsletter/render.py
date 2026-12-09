"""
QuantOS Brief email: the owner's text from the Google Doc, then the week in numbers, then the footer.

Placeholder design (inline styles, table layout, so Gmail, Outlook and Apple Mail all show it the same).
Returns (html, plain_text). Nothing here sends anything.
"""

from __future__ import annotations

import datetime as dt
from html import escape

SITE = "https://dhruvilgalaiya.github.io/QuantOS/"
LOGO = SITE + "icon-192.png"
INK, MUTED, LINE, GOLD, UP, DOWN = "#152033", "#5d6a80", "#dde2ea", "#b36b06", "#138a5e", "#c8403c"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def _pct(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x * 100:+.{digits}f}%"


def _level(x: float | None) -> str:
    if x is None:
        return "–"
    return f"{x:,.2f}" if x < 1000 else f"{x:,.0f}"


def _move(row: dict) -> tuple[str, str]:
    """Change text and colour. The US 10-year yield is shown in basis points, everything else in percent."""
    if row.get("ticker") == "^TNX":
        bps = (row["last"] - row["prev"]) * 100
        return f"{bps:+.0f} bp", (DOWN if bps > 0 else UP)
    c = row["change"]
    return _pct(c), (UP if c >= 0 else DOWN)


def _table(title: str, rows: list[dict]) -> str:
    if not rows:
        return ""
    body = []
    for r in rows:
        txt, colour = _move(r)
        body.append(
            f'<tr><td width="55%" style="padding:7px 0;border-bottom:1px solid {LINE};color:{INK}">{escape(r["name"])}</td>'
            f'<td width="25%" align="right" style="padding:7px 0;border-bottom:1px solid {LINE};color:{MUTED};font-variant-numeric:tabular-nums">{_level(r["last"])}</td>'
            f'<td width="20%" align="right" style="padding:7px 0 7px 16px;border-bottom:1px solid {LINE};color:{colour};font-weight:600;font-variant-numeric:tabular-nums">{txt}</td></tr>'
        )
    return (
        f'<h3 style="margin:28px 0 6px;font-size:15px;color:{INK}">{escape(title)}</h3>'
        f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="font-size:14px;border-collapse:collapse">{"".join(body)}</table>'
    )


def _quant(n: dict) -> str:
    q = n.get("quant") or {}
    items = []
    if q.get("realized_vol") is not None:
        pct = q.get("realized_vol_pct")
        where = f", higher than {pct * 100:.0f}% of the past" if pct is not None else ""
        items.append(f"NIFTY 50 realised volatility (last 21 sessions): <b>{q['realized_vol'] * 100:.1f}%</b> a year{where}.")
    if q.get("regime"):
        streak = f" for {q['regime_streak']} sessions" if q.get("regime_streak") else ""
        items.append(f"Market regime model: <b>{escape(str(q['regime']))}</b>{streak}.")
    if q.get("drawdown") is not None:
        items.append(f"NIFTY 50 is <b>{abs(q['drawdown']) * 100:.1f}%</b> below its 1-year high." if q["drawdown"] < -0.001 else "NIFTY 50 closed at a 1-year high.")
    if q.get("var95") is not None and q.get("close"):
        pts = q["var95"] * q["close"]
        items.append(f"Bad-day size: on 1 day in 20, NIFTY 50 could fall <b>{q['var95'] * 100:.1f}%</b> (about {pts:,.0f} points) or more, based on its own history.")
    vix = n.get("vix")
    if vix:
        items.append(f"India VIX ended the week at <b>{vix['last']:.2f}</b> ({_pct(vix['change'], 1)}).")
    if not items:
        return ""
    lis = "".join(f'<li style="margin:0 0 8px">{i}</li>' for i in items)
    return f'<h3 style="margin:28px 0 8px;font-size:15px;color:{INK}">By the numbers</h3><ul style="margin:0;padding-left:20px;color:{INK};font-size:14px;line-height:1.55">{lis}</ul>'


def _events(n: dict) -> str:
    ev = n.get("next_week") or []
    if not ev:
        return ""
    rows = []
    for e in ev:
        day = dt.date.fromisoformat(e["date"]).strftime("%a %d %b")
        where = f' <span style="color:{MUTED}">({escape(e["country"])})</span>' if e.get("country") else ""
        rows.append(
            f'<tr><td valign="top" style="padding:6px 12px 6px 0;color:{MUTED};white-space:nowrap">{day}</td>'
            f'<td style="padding:6px 0;color:{INK}">{escape(e["title"])}{where}</td></tr>'
        )
    rows = "".join(rows)
    return f'<h3 style="margin:28px 0 6px;font-size:15px;color:{INK}">Coming up next week</h3><table role="presentation" cellpadding="0" cellspacing="0" style="font-size:14px">{rows}</table>'


def render(subject: str, body_html: str, numbers: dict, unsubscribe_url: str) -> tuple[str, str]:
    week = dt.date.fromisoformat(numbers["as_of"]).strftime("%d %b %Y") if numbers.get("as_of") else ""
    numbers_html = (
        _table("India this week", numbers.get("india") or [])
        + _table("Sectors, best to worst", numbers.get("sectors") or [])
        + _table("World markets this week", numbers.get("global") or [])
        + _table("Oil, gold, rupee and bonds", numbers.get("assets") or [])
        + _quant(numbers)
        + _events(numbers)
    )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(subject)}</title></head>
<body style="margin:0;padding:0;background:#f2f4f7">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f2f4f7"><tr><td align="center" style="padding:24px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:600px;background:#ffffff;border-radius:12px;font-family:{FONT}">
<tr><td style="padding:28px 28px 0">
  <table role="presentation" cellpadding="0" cellspacing="0"><tr>
    <td><img src="{LOGO}" width="36" height="36" alt="" style="display:block;border-radius:8px"></td>
    <td style="padding-left:10px;font-size:17px;font-weight:700;color:{INK}">QuantOS Brief</td>
    <td style="padding-left:10px;font-size:13px;color:{MUTED}">{week}</td>
  </tr></table>
</td></tr>
<tr><td style="padding:8px 28px 4px;font-size:15px;line-height:1.6;color:{INK}">
  <div style="color:{INK}">{body_html}</div>
  {numbers_html}
  <p style="margin:32px 0 0"><a href="{SITE}today/" style="display:inline-block;background:{GOLD};color:#ffffff;text-decoration:none;font-weight:600;padding:11px 18px;border-radius:999px">Open today's brief on QuantOS</a></p>
</td></tr>
<tr><td style="padding:28px;font-size:12px;line-height:1.6;color:{MUTED};border-top:1px solid {LINE}">
  Measurements, not predictions. This is analysis and education, not investment advice.<br>
  You're getting this because you signed up on <a href="{SITE}" style="color:{MUTED}">QuantOS</a>.
  <a href="{escape(unsubscribe_url)}" style="color:{MUTED}">Unsubscribe in one click</a>.
</td></tr>
</table></td></tr></table></body></html>"""
    text = _plain(subject, body_html, numbers, unsubscribe_url)
    return html, text


def _plain(subject: str, body_html: str, numbers: dict, unsubscribe_url: str) -> str:
    import re

    body = re.sub(r"<(br|/p|/h[23]|/li)>", "\n", body_html)
    body = re.sub(r"<li>", "- ", body)
    body = re.sub(r"<[^>]+>", "", body)
    lines = [f"QuantOS Brief: {subject}", "", body.strip(), ""]
    for title, key in (("India this week", "india"), ("World markets this week", "global"), ("Oil, gold, rupee and bonds", "assets")):
        rows = numbers.get(key) or []
        if rows:
            lines.append(title)
            lines += [f"  {r['name']}: {_level(r['last'])} ({_move(r)[0]})" for r in rows]
            lines.append("")
    lines += [f"Open today's brief: {SITE}today/", "", "Analysis and education, not investment advice.", f"Unsubscribe: {unsubscribe_url}"]
    return "\n".join(lines)
