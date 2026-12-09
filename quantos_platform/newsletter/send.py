"""
Send the QuantOS Brief.

    python -m quantos_platform.newsletter.send preview   # owner only, "[Preview]" subject (Saturday 18:00 IST)
    python -m quantos_platform.newsletter.send test      # owner only, any time (manual button)
    python -m quantos_platform.newsletter.send send      # every active subscriber (Sunday 09:00 IST)
    python -m quantos_platform.newsletter.send render    # write the email to newsletter_preview.html, send nothing
    python -m quantos_platform.newsletter.send test --to you@example.com   # one email exactly as a subscriber sees it

Env: NEWSLETTER_API_URL, NEWSLETTER_TOKEN (Apps Script web app + its key), GMAIL_USER, GMAIL_APP_PASSWORD.
Guards: an empty or placeholder Doc, or one already sent, is never sent to subscribers; the Saturday preview reminds the owner.
Email addresses are never printed.
"""

from __future__ import annotations

import json
import os
import smtplib
import sys
import time
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from pathlib import Path
from urllib.parse import urlencode

import requests

from quantos_platform.newsletter import numbers as numbers_mod
from quantos_platform.newsletter.render import render

SENDER_NAME = "QuantOS Brief"
PLACEHOLDER = "Subject line goes here"
PAUSE_S = 1.0  # between messages; well inside Gmail's sending limits


def api(action: str, **extra) -> dict:
    url, key = os.environ["NEWSLETTER_API_URL"], os.environ["NEWSLETTER_TOKEN"]
    r = requests.post(url, data=json.dumps({"action": action, "key": key, **extra}), headers={"Content-Type": "text/plain"}, timeout=60)
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"newsletter API refused {action!r}: {data.get('error')}")
    return data


def unsubscribe_url(token: str) -> str:
    return f"{os.environ['NEWSLETTER_API_URL']}?{urlencode({'a': 'unsub', 't': token})}"


def is_blank(issue: dict) -> bool:
    subject = (issue.get("subject") or "").strip()
    return not subject or subject == PLACEHOLDER or not (issue.get("html") or "").strip()


def build_message(sender: str, to: str, subject: str, html: str, text: str, unsub: str | None) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = formataddr((SENDER_NAME, sender))
    msg["To"] = to
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain=sender.split("@")[-1])
    if unsub:
        # lets Gmail and Apple Mail show their own "Unsubscribe" button next to the sender
        msg["List-Unsubscribe"] = f"<{unsub}>, <mailto:{sender}?subject=unsubscribe>"
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    return msg


def deliver(messages: list[EmailMessage], smtp_factory=None) -> tuple[int, int]:
    """Send each message on one Gmail connection. Returns (sent, failed); one bad address never stops the rest."""
    user, password = os.environ["GMAIL_USER"], os.environ["GMAIL_APP_PASSWORD"].replace(" ", "")  # Google shows it in groups of 4
    factory = smtp_factory or (lambda: smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60))
    sent = failed = 0
    with factory() as smtp:
        smtp.login(user, password)
        for i, m in enumerate(messages):
            try:
                smtp.send_message(m)
                sent += 1
            except smtplib.SMTPException as exc:
                failed += 1
                print(f"message {i + 1}: not delivered ({type(exc).__name__})")
            if i + 1 < len(messages):
                time.sleep(PAUSE_S)
    return sent, failed


def run(mode: str, smtp_factory=None, to: str | None = None) -> int:
    issue = api("issue")
    owner = os.environ.get("GMAIL_USER", "")
    nums = numbers_mod.build()

    if mode == "render":
        html, _ = render(issue.get("subject") or PLACEHOLDER, issue.get("html") or "", nums, "#unsubscribe")
        Path("newsletter_preview.html").write_text(html)
        print(f"wrote newsletter_preview.html ({len(issue.get('subscribers', []))} active subscribers)")
        return 0

    if mode == "test" and is_blank(issue):  # plumbing check: still send, with a stand-in body
        issue = {**issue, "subject": "Test run", "html": "<p>Test run</p>"}

    if mode == "test" and to:  # one email to one address, looking exactly like a subscriber's (nothing archived)
        html, text = render(issue["subject"], issue["html"], nums, "#unsubscribe-test")
        sent, _ = deliver([build_message(owner, to, issue["subject"], html, text, None)], smtp_factory)
        print("Test email sent." if sent else "Test email NOT sent.")
        return 0 if sent else 1

    if is_blank(issue) or (mode == "send" and issue.get("hash") == issue.get("last_sent_hash")):
        why = "is empty" if is_blank(issue) else "was already sent"
        print(f"This week's issue {why}; nothing goes to subscribers.")
        # Only the Saturday preview reminds the owner. Sunday runs stay quiet: the backup runs (GitHub can start a
        # scheduled job hours late) then see "already sent" or the cleared Doc and simply do nothing.
        if mode == "preview":
            note = render("Reminder: write this week's QuantOS Brief", f"<p>The issue Doc {why}, so nothing was sent to subscribers.</p>"
                          "<p>Write the subject on the first line and your notes below it. The numbers are added automatically.</p>", nums, "#")
            deliver([build_message(owner, owner, "Reminder: this week's QuantOS Brief " + ("is empty" if is_blank(issue) else "was already sent"), *note, None)], smtp_factory)
        return 0

    subject = issue["subject"]
    if mode in ("preview", "test"):
        html, text = render(subject, issue["html"], nums, "#unsubscribe-preview")
        n = len(issue.get("subscribers", []))
        deliver([build_message(owner, owner, f"[Preview, goes to {n} subscriber{'s' if n != 1 else ''}] {subject}", html, text, None)], smtp_factory)
        print(f"Preview sent to the owner. Active subscribers: {n}.")
        return 0

    messages = []
    for s in issue.get("subscribers", []):
        unsub = unsubscribe_url(s["token"])
        html, text = render(subject, issue["html"], nums, unsub)
        messages.append(build_message(owner, s["email"], subject, html, text, unsub))
    if not messages:
        print("No active subscribers yet; nothing sent.")
        return 0
    sent, failed = deliver(messages, smtp_factory)
    print(f"Sent {sent} of {len(messages)} ({failed} failed).")
    if sent:
        api("sent", hash=issue["hash"])  # archive the Doc and clear it for next week
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    mode = args[0] if args else "render"
    to = args[args.index("--to") + 1] if "--to" in args[:-1] else None
    if mode not in ("preview", "test", "send", "render") or (to and mode != "test"):
        print(__doc__)
        return 2
    return run(mode, to=to)


if __name__ == "__main__":
    raise SystemExit(main())
