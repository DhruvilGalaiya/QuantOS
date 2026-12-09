# QuantOS Weekly email

Visitors sign up on the site, the address goes straight into a Google Sheet, and every Sunday 09:00 IST GitHub
Actions sends the issue the owner wrote in a Google Doc, with a numbers table added automatically.

- `apps-script/Code.gs`: the Google side (sign-ups, unsubscribes, serving the issue). Runs in the dedicated
  QuantOS Gmail account, bound to the "QuantOS Weekly subscribers" Sheet.

## One-time setup (in the dedicated Gmail account)

1. Google Sheets → new blank sheet → name it **QuantOS Weekly subscribers**.
2. Extensions → Apps Script → delete the sample code → paste all of `apps-script/Code.gs` → Save.
3. Pick **setup** in the function menu → Run → allow the permissions it asks for.
   The log prints the issue Doc link and the `NEWSLETTER_TOKEN` value (keep it for GitHub secrets).
4. Deploy → New deployment → type **Web app** → Execute as **Me**, Who has access **Anyone** → Deploy.
   Copy the Web app URL (ends in `/exec`).

After editing `Code.gs` later: Deploy → Manage deployments → edit → Version: New version (the URL stays the same).

## Every week

Write the issue in the Doc **QuantOS Weekly – next issue**: first line = subject, then your headlines and notes
(headings, bold, links and bullet lists come through). A preview reaches you Saturday 18:00 IST; Sunday 09:00 it goes
to everyone, then the Doc is archived to the "sent issues" folder and cleared. An empty or unchanged Doc is not sent.
