"""Alert notifications.

Demo mode (default): every alert message is shown in the app and appended to outbox/alerts_outbox.jsonl
(and a readable outbox/alerts_outbox.txt). Real delivery happens ONLY if the user configures
.streamlit/secrets.toml locally (never committed):

    [slack]
    webhook_url = "https://hooks.slack.com/services/..."

    [smtp]
    host = "smtp.example.com"   port = 587   user = "..."   password = "..."   to = "team@example.com"
"""
import json
import os
import smtplib
import urllib.request
from datetime import datetime
from email.mime.text import MIMEText

OUTBOX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outbox")


def build_message(unit, cycle, prob, rul_low, rul_high, reason):
    subject = f"🔴 מנוע {unit} — התרעת תחזוקה"
    body = (f"{subject}\n"
            f"חריגה צפויה בתוך כ-{rul_low} עד {rul_high} מחזורים (הסתברות לכשל בתוך 30 מחזורים: {prob:.2f}).\n"
            f"בגלל: {reason}.\n"
            f"נפתחה במחזור {cycle}. ההתרעה תישאר פתוחה עד שתאושר בממשק.\n"
            f"פעולה: לאשר בממשק ולפתוח הזמנת עבודה.")
    return subject, body


def send(unit, cycle, prob, rul_low, rul_high, reason, secrets=None):
    subject, body = build_message(unit, cycle, prob, rul_low, rul_high, reason)
    os.makedirs(OUTBOX, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "unit": unit, "cycle": cycle, "prob": round(prob, 4),
           "rul_low": rul_low, "rul_high": rul_high, "subject": subject, "body": body, "delivered": []}
    secrets = secrets or {}
    try:
        if "slack" in secrets and secrets["slack"].get("webhook_url"):
            req = urllib.request.Request(secrets["slack"]["webhook_url"], data=json.dumps({"text": body}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10); rec["delivered"].append("slack")
        if "smtp" in secrets and secrets["smtp"].get("host"):
            s = secrets["smtp"]; msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"], msg["From"], msg["To"] = subject, s["user"], s["to"]
            with smtplib.SMTP(s["host"], int(s.get("port", 587)), timeout=15) as srv:
                srv.starttls(); srv.login(s["user"], s["password"]); srv.send_message(msg)
            rec["delivered"].append("email")
    except Exception as e:  # delivery problems must never stop the dashboard
        rec["error"] = str(e)
    with open(os.path.join(OUTBOX, "alerts_outbox.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(OUTBOX, "alerts_outbox.txt"), "a", encoding="utf-8") as f:
        f.write(body + "\n" + "-" * 60 + "\n")
    return rec


def read_outbox(n=50):
    p = os.path.join(OUTBOX, "alerts_outbox.jsonl")
    if not os.path.exists(p):
        return []
    lines = open(p, encoding="utf-8").read().strip().splitlines()
    return [json.loads(l) for l in lines[-n:]][::-1]


def clear_outbox():
    for fn in ("alerts_outbox.jsonl", "alerts_outbox.txt"):
        p = os.path.join(OUTBOX, fn)
        if os.path.exists(p):
            os.remove(p)
