"""Alert notifications — Slack (main channel).

Demo mode (default): every alert message is shown in the app and appended to outbox/alerts_outbox.jsonl
(and a readable outbox/alerts_outbox.txt). Real delivery happens ONLY if the user configures
.streamlit/secrets.toml locally (never committed):

    [slack]
    webhook_url = "https://hooks.slack.com/services/..."   # Slack Incoming Webhook

An optional [smtp] section (e-mail) is still supported as a secondary channel; see secrets.toml.example.
"""
import json
import os
import smtplib
import urllib.request
from datetime import datetime
from email.mime.text import MIMEText

from core.i18n import t

OUTBOX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outbox")


def set_outbox(path):
    """Use another outbox folder for this visitor (kept in the visitor's session, not shared)."""
    import streamlit as st
    st.session_state["_outbox"] = path


def outbox():
    from core.i18n import session_get
    return session_get("_outbox") or OUTBOX

CHANNEL_HE = {"slack": "Slack", "email": "מייל"}


def channel_name(c):
    return {"slack": "Slack", "email": t("מייל", "e-mail")}.get(c, c)


def build_message(unit, cycle, prob, rul_low, rul_high, reason):
    if t("he", "en") == "en":
        subject = f"🔴 Engine {unit} — maintenance alert"
        body = (f"{subject}\n"
                f"Expected failure in about {rul_low} to {rul_high} cycles (probability of failure within 30 cycles: {prob:.2f}).\n"
                f"Because of: {reason}.\n"
                f"Opened at cycle {cycle}. The alert stays open until it is acknowledged in the dashboard.\n"
                f"Action: acknowledge in the dashboard and open a work order.")
        return subject, body
    subject = f"🔴 מנוע {unit} — התרעת תחזוקה"
    body = (f"{subject}\n"
            f"חריגה צפויה בתוך כ-{rul_low} עד {rul_high} מחזורים (הסתברות לכשל בתוך 30 מחזורים: {prob:.2f}).\n"
            f"בגלל: {reason}.\n"
            f"נפתחה במחזור {cycle}. ההתרעה תישאר פתוחה עד שתאושר בממשק.\n"
            f"פעולה: לאשר בממשק ולפתוח הזמנת עבודה.")
    return subject, body


def slack_payload(unit, cycle, prob, rul_low, rul_high, reason, subject, body):
    """Readable Slack message (Block Kit). `text` is the fallback shown in notifications."""
    return {
        "text": body,
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": subject, "emoji": True}},
            {"type": "section", "fields": [
                {"type": "mrkdwn", "text": t("*הסתברות לכשל בתוך 30 מחזורים:*", "*Probability of failure within 30 cycles:*") + f"\n{prob:.2f}"},
                {"type": "mrkdwn", "text": t("*זמן משוער שנותר (RUL):*", "*Estimated remaining life (RUL):*")
                 + "\n" + t(f"{rul_low} עד {rul_high} מחזורים", f"{rul_low} to {rul_high} cycles")},
                {"type": "mrkdwn", "text": t("*נפתחה במחזור:*", "*Opened at cycle:*") + f"\n{cycle}"},
                {"type": "mrkdwn", "text": t("*מצב:*\nפתוחה — ממתינה לאישור", "*Status:*\nOpen — waiting for acknowledgement")},
            ]},
            {"type": "section", "text": {"type": "mrkdwn", "text": t("*למה?* ", "*Why?* ") + f"{reason}."}},
            {"type": "context", "elements": [{"type": "mrkdwn",
                "text": t("פעולה: לאשר בממשק ולפתוח הזמנת עבודה. ההתרעה תישאר פתוחה עד שתאושר (Latch).",
                          "Action: acknowledge in the dashboard and open a work order. The alert stays open until acknowledged (latch).")}]},
        ],
    }


def configured(secrets):
    secrets = secrets or {}
    out = []
    if secrets.get("slack", {}).get("webhook_url"):
        out.append("slack")
    if secrets.get("smtp", {}).get("host"):
        out.append("email")
    return out


def send(unit, cycle, prob, rul_low, rul_high, reason, secrets=None):
    subject, body = build_message(unit, cycle, prob, rul_low, rul_high, reason)
    box = outbox(); os.makedirs(box, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "unit": unit, "cycle": cycle, "prob": round(prob, 4),
           "rul_low": rul_low, "rul_high": rul_high, "subject": subject, "body": body, "delivered": [], "errors": {}}
    secrets = secrets or {}
    channels = configured(secrets)
    # each channel separately: a failure in one never blocks the other, and never stops the dashboard
    if "slack" in channels:
        try:
            payload = slack_payload(unit, cycle, prob, rul_low, rul_high, reason, subject, body)
            req = urllib.request.Request(secrets["slack"]["webhook_url"], data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    raise RuntimeError(t(f"Slack החזיר קוד {resp.status}", f"Slack returned status {resp.status}"))
            rec["delivered"].append("slack")
        except Exception as e:
            rec["errors"]["slack"] = str(e)
    if "email" in channels:
        try:
            s = secrets["smtp"]; msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"], msg["From"], msg["To"] = subject, s["user"], s["to"]
            with smtplib.SMTP(s["host"], int(s.get("port", 587)), timeout=15) as srv:
                srv.starttls(); srv.login(s["user"], s["password"]); srv.send_message(msg)
            rec["delivered"].append("email")
        except Exception as e:
            rec["errors"]["email"] = str(e)
    if not rec["errors"]:
        del rec["errors"]
    with open(os.path.join(box, "alerts_outbox.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(box, "alerts_outbox.txt"), "a", encoding="utf-8") as f:
        f.write(body + "\n" + "-" * 60 + "\n")
    return rec


def delivered_he(rec):
    return ", ".join(channel_name(c) for c in rec.get("delivered", [])) or t("תיבת יוצא מקומית בלבד", "local outbox only")


def read_outbox(n=50):
    p = os.path.join(outbox(), "alerts_outbox.jsonl")
    if not os.path.exists(p):
        return []
    lines = open(p, encoding="utf-8").read().strip().splitlines()
    return [json.loads(l) for l in lines[-n:]][::-1]


def clear_outbox():
    for fn in ("alerts_outbox.jsonl", "alerts_outbox.txt"):
        p = os.path.join(outbox(), fn)
        if os.path.exists(p):
            os.remove(p)
