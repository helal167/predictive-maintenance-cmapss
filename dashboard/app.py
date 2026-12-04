"""מערכת תחזוקה חזויה — Dashboard (Streamlit). הפעלה:  streamlit run app.py"""
import json
import os
import tempfile
import time
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import notify, state
from core.i18n import t
from core.pipeline import (ACTIVE, ALERT_THR, MODELS, Models, feature_label, load_test_set, read_cmapss, rul_band)

# Interface language: English (default) or Hebrew. A link with ?lang=he opens the Hebrew version.
if "lang" not in st.session_state:
    st.session_state.lang = "he" if st.query_params.get("lang") == "he" else "en"
EN = st.session_state.lang == "en"
DIR, ALIGN = ("ltr", "left") if EN else ("rtl", "right")

st.set_page_config(page_title=t("תחזוקה חזויה — צי מנועים", "Predictive maintenance — engine fleet"), page_icon="🛠️", layout="wide")

# On the web (Streamlit Community Cloud) every visitor gets a private alert log and outbox. With one shared log,
# two open tabs advanced and reset each other's replay, and pop-ups appeared and vanished.
# Locally the log stays in dashboard/state/ and survives restarts.
if os.path.isdir("/mount/src"):
    _sid = st.session_state.setdefault("sid", uuid.uuid4().hex[:12])
    _base = os.path.join(tempfile.gettempdir(), "pm_sessions", _sid)
    state.set_db(os.path.join(_base, "alerts.db")); notify.set_outbox(os.path.join(_base, "outbox"))

# ── text direction (LTR for English, RTL for Hebrew) + visual style ──
st.markdown(("""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] { direction: __DIR__; }
[data-testid="stAppViewContainer"] * { text-align: __ALIGN__; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { direction: __DIR__; }
.js-plotly-plot, .js-plotly-plot * { direction: ltr !important; text-align: left; }
.js-plotly-plot svg text { direction: ltr !important; unicode-bidi: plaintext; }
.fleet { display:grid; grid-template-columns:repeat(auto-fill,minmax(112px,1fr)); gap:8px; }
.eng { border-radius:8px; padding:7px 9px; font-size:13px; border:1px solid #e5e7eb; line-height:1.35; }
.eng b { font-size:15px; display:block; }
.alert { background:#fee2e2; border-color:#fca5a5; } .watch { background:#fef9c3; border-color:#fde047; }
.ok { background:#dcfce7; border-color:#bbf7d0; } .done { background:#f3f4f6; color:#6b7280; }
.tag { padding:2px 8px; border-radius:99px; font-size:12px; font-weight:700; }
.tag.a { background:#fee2e2; color:#b91c1c; } .tag.w { background:#fef9c3; color:#a16207; }
.msg { background:#f8fafc; border:1px dashed #94a3b8; border-radius:8px; padding:10px 12px; white-space:pre-line; line-height:1.55; }
.warn { background:#fffbeb; color:#92400e; border-radius:6px; padding:6px 10px; font-size:13px; }
.big { font-size:34px; font-weight:800; color:#b91c1c; }
/* while the page refreshes (every click, every replay step), Streamlit fades the old content to 33% —
   seen as the whole screen blinking. Keep it fully visible; the new content simply replaces it. */
[data-stale="true"] { opacity:1 !important; transition:none !important; }
/* speed slider numbers: 20 on the left and 1 on the right, in both languages (in Hebrew this is the default; in English it was asked for) */
[data-testid="stSliderTickBar"] { direction: rtl; }
.pm-backdrop { position:fixed; inset:0; background:rgba(15,23,42,.45); z-index:999990; }
.st-key-alertpopup { position:fixed; top:6vh; left:50%; transform:translateX(-50%); width:min(780px,94vw);
  max-height:86vh; overflow:auto; background:#fff; border-radius:14px; padding:18px 22px; z-index:999991;
  box-shadow:0 20px 60px rgba(0,0,0,.35); direction:__DIR__; }
</style>""").replace("__DIR__", DIR).replace("__ALIGN__", ALIGN), unsafe_allow_html=True)

RED, YEL, GRN, GRY, TEAL = "#dc2626", "#ca8a04", "#16a34a", "#6b7280", "#0f766e"


# ── cached models and the replay data (scoring only — no training) ──
@st.cache_resource(show_spinner="Loading the frozen models…")
def get_models():
    return Models()


@st.cache_data(show_spinner="Scoring all replay cycles…")
def replay_data():
    M = get_models()
    te = load_test_set()
    sc, X = M.score_all(te.drop(columns=["RUL_true"]))
    sc = sc.merge(te[["unit_id", "time_cycle", "RUL_true"] + ACTIVE], on=["unit_id", "time_cycle"])
    band = sc["rul_pred"].apply(rul_band)
    sc["rul_low"] = [int(b[0]) for b in band]
    sc["rul_high"] = [int(b[1]) for b in band]
    return sc, X


M = get_models()
WATCH_THR = json.load(open(os.path.join(MODELS, "watch_threshold.json")))["watch_threshold"]
SC, XALL = replay_data()
SHAP = M.shap_values(XALL)
MAXC = int(SC["time_cycle"].max())
FIRST_ALERT = int(SC.loc[SC["prob"] >= ALERT_THR, "time_cycle"].min())   # first cycle where any engine crosses the frozen threshold
DEMO_START = max(1, FIRST_ALERT - 8)                                      # demo starts a few cycles before it


def html_bars(labels, values):
    """RTL-friendly horizontal bars: label, bar (red = towards alert, blue = away), value."""
    mx = max(1e-9, float(np.max(np.abs(values))))
    rows = []
    for lab, v in zip(labels, values):
        w = int(round(100 * abs(v) / mx)); col = RED if v > 0 else "#60a5fa"
        rows.append(f"<div style='display:grid;grid-template-columns:46% 1fr 56px;gap:8px;align-items:center;margin:5px 0;font-size:13px'>"
                    f"<span>{lab}</span><span style='background:#f1f5f9;border-radius:4px;height:14px'>"
                    f"<i style='display:block;height:14px;width:{w}%;background:{col};border-radius:4px'></i></span>"
                    f"<span style='direction:ltr;text-align:{"right" if EN else "left"}'>{v:+.2f}</span></div>")
    return "".join(rows)


def html_table(df):
    """Native RTL HTML table in a scrollable box."""
    return ("<div style='max-height:420px;overflow:auto;border:1px solid #e5e7eb;border-radius:8px'>"
            + df.to_html(index=False, escape=True, border=0).replace('<table class="dataframe">', "<table style='width:100%;border-collapse:collapse;font-size:13px'>")
            .replace("<th>", "<th style='position:sticky;top:0;background:#f8fafc;padding:6px 8px;border-bottom:1px solid #e5e7eb;text-align:" + ALIGN + "'>")
            .replace("<td>", "<td style='padding:5px 8px;border-bottom:1px solid #f1f5f9'>") + "</div>")


def log_view(df):
    """Alert log in the interface language (texts are rebuilt in that language, whatever language they were saved in)."""
    v = df.copy()
    v["level"] = v["level"].map({"alert": t("התרעה", "Alert"), "watch": t("מעקב", "Watch")})
    v["status"] = v["status"].map({"open": t("פתוחה", "Open"), "acked": t("אושרה", "Acknowledged"), "closed": t("נסגרה", "Closed")})
    v["close_reason"] = v["close_reason"].map({"handled": t("טופל", "Handled"), "false_alarm": t("התרעת שווא", "False alarm"),
                                               "checked": t("נבדק", "Checked"), "upgraded": t("שודרגה להתרעה", "Upgraded to alert")})
    v["feedback"] = v["feedback"].map({"correct": t("נכונה", "Correct"), "wrong": t("שגויה", "Wrong")})
    v["rul"] = v["rul_low"].astype(int).astype(str) + t(" עד ", " to ") + v["rul_high"].astype(int).astype(str)
    v["acked_by"] = v["acked_by"].map(who_label)
    v["reason"] = [reason_text(int(u), int(c)) for u, c in zip(v["unit_id"], v["opened_cycle"])]
    if "opened_at" not in v:
        v["opened_at"] = None
    cols = [("unit_id", t("מנוע", "Engine")), ("level", t("רמה", "Level")), ("opened_cycle", t("נפתחה במחזור", "Opened at cycle")),
            ("opened_at", t("נפתחה בשעה", "Opened at")), ("opened_prob", t("ציון", "Score")), ("rul", t("RUL משוער", "Estimated RUL")),
            ("status", t("סטטוס", "Status")), ("acked_by", t("אושר ע\"י", "Acknowledged by")), ("acked_at", t("מתי", "When")),
            ("close_reason", t("סיבת סגירה", "Close reason")), ("feedback", t("משוב", "Feedback")), ("note", t("נימוק", "Note")),
            ("flaps", t("הבהובים שנחסמו", "Blocked flaps")), ("reason", t("למה", "Why"))]
    v = v[[c for c, _ in cols]].rename(columns=dict(cols)).fillna("")
    sc, wh, op = t("ציון", "Score"), t("מתי", "When"), t("נפתחה בשעה", "Opened at")
    v[sc] = v[sc].map(lambda x: f"{x:.3f}" if x != "" else "")
    v[wh] = v[wh].map(lambda x: x[5:16] if x else "")
    v[op] = v[op].map(lambda x: x[5:16] if x else "")
    return v


TECH = "טכנאי/ת משמרת"   # stored in the log as the acknowledging user; shown in the interface language


def who_label(w):
    return t(TECH, "Shift technician") if w == TECH else (w or "")


def secrets_dict():
    try:
        return {k: dict(v) for k, v in st.secrets.items()}
    except Exception:
        return {}


def explain(idx, top=3):
    """Top contributors (exact linear SHAP) for row index idx -> list of (label, value, shap)."""
    s = SHAP[idx]; order = np.argsort(-s)[:top]
    return [(feature_label(M.fc[j]), XALL[idx, j], s[j]) for j in order if s[j] > 0]


def reason_text(unit, cycle):
    m = SC.index[(SC["unit_id"] == unit) & (SC["time_cycle"] == cycle)]
    if len(m) == 0:
        return ""
    parts = [lab for lab, _, _ in explain(m[0], 2)]
    if not parts:
        return t("שינוי כללי בדפוס החיישנים", "general change in the sensor pattern")
    return t("חריגה ב" + " וב".join(parts), "deviation in " + " and ".join(parts))


def on_new_alert(unit, cycle, prob, lo, hi, reason):
    rec = notify.send(unit, cycle, prob, lo, hi, reason, secrets_dict())
    st.session_state.setdefault("toasts", []).append(t(f"🔴 התרעה חדשה: מנוע {unit} (מחזור {cycle})", f"🔴 New alert: engine {unit} (cycle {cycle})")
                                                     + (t(" — נשלח ל-", " — sent to ") + notify.delivered_he(rec) if rec["delivered"] else ""))
    st.session_state.setdefault("popup", []).append(dict(unit=unit, cycle=cycle, prob=prob, lo=lo, hi=hi, sent=list(rec["delivered"])))
    # a new alert pauses the replay and opens a pop-up, so it cannot be missed
    st.session_state.playing = False; st.session_state.demo = False


def clear_popup():
    st.session_state.popup = []


# The pop-up is our own fixed window over a dimmed page (CSS on the keyed container), not st.dialog:
# once an st.dialog has been shown, it flashes open and closed on every later rerun, i.e. many times a
# second while the replay plays. This window exists only while alerts are waiting in session_state, and
# the replay stays paused until one of its buttons is used.
# To keep it from jumping when a button is pressed: the buttons use callbacks (one page run per click,
# no st.rerun), the window has the same layout before and after acknowledging (buttons are disabled,
# not removed), and it always sits in the same slot of the page (see POPUP_SLOT below).
def _open_alert(unit):
    a = state.active().get(unit)
    return a if a and a["level"] == "alert" and a["status"] == "open" else None


def _ack(units):
    for u in units:
        a = _open_alert(u)
        if a:
            state.acknowledge(a["id"], TECH)


def _resume():
    clear_popup(); st.session_state.playing = True


def alert_popup(items):
    """One card per new alert, each with its own acknowledge button; 'acknowledge all' when there are several."""
    st.markdown("<div class='pm-backdrop'></div>", unsafe_allow_html=True)
    with st.container(key="alertpopup"):
        st.markdown("<div style='font-size:24px;font-weight:800;margin-bottom:8px'>" + t("🔴 התרעת תחזוקה חדשה", "🔴 New maintenance alert")
                    + "</div>", unsafe_allow_html=True)
        if len(items) > 1:
            st.markdown(t(f"**נפתחו {len(items)} התרעות חדשות.** אפשר לאשר כל אחת בנפרד, או את כולן יחד.",
                          f"**{len(items)} new alerts opened.** Acknowledge each one separately, or all at once."))
        n_open = 0
        for it in items:
            pending = _open_alert(it["unit"]) is not None
            n_open += pending
            border, bg = ("#dc2626", "#fee2e2") if pending else ("#16a34a", "#f0fdf4")
            st.markdown(f"<div style='background:{bg};border:2px solid {border};border-radius:10px;padding:10px 16px;margin-bottom:6px'>"
                        f"<div style='font-size:24px;font-weight:800;color:#b91c1c'>{t('מנוע', 'Engine')} {it['unit']}</div>"
                        f"<div style='font-size:15px;line-height:1.65'>"
                        + t(f"הסתברות לכשל בתוך 30 מחזורים: <b>{it['prob']:.2f}</b> · זמן משוער שנותר: <b>{it['lo']} עד {it['hi']} מחזורים</b> · "
                            f"נפתחה במחזור {it['cycle']}<br>למה: ",
                            f"Probability of failure within 30 cycles: <b>{it['prob']:.2f}</b> · Estimated remaining life: "
                            f"<b>{it['lo']} to {it['hi']} cycles</b> · Opened at cycle {it['cycle']}<br>Why: ")
                        + f"{reason_text(it['unit'], it['cycle'])}</div></div>", unsafe_allow_html=True)
            st.button(t(f"✔ אשר טיפול — מנוע {it['unit']}", f"✔ Acknowledge — engine {it['unit']}") if pending
                      else t(f"✔ אושר טיפול — מנוע {it['unit']}", f"✔ Acknowledged — engine {it['unit']}"),
                      key=f"pop_ack{it['unit']}", type="primary" if pending else "secondary", disabled=not pending,
                      on_click=_ack, args=([it["unit"]],))
        sent = sorted({c for it in items for c in (it.get("sent") or [])})
        st.caption((t("ההודעות נשלחו גם ל-", "The messages were also sent to ") + ", ".join(map(notify.channel_name, sent)) + ". " if sent else "")
                   + t("ההשמעה נעצרה. התרעה נשארת פתוחה עד אישור.", "The replay is paused. An alert stays open until acknowledged."))
        c = st.columns(3)
        if len(items) > 1:
            c[0].button(t(f"✔ אשר הכל ({n_open})", f"✔ Acknowledge all ({n_open})") if n_open
                        else t("✔ כל ההתרעות אושרו", "✔ All alerts acknowledged"), key="pop_ackall",
                        type="primary" if n_open else "secondary", disabled=not n_open, use_container_width=True,
                        on_click=_ack, args=([it["unit"] for it in items],))
        c[1].button(t("▶ המשך השמעה", "▶ Resume replay"), key="pop_resume", use_container_width=True, on_click=_resume)
        c[2].button(t("סגור חלון", "Close window"), key="pop_close", use_container_width=True, on_click=clear_popup)


def start_demo():
    state.reset(); notify.clear_outbox(); clear_popup()
    st.session_state.cycle = DEMO_START; st.session_state.playing = True; st.session_state.demo = True


def advance_to(cycle):
    last = int(state.get_meta("processed_cycle", 0))
    if cycle <= last:
        return
    new = SC[(SC["time_cycle"] > last) & (SC["time_cycle"] <= cycle)].sort_values(["time_cycle", "unit_id"])
    state.process(new.to_dict("records"), WATCH_THR, ALERT_THR, reason_text, on_new_alert)
    state.set_meta("processed_cycle", cycle)


# ── sidebar: replay controls ──
if "cycle" not in st.session_state:
    st.session_state.cycle = int(state.get_meta("processed_cycle", 0)) or 1
    st.session_state.playing = False
def _lang_changed():
    st.query_params["lang"] = st.session_state.lang


with st.sidebar:
    st.radio("Language / שפה", ["en", "he"], format_func={"en": "English", "he": "עברית"}.get, key="lang",
             horizontal=True, on_change=_lang_changed)
    st.header(t("▶ השמעת נתונים", "▶ Data replay"))
    st.caption(t("נתוני 100 מנועי הבדיקה (test_FD001) מוזנים מחזור אחרי מחזור, כאילו בזמן אמת.",
                 "The data of the 100 test engines (test_FD001) is fed cycle by cycle, as if in real time."))
    c1, c2, c3 = st.columns(3)
    if c1.button(t("▶ הפעל", "▶ Play"), use_container_width=True):
        st.session_state.playing = True
    if c2.button(t("⏸ עצור", "⏸ Pause"), use_container_width=True):
        st.session_state.playing = False
    if c3.button("⏭ +1", use_container_width=True):
        st.session_state.cycle = min(MAXC, st.session_state.cycle + 1)
    speed = st.select_slider(t("מהירות (מחזורים לשנייה)", "Speed (cycles per second)"), options=[1, 2, 5, 10, 20], value=5, key="speed")
    j1, j2 = st.columns([2, 1], vertical_alignment="bottom")
    jump = j1.number_input(t("קפיצה קדימה למחזור", "Jump forward to cycle"), 1, MAXC, FIRST_ALERT, key="jump")
    if j2.button(t("קפוץ", "Jump"), use_container_width=True):
        if jump < st.session_state.cycle:
            st.warning(t("אפשר לקפוץ רק קדימה. כדי לחזור אחורה — אפסו את ההדגמה.", "You can only jump forward. To go back, reset the demo."))
        else:
            st.session_state.cycle = int(jump)
    st.metric(t("מחזור נוכחי", "Current cycle"), st.session_state.cycle)
    if st.button(t("↺ איפוס ההדגמה (מוחק יומן והודעות)", "↺ Reset the demo (clears log and messages)")):
        state.reset(); notify.clear_outbox(); st.session_state.cycle = 1; st.session_state.playing = False
        st.session_state.demo = False; clear_popup(); st.rerun()
    st.divider()
    st.caption(t(f"כלל התרעה קפוא: הסתברות ≥ {ALERT_THR} (k=1). סף \"מעקב\": ≥ {WATCH_THR} (נבחר על נתוני פיתוח בלבד).",
                 f"Frozen alert rule: probability ≥ {ALERT_THR} (k=1). \"Watch\" threshold: ≥ {WATCH_THR} (chosen on development data only)."))
    st.caption(t("✅ חתימת התצורה הקפואה אומתה", "✅ Frozen configuration signature verified") if M.config_ok
               else t("⚠ חתימת התצורה לא תואמת!", "⚠ Configuration signature does not match!"))
    chans = notify.configured(secrets_dict())
    st.caption(t("💬 שליחת התרעות ל-Slack: מופעלת", "💬 Slack alerts: on") if "slack" in chans
               else t("💬 מצב הדגמה: Slack לא הוגדר — ההודעות נשמרות בתיבת יוצא מקומית",
                      "💬 Demo mode: Slack is not set up — messages are kept in a local outbox"))

advance_to(st.session_state.cycle)
for msg in st.session_state.pop("toasts", []):
    st.toast(msg)
# The window always takes the same slot of the page, so opening or closing it never shifts the rest of the
# page. When no alert waits, the slot gets an explicit empty element: the replay refreshes the page with
# st.rerun, and in such refreshes Streamlit leaves on screen anything that was simply not drawn again.
if st.session_state.get("popup"):
    st.session_state.playing = False
    with st.container(key="popupslot"):
        alert_popup(list(st.session_state.popup))
else:
    st.empty()

# current view of every engine at the current replay cycle
cur = SC[SC["time_cycle"] <= st.session_state.cycle].sort_values("time_cycle").groupby("unit_id").tail(1).set_index("unit_id")
ACT = state.active()
HIST = pd.DataFrame(state.all_alerts())


def level_of(u):
    a = ACT.get(u)
    if a is None:
        closed = (not HIST.empty) and ((HIST["unit_id"] == u) & (HIST["close_reason"].isin(["handled", "false_alarm", "checked"]))).any()
        return "done" if closed else "ok"
    return a["level"]


st.title(t("🛠️ מערכת תחזוקה חזויה — צי מנועי טורבינה", "🛠️ Predictive maintenance — turbofan engine fleet"))
tab_fleet, tab_engine, tab_log, tab_new, tab_perf = st.tabs(
    [t("מסך צי", "Fleet"), t("מנוע", "Engine"), t("התרעות ויומן", "Alerts & log"),
     t("חיזוי על נתונים חדשים", "Predict on new data"), t("ביצועי המודל", "Model performance")])

# ═════════ Fleet ═════════
with tab_fleet:
    d1, d2 = st.columns([1, 3], vertical_alignment="center")
    if d1.button(t("🎬 הדגמה: הצג התרעה", "🎬 Demo: show an alert"), type="primary", use_container_width=True):
        start_demo(); st.rerun()
    waiting = [a for a in ACT.values() if a["level"] == "alert" and a["status"] == "open"]
    if waiting:
        d2.error(t("🔴 התרעה פעילה: ", "🔴 Active alert: ")
                 + ", ".join(t(f"מנוע {a['unit_id']} (נפתחה במחזור {a['opened_cycle']})", f"engine {a['unit_id']} (opened at cycle {a['opened_cycle']})")
                             for a in waiting)
                 + t(" — ממתינה לאישור טיפול. ההסבר והזמן שנותר — בכרטיס מימין ובלשונית \"מנוע\".",
                     " — waiting for acknowledgement. The explanation and remaining time are in the card on the right and in the \"Engine\" tab."))
    elif st.session_state.get("demo"):
        d2.info(t(f"▶ ההדגמה רצה מהמחזור {DEMO_START}. בעוד כמה שניות מנוע יחצה את סף ההתרעה ({ALERT_THR}).",
                  f"▶ The demo is running from cycle {DEMO_START}. In a few seconds an engine will cross the alert threshold ({ALERT_THR})."))
    elif st.session_state.cycle < FIRST_ALERT and not ACT:
        d2.info(t(f"👈 לחצו על \"הדגמה\" כדי לראות התרעה תוך שניות. בנתוני הבדיקה ההתרעה הראשונה מופיעה במחזור {FIRST_ALERT}, "
                  f"ולכן בהשמעה רגילה ממחזור 1 צריך לחכות.",
                  f"👈 Click \"Demo\" to see an alert within seconds. In the test data the first alert appears at cycle {FIRST_ALERT}, "
                  f"so a normal replay from cycle 1 takes a while."))
    levels = {u: level_of(u) for u in cur.index}
    n_alert = sum(1 for v in levels.values() if v == "alert")
    n_wait = sum(1 for a in ACT.values() if a["level"] == "alert" and a["status"] == "open")
    n_watch = sum(1 for v in levels.values() if v == "watch")
    closed_today = 0 if HIST.empty else int((HIST["status"] == "closed").sum() - (HIST["close_reason"] == "upgraded").sum())
    k = st.columns(5)
    k[0].metric(t("🔴 התרעות פתוחות", "🔴 Open alerts"), n_alert); k[1].metric(t("⏳ ממתינות לאישור", "⏳ Waiting for ack"), n_wait)
    k[2].metric(t("🟡 במעקב", "🟡 Watch"), n_watch); k[3].metric(t("🟢 תקינים", "🟢 Healthy"), sum(1 for v in levels.values() if v == "ok"))
    k[4].metric(t("✔ נסגרו", "✔ Closed"), closed_today)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(t("מצב הצי — ממוין לפי דחיפות", "Fleet status — sorted by urgency"))
        st.caption(t("🔴 התרעה · 🟡 מעקב · 🟢 תקין · ⚪ טופל. התרעה נשארת פתוחה עד אישור (Latch), גם אם הציון יורד.",
                     "🔴 Alert · 🟡 Watch · 🟢 Healthy · ⚪ Handled. An alert stays open until acknowledged (latch), even if the score drops."))
        rank = {"alert": 0, "watch": 1, "done": 2, "ok": 3}
        order = sorted(cur.index, key=lambda u: (rank[levels[u]], -cur.loc[u, "prob"]))
        cards = []
        for u in order:
            r = cur.loc[u]; lv = levels[u]
            extra = ("<br>" + t(f"נותרו {int(r['rul_low'])} עד {int(r['rul_high'])}", f"{int(r['rul_low'])}–{int(r['rul_high'])} left")
                     if lv in ("alert", "watch") else "")
            star = " *" if lv == "alert" and r["prob"] < ALERT_THR else ""
            cards.append(f"<div class='eng {lv}'><b>{t('מנוע', 'Engine')} {u}</b>{t('ציון', 'Score')} {r['prob']:.2f}{star}{extra}</div>")
        st.markdown("<div class='fleet'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
        st.caption(t("* הציון ירד מתחת לסף, אבל ההתרעה נשארת פתוחה עד אישור.",
                     "* The score fell below the threshold, but the alert stays open until acknowledged."))
    with right:
        st.subheader(t("התרעות פתוחות", "Open alerts"))
        opened = sorted(ACT.values(), key=lambda a: (a["level"] != "alert", a["status"] != "open", -a["opened_cycle"]))
        if not opened:
            st.info(t("אין התרעות פתוחות. לחצו על \"🎬 הדגמה: הצג התרעה\" למעלה, או הפעילו את ההשמעה בסרגל הצד.",
                      "No open alerts. Click \"🎬 Demo: show an alert\" above, or start the replay in the sidebar."))
        for a in opened:
            with st.container(border=True):
                tag = (f"<span class='tag a'>{t('התרעה', 'Alert')}</span>" if a["level"] == "alert"
                       else f"<span class='tag w'>{t('מעקב', 'Watch')}</span>")
                st.markdown(f"{tag} **{t('מנוע', 'Engine')} {a['unit_id']}**<br>"
                            + t(f"נפתחה במחזור {a['opened_cycle']}. זמן משוער שנותר: {int(a['rul_low'])} עד {int(a['rul_high'])} מחזורים",
                                f"Opened at cycle {a['opened_cycle']}. Estimated remaining life: {int(a['rul_low'])} to {int(a['rul_high'])} cycles"),
                            unsafe_allow_html=True)
                st.caption(t("למה: ", "Why: ") + reason_text(a["unit_id"], a["opened_cycle"]))
                b = st.columns(3)
                if a["level"] == "alert" and a["status"] == "open":
                    if b[0].button(t("אשר טיפול", "Acknowledge"), key=f"ack{a['id']}", type="primary"):
                        state.acknowledge(a["id"], TECH); st.rerun()
                elif a["level"] == "alert":
                    b[0].caption(t("אושר ע\"י ", "Acknowledged by ") + who_label(a["acked_by"]))
                    if b[1].button(t("סגור — טופל", "Close — handled"), key=f"done{a['id']}"):
                        state.close(a["id"], st.session_state.cycle, "handled", "correct"); st.rerun()
                if a["level"] == "alert":
                    if b[2].button(t("התרעת שווא", "False alarm"), key=f"fa{a['id']}"):
                        st.session_state[f"fa_open{a['id']}"] = True
                    if st.session_state.get(f"fa_open{a['id']}"):
                        note = st.text_input(t("נימוק (חובה)", "Reason (required)"), key=f"note{a['id']}")
                        if st.button(t("שמור כהתרעת שווא", "Save as false alarm"), key=f"fas{a['id']}", disabled=not note):
                            state.close(a["id"], st.session_state.cycle, "false_alarm", "wrong", note); st.rerun()
                else:
                    if b[0].button(t("נבדק", "Checked"), key=f"chk{a['id']}"):
                        state.close(a["id"], st.session_state.cycle, "checked", None); st.rerun()

    # acknowledged engines: when the alert opened and when it was acknowledged
    st.subheader(t("✔ מנועים שאושרו", "✔ Acknowledged engines"))
    acked = HIST[HIST["acked_at"].notna()] if not HIST.empty else HIST
    if acked.empty:
        st.caption(t("עוד לא אושרה אף התרעה.", "No alert has been acknowledged yet."))
    else:
        def hhmm(x):
            return "" if not x else f"{x[11:19]}  ({x[8:10]}/{x[5:7]})"

        def took(a, b):
            if not a or not b:
                return ""
            s = int((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds())
            return t(f"{s // 60} דק' {s % 60} שנ'", f"{s // 60} min {s % 60} s") if s >= 60 else t(f"{s} שנ'", f"{s} s")

        acked = acked.sort_values("acked_at", ascending=False)
        st.markdown(html_table(pd.DataFrame({
            t("מנוע", "Engine"): acked["unit_id"].astype(int),
            t("מחזור ההתרעה", "Alert cycle"): acked["opened_cycle"].astype(int),
            t("שעת ההתרעה", "Alert time"): [hhmm(x) for x in acked["opened_at"].fillna("")],
            t("שעת האישור", "Acknowledged at"): [hhmm(x) for x in acked["acked_at"]],
            t("זמן עד אישור", "Time to acknowledge"): [took(a, b) for a, b in zip(acked["opened_at"].fillna(""), acked["acked_at"])],
            t("אושר ע\"י", "Acknowledged by"): acked["acked_by"].map(who_label),
            t("סטטוס", "Status"): acked["status"].map({"acked": t("אושרה — ממתינה לסגירה", "Acknowledged — waiting to be closed"),
                                                        "closed": t("נסגרה", "Closed")}).fillna(""),
        })), unsafe_allow_html=True)
        st.caption(t("השעות לפי שעון ישראל. \"שעת ההתרעה\" היא הרגע שבו המודל זיהה סיכון לכשל ופתח התרעה; המנוע עצמו עוד לא נכשל.",
                     "Times are Israel time. \"Alert time\" is when the model detected a failure risk and opened an alert; the engine itself has not failed."))

# ═════════ Engine detail ═════════
with tab_engine:
    units = sorted(cur.index, key=lambda u: ({"alert": 0, "watch": 1, "done": 2, "ok": 3}[level_of(u)], u))
    LV = dict(alert=t("התרעה", "Alert"), watch=t("מעקב", "Watch"), done=t("טופל", "Handled"), ok=t("תקין", "Healthy"))
    u = st.selectbox(t("בחרו מנוע", "Choose an engine"), units, format_func=lambda x: f"{t('מנוע', 'Engine')} {x} — {LV[level_of(x)]}")
    eh = SC[(SC["unit_id"] == u) & (SC["time_cycle"] <= st.session_state.cycle)]
    r = eh.iloc[-1]; idx = eh.index[-1]
    a1, a2 = st.columns([1, 1], gap="large")
    with a1:
        st.metric(t("הסתברות לכשל בתוך 30 מחזורים", "Probability of failure within 30 cycles"), f"{r['prob']:.2f}")
        st.markdown(t(f"זמן משוער שנותר (RUL): <span class='big'>{int(r['rul_low'])} עד {int(r['rul_high'])}</span> מחזורים",
                      f"Estimated remaining life (RUL): <span class='big'>{int(r['rul_low'])} to {int(r['rul_high'])}</span> cycles"),
                    unsafe_allow_html=True)
        st.markdown("<div class='warn'>" + t("⚠ ליד הכשל המודל נוטה להעריך יותר זמן ממה שנשאר (בבדיקה: +6.5 מחזורים בממוצע). "
                                             "התייחסו לגבול התחתון.",
                                             "⚠ Near failure the model tends to overestimate the time left (test set: +6.5 cycles on average). "
                                             "Rely on the lower bound.") + "</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eh["time_cycle"], y=eh["prob"], mode="lines", line=dict(color=TEAL, width=3), name=t("ציון", "Score")))
        fig.add_hline(y=ALERT_THR, line=dict(color=RED, dash="dash"), annotation_text=t(f"סף התרעה {ALERT_THR}", f"Alert threshold {ALERT_THR}"))
        fig.add_hline(y=WATCH_THR, line=dict(color=YEL, dash="dash"), annotation_text=t(f"סף מעקב {WATCH_THR}", f"Watch threshold {WATCH_THR}"))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1.02], title=t("הסתברות", "Probability")),
                          xaxis_title=t("מחזור", "Cycle"), showlegend=False, title=t("הציון לאורך זמן", "Score over time"))
        st.plotly_chart(fig, use_container_width=True)
    with a2:
        st.subheader(t("למה? הסבר SHAP למחזור הנוכחי", "Why? SHAP explanation for the current cycle"))
        s = SHAP[idx]; order = np.argsort(-np.abs(s))[:8]
        st.markdown(html_bars([feature_label(M.fc[j]) for j in order], s[order]), unsafe_allow_html=True)
        st.caption(t("אדום = דוחף לכיוון התרעה; כחול = מרחיק מהתרעה. המודל ליניארי, ולכן ערכי SHAP מדויקים: מקדם × (ערך − ממוצע האימון).",
                     "Red = pushes towards an alert; blue = pushes away. The model is linear, so SHAP values are exact: coefficient × (value − training mean)."))
        if r["prob"] >= WATCH_THR:
            _, body = notify.build_message(u, int(r["time_cycle"]), r["prob"], int(r["rul_low"]), int(r["rul_high"]), reason_text(u, int(r["time_cycle"])))
            st.subheader(t("ההודעה שנשלחת", "The message that is sent"))
            st.markdown(f"<div class='msg'>{body}</div>", unsafe_allow_html=True)
    if not HIST.empty and (HIST["unit_id"] == u).any():
        st.subheader(t("היסטוריית התרעות של המנוע", "Alert history of this engine"))
        st.markdown(html_table(log_view(HIST[HIST["unit_id"] == u])), unsafe_allow_html=True)

# ═════════ Alerts log + outbox + feedback ═════════
with tab_log:
    st.subheader(t("יומן התרעות", "Alert log"))
    if HIST.empty:
        st.info(t("היומן ריק.", "The log is empty."))
    else:
        st.markdown(html_table(log_view(HIST)), unsafe_allow_html=True)
        st.download_button(t("⬇ ייצוא היומן (CSV)", "⬇ Export the log (CSV)"), HIST.to_csv(index=False).encode("utf-8-sig"), "alerts_log.csv", "text/csv")
    st.subheader(t("💬 הודעות התרעה שנשלחו (Slack)", "💬 Alert messages sent (Slack)"))
    if st.button(t("שלח הודעת בדיקה ל-Slack", "Send a test message to Slack")):
        rec = notify.send(0, st.session_state.cycle, 0.99, 10, 25, t("הודעת בדיקה מהמערכת", "test message from the system"), secrets_dict())
        if rec["delivered"]:
            st.success(t("הודעת הבדיקה נשלחה ל-", "The test message was sent to ") + notify.delivered_he(rec) + ".")
        if rec.get("errors"):
            for ch, err in rec["errors"].items():
                st.error(t(f"השליחה ל-{notify.channel_name(ch)} נכשלה: {err}", f"Sending to {notify.channel_name(ch)} failed: {err}"))
        if not rec["delivered"] and not rec.get("errors"):
            st.warning(t("Slack לא הוגדר (.streamlit/secrets.toml). ההודעה נשמרה בתיבת היוצא המקומית בלבד.",
                         "Slack is not set up (.streamlit/secrets.toml). The message was kept in the local outbox only."))
    for m in notify.read_outbox(20):
        st.markdown(f"<div class='msg'>{m['body']}<br><small>{m['time']} · {t('נשלח ל:', 'Sent to:')} {notify.delivered_he(m)}</small></div>",
                    unsafe_allow_html=True)
        st.write("")

# ═════════ New data ═════════
with tab_new:
    st.subheader(t("חיזוי על נתונים חדשים", "Predict on new data"))
    mode = st.radio(t("איך מזינים נתונים?", "How do you enter data?"), ["upload", "manual"], horizontal=True,
                    format_func={"upload": t("העלאת קובץ היסטוריה של מנוע", "Upload an engine history file"),
                                 "manual": t("שינוי ידני של ערכי החיישנים", "Edit sensor values by hand")}.get)

    def show_result(raw):
        out, X = M.score_all(raw)
        last = out.groupby("unit_id").tail(1)
        for _, rr in last.iterrows():
            i = out.index.get_loc(rr.name); lo, hi = rul_band(rr["rul_pred"])
            lv = t("🔴 התרעה", "🔴 Alert") if rr["prob"] >= ALERT_THR else t("🟡 מעקב", "🟡 Watch") if rr["prob"] >= WATCH_THR else t("🟢 תקין", "🟢 Healthy")
            with st.container(border=True):
                c = st.columns(3)
                c[0].metric(f"{t('מנוע', 'Engine')} {int(rr['unit_id'])}", lv); c[1].metric(t("הסתברות", "Probability"), f"{rr['prob']:.2f}")
                c[2].metric(t("RUL משוער", "Estimated RUL"), t(f"{lo} עד {hi}", f"{lo} to {hi}"))
                s = M.shap_values(X[i:i + 1])[0]; top = np.argsort(-s)[:3]
                st.caption(t("גורמים מרכזיים: ", "Main factors: ") + " ; ".join(f"{feature_label(M.fc[j])}" for j in top if s[j] > 0))

    if mode == "upload":
        st.caption(t("קובץ בפורמט C-MAPSS: 26 עמודות (מנוע, מחזור, 3 הגדרות הפעלה, 21 חיישנים), מופרדות ברווח או בפסיק; או CSV עם כותרות באותם שמות.",
                     "A C-MAPSS format file: 26 columns (engine, cycle, 3 operating settings, 21 sensors), separated by spaces or commas; "
                     "or a CSV with headers of the same names."))
        f = st.file_uploader(t("קובץ נתונים", "Data file"), type=["txt", "csv"])
        if f is not None:
            try:
                show_result(read_cmapss(f))
            except Exception as e:
                st.error(t("לא ניתן לקרוא את הקובץ: ", "Cannot read the file: ") + str(e))
    else:
        te = load_test_set().drop(columns=["RUL_true"])
        uu = st.selectbox(t("מנוע בסיס (מנתוני הבדיקה)", "Base engine (from the test data)"), sorted(te["unit_id"].unique()), index=33)
        hist = te[te["unit_id"] == uu].copy(); last_row = hist.iloc[-1]
        st.caption(t(f"ערכי המחזור האחרון ({int(last_row['time_cycle'])}). שנו ערכים ולחצו \"חזה\".",
                     f"Values of the last cycle ({int(last_row['time_cycle'])}). Change values and click \"Predict\"."))
        cols = st.columns(4); new_vals = {}
        for i, s_ in enumerate(ACTIVE):
            new_vals[s_] = cols[i % 4].number_input(feature_label(s_), value=float(last_row[s_]), format="%.4f", key=f"in_{s_}")
        if st.button(t("חזה", "Predict"), type="primary"):
            for s_, v in new_vals.items():
                hist.loc[hist.index[-1], s_] = v
            show_result(hist)

# ═════════ Performance ═════════
with tab_perf:
    st.subheader(t("ביצועי המודל הסופי (Logistic Regression)", "Performance of the final model (Logistic Regression)"))
    st.caption(t("מקור: ההרצה היחידה על מערך הבדיקה (ML_5). F1 ו-Recall נמדדו ברמת מחזור, בנקודת העבודה הקפואה (סף 0.97).",
                 "Source: the single run on the test set (ML_5). F1 and Recall are measured per cycle, at the frozen operating point (threshold 0.97)."))
    m = st.columns(7)
    for col, (lab, val) in zip(m, [("Accuracy", "0.978"), ("ROC-AUC", "0.989"), ("PR-AUC", "0.801"), ("F1", "0.201"),
                                   ("Precision", "1.000"), ("Recall", "0.111"), ("RUL RMSE", "18.24")]):
        col.metric(lab, val)
    st.markdown(t("**יעדי הפרויקט מול תוצאות**", "**Project goals vs. results**"))
    met, not_met = t("עמדנו", "Met"), t("לא עמדנו", "Not met")
    st.markdown(html_table(pd.DataFrame([
        ["F1 > 0.85", "0.201", not_met, t("הסף נבחר לאפס התרעות שווא; ברמת מנוע 99/100 בזמן (פיתוח)",
                                          "The threshold was chosen for zero false alarms; per engine 99/100 on time (development)")],
        ["Precision > 85%", "1.000", met, "—"],
        ["Recall > 85%", "0.111", not_met, t("ההתרעה מגיעה כ-15 מחזורים לפני הכשל", "The alert comes about 15 cycles before failure")],
        ["AUC-ROC > 0.90", "0.989", met, "—"],
        ["RMSE < 20", "18.24", t("עמדנו (ערך נקודתי)", "Met (point value)"), t("רווח סמך עד 21.14; מוצג כטווח", "Confidence interval up to 21.14; shown as a range")],
        [t("התרעה 48 שעות מראש", "Alert 48 hours ahead"), t("חציון 14.5 מחזורים", "Median 14.5 cycles"), t("היעד הוחלף", "Goal replaced"),
         t("בנתונים יש מחזורים ולא שעות", "The data has cycles, not hours")]],
        columns=[t("יעד", "Goal"), t("תוצאה", "Result"), t("סטטוס", "Status"), t("הערה", "Note")])), unsafe_allow_html=True)
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown(t("**Feature Importance — 12 המקדמים הגדולים של המודל**", "**Feature importance — the model's 12 largest coefficients**"))
        o = np.argsort(-np.abs(M.coef))[:12]
        st.markdown(html_bars([feature_label(M.fc[j]) for j in o], M.coef[o]), unsafe_allow_html=True)
        st.caption(t("אדום = מגדיל את הסיכוי להתרעה; כחול = מקטין. מקדמים על נתונים מנורמלים (0–1).",
                     "Red = raises the chance of an alert; blue = lowers it. Coefficients on normalized data (0–1)."))
    with p2:
        st.markdown(t("**משוב על התרעות (Feedback Loop)**", "**Alert feedback (feedback loop)**"))
        if HIST.empty or HIST["feedback"].isna().all():
            st.info(t("עוד אין משוב. סגרו התרעה כ\"טופל\" או כ\"התרעת שווא\" כדי לראות כאן נתונים.",
                      "No feedback yet. Close an alert as \"handled\" or \"false alarm\" to see data here."))
        else:
            fb = HIST["feedback"].value_counts().rename({"correct": t("התרעה נכונה", "Correct alert"), "wrong": t("התרעת שווא", "False alarm")})
            st.plotly_chart(go.Figure(go.Pie(labels=fb.index, values=fb.values, hole=0.5,
                                             marker_colors=[GRN, RED])).update_layout(height=300, margin=dict(t=10, b=10)),
                            use_container_width=True)
            st.caption(t("המשוב נשמר ביומן ומשמש להערכה ולגרסת המודל הבאה. הוא לא מאמן את המודל מחדש בזמן אמת.",
                         "Feedback is saved in the log and used for evaluation and the next model version. It does not retrain the model in real time."))
        if not HIST.empty:
            al = HIST[HIST["level"] == "alert"].groupby("opened_cycle").size()
            st.markdown(t("**התרעות חדשות לאורך ההדגמה**", "**New alerts during the demo**"))
            st.bar_chart(al)

# ── auto-advance while playing ──
# Each rerun costs time (more on the cloud), so at higher speeds several cycles are taken per rerun.
# advance_to() still processes every cycle in between, so no alert is skipped. The demo goes one cycle at a time.
if st.session_state.playing and st.session_state.cycle < MAXC:
    step = 1 if st.session_state.get("demo") else max(1, speed // 4)
    time.sleep(min(1.0, step / speed))
    st.session_state.cycle = min(MAXC, st.session_state.cycle + step)
    st.rerun()
