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
from core.pipeline import (ACTIVE, ALERT_THR, MODELS, Models, feature_label, load_test_set, read_cmapss, rul_band)

st.set_page_config(page_title="תחזוקה חזויה — צי מנועים", page_icon="🛠️", layout="wide")

# On the web (Streamlit Community Cloud) every visitor gets a private alert log and outbox. With one shared log,
# two open tabs advanced and reset each other's replay, and pop-ups appeared and vanished.
# Locally the log stays in dashboard/state/ and survives restarts.
if os.path.isdir("/mount/src"):
    _sid = st.session_state.setdefault("sid", uuid.uuid4().hex[:12])
    _base = os.path.join(tempfile.gettempdir(), "pm_sessions", _sid)
    state.set_db(os.path.join(_base, "alerts.db")); notify.set_outbox(os.path.join(_base, "outbox"))

# ── RTL + visual style ──
st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] { direction: rtl; }
[data-testid="stAppViewContainer"] * { text-align: right; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { direction: rtl; }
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
.pm-backdrop { position:fixed; inset:0; background:rgba(15,23,42,.45); z-index:999990; }
.st-key-alertpopup { position:fixed; top:6vh; left:50%; transform:translateX(-50%); width:min(780px,94vw);
  max-height:86vh; overflow:auto; background:#fff; border-radius:14px; padding:18px 22px; z-index:999991;
  box-shadow:0 20px 60px rgba(0,0,0,.35); direction:rtl; }
</style>""", unsafe_allow_html=True)

RED, YEL, GRN, GRY, TEAL = "#dc2626", "#ca8a04", "#16a34a", "#6b7280", "#0f766e"


# ── cached models and the replay data (scoring only — no training) ──
@st.cache_resource(show_spinner="טוען את המודלים הקפואים…")
def get_models():
    return Models()


@st.cache_data(show_spinner="מחשב תחזיות לכל מחזורי ההדגמה…")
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
                    f"<span style='direction:ltr;text-align:left'>{v:+.2f}</span></div>")
    return "".join(rows)


def html_table(df):
    """Native RTL HTML table in a scrollable box."""
    return ("<div style='max-height:420px;overflow:auto;border:1px solid #e5e7eb;border-radius:8px'>"
            + df.to_html(index=False, escape=True, border=0).replace('<table class="dataframe">', "<table style='width:100%;border-collapse:collapse;font-size:13px'>")
            .replace("<th>", "<th style='position:sticky;top:0;background:#f8fafc;padding:6px 8px;border-bottom:1px solid #e5e7eb;text-align:right'>")
            .replace("<td>", "<td style='padding:5px 8px;border-bottom:1px solid #f1f5f9'>") + "</div>")


def log_view(df):
    """Hebrew alert log, columns ordered right-to-left (the grid renders left-to-right, so the list is reversed)."""
    v = df.copy()
    v["level"] = v["level"].map({"alert": "התרעה", "watch": "מעקב"})
    v["status"] = v["status"].map({"open": "פתוחה", "acked": "אושרה", "closed": "נסגרה"})
    v["close_reason"] = v["close_reason"].map({"handled": "טופל", "false_alarm": "התרעת שווא", "checked": "נבדק", "upgraded": "שודרגה להתרעה"})
    v["feedback"] = v["feedback"].map({"correct": "נכונה", "wrong": "שגויה"})
    v["rul"] = v["rul_low"].astype(int).astype(str) + " עד " + v["rul_high"].astype(int).astype(str)
    if "opened_at" not in v:
        v["opened_at"] = None
    cols = [("unit_id", "מנוע"), ("level", "רמה"), ("opened_cycle", "נפתחה במחזור"), ("opened_at", "נפתחה בשעה"), ("opened_prob", "ציון"), ("rul", "RUL משוער"),
            ("status", "סטטוס"), ("acked_by", "אושר ע\"י"), ("acked_at", "מתי"), ("close_reason", "סיבת סגירה"),
            ("feedback", "משוב"), ("note", "נימוק"), ("flaps", "הבהובים שנחסמו"), ("reason", "למה")]
    v = v[[c for c, _ in cols]].rename(columns=dict(cols)).fillna("")
    v["ציון"] = v["ציון"].map(lambda x: f"{x:.3f}" if x != "" else "")
    v["מתי"] = v["מתי"].map(lambda t: t[5:16] if t else "")
    v["נפתחה בשעה"] = v["נפתחה בשעה"].map(lambda t: t[5:16] if t else "")
    return v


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
    idx = SC.index[(SC["unit_id"] == unit) & (SC["time_cycle"] == cycle)][0]
    parts = [lab for lab, _, _ in explain(idx, 2)]
    return ("חריגה ב" + " וב".join(parts)) if parts else "שינוי כללי בדפוס החיישנים"


def on_new_alert(unit, cycle, prob, lo, hi, reason):
    rec = notify.send(unit, cycle, prob, lo, hi, reason, secrets_dict())
    st.session_state.setdefault("toasts", []).append(f"🔴 התרעה חדשה: מנוע {unit} (מחזור {cycle})"
                                                     + (f" — נשלח ל-{notify.delivered_he(rec)}" if rec["delivered"] else ""))
    st.session_state.setdefault("popup", []).append(dict(unit=unit, cycle=cycle, prob=prob, lo=lo, hi=hi, reason=reason,
                                                         sent=notify.delivered_he(rec) if rec["delivered"] else ""))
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
            state.acknowledge(a["id"], "טכנאי/ת משמרת")


def _resume():
    clear_popup(); st.session_state.playing = True


def alert_popup(items):
    """One card per new alert, each with its own acknowledge button; 'acknowledge all' when there are several."""
    st.markdown("<div class='pm-backdrop'></div>", unsafe_allow_html=True)
    with st.container(key="alertpopup"):
        st.markdown("<div style='font-size:24px;font-weight:800;margin-bottom:8px'>🔴 התרעת תחזוקה חדשה</div>",
                    unsafe_allow_html=True)
        if len(items) > 1:
            st.markdown(f"**נפתחו {len(items)} התרעות חדשות.** אפשר לאשר כל אחת בנפרד, או את כולן יחד.")
        n_open = 0
        for it in items:
            pending = _open_alert(it["unit"]) is not None
            n_open += pending
            border, bg = ("#dc2626", "#fee2e2") if pending else ("#16a34a", "#f0fdf4")
            st.markdown(f"<div style='background:{bg};border:2px solid {border};border-radius:10px;padding:10px 16px;margin-bottom:6px'>"
                        f"<div style='font-size:24px;font-weight:800;color:#b91c1c'>מנוע {it['unit']}</div>"
                        f"<div style='font-size:15px;line-height:1.65'>הסתברות לכשל בתוך 30 מחזורים: <b>{it['prob']:.2f}</b> · "
                        f"זמן משוער שנותר: <b>{it['lo']} עד {it['hi']} מחזורים</b> · נפתחה במחזור {it['cycle']}<br>"
                        f"למה: {it['reason']}</div></div>", unsafe_allow_html=True)
            st.button(f"✔ אשר טיפול — מנוע {it['unit']}" if pending else f"✔ אושר טיפול — מנוע {it['unit']}",
                      key=f"pop_ack{it['unit']}", type="primary" if pending else "secondary", disabled=not pending,
                      on_click=_ack, args=([it["unit"]],))
        sent = [it["sent"] for it in items if it["sent"]]
        st.caption((f"ההודעות נשלחו גם ל-{sent[0]}. " if sent else "") + "ההשמעה נעצרה. התרעה נשארת פתוחה עד אישור.")
        c = st.columns(3)
        if len(items) > 1:
            c[0].button(f"✔ אשר הכל ({n_open})" if n_open else "✔ כל ההתרעות אושרו", key="pop_ackall",
                        type="primary" if n_open else "secondary", disabled=not n_open, use_container_width=True,
                        on_click=_ack, args=([it["unit"] for it in items],))
        c[1].button("▶ המשך השמעה", key="pop_resume", use_container_width=True, on_click=_resume)
        c[2].button("סגור חלון", key="pop_close", use_container_width=True, on_click=clear_popup)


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
with st.sidebar:
    st.header("▶ השמעת נתונים")
    st.caption("נתוני 100 מנועי הבדיקה (test_FD001) מוזנים מחזור אחרי מחזור, כאילו בזמן אמת.")
    c1, c2, c3 = st.columns(3)
    if c1.button("▶ הפעל", use_container_width=True):
        st.session_state.playing = True
    if c2.button("⏸ עצור", use_container_width=True):
        st.session_state.playing = False
    if c3.button("⏭ +1", use_container_width=True):
        st.session_state.cycle = min(MAXC, st.session_state.cycle + 1)
    speed = st.select_slider("מהירות (מחזורים לשנייה)", options=[1, 2, 5, 10, 20], value=5)
    j1, j2 = st.columns([2, 1], vertical_alignment="bottom")
    jump = j1.number_input("קפיצה קדימה למחזור", 1, MAXC, FIRST_ALERT)
    if j2.button("קפוץ", use_container_width=True):
        if jump < st.session_state.cycle:
            st.warning("אפשר לקפוץ רק קדימה. כדי לחזור אחורה — אפסו את ההדגמה.")
        else:
            st.session_state.cycle = int(jump)
    st.metric("מחזור נוכחי", st.session_state.cycle)
    if st.button("↺ איפוס ההדגמה (מוחק יומן והודעות)"):
        state.reset(); notify.clear_outbox(); st.session_state.cycle = 1; st.session_state.playing = False
        st.session_state.demo = False; clear_popup(); st.rerun()
    st.divider()
    st.caption(f"כלל התרעה קפוא: הסתברות ≥ {ALERT_THR} (k=1). סף \"מעקב\": ≥ {WATCH_THR} (נבחר על נתוני פיתוח בלבד).")
    st.caption("✅ חתימת התצורה הקפואה אומתה" if M.config_ok else "⚠ חתימת התצורה לא תואמת!")
    chans = notify.configured(secrets_dict())
    st.caption("💬 שליחת התרעות ל-Slack: מופעלת" if "slack" in chans
               else "💬 מצב הדגמה: Slack לא הוגדר — ההודעות נשמרות בתיבת יוצא מקומית")

advance_to(st.session_state.cycle)
for t in st.session_state.pop("toasts", []):
    st.toast(t)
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


st.title("🛠️ מערכת תחזוקה חזויה — צי מנועי טורבינה")
tab_fleet, tab_engine, tab_log, tab_new, tab_perf = st.tabs(
    ["מסך צי", "מנוע", "התרעות ויומן", "חיזוי על נתונים חדשים", "ביצועי המודל"])

# ═════════ Fleet ═════════
with tab_fleet:
    d1, d2 = st.columns([1, 3], vertical_alignment="center")
    if d1.button("🎬 הדגמה: הצג התרעה", type="primary", use_container_width=True):
        start_demo(); st.rerun()
    waiting = [a for a in ACT.values() if a["level"] == "alert" and a["status"] == "open"]
    if waiting:
        d2.error("🔴 התרעה פעילה: " + ", ".join(f"מנוע {a['unit_id']} (נפתחה במחזור {a['opened_cycle']})" for a in waiting)
                 + " — ממתינה לאישור טיפול. ההסבר והזמן שנותר — בכרטיס מימין ובלשונית \"מנוע\".")
    elif st.session_state.get("demo"):
        d2.info(f"▶ ההדגמה רצה מהמחזור {DEMO_START}. בעוד כמה שניות מנוע יחצה את סף ההתרעה ({ALERT_THR}).")
    elif st.session_state.cycle < FIRST_ALERT and not ACT:
        d2.info(f"👈 לחצו על \"הדגמה\" כדי לראות התרעה תוך שניות. בנתוני הבדיקה ההתרעה הראשונה מופיעה במחזור {FIRST_ALERT}, "
                f"ולכן בהשמעה רגילה ממחזור 1 צריך לחכות.")
    levels = {u: level_of(u) for u in cur.index}
    n_alert = sum(1 for v in levels.values() if v == "alert")
    n_wait = sum(1 for a in ACT.values() if a["level"] == "alert" and a["status"] == "open")
    n_watch = sum(1 for v in levels.values() if v == "watch")
    closed_today = 0 if HIST.empty else int((HIST["status"] == "closed").sum() - (HIST["close_reason"] == "upgraded").sum())
    k = st.columns(5)
    k[0].metric("🔴 התרעות פתוחות", n_alert); k[1].metric("⏳ ממתינות לאישור", n_wait)
    k[2].metric("🟡 במעקב", n_watch); k[3].metric("🟢 תקינים", sum(1 for v in levels.values() if v == "ok"))
    k[4].metric("✔ נסגרו", closed_today)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("מצב הצי — ממוין לפי דחיפות")
        st.caption("🔴 התרעה · 🟡 מעקב · 🟢 תקין · ⚪ טופל. התרעה נשארת פתוחה עד אישור (Latch), גם אם הציון יורד.")
        rank = {"alert": 0, "watch": 1, "done": 2, "ok": 3}
        order = sorted(cur.index, key=lambda u: (rank[levels[u]], -cur.loc[u, "prob"]))
        cards = []
        for u in order:
            r = cur.loc[u]; lv = levels[u]
            extra = f"<br>נותרו {int(r['rul_low'])} עד {int(r['rul_high'])}" if lv in ("alert", "watch") else ""
            star = " *" if lv == "alert" and r["prob"] < ALERT_THR else ""
            cards.append(f"<div class='eng {lv}'><b>מנוע {u}</b>ציון {r['prob']:.2f}{star}{extra}</div>")
        st.markdown("<div class='fleet'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
        st.caption("* הציון ירד מתחת לסף, אבל ההתרעה נשארת פתוחה עד אישור.")
    with right:
        st.subheader("התרעות פתוחות")
        opened = sorted(ACT.values(), key=lambda a: (a["level"] != "alert", a["status"] != "open", -a["opened_cycle"]))
        if not opened:
            st.info("אין התרעות פתוחות. לחצו על \"🎬 הדגמה: הצג התרעה\" למעלה, או הפעילו את ההשמעה בסרגל הצד.")
        for a in opened:
            with st.container(border=True):
                tag = "<span class='tag a'>התרעה</span>" if a["level"] == "alert" else "<span class='tag w'>מעקב</span>"
                st.markdown(f"{tag} **מנוע {a['unit_id']}**<br>נפתחה במחזור {a['opened_cycle']}. זמן משוער שנותר: {int(a['rul_low'])} עד {int(a['rul_high'])} מחזורים",
                            unsafe_allow_html=True)
                st.caption("למה: " + (a["reason"] or ""))
                b = st.columns(3)
                if a["level"] == "alert" and a["status"] == "open":
                    if b[0].button("אשר טיפול", key=f"ack{a['id']}", type="primary"):
                        state.acknowledge(a["id"], "טכנאי/ת משמרת"); st.rerun()
                elif a["level"] == "alert":
                    b[0].caption(f"אושר ע\"י {a['acked_by']}")
                    if b[1].button("סגור — טופל", key=f"done{a['id']}"):
                        state.close(a["id"], st.session_state.cycle, "handled", "correct"); st.rerun()
                if a["level"] == "alert":
                    if b[2].button("התרעת שווא", key=f"fa{a['id']}"):
                        st.session_state[f"fa_open{a['id']}"] = True
                    if st.session_state.get(f"fa_open{a['id']}"):
                        note = st.text_input("נימוק (חובה)", key=f"note{a['id']}")
                        if st.button("שמור כהתרעת שווא", key=f"fas{a['id']}", disabled=not note):
                            state.close(a["id"], st.session_state.cycle, "false_alarm", "wrong", note); st.rerun()
                else:
                    if b[0].button("נבדק", key=f"chk{a['id']}"):
                        state.close(a["id"], st.session_state.cycle, "checked", None); st.rerun()

    # acknowledged engines: when the alert opened and when it was acknowledged
    st.subheader("✔ מנועים שאושרו")
    acked = HIST[HIST["acked_at"].notna()] if not HIST.empty else HIST
    if acked.empty:
        st.caption("עוד לא אושרה אף התרעה.")
    else:
        def hhmm(t):
            return "" if not t else f"{t[11:19]}  ({t[8:10]}/{t[5:7]})"

        def took(a, b):
            if not a or not b:
                return ""
            s = int((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds())
            return f"{s // 60} דק' {s % 60} שנ'" if s >= 60 else f"{s} שנ'"

        acked = acked.sort_values("acked_at", ascending=False)
        st.markdown(html_table(pd.DataFrame({
            "מנוע": acked["unit_id"].astype(int),
            "מחזור ההתרעה": acked["opened_cycle"].astype(int),
            "שעת ההתרעה": [hhmm(t) for t in acked["opened_at"].fillna("")],
            "שעת האישור": [hhmm(t) for t in acked["acked_at"]],
            "זמן עד אישור": [took(a, b) for a, b in zip(acked["opened_at"].fillna(""), acked["acked_at"])],
            "אושר ע\"י": acked["acked_by"],
            "סטטוס": acked["status"].map({"acked": "אושרה — ממתינה לסגירה", "closed": "נסגרה"}).fillna(""),
        })), unsafe_allow_html=True)
        st.caption("השעות לפי שעון ישראל. \"שעת ההתרעה\" היא הרגע שבו המודל זיהה סיכון לכשל ופתח התרעה; המנוע עצמו עוד לא נכשל.")

# ═════════ Engine detail ═════════
with tab_engine:
    units = sorted(cur.index, key=lambda u: ({"alert": 0, "watch": 1, "done": 2, "ok": 3}[level_of(u)], u))
    u = st.selectbox("בחרו מנוע", units, format_func=lambda x: f"מנוע {x} — {dict(alert='התרעה', watch='מעקב', done='טופל', ok='תקין')[level_of(x)]}")
    eh = SC[(SC["unit_id"] == u) & (SC["time_cycle"] <= st.session_state.cycle)]
    r = eh.iloc[-1]; idx = eh.index[-1]
    a1, a2 = st.columns([1, 1], gap="large")
    with a1:
        st.metric("הסתברות לכשל בתוך 30 מחזורים", f"{r['prob']:.2f}")
        st.markdown(f"זמן משוער שנותר (RUL): <span class='big'>{int(r['rul_low'])} עד {int(r['rul_high'])}</span> מחזורים",
                    unsafe_allow_html=True)
        st.markdown("<div class='warn'>⚠ ליד הכשל המודל נוטה להעריך יותר זמן ממה שנשאר (בבדיקה: +6.5 מחזורים בממוצע). "
                    "התייחסו לגבול התחתון.</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eh["time_cycle"], y=eh["prob"], mode="lines", line=dict(color=TEAL, width=3), name="ציון"))
        fig.add_hline(y=ALERT_THR, line=dict(color=RED, dash="dash"), annotation_text=f"סף התרעה {ALERT_THR}")
        fig.add_hline(y=WATCH_THR, line=dict(color=YEL, dash="dash"), annotation_text=f"סף מעקב {WATCH_THR}")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1.02], title="הסתברות"),
                          xaxis_title="מחזור", showlegend=False, title="הציון לאורך זמן")
        st.plotly_chart(fig, use_container_width=True)
    with a2:
        st.subheader("למה? הסבר SHAP למחזור הנוכחי")
        s = SHAP[idx]; order = np.argsort(-np.abs(s))[:8]
        st.markdown(html_bars([feature_label(M.fc[j]) for j in order], s[order]), unsafe_allow_html=True)
        st.caption("אדום = דוחף לכיוון התרעה; כחול = מרחיק מהתרעה. המודל ליניארי, ולכן ערכי SHAP מדויקים: מקדם × (ערך − ממוצע האימון).")
        if r["prob"] >= WATCH_THR:
            _, body = notify.build_message(u, int(r["time_cycle"]), r["prob"], int(r["rul_low"]), int(r["rul_high"]), reason_text(u, int(r["time_cycle"])))
            st.subheader("ההודעה שנשלחת")
            st.markdown(f"<div class='msg'>{body}</div>", unsafe_allow_html=True)
    if not HIST.empty and (HIST["unit_id"] == u).any():
        st.subheader("היסטוריית התרעות של המנוע")
        st.markdown(html_table(log_view(HIST[HIST["unit_id"] == u])), unsafe_allow_html=True)

# ═════════ Alerts log + outbox + feedback ═════════
with tab_log:
    st.subheader("יומן התרעות")
    if HIST.empty:
        st.info("היומן ריק.")
    else:
        st.markdown(html_table(log_view(HIST)), unsafe_allow_html=True)
        st.download_button("⬇ ייצוא היומן (CSV)", HIST.to_csv(index=False).encode("utf-8-sig"), "alerts_log.csv", "text/csv")
    st.subheader("💬 הודעות התרעה שנשלחו (Slack)")
    if st.button("שלח הודעת בדיקה ל-Slack"):
        rec = notify.send(0, st.session_state.cycle, 0.99, 10, 25, "הודעת בדיקה מהמערכת", secrets_dict())
        if rec["delivered"]:
            st.success(f"הודעת הבדיקה נשלחה ל-{notify.delivered_he(rec)}.")
        if rec.get("errors"):
            for ch, err in rec["errors"].items():
                st.error(f"השליחה ל-{notify.CHANNEL_HE.get(ch, ch)} נכשלה: {err}")
        if not rec["delivered"] and not rec.get("errors"):
            st.warning("Slack לא הוגדר (.streamlit/secrets.toml). ההודעה נשמרה בתיבת היוצא המקומית בלבד.")
    for m in notify.read_outbox(20):
        st.markdown(f"<div class='msg'>{m['body']}<br><small>{m['time']} · נשלח ל: {notify.delivered_he(m)}</small></div>",
                    unsafe_allow_html=True)
        st.write("")

# ═════════ New data ═════════
with tab_new:
    st.subheader("חיזוי על נתונים חדשים")
    mode = st.radio("איך מזינים נתונים?", ["העלאת קובץ היסטוריה של מנוע", "שינוי ידני של ערכי החיישנים"], horizontal=True)

    def show_result(raw):
        out, X = M.score_all(raw)
        last = out.groupby("unit_id").tail(1)
        for _, rr in last.iterrows():
            i = out.index.get_loc(rr.name); lo, hi = rul_band(rr["rul_pred"])
            lv = "🔴 התרעה" if rr["prob"] >= ALERT_THR else "🟡 מעקב" if rr["prob"] >= WATCH_THR else "🟢 תקין"
            with st.container(border=True):
                c = st.columns(3)
                c[0].metric(f"מנוע {int(rr['unit_id'])}", lv); c[1].metric("הסתברות", f"{rr['prob']:.2f}"); c[2].metric("RUL משוער", f"{lo} עד {hi}")
                s = M.shap_values(X[i:i + 1])[0]; top = np.argsort(-s)[:3]
                st.caption("גורמים מרכזיים: " + " ; ".join(f"{feature_label(M.fc[j])}" for j in top if s[j] > 0))

    if mode.startswith("העלאת"):
        st.caption("קובץ בפורמט C-MAPSS: 26 עמודות (מנוע, מחזור, 3 הגדרות הפעלה, 21 חיישנים), מופרדות ברווח או בפסיק; או CSV עם כותרות באותם שמות.")
        f = st.file_uploader("קובץ נתונים", type=["txt", "csv"])
        if f is not None:
            try:
                show_result(read_cmapss(f))
            except Exception as e:
                st.error(f"לא ניתן לקרוא את הקובץ: {e}")
    else:
        te = load_test_set().drop(columns=["RUL_true"])
        uu = st.selectbox("מנוע בסיס (מנתוני הבדיקה)", sorted(te["unit_id"].unique()), index=33)
        hist = te[te["unit_id"] == uu].copy(); last_row = hist.iloc[-1]
        st.caption(f"ערכי המחזור האחרון ({int(last_row['time_cycle'])}). שנו ערכים ולחצו \"חזה\".")
        cols = st.columns(4); new_vals = {}
        for i, s_ in enumerate(ACTIVE):
            new_vals[s_] = cols[i % 4].number_input(feature_label(s_), value=float(last_row[s_]), format="%.4f", key=f"in_{s_}")
        if st.button("חזה", type="primary"):
            for s_, v in new_vals.items():
                hist.loc[hist.index[-1], s_] = v
            show_result(hist)

# ═════════ Performance ═════════
with tab_perf:
    st.subheader("ביצועי המודל הסופי (Logistic Regression)")
    st.caption("מקור: ההרצה היחידה על מערך הבדיקה (ML_5). F1 ו-Recall נמדדו ברמת מחזור, בנקודת העבודה הקפואה (סף 0.97).")
    m = st.columns(7)
    for col, (lab, val) in zip(m, [("Accuracy", "0.978"), ("ROC-AUC", "0.989"), ("PR-AUC", "0.801"), ("F1", "0.201"),
                                   ("Precision", "1.000"), ("Recall", "0.111"), ("RUL RMSE", "18.24")]):
        col.metric(lab, val)
    st.markdown("**יעדי הפרויקט מול תוצאות**")
    st.markdown(html_table(pd.DataFrame([
        ["F1 > 0.85", "0.201", "לא עמדנו", "הסף נבחר לאפס התרעות שווא; ברמת מנוע 99/100 בזמן (פיתוח)"],
        ["Precision > 85%", "1.000", "עמדנו", "—"],
        ["Recall > 85%", "0.111", "לא עמדנו", "ההתרעה מגיעה כ-15 מחזורים לפני הכשל"],
        ["AUC-ROC > 0.90", "0.989", "עמדנו", "—"],
        ["RMSE < 20", "18.24", "עמדנו (ערך נקודתי)", "רווח סמך עד 21.14; מוצג כטווח"],
        ["התרעה 48 שעות מראש", "חציון 14.5 מחזורים", "היעד הוחלף", "בנתונים יש מחזורים ולא שעות"]],
        columns=["יעד", "תוצאה", "סטטוס", "הערה"])), unsafe_allow_html=True)
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown("**Feature Importance — 12 המקדמים הגדולים של המודל**")
        o = np.argsort(-np.abs(M.coef))[:12]
        st.markdown(html_bars([feature_label(M.fc[j]) for j in o], M.coef[o]), unsafe_allow_html=True)
        st.caption("אדום = מגדיל את הסיכוי להתרעה; כחול = מקטין. מקדמים על נתונים מנורמלים (0–1).")
    with p2:
        st.markdown("**משוב על התרעות (Feedback Loop)**")
        if HIST.empty or HIST["feedback"].isna().all():
            st.info("עוד אין משוב. סגרו התרעה כ\"טופל\" או כ\"התרעת שווא\" כדי לראות כאן נתונים.")
        else:
            fb = HIST["feedback"].value_counts().rename({"correct": "התרעה נכונה", "wrong": "התרעת שווא"})
            st.plotly_chart(go.Figure(go.Pie(labels=fb.index, values=fb.values, hole=0.5,
                                             marker_colors=[GRN, RED])).update_layout(height=300, margin=dict(t=10, b=10)),
                            use_container_width=True)
            st.caption("המשוב נשמר ביומן ומשמש להערכה ולגרסת המודל הבאה. הוא לא מאמן את המודל מחדש בזמן אמת.")
        if not HIST.empty:
            al = HIST[HIST["level"] == "alert"].groupby("opened_cycle").size()
            st.markdown("**התרעות חדשות לאורך ההדגמה**")
            st.bar_chart(al)

# ── auto-advance while playing ──
# Each rerun costs time (more on the cloud), so at higher speeds several cycles are taken per rerun.
# advance_to() still processes every cycle in between, so no alert is skipped. The demo goes one cycle at a time.
if st.session_state.playing and st.session_state.cycle < MAXC:
    step = 1 if st.session_state.get("demo") else max(1, speed // 4)
    time.sleep(min(1.0, step / speed))
    st.session_state.cycle = min(MAXC, st.session_state.cycle + step)
    st.rerun()
