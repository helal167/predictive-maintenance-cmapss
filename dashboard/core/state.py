"""Alert state with Latch, stored in SQLite (survives restarts).

Levels: 'watch' (yellow, informational) and 'alert' (red, frozen rule prob >= 0.97).
Latch: an alert/watch never closes by itself when the score drops. It closes only by a user action:
  watch -> 'checked' (נבדק) or upgraded to alert;  alert -> acknowledged, then closed as 'handled' or 'false_alarm'.
"""
import os
import sqlite3
from datetime import datetime

DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state", "alerts.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_id INTEGER, level TEXT, opened_cycle INTEGER, opened_prob REAL, rul_low INTEGER, rul_high INTEGER,
  reason TEXT, status TEXT DEFAULT 'open', acked_by TEXT, acked_at TEXT, closed_at TEXT, closed_cycle INTEGER,
  close_reason TEXT, feedback TEXT, note TEXT, flaps INTEGER DEFAULT 0, opened_at TEXT);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""

try:                                   # clock times in Israel time (the cloud server runs on UTC)
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Asia/Jerusalem")
except Exception:
    TZ = None


def _now():
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def set_db(path):
    """Use another log file for this visitor (the web version gives every visitor a private log).
    Kept in the visitor's session, not in a module variable shared by all visitors."""
    import streamlit as st
    st.session_state["_alerts_db"] = path


def db_path():
    from core.i18n import session_get
    return session_get("_alerts_db") or DB


def conn():
    path = db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    if "opened_at" not in [r["name"] for r in c.execute("PRAGMA table_info(alerts)")]:   # logs created before this column
        c.execute("ALTER TABLE alerts ADD COLUMN opened_at TEXT"); c.commit()
    return c


def reset():
    c = conn(); c.execute("DELETE FROM alerts"); c.execute("DELETE FROM meta"); c.commit()


def get_meta(k, default=None):
    r = conn().execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r["v"] if r else default


def set_meta(k, v):
    c = conn(); c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, str(v))); c.commit()


def active(c=None):
    """Open records (status open or acknowledged), keyed by unit."""
    c = c or conn()
    return {r["unit_id"]: dict(r) for r in c.execute("SELECT * FROM alerts WHERE status IN ('open','acked')")}


def process(rows, watch_thr, alert_thr, make_reason, on_new_alert):
    """Feed new (unit, cycle, prob, rul_low, rul_high) rows in time order. Opens/upgrades records; never auto-closes."""
    c = conn(); act = active(c); new_alerts = []
    for r in rows:
        u, cyc, p = int(r["unit_id"]), int(r["time_cycle"]), float(r["prob"])
        cur = act.get(u)
        if p >= alert_thr:
            if cur is None or cur["level"] == "watch":
                if cur is not None:   # upgrade: close the watch record as superseded
                    c.execute("UPDATE alerts SET status='closed', closed_at=?, closed_cycle=?, close_reason='upgraded' WHERE id=?",
                              (_now(), cyc, cur["id"]))
                reason = make_reason(u, cyc)
                cur_id = c.execute("INSERT INTO alerts (unit_id, level, opened_cycle, opened_prob, rul_low, rul_high, reason, opened_at) "
                                   "VALUES (?,?,?,?,?,?,?,?)", (u, "alert", cyc, p, r["rul_low"], r["rul_high"], reason, _now())).lastrowid
                act[u] = {"id": cur_id, "level": "alert", "status": "open"}
                new_alerts.append((u, cyc, p, r["rul_low"], r["rul_high"], reason))
        elif p >= watch_thr:
            if cur is None:
                cur_id = c.execute("INSERT INTO alerts (unit_id, level, opened_cycle, opened_prob, rul_low, rul_high, reason, opened_at) "
                                   "VALUES (?,?,?,?,?,?,?,?)", (u, "watch", cyc, p, r["rul_low"], r["rul_high"], make_reason(u, cyc), _now())).lastrowid
                act[u] = {"id": cur_id, "level": "watch", "status": "open"}
        elif cur is not None and cur["level"] == "alert":
            # score fell below the alert threshold: Latch keeps it open, but we log the flap
            c.execute("UPDATE alerts SET flaps = flaps + 1 WHERE id=?", (cur["id"],))
    c.commit()
    for a in new_alerts:
        on_new_alert(*a)
    return len(new_alerts)


def acknowledge(alert_id, who):
    c = conn(); c.execute("UPDATE alerts SET status='acked', acked_by=?, acked_at=? WHERE id=?", (who, _now(), alert_id)); c.commit()


def close(alert_id, cycle, reason, feedback=None, note=None):
    c = conn()
    c.execute("UPDATE alerts SET status='closed', closed_at=?, closed_cycle=?, close_reason=?, feedback=?, note=? WHERE id=?",
              (_now(), cycle, reason, feedback, note, alert_id))
    c.commit()


def all_alerts():
    return [dict(r) for r in conn().execute("SELECT * FROM alerts ORDER BY id DESC")]
