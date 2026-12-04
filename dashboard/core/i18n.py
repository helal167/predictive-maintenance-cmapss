"""Interface language (Hebrew / English) and other per-visitor settings.

Values are read from the visitor's own Streamlit session (st.session_state), not from module variables:
on the web several visitors run in the same process at once, and a module variable would be shared by all.
Outside Streamlit (tools, tests) the defaults apply.
"""


def session_get(key, default=None):
    try:
        import streamlit as st
        return st.session_state.get(key, default)
    except Exception:
        return default


def lang():
    return "en" if session_get("lang") == "en" else "he"


def t(he, en):
    return en if lang() == "en" else he
