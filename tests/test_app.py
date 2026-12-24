"""The Streamlit app, run headlessly with synthetic data in place of the Yahoo download."""
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

import idm.studies as studies

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_default_earnings():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="dataset").set_value("Earnings").run()
    return at.button[0].click().run()


def test_repeated_earnings_run_loads_from_cache(monkeypatch):
    calls = []

    def fake_earnings(tickers, freq, pre, post, sign_mode, progress=None):
        calls.append(tickers)
        for i, ticker in enumerate(tickers):
            progress(i, len(tickers), ticker)
        return studies.simulation_study(n_events=100, post=post)

    monkeypatch.setattr(studies, "earnings_study", fake_earnings)
    st.cache_data.clear()
    try:
        for at in (run_default_earnings(), run_default_earnings()):
            assert not at.exception
            assert not at.error
            assert at.subheader[0].value == "Earnings announcements"
            assert any("full 60-company study" in note.value for note in at.info)
        assert len(calls) == 1  # the second visitor is served from the cache
    finally:
        st.cache_data.clear()
