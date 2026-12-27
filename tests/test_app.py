from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_navigation_and_submit():
    at = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90
    ).run()
    assert not at.exception
    for p in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception and at.title[0].value == p
        if p == "Strategy backtester":
            next(b for b in at.button if b.label == "Run backtest").click().run()
            assert not at.error and not at.exception
            assert at.session_state["run_data"][1].phase == "validation"
