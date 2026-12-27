from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

import app
from utils.fitting import rank_distributions
from tests.test_fitting import TEST_DATA

APP = str(Path(__file__).parent.parent / "app.py")


def button(at, label):
    return next(b for b in at.button if b.label == label)


def paste(at, values):
    at.sidebar.radio[0].set_value("Paste Values").run()
    at.sidebar.text_area[0].set_value(", ".join(f"{v:.4f}" for v in values)).run()
    return at


def fit_titles(at):
    return [e.label for e in at.expander if e.label.startswith("#")]


@pytest.fixture
def loaded():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Use Test Data").run()
    button(at, "Load Test Dataset").click().run()
    assert not at.exception
    return at


def test_fits_are_cleared_when_the_data_changes(loaded):
    at = loaded
    button(at, "Fit Distributions").click().run()
    assert not at.exception and not at.error
    titles = fit_titles(at)
    assert len(titles) == 10 and titles[0].startswith("#1: Gumbel")
    at.run()
    assert fit_titles(at) == titles  # kept while the data is the same
    paste(at, np.random.default_rng(0).exponential(5, 200))
    assert not at.exception
    assert len(at.session_state["data"]) == 200
    assert fit_titles(at) == []


def test_log_scale_ranking_and_corrected_p_value(loaded):
    at = loaded
    button(at, "Fit Distributions").click().run()
    at.checkbox(key="best_fit_log").check().run()
    at.checkbox(key="manual_fit_log").check().run()
    assert not at.exception and not at.warning
    at.radio(key="rank_by").set_value("KS statistic").run()
    assert fit_titles(at)[0].startswith("#1: Gumbel")
    at.button(key="bootstrap_Gumbel (Right)").click().run()
    assert not at.exception
    assert 0.05 < at.session_state["fit_results"][0]["p_corrected"] <= 1


def test_negative_values_are_kept_unless_left_out():
    at = paste(AppTest.from_file(APP, default_timeout=60).run(), np.linspace(-5, 14, 20))
    assert len(at.session_state["data"]) == 20
    at.checkbox(key="drop_negative").check().run()
    assert at.session_state["data"].min() >= 0
    assert not at.exception


def test_manual_fit_controls(loaded):
    at = loaded
    slider, number = "slider_Normal_loc (μ)", "number_Normal_loc (μ)"
    at.slider(key=slider).set_value(at.slider(key=slider).min).run()
    assert at.number_input(key=number).value == pytest.approx(at.slider(key=slider).min)
    at.number_input(key=number).set_value(401.4).run()
    assert at.number_input(key=number).value == pytest.approx(401.4)
    at.run()
    assert at.number_input(key=number).value == pytest.approx(401.4)
    assert not at.exception


def test_manual_fit_runs_for_every_distribution(loaded):
    at = loaded
    for name in at.selectbox[0].options:
        at.selectbox[0].set_value(name).run()
        assert not at.exception, name
        assert not at.warning, (name, [w.value for w in at.warning])


def test_excel_export():
    results = rank_distributions(TEST_DATA)
    content = app.create_excel_export(TEST_DATA, results, app.calculate_statistics(TEST_DATA), 24)
    book = load_workbook(BytesIO(content))
    for sheet in book:
        for row in sheet.iter_rows():
            for cell in row:
                assert cell.data_type not in ("f", "e"), (sheet.title, cell.coordinate, cell.value)
    formulas = [c.value for row in book["Report"].iter_rows() for c in row if str(c.value).startswith("=")]
    assert len(formulas) == 16
    # The chart data has to reach the largest value
    charts = book["Charts"]
    assert max(c.value for c in charts["A"][1:] if c.value is not None) == pytest.approx(TEST_DATA.max())
    assert len(charts._charts) == 2
