from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook
from scipy import stats
from streamlit.testing.v1 import AppTest

import app
from utils.fitting import bootstrap_fit, rank_distributions
from tests.test_fitting import TEST_DATA

APP = str(Path(__file__).parent.parent / "app.py")


def button(at, label):
    return next(b for b in at.button if b.label == label)


def paste(at, values):
    at.sidebar.radio[0].set_value("Paste Values").run()
    at.sidebar.text_area[0].set_value(", ".join(f"{v:.4f}" for v in values)).run()
    return at


def ranking(at):
    """Distribution names in the results table, or [] if there is no table."""
    tables = [d.value for d in at.dataframe if "ΔAICc" in d.value.columns]
    return list(tables[0]["Distribution"]) if tables else []


def metrics(at, label):
    return [m.value for m in at.metric if m.label == label]


@pytest.fixture
def loaded():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Use Test Data").run()
    button(at, "Load Test Dataset").click().run()
    assert not at.exception
    return at


@pytest.fixture
def fitted(loaded):
    button(loaded, "Fit Distributions").click().run()
    assert not loaded.exception and not loaded.error and not loaded.warning
    return loaded


def test_fits_are_cleared_when_the_data_changes(fitted):
    at = fitted
    names = ranking(at)
    assert len(names) == 24 and names[0] == "Gumbel (Right)"
    assert at.selectbox(key="manual_distribution").value == names[0]
    at.run()
    assert ranking(at) == names  # kept while the data is the same
    paste(at, np.random.default_rng(0).exponential(5, 200))
    assert not at.exception
    assert len(at.session_state["data"]) == 200
    assert ranking(at) == []


def test_display_options(fitted):
    at = fitted
    at.radio(key="plot_layout").set_value("Separate cumulative and density").run()
    at.checkbox(key="log_scale").check().run()
    at.number_input(key="num_curves").set_value(8).run()
    at.radio(key="rank_by").set_value("KS statistic").run()
    at.checkbox(key="auto_x").uncheck().run()
    at.checkbox(key="show_uncertainty").uncheck().run()
    assert not at.exception and not at.warning


def test_percentile_switch(fitted):
    at = fitted
    low = metrics(at, "P10")[0], metrics(at, "P90")[0]
    at.radio(key="percentile_convention").set_value("P10 is the high value").run()
    assert (metrics(at, "P90")[0], metrics(at, "P10")[0]) == low
    percentiles = next(d.value for d in at.dataframe if "Range low" in d.value.columns).set_index("Percentile")
    assert percentiles.loc["P10", "Fit"] > percentiles.loc["P90", "Fit"]
    assert (percentiles["Range low"] < percentiles["Fit"]).all() and (percentiles["Fit"] < percentiles["Range high"]).all()


def test_details_for_every_distribution(fitted):
    at = fitted
    at.checkbox(key="show_uncertainty").uncheck().run()
    for name in ranking(at):
        at.selectbox(key="detail_distribution").set_value(name).run()
        assert not at.exception and not at.warning, name


@pytest.mark.parametrize("separate", [False, True])
def test_histogram_and_density_share_a_scale(separate):
    data = np.random.default_rng(0).normal(50, 5, 5000)
    fit = dict(name="Normal", dist_func=stats.norm, params=(50, 5), color_index=0)
    view = dict(separate=separate, log_scale=False, x_min=None, x_max=None, n_bins=30, p10_is_high=False)
    fig = app.plot_fits(data, [fit], view, "")
    bars = next(t for t in fig.data if t.type == "bar")
    assert np.sum(np.array(bars.y) * np.array(bars.width) / 0.96) == pytest.approx(1)
    density = next(t for t in fig.data if t.name == "Normal (density)")
    assert max(density.y) == pytest.approx(max(bars.y), rel=0.15)


def test_negative_values_are_kept_unless_left_out():
    at = paste(AppTest.from_file(APP, default_timeout=60).run(), np.linspace(-5, 14, 20))
    assert len(at.session_state["data"]) == 20
    at.checkbox(key="drop_negative").check().run()
    assert at.session_state["data"].min() >= 0
    assert not at.exception


def test_manual_fit_controls(loaded):
    at = loaded
    assert at.number_input(key="number_Normal_loc (μ)").value == pytest.approx(TEST_DATA.mean())
    slider, number = "slider_Normal_loc (μ)", "number_Normal_loc (μ)"
    at.slider(key=slider).set_value(at.slider(key=slider).min).run()
    assert at.number_input(key=number).value == pytest.approx(at.slider(key=slider).min)
    at.number_input(key=number).set_value(401.4).run()
    assert at.number_input(key=number).value == pytest.approx(401.4)
    assert at.slider(key=slider).value == pytest.approx(401.4)
    at.number_input(key=number).set_value(5000.0).run()  # outside the slider's range
    assert at.number_input(key=number).value == 5000
    assert at.slider(key=slider).value == at.slider(key=slider).max
    button(at, "Reset to best fit").click().run()
    assert at.number_input(key=number).value == pytest.approx(TEST_DATA.mean())
    assert not at.exception


def test_manual_fit_runs_for_every_distribution(loaded):
    at = loaded
    for name in at.selectbox(key="manual_distribution").options:
        at.selectbox(key="manual_distribution").set_value(name).run()
        assert not at.exception, name
        assert not at.warning, (name, [w.value for w in at.warning])


def test_excel_export():
    results = rank_distributions(TEST_DATA)
    best = results[0]
    boot = bootstrap_fit(TEST_DATA, best["dist_func"], best["params"], n_boot=30)
    content = app.create_excel_export(TEST_DATA, results, app.calculate_statistics(TEST_DATA, True), 24,
                                      p10_is_high=True, ranges={best["name"]: boot})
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
    quantiles = {row[0]: row[1:6] for row in book["Quantiles"].iter_rows(values_only=True)}
    assert quantiles["Distribution"][0] == "P10"
    assert quantiles[best["name"]][0] == pytest.approx(best["dist_func"].ppf(0.9, *best["params"]))
    p10 = next(row for row in book["Uncertainty"].iter_rows(values_only=True) if row[1] == "P10")
    assert p10[3] < p10[2] < p10[4]
