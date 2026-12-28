from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from utils.fitting import (DISTRIBUTIONS, anderson_darling, aicc, bootstrap_fit, chi_square_test, data_mode,
                           distribution_mode, fit_distribution, log_likelihood, quantile_range,
                           rank_distributions, sort_results)

TEST_DATA = pd.read_csv(Path(__file__).parent.parent / "data" / "default_data.csv")["value"].values


@pytest.fixture(scope="module")
def results():
    return rank_distributions(TEST_DATA)


def test_every_fit_covers_all_the_data(results):
    assert len(results) == len(DISTRIBUTIONS)
    for r in results:
        assert np.all(r["dist_func"].pdf(TEST_DATA, *r["params"]) > 0), r["name"]
        assert np.isfinite(r["aicc"]), r["name"]


def test_gev_is_at_least_as_good_as_its_special_case(results):
    by_name = {r["name"]: r for r in results}
    gev, gumbel = by_name["Generalized Extreme Value (GEV)"], by_name["Gumbel (Right)"]
    assert gev["aicc"] <= gumbel["aicc"] + 2.5  # one extra parameter costs 2, plus the small-sample term
    assert gev["ks_stat"] < 0.1


def test_ranking(results):
    assert [r["aicc"] for r in results] == sorted(r["aicc"] for r in results)
    ks = [r["ks_stat"] for r in sort_results(results, "KS statistic")]
    assert ks == sorted(ks)


@pytest.mark.parametrize("name, func, params", [
    ("Weibull", stats.weibull_min, (2.0, 10.0, 5.0)),
    ("Gamma", stats.gamma, (3.0, -20.0, 4.0)),
    ("Lognormal", stats.lognorm, (0.5, 5.0, 10.0)),
    ("GEV", stats.genextreme, (-0.2, 100.0, 10.0)),
])
def test_fit_is_at_least_as_likely_as_the_truth(name, func, params):
    data = func.rvs(*params, size=400, random_state=1)
    fitted, ks_stat, _ = fit_distribution(data, func)
    assert log_likelihood(data, func, fitted) >= log_likelihood(data, func, params) - 0.01
    assert ks_stat < 0.06


def test_density_spike_does_not_win():
    data = stats.expon.rvs(size=100, random_state=2)
    spike = (0.5, data.min() - 1e-14, 1.0)
    assert np.isfinite(log_likelihood(data, stats.weibull_min, spike))
    assert log_likelihood(data, stats.weibull_min, spike) < log_likelihood(data, stats.expon, (0, 1))


def test_anderson_darling_matches_scipy():
    params = (TEST_DATA.mean(), TEST_DATA.std(ddof=1))
    ours = anderson_darling(TEST_DATA, stats.norm, params)
    z = (np.sort(TEST_DATA) - params[0]) / params[1]
    i = np.arange(1, len(z) + 1)
    expected = -len(z) - np.sum((2 * i - 1) / len(z) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
    assert ours == pytest.approx(expected)


def test_weights_and_delta(results):
    assert sum(r["weight"] for r in results) == pytest.approx(1)
    assert results[0]["delta"] == 0
    assert results[0]["weight"] == max(r["weight"] for r in results)


def test_aicc():
    params = stats.norm.fit(TEST_DATA)
    n = len(TEST_DATA)
    aic = 4 - 2 * stats.norm.logpdf(TEST_DATA, *params).sum()
    assert aicc(TEST_DATA, stats.norm, params) == pytest.approx(aic + 12 / (n - 3), abs=1e-3)


def test_modes():
    data = np.random.default_rng(0).normal(50, 5, 2000)
    assert data_mode(data) == pytest.approx(50, abs=1.5)
    assert distribution_mode(stats.gumbel_r, (345, 100)) == pytest.approx(345, abs=1)
    assert distribution_mode(stats.expon, (3, 10)) == pytest.approx(3, abs=0.1)


def test_uncertainty_p_value_and_chi_square_are_calibrated():
    """The truth should lie in the 90% range, and true models be rejected, about as often as claimed."""
    rng = np.random.default_rng(5)
    covered, p, chi2_p = [], [], []
    truth = (400, 120)
    for i in range(250):
        data = rng.normal(*truth, 36)
        params = stats.norm.fit(data)
        boot = bootstrap_fit(data, stats.norm, params, n_boot=99, seed=i)
        covered.append([low <= stats.norm.ppf(q, *truth) <= high
                        for q in (0.1, 0.9) for low, high in [quantile_range(stats.norm, boot, q)]])
        p.append(boot["p_value"])
        chi2_p.append(chi_square_test(data, stats.norm, params)[1])
    assert 0.82 < np.mean(covered) < 0.95
    assert 0.02 <= np.mean(np.array(p) <= 0.05) <= 0.09
    assert np.mean(np.array(chi2_p) < 0.05) < 0.11


def test_chi_square_sees_a_wrong_model_and_needs_enough_values():
    data = np.random.default_rng(1).exponential(5, 300)
    assert chi_square_test(data, stats.norm, stats.norm.fit(data))[1] < 1e-6
    assert np.isnan(chi_square_test(data[:12], stats.norm, stats.norm.fit(data[:12]))[1])
