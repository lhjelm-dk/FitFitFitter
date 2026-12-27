from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from utils.fitting import (DISTRIBUTIONS, anderson_darling, bootstrap_ks_pvalue, fit_distribution,
                           log_likelihood, rank_distributions, sort_results)

TEST_DATA = pd.read_csv(Path(__file__).parent.parent / "data" / "default_data.csv")["value"].values


@pytest.fixture(scope="module")
def results():
    return rank_distributions(TEST_DATA)


def test_every_fit_covers_all_the_data(results):
    assert len(results) == len(DISTRIBUTIONS)
    for r in results:
        assert np.all(r["dist_func"].pdf(TEST_DATA, *r["params"]) > 0), r["name"]
        assert np.isfinite(r["aic"]), r["name"]


def test_gev_is_at_least_as_good_as_its_special_case(results):
    by_name = {r["name"]: r for r in results}
    gev, gumbel = by_name["Generalized Extreme Value (GEV)"], by_name["Gumbel (Right)"]
    assert gev["aic"] <= gumbel["aic"] + 2.01  # one extra parameter costs 2
    assert gev["ks_stat"] < 0.1


def test_ranking(results):
    assert [r["aic"] for r in results] == sorted(r["aic"] for r in results)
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


def test_corrected_p_value_rejects_a_true_model_about_5_percent_of_the_time():
    rng = np.random.default_rng(5)
    p = []
    for i in range(300):
        data = rng.normal(400, 120, 36)
        p.append(bootstrap_ks_pvalue(data, stats.norm, stats.norm.fit(data), n_boot=99, seed=i))
    assert 0.02 <= np.mean(np.array(p) <= 0.05) <= 0.085
    assert 0.4 < np.median(p) < 0.6
