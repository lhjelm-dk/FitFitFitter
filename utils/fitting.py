"""
Distribution fitting and ranking utilities for fitfitfit
"""

import warnings

import numpy as np
from scipy import stats


# List of distributions to fit
DISTRIBUTIONS = [
    {'name': 'Normal', 'func': stats.norm},
    {'name': 'Lognormal', 'func': stats.lognorm},
    {'name': 'Exponential', 'func': stats.expon},
    {'name': 'Weibull (minimum)', 'func': stats.weibull_min},
    {'name': 'Gamma', 'func': stats.gamma},
    {'name': 'Beta', 'func': stats.beta},
    {'name': 'Triangular', 'func': stats.triang},
    {'name': 'Logistic', 'func': stats.logistic},
    {'name': 'Generalized Extreme Value (GEV)', 'func': stats.genextreme},
    {'name': 'Pareto', 'func': stats.pareto},
    {'name': 'Uniform', 'func': stats.uniform},
    {'name': 'Inverse Gaussian', 'func': stats.invgauss},
    {'name': 'Burr', 'func': stats.burr},
    {'name': 'Rayleigh', 'func': stats.rayleigh},
    {'name': 'Nakagami', 'func': stats.nakagami},
    {'name': 'Laplace', 'func': stats.laplace},
    {'name': 'Gumbel (Right)', 'func': stats.gumbel_r},
    {'name': 'Log-Logistic', 'func': stats.fisk},
    {'name': 'Cauchy', 'func': stats.cauchy},
    {'name': 'Half-Normal', 'func': stats.halfnorm},
    {'name': 'Maxwell', 'func': stats.maxwell},
    {'name': 'Generalized Pareto', 'func': stats.genpareto},
    {'name': 'Johnson SU', 'func': stats.johnsonsu},
    {'name': 'Johnson SB', 'func': stats.johnsonsb},
]


# Shapes to start the optimiser from. SciPy's own start can end in a poor local
# optimum, or in a fit that gives some of the data zero probability.
# Distributions not listed here use loc and scale only.
SHAPE_STARTS = {
    'Lognormal': [(0.1,), (0.3,), (1.0,)],
    'Weibull (minimum)': [(1.2,), (2.0,), (3.5,)],
    'Gamma': [(1.5,), (5.0,), (30.0,)],
    'Beta': [(2.0, 2.0), (2.0, 5.0), (5.0, 2.0)],
    'Triangular': [(0.2,), (0.5,), (0.8,)],
    'Generalized Extreme Value (GEV)': [(0.1,), (-0.1,), (0.4,)],
    'Pareto': [(2.5,), (5.0,)],
    'Inverse Gaussian': [(0.1,), (0.5,), (1.5,)],
    'Burr': [(3.0, 1.0), (5.0, 0.5), (8.0, 2.0)],
    'Nakagami': [(0.6,), (1.0,), (3.0,)],
    'Log-Logistic': [(3.0,), (8.0,)],
    'Generalized Pareto': [(-0.3,), (0.1,)],
    'Johnson SU': [(0.0, 1.5), (-1.0, 1.5), (1.0, 1.5)],
    'Johnson SB': [(0.0, 1.0), (1.0, 1.0), (-1.0, 1.0)],
}

NAME_BY_FUNC = {d['func'].name: d['name'] for d in DISTRIBUTIONS}


def log_likelihood(data, dist_func, params):
    """
    Log-likelihood of the data; -inf if any point has zero probability.

    Some densities go to infinity at the edge of their support, so a fit could
    look perfect by putting that edge on a data point. The density at a point is
    therefore capped at its average over a step of 1/1000 of the data range.
    """
    data = np.asarray(data, dtype=float)
    with np.errstate(all='ignore'):
        logpdf = dist_func.logpdf(data, *params)
        step = np.ptp(data) / 1000
        if step > 0:
            cdf = dist_func.cdf(data, *params)
            mass = np.maximum(dist_func.cdf(data + step, *params) - cdf,
                              cdf - dist_func.cdf(data - step, *params))
            # Far in a tail the mass can round to zero; the density is fine there
            cap = np.where(mass > 0, np.log(mass / step), np.inf)
            logpdf = np.minimum(logpdf, cap)
        total = np.sum(logpdf)
    return total if np.isfinite(total) else -np.inf


def _starting_points(data, dist_func):
    """Parameter sets that match the data's quartiles and cover all the data."""
    q25, q50, q75 = np.percentile(data, [25, 50, 75])
    data_min, data_max = np.min(data), np.max(data)
    margin = 0.05 * (data_max - data_min)
    starts = []
    for shapes in SHAPE_STARTS.get(NAME_BY_FUNC.get(dist_func.name), [()]):
        z25, z50, z75 = dist_func.ppf([0.25, 0.5, 0.75], *shapes)
        scale = (q75 - q25) / (z75 - z25)
        loc = q50 - scale * z50
        low, high = dist_func.support(*shapes)
        if np.isfinite(low) and np.isfinite(high):
            if loc + scale * low >= data_min or loc + scale * high <= data_max:
                scale = (data_max - data_min + 2 * margin) / (high - low)
                loc = data_min - margin - scale * low
        elif np.isfinite(low) and loc + scale * low >= data_min:
            scale = (q50 - data_min + margin) / (z50 - low)
            loc = data_min - margin - scale * low
        elif np.isfinite(high) and loc + scale * high <= data_max:
            scale = (data_max + margin - q50) / (high - z50)
            loc = data_max + margin - scale * high
        if np.isfinite(loc) and np.isfinite(scale) and scale > 0:
            starts.append((*shapes, loc, scale))
    return starts


def fit_distribution(data, dist_func):
    """
    Fit a distribution by maximum likelihood, from several starting points.

    Parameters:
    -----------
    data : array-like
        Input data to fit
    dist_func : scipy.stats distribution
        Distribution function to fit

    Returns:
    --------
    params : tuple or None
        Fitted parameters. None if no fit gives every data point a non-zero
        probability.
    ks_stat : float
        Kolmogorov-Smirnov statistic
    p_value : float
        Standard KS p-value. Too high, because the parameters were fitted to the
        same data; see bootstrap_ks_pvalue.
    """
    data = np.asarray(data, dtype=float)
    best_params, best_ll = None, -np.inf

    def consider(params):
        nonlocal best_params, best_ll
        params = tuple(float(p) for p in params)
        if not np.all(np.isfinite(params)) or params[-1] <= 0:
            return
        ll = log_likelihood(data, dist_func, params)
        if ll > best_ll:
            best_params, best_ll = params, ll

    def try_fit(*args, **kwargs):
        try:
            consider(dist_func.fit(data, *args, **kwargs))
        except Exception:
            pass  # this start did not work; the others still can

    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        try_fit()
        if np.min(data) > 0:
            try_fit(floc=0)
        starts = _starting_points(data, dist_func)
        starts.sort(key=lambda p: log_likelihood(data, dist_func, p), reverse=True)
        for start in starts[:2]:
            consider(start)
            try_fit(*start[:-2], loc=start[-2], scale=start[-1])
        # Polish the winner: the simplex search can stop early
        if best_params is not None:
            try_fit(*best_params[:-2], loc=best_params[-2], scale=best_params[-1])

    if best_params is None:
        return None, np.inf, 0.0
    ks_stat, p_value = stats.kstest(data, lambda x: dist_func.cdf(x, *best_params))
    return best_params, ks_stat, p_value


def bootstrap_fit(data, dist_func, params, n_boot=199, seed=0):
    """
    Parametric bootstrap: draw samples from the fitted distribution and refit each one.

    Returns:
    --------
    dict or None
        'params': one row of refitted parameters per sample
        'p_value': KS p-value that allows for the parameters having been fitted
        to the same data, i.e. how often a refitted KS statistic is at least as
        large as the observed one
        None if more than a tenth of the refits fail.
    """
    data = np.asarray(data, dtype=float)
    rng = np.random.default_rng(seed)
    observed = stats.kstest(data, lambda x: dist_func.cdf(x, *params)).statistic
    refits, simulated = [], []
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for _ in range(n_boot):
            sample = dist_func.rvs(*params, size=len(data), random_state=rng)
            try:
                refit = dist_func.fit(sample, *params[:-2], loc=params[-2], scale=params[-1])
                if np.isfinite(log_likelihood(sample, dist_func, refit)):
                    simulated.append(stats.kstest(sample, lambda x: dist_func.cdf(x, *refit)).statistic)
                    refits.append([float(p) for p in refit])
            except Exception:
                continue
    if len(refits) < 0.9 * n_boot:
        return None
    return {
        'params': np.array(refits),
        'p_value': (1 + np.sum(np.array(simulated) >= observed)) / (1 + len(simulated)),
    }


def quantile_range(dist_func, boot, q, level=0.90):
    """Uncertainty range (low, high) of the fitted value at cumulative probability q."""
    values = np.array([dist_func.ppf(q, *p) for p in boot['params']])
    tail = 100 * (1 - level) / 2
    return tuple(np.nanpercentile(values, [tail, 100 - tail]))


def exceedance_band(dist_func, boot, x, level=0.90):
    """Uncertainty band (low, high) of the probability of exceeding each x."""
    curves = np.array([dist_func.sf(x, *p) for p in boot['params']])
    tail = 100 * (1 - level) / 2
    return np.nanpercentile(curves, [tail, 100 - tail], axis=0)


def chi_square_test(data, dist_func, params):
    """
    Chi-square test with bins of equal probability under the fitted distribution.

    Every bin expects the same count (at least 5), so the tails are included.
    Returns (statistic, p-value), or NaNs if there are too few values.
    """
    n = len(data)
    n_bins = min(int(2 * n ** 0.4), n // 5)
    dof = n_bins - 1 - len(params)
    if dof < 1:
        return np.nan, np.nan
    u = dist_func.cdf(data, *params)
    if not np.all(np.isfinite(u)):
        return np.nan, np.nan
    counts, _ = np.histogram(u, bins=n_bins, range=(0, 1))
    expected = n / n_bins
    statistic = float(np.sum((counts - expected) ** 2) / expected)
    return statistic, float(stats.chi2.sf(statistic, dof))


def aicc(data, dist_func, params):
    """AIC with the small-sample correction: 2k - 2ln(L) + 2k(k+1)/(n-k-1)."""
    n, k = len(data), len(params)
    if n - k - 1 <= 0:
        return np.inf
    return 2 * k - 2 * log_likelihood(data, dist_func, params) + 2 * k * (k + 1) / (n - k - 1)


def plotting_positions(n):
    """Cumulative probabilities (i - 0.5) / n of n sorted values."""
    return (np.arange(1, n + 1) - 0.5) / n


def data_mode(data):
    """Peak of a smoothed density. The most repeated value means little for continuous data."""
    data = np.asarray(data, dtype=float)
    if np.ptp(data) == 0:
        return float(data[0])
    if len(data) > 5000:  # the peak does not need every value
        data = np.quantile(data, np.linspace(0, 1, 5000))
    x = np.linspace(data.min(), data.max(), 512)
    return float(x[np.argmax(stats.gaussian_kde(data)(x))])


def distribution_mode(dist_func, params):
    """Peak of the fitted density."""
    low, high = dist_func.ppf([0.001, 0.999], *params)
    x = np.unique(np.concatenate([np.linspace(low, high, 2000), dist_func.ppf(np.linspace(0.001, 0.999, 999), *params)]))
    with np.errstate(all='ignore'):
        pdf = dist_func.pdf(x, *params)
    return float(x[np.nanargmax(pdf)])


def anderson_darling(data, dist_func, params):
    """Anderson-Darling statistic A² of the data against the fitted distribution."""
    x = np.sort(np.asarray(data, dtype=float))
    n = len(x)
    i = np.arange(1, n + 1)
    with np.errstate(all='ignore'):
        a2 = -n - np.mean((2 * i - 1) * (dist_func.logcdf(x, *params) + dist_func.logsf(x[::-1], *params)))
    return float(a2) if np.isfinite(a2) else np.nan


def sort_results(results, rank_by='AICc'):
    """Return the results ranked by 'AICc' or by 'KS statistic', best first."""
    key = 'ks_stat' if rank_by == 'KS statistic' else 'aicc'
    return sorted(results, key=lambda r: r[key])


def rank_distributions(data):
    """
    Fit all distributions and rank them by AICc (lower is better).

    A distribution is left out if no fit gives every data point a non-zero
    probability.

    Returns:
    --------
    results : list of dicts
        Each dict contains: name, params, ks_stat, p_value, aicc, delta (AICc above the best),
        weight (relative support among the fitted distributions), ad_stat, chi2_stat, chi2_pvalue
    """
    results = []

    for dist_info in DISTRIBUTIONS:
        params, ks_stat, p_value = fit_distribution(data, dist_info['func'])

        if params is not None:
            dist_func = dist_info['func']
            dist_name = dist_info['name']

            ad_stat = anderson_darling(data, dist_func, params)

            chi2_stat, chi2_pvalue = chi_square_test(data, dist_func, params)

            results.append({
                'name': dist_name,
                'params': params,
                'ks_stat': ks_stat,
                'p_value': p_value,
                'aicc': aicc(data, dist_func, params),
                'ad_stat': ad_stat,
                'chi2_stat': chi2_stat,
                'chi2_pvalue': chi2_pvalue,
                'dist_func': dist_func
            })

    if results:
        delta = np.array([r['aicc'] for r in results])
        delta = delta - delta.min()
        weights = np.exp(-delta / 2)
        weights = weights / weights.sum()
        for r, d, w in zip(results, delta, weights):
            r['delta'], r['weight'] = float(d), float(w)

    return sort_results(results)


def format_params(dist_name, params):
    """
    Format distribution parameters for display.
    
    Parameters:
    -----------
    dist_name : str
        Name of the distribution
    params : tuple
        Fitted parameters (shape, loc, scale) or similar
        
    Returns:
    --------
    formatted : str
        Formatted parameter string
    """
    if dist_name == 'Normal':
        # (loc, scale)
        return f"μ={params[0]:.4f}, σ={params[1]:.4f}"
    elif dist_name == 'Lognormal':
        # (s, loc, scale) where s is shape
        return f"s={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Exponential':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Weibull (minimum)':
        # (c, loc, scale) where c is shape
        return f"c={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Gamma':
        # (a, loc, scale) where a is shape
        return f"a={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Beta':
        # (a, b, loc, scale) where a and b are shape parameters
        return f"a={params[0]:.4f}, b={params[1]:.4f}, loc={params[2]:.4f}, scale={params[3]:.4f}"
    elif dist_name == 'Triangular':
        # (c, loc, scale) where c is shape parameter
        return f"c={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Logistic':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Generalized Extreme Value (GEV)':
        # (c, loc, scale) where c is shape parameter
        return f"c={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Pareto':
        # (b, loc, scale) where b is shape parameter
        return f"b={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Uniform':
        # (loc, scale) where scale is the width
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Inverse Gaussian':
        # (mu, loc, scale) where mu is shape parameter
        return f"μ={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Burr':
        # (c, d, loc, scale) where c and d are shape parameters
        return f"c={params[0]:.4f}, d={params[1]:.4f}, loc={params[2]:.4f}, scale={params[3]:.4f}"
    elif dist_name == 'Rayleigh':
        # (loc, scale) where scale is the mode parameter
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Nakagami':
        # (nu, loc, scale) where nu is shape parameter
        return f"ν={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Laplace':
        # (loc, scale) where scale is the diversity parameter
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Gumbel (Right)':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Log-Logistic':
        # (c, loc, scale) where c is shape parameter
        return f"c={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Cauchy':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Half-Normal':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Maxwell':
        # (loc, scale)
        return f"loc={params[0]:.4f}, scale={params[1]:.4f}"
    elif dist_name == 'Generalized Pareto':
        # (c, loc, scale) where c is shape parameter
        return f"c={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}"
    elif dist_name == 'Johnson SU':
        # (a, b, loc, scale) where a and b are shape parameters
        return f"a={params[0]:.4f}, b={params[1]:.4f}, loc={params[2]:.4f}, scale={params[3]:.4f}"
    elif dist_name == 'Johnson SB':
        # (a, b, loc, scale) where a and b are shape parameters
        return f"a={params[0]:.4f}, b={params[1]:.4f}, loc={params[2]:.4f}, scale={params[3]:.4f}"
    else:
        return str(params)


def get_param_names(dist_name):
    """
    Get parameter names for a distribution.
    
    Parameters:
    -----------
    dist_name : str
        Name of the distribution
        
    Returns:
    --------
    param_names : list
        List of parameter names
    """
    if dist_name == 'Normal':
        return ['loc (μ)', 'scale (σ)']
    elif dist_name == 'Lognormal':
        return ['shape (s)', 'loc', 'scale']
    elif dist_name == 'Exponential':
        return ['loc', 'scale (λ)']
    elif dist_name == 'Weibull (minimum)':
        return ['shape (c)', 'loc', 'scale']
    elif dist_name == 'Gamma':
        return ['shape (a)', 'loc', 'scale']
    elif dist_name == 'Beta':
        return ['shape (a)', 'shape (b)', 'loc', 'scale']
    elif dist_name == 'Triangular':
        return ['shape (c)', 'loc', 'scale']
    elif dist_name == 'Logistic':
        return ['loc', 'scale']
    elif dist_name == 'Generalized Extreme Value (GEV)':
        return ['shape (c)', 'loc', 'scale']
    elif dist_name == 'Pareto':
        return ['shape (b)', 'loc', 'scale']
    elif dist_name == 'Uniform':
        return ['loc', 'scale']
    elif dist_name == 'Inverse Gaussian':
        return ['shape (μ)', 'loc', 'scale']
    elif dist_name == 'Burr':
        return ['shape (c)', 'shape (d)', 'loc', 'scale']
    elif dist_name == 'Rayleigh':
        return ['loc', 'scale']
    elif dist_name == 'Nakagami':
        return ['shape (ν)', 'loc', 'scale']
    elif dist_name == 'Laplace':
        return ['loc', 'scale']
    elif dist_name == 'Gumbel (Right)':
        return ['loc', 'scale']
    elif dist_name == 'Log-Logistic':
        return ['shape (c)', 'loc', 'scale']
    elif dist_name == 'Cauchy':
        return ['loc', 'scale']
    elif dist_name == 'Half-Normal':
        return ['loc', 'scale']
    elif dist_name == 'Maxwell':
        return ['loc', 'scale']
    elif dist_name == 'Generalized Pareto':
        return ['shape (c)', 'loc', 'scale']
    elif dist_name == 'Johnson SU':
        return ['shape (a)', 'shape (b)', 'loc', 'scale']
    elif dist_name == 'Johnson SB':
        return ['shape (a)', 'shape (b)', 'loc', 'scale']
    else:
        return []


def get_default_bounds(dist_name, data):
    """
    Get default parameter bounds for sliders based on data.
    
    Parameters:
    -----------
    dist_name : str
        Name of the distribution
    data : array-like
        Input data
        
    Returns:
    --------
    bounds : dict
        Dictionary with parameter names as keys and (min, max) tuples as values
    """
    data_min = np.min(data)
    data_max = np.max(data)
    data_mean = np.mean(data)
    data_std = np.std(data)
    data_range = data_max - data_min
    
    # Calculate more appropriate bounds based on data characteristics
    # For loc parameters, use data range with some padding
    loc_min = max(data_min - data_range * 0.5, data_min - data_std * 3)
    loc_max = min(data_max + data_range * 0.5, data_max + data_std * 3)
    
    # For scale parameters, use data standard deviation or range as appropriate
    # Scale should typically be positive and related to data spread
    scale_min = max(0.001, data_std * 0.01)  # Very small minimum
    scale_max = max(data_std * 10, data_range * 2)  # Generous maximum
    
    bounds = {}
    
    if dist_name == 'Normal':
        bounds['loc (μ)'] = (loc_min, loc_max)
        bounds['scale (σ)'] = (scale_min, min(scale_max, data_std * 5))
    elif dist_name == 'Lognormal':
        bounds['shape (s)'] = (0.1, 5.0)
        bounds['loc'] = (loc_min, min(loc_max, data_max + data_std))
        bounds['scale'] = (max(0.1, data_mean * 0.1), max(data_mean * 2, data_max * 1.5))
    elif dist_name == 'Exponential':
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        # For exponential, scale is related to mean (1/rate)
        bounds['scale (λ)'] = (0.01, max(data_mean * 5, data_max * 2))
    elif dist_name == 'Weibull (minimum)':
        bounds['shape (c)'] = (0.1, 10.0)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_range * 2, data_max * 3))
    elif dist_name == 'Gamma':
        bounds['shape (a)'] = (0.1, 20.0)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        # For Gamma, scale relates to variance/mean ratio
        if data_mean > 0:
            bounds['scale'] = (max(0.1, data_std * 0.1), max(data_std * 3, data_mean * 2))
        else:
            bounds['scale'] = (0.1, scale_max)
    elif dist_name == 'Beta':
        # Beta distribution needs to be scaled to fit data range
        bounds['shape (a)'] = (0.1, 20.0)
        bounds['shape (b)'] = (0.1, 200.0)  # Wider range for shape (b)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_range * 0.1), data_range * 5)
    elif dist_name == 'Triangular':
        bounds['shape (c)'] = (0.0, 1.0)  # c is between 0 and 1
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_range * 0.1), data_range * 4)
    elif dist_name == 'Logistic':
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Generalized Extreme Value (GEV)':
        bounds['shape (c)'] = (-5.0, 5.0)  # Shape parameter can be negative or positive
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Pareto':
        bounds['shape (b)'] = (0.1, 10.0)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_range * 1.5, data_max * 2))
    elif dist_name == 'Uniform':
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_range * 0.1), data_range * 3)
    elif dist_name == 'Inverse Gaussian':
        bounds['shape (μ)'] = (max(0.1, data_mean * 0.1), data_mean * 5)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Burr':
        bounds['shape (c)'] = (0.1, 10.0)
        bounds['shape (d)'] = (0.1, 10.0)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_range * 1.5, data_max * 2))
    elif dist_name == 'Rayleigh':
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_std * 3, data_mean * 2))
    elif dist_name == 'Nakagami':
        bounds['shape (ν)'] = (0.5, 10.0)  # nu >= 0.5
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_std * 3, data_mean * 2))
    elif dist_name == 'Laplace':
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Gumbel (Right)':
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Log-Logistic':
        bounds['shape (c)'] = (0.1, 10.0)
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_mean * 0.1), max(data_mean * 2, data_max * 1.5))
    elif dist_name == 'Cauchy':
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Half-Normal':
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Maxwell':
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_std * 3, data_mean * 2))
    elif dist_name == 'Generalized Pareto':
        bounds['shape (c)'] = (-2.0, 2.0)  # Can be negative or positive
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_std * 0.1), max(data_range * 2, data_std * 5))
    elif dist_name == 'Johnson SU':
        bounds['shape (a)'] = (-5.0, 5.0)  # Can be negative or positive
        bounds['shape (b)'] = (0.1, 5.0)  # Must be positive
        bounds['loc'] = (loc_min, loc_max)
        bounds['scale'] = (scale_min, min(scale_max, data_std * 3))
    elif dist_name == 'Johnson SB':
        bounds['shape (a)'] = (-5.0, 5.0)  # Can be negative or positive
        bounds['shape (b)'] = (0.1, 5.0)  # Must be positive
        bounds['loc'] = (loc_min, min(loc_max, data_min + data_std))
        bounds['scale'] = (max(0.1, data_range * 0.1), data_range * 3)
    
    return bounds

