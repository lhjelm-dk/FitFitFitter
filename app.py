"""
FitFitFitter - Interactive Distribution Fitting and Statistical Analysis Tool
A Streamlit application for analyzing data and fitting probability distributions.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from io import BytesIO
try:
    from openpyxl import Workbook
    from openpyxl.chart import ScatterChart, LineChart, BarChart, Reference, Series
    from openpyxl.chart.marker import DataPoint
    from openpyxl.chart.axis import DateAxis, NumericAxis
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

# Set seaborn color palette
sns.set_palette("husl")

# Import utilities
from utils.fitting import (
    rank_distributions, 
    format_params, 
    get_param_names, 
    get_default_bounds,
    sort_results,
    fit_distribution,
    bootstrap_fit,
    quantile_range,
    exceedance_band,
    aicc,
    plotting_positions,
    data_mode,
    distribution_mode,
    DISTRIBUTIONS
)

# Page configuration
st.set_page_config(
    page_title="FitFitFitter - Distribution Fitting Tool",
    layout="wide"
)

# Title
st.title("FitFitFitter")
st.markdown("**Interactive Distribution Fitting and Statistical Analysis Tool**")

def show_help():
    """The guides in the Help tab."""
    with st.expander("Quick Start Guide", expanded=False):
        st.markdown("""
    ### Getting Started
    
    1. **Input Your Data**
       - **Upload File**: Supports multiple formats (CSV, TXT, Excel .xlsx/.xls, JSON, Parquet)
         - After uploading, a preview table shows the first 10 rows
         - Select which numeric column to analyze (auto-detected if multiple columns exist)
         - Optional data cleaning: remove non-numeric values, zeros, or clip outliers above P99
         - Your uploaded dataset is cached - use "Reload Last Data" if you refresh the page
       - **Paste Values**: Paste comma-separated values or tabular data (e.g., column from Excel)
       - **Use Test Data**: Explore the tool with the provided example dataset
       - Ensure you have at least 10 valid numeric values. Negative values are included unless you choose to leave them out
    
    2. **View Descriptive Statistics**
       - Once data is loaded, basic statistics are automatically displayed
       - Includes: count, mean, min, max, standard deviation, and percentiles (P10, P50, P90). Choose in the sidebar whether P10 is the low or the high value
       - **Skewness** and **Kurtosis** describe data shape (asymmetry and tail weight)
       - Use these shape metrics to guide distribution selection
    
    3. **Automatic Distribution Fitting** (tab **Fit and compare**)
       - Click "Fit Distributions" to automatically fit multiple distributions to your data
       - Results are ranked by **AICc** (lower = better fit); you can switch to the **Kolmogorov-Smirnov (KS) statistic**
       - A distribution is left out if no fit gives every data point a non-zero probability
       - Review the top fits with their parameters and goodness-of-fit statistics
       - View **Q-Q plots, P-P plots, Histogram+PDF overlays, and CDF Difference plots** for visual diagnostics
       - Get **LaTeX and Excel formulas** for each fitted distribution
       - Open **Fit details** for uncertainty ranges, diagnostic plots and formulas of one distribution
       - Set the plot layout, x-axis range, bins and log scale in the sidebar
       - 📖 **For detailed interpretation**: See "Understanding Goodness-of-Fit Tests" section below
    
    4. **Interactive Manual Fitting**
       - Select a distribution type from the dropdown
       - Adjust parameters, starting from the best fit
       - Watch the curve update on the plot
       - Compare your manual fit with the empirical data
    
    ### Understanding the Plots
    
    - **Grey dots**: Your data, as the share of values exceeding each value (1 - CDF)
    - **Coloured lines**: The same for the fitted distributions
    - **Shaded band**: Approximate 90% uncertainty range of the best fit
    - **Grey bars**: Histogram of your data, as a density
    - **Filled area**: Density of the best fit, on the same scale as the histogram
    - **Dotted lines**: P10, P50 and P90 of the best fit
    
    Choose **Separate cumulative and density** in the sidebar to split the plot in two.
    
    ### Interpreting Results (Quick Reference)
    
    The tool provides several goodness-of-fit statistics to help you evaluate distribution fits:
    
    - **AICc** (Default ranking): Lower values = better relative fit, allowing for the number of parameters (only meaningful when comparing models on same data).
    - **KS Statistic**: Lower values = better fit.
    - **P-value**: p < 0.05 indicates a poor fit. A high value is not evidence of a good fit, because the parameters were fitted to the same data. With **Show uncertainty ranges** on, the p-value under Fit details is corrected for this.
    - **Chi-square Test**: Compares observed vs. expected frequencies. p ≥ 0.05 suggests good fit.
    - **Anderson-Darling**: Lower values = better fit, especially in the tails.
    - **Visual Diagnostics**: Q-Q and P-P plots show quantile and probability matching. CDF Difference plot shows systematic biases in cumulative probability estimation.
    
    **For detailed explanations, mathematical foundations, and interpretation guidelines**, see the **"Understanding Goodness-of-Fit Tests"** section below.
    """)

    with st.expander("Understanding Goodness-of-Fit Tests", expanded=False):
        st.markdown("""
    ### Overview
    
    This section provides detailed explanations of the statistical tests used to evaluate distribution fits. The tool ranks distributions by **AICc** (or, if you choose, the **Kolmogorov-Smirnov (KS) statistic**), with the other tests (Chi-square, Anderson-Darling) providing complementary information for comprehensive assessment.
    
    
    ---
    
    ### Kolmogorov-Smirnov (KS) Test
    
    #### Mathematical Foundation
    
    The KS statistic measures the **supremum** (maximum) distance between the empirical cumulative distribution function (ECDF) and the theoretical cumulative distribution function (CDF) of the fitted distribution:
    
    $$D_n = \\sup_x |F_n(x) - F(x)|$$
    
    where:
    - $F_n(x)$ is the empirical CDF: $F_n(x) = \\frac{1}{n}\\sum_{i=1}^{n} I_{[x_i \\leq x]}$
    - $F(x)$ is the theoretical CDF of the fitted distribution
    - $n$ is the sample size
    - $I_{[x_i \\leq x]}$ is the indicator function
    
    **Key properties**:
    - **Non-parametric**: Makes no assumptions about the underlying distribution
    - **Distribution-free**: Critical values depend only on sample size, but only if the parameters were not estimated from the same data
    - **Sensitive to all deviations**: Detects differences in location, scale, and shape
    
    #### Interpretation Guidelines
    
    | KS Statistic | Interpretation | Action |
    |:------------|:--------------|:------|
    | < 0.05 | Excellent fit | Distribution is a very good model |
    | 0.05 - 0.10 | Good fit | Distribution adequately describes the data |
    | 0.10 - 0.20 | Acceptable fit | Distribution reasonably matches data, but consider alternatives |
    | > 0.20 | Poor fit | Distribution does not fit well; try other distributions |
    
    **Note**: These thresholds are general guidelines. Consider your specific application context and sample size.
    
    #### KS Statistic vs P-value
    
    - **KS Statistic ($D_n$)**: The actual maximum distance between ECDF and CDF (lower = better fit)
    - **P-value**: The probability of observing a KS statistic this large or larger under the null hypothesis that the data comes from the fitted distribution
      - **Null hypothesis ($H_0$)**: Data follows the fitted distribution
      - **High p-value** (e.g., p > 0.05): Cannot reject $H_0$; data is consistent with the distribution
      - **Low p-value** (e.g., p < 0.05): Reject $H_0$; data is unlikely to come from this distribution
    
    **Why the standard p-value is too high here**: It assumes the parameters were chosen without looking at the data. This tool fits them to the same data, so the curve is always closer than the test expects. A low p-value still means a poor fit, but a high one proves little.
    
    **Corrected p-value**: Simulates samples from the fitted distribution, refits each one, and reports how often the simulated KS statistic is at least as large as yours (a parametric bootstrap).
    
    #### Ranking by KS Statistic
    
    1. **Visual correspondence**: The KS statistic directly corresponds to the maximum gap you see between data points and fitted curve on the inverse CDF plot
    2. **Robustness**: Works well across different sample sizes (though critical values adjust with n)
    3. **Comparability**: Allows ranking different distributions on the same scale
    4. **No distributional assumptions**: Works for any continuous distribution
    5. **Limitation**: Does not allow for the number of parameters, so it favours flexible distributions
    
    #### Visual Interpretation
    
    On the cumulative plot (1 - CDF):
    - **Grey dots**: Your empirical data points
    - **Colored lines**: Fitted distribution curves
    - **KS statistic**: The maximum vertical distance between the data points and the fitted curve
    - **Better fits**: Show fitted lines closely following data points with minimal gaps
    
    #### Further Reading
    
    - **Wikipedia**: [Kolmogorov–Smirnov test](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test)
    - **Scipy Documentation**: [scipy.stats.kstest](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kstest.html)
    - **Statistical Text**: Massey, F. J. (1951). "The Kolmogorov-Smirnov Test for Goodness of Fit." *Journal of the American Statistical Association*, 46(253), 68-78.
    
    ---
    
    ### Akaike Information Criterion (AICc) (Default Ranking Criterion)
    
    #### Mathematical Foundation
    
    AIC is a model selection criterion that balances goodness-of-fit with model complexity:
    
    $$\\text{AIC} = 2k - 2\\ln(L)$$
    
    where:
    - $k$ is the number of parameters in the model
    - $L$ is the maximum likelihood value
    - $\\ln(L)$ is the log-likelihood
    
    **Derivation**: Based on information theory, AIC estimates the relative information loss when using a model to approximate reality. The penalty term ($2k$) prevents overfitting by penalizing models with more parameters.
    
    **AICc** adds a correction for small samples, $\\frac{2k(k+1)}{n-k-1}$, where $n$ is the number of values. It approaches AIC for large samples.
    
    **ΔAICc** is the difference from the best fit, and **weight** is $e^{-\\Delta/2}$ scaled to sum to 100%: the relative support among the fitted distributions, not the probability that one is true.
    
    #### Interpretation
    
    - **Lower AIC = Better relative fit**: Among models fitted to the same data, the model with the lowest AIC is preferred
    - **Relative measure**: AIC values are only meaningful when comparing models on the **same dataset**
    - **Absolute values**: The absolute AIC value has no meaning; only differences matter
    - **Rule of thumb**: Below 2, the fits are practically tied; 2-6 suggests moderate evidence for the better model; >10 suggests strong evidence
    
    #### When to Use AIC
    
    - **Model comparison**: Choose between distributions with different numbers of parameters
    - **Complexity penalty**: Prefer simpler models when fit is similar (parsimony principle)
    - **Not for**: Absolute goodness-of-fit assessment (use KS test for that)
    
    #### Limitations
    
    - Requires maximum likelihood estimation (used in this tool)
    - Assumes large sample sizes (asymptotic property)
    - Only valid for comparing models on identical data
    
    #### Further Reading
    
    - **Wikipedia**: [Akaike Information Criterion](https://en.wikipedia.org/wiki/Akaike_information_criterion)
    - **Burnham & Anderson (2002)**: *Model Selection and Multimodel Inference: A Practical Information-Theoretic Approach*
    
    ---
    
    ### Chi-Square Goodness-of-Fit Test
    
    #### Mathematical Foundation
    
    The Chi-square test compares observed frequencies in histogram bins with expected frequencies under the fitted distribution:
    
    $$\\chi^2 = \\sum_{i=1}^{k} \\frac{(O_i - E_i)^2}{E_i}$$
    
    where:
    - $O_i$ is the observed frequency in bin $i$
    - $E_i$ is the expected frequency in bin $i$ under the fitted distribution
    - $k$ is the number of bins
    
    Under the null hypothesis that data follows the fitted distribution, the test statistic follows a Chi-square distribution with degrees of freedom:
    
    $$\\text{df} = k - 1 - p$$
    
    where $p$ is the number of fitted parameters.
    
    #### Interpretation
    
    | P-value | Interpretation | Meaning |
    |:--------|:--------------|:--------|
    | ≥ 0.05 | Good fit | Cannot reject $H_0$; observed frequencies match expected frequencies well |
    | < 0.05 | Poor fit | Reject $H_0$; observed and expected frequencies differ significantly |
    
    **Null hypothesis ($H_0$)**: Data follows the fitted distribution (frequencies match expected values)
    
    #### Limitations and Considerations
    
    1. **Bin dependence**: Results sensitive to the number of bins
    2. **Sample size**: Requires sufficient expected frequencies (typically ≥ 5 per bin)
    3. **Equal-probability bins**: Each bin expects the same number of values under the fit, so the tails are included. With too few values the test is not available
    4. **Discrete approximation**: Treats continuous data as discrete bins, which may lose information
    
    **Best practices**:
    - Most reliable with large samples (n > 50)
    - Use as supplementary test alongside KS test
    - Consider visual inspection of histogram + PDF overlay
    
    #### Further Reading
    
    - **Wikipedia**: [Pearson's Chi-squared test](https://en.wikipedia.org/wiki/Pearson%27s_chi-squared_test)
    - **Statistical Text**: Snedecor, G. W., & Cochran, W. G. (1989). *Statistical Methods* (8th ed.), Chapter 6
    
    ---
    
    ### Anderson-Darling Test
    
    #### Mathematical Foundation
    
    The Anderson-Darling test is a modification of the KS test that gives more weight to the tails of the distribution:
    
    $$A^2 = -n - \\frac{1}{n}\\sum_{i=1}^{n}(2i-1)[\\ln F(x_i) + \\ln(1-F(x_{n+1-i}))]$$
    
    where $F(x_i)$ is the CDF of the fitted distribution evaluated at the $i$-th ordered data point.
    
    **Key difference from KS test**: The weight function $(2i-1)$ emphasizes deviations in the tails, making it more sensitive to extreme values.
    
    #### Interpretation
    
    - **Lower values = Better fit**: Unlike KS, Anderson-Darling has distribution-specific critical values
    - **Tail sensitivity**: More likely to detect deviations in distribution tails than KS test
    - **Use case**: Particularly useful when tail behavior is important (e.g., risk assessment, extreme events)
    
    #### Availability
    
    The statistic is calculated for every fitted distribution. It shows N/A when a data point lies exactly on the edge of the fitted distribution, where it is infinite. Critical values are not given.
    
    #### Further Reading
    
    - **Wikipedia**: [Anderson-Darling test](https://en.wikipedia.org/wiki/Anderson%E2%80%93Darling_test)
    - **Original Paper**: Anderson, T. W., & Darling, D. A. (1954). "A Test of Goodness of Fit." *Journal of the American Statistical Association*, 49(268), 765-769.
    - **Scipy Documentation**: [scipy.stats.anderson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson.html)
    
    ---
    
    ### Visual Diagnostic Plots
    
    #### Q-Q Plot (Quantile-Quantile Plot)
    
    Plots empirical quantiles (from your data) against theoretical quantiles (from the fitted distribution).
    
    **Interpretation**:
    - **Points on diagonal line**: Good fit (quantiles match)
    - **Systematic deviations**: Indicates distribution mismatch
    - **Curved patterns**: Suggest distribution shape mismatch (e.g., skewness, tail behavior)
    - **Outliers**: Points far from diagonal indicate extreme values not well captured
    
    #### P-P Plot (Probability-Probability Plot)
    
    Plots empirical cumulative probabilities against theoretical cumulative probabilities.
    
    **Interpretation**:
    - **Points on diagonal line**: Good fit (probabilities match)
    - **S-shaped curve**: Indicates location/scale issues
    - **U-shaped or inverted U**: Suggests shape parameter mismatch
    
    **Q-Q vs P-P**: Q-Q plots are more sensitive to tail deviations; P-P plots are more sensitive to center deviations.
    
    #### Histogram + PDF Overlay
    
    Direct visual comparison of:
    - **Histogram**: Empirical density (what your data looks like)
    - **PDF curve**: Theoretical density (what the distribution predicts)
    
    **Interpretation**: Good fit shows histogram bars aligning with PDF curve shape.
    
    #### CDF Difference Plot
    
    Plots the difference between the theoretical CDF (from fitted distribution) and the empirical CDF (cumulative frequency of sample data) at each data point:
    
    $$\\text{Difference} = F_{\\text{theoretical}}(x_i) - F_{\\text{empirical}}(x_i)$$
    
    where:
    - $F_{\\text{theoretical}}(x_i)$ is the fitted distribution's CDF evaluated at data point $x_i$
    - $F_{\\text{empirical}}(x_i) = \\frac{i-0.5}{n}$ is the empirical cumulative frequency (where $i$ is the rank of $x_i$ in sorted data)
    
    **Interpretation**:
    - **Perfect fit**: Flat line at y=0 (coinciding with x-axis) - theoretical and empirical CDFs match exactly
    - **Positive values**: Fitted distribution overestimates cumulative probability (theoretical CDF > empirical)
    - **Negative values**: Fitted distribution underestimates cumulative probability (theoretical CDF < empirical)
    - **Systematic patterns**: 
      - Curved patterns indicate shape mismatch
      - Consistent offset indicates location/scale issues
      - Oscillations suggest multimodal behavior or distribution mismatch
    
    **Advantages**:
    - Directly shows systematic biases in cumulative probability estimation
    - Easy to interpret: zero line = perfect fit
    - Complements Q-Q and P-P plots by showing signed differences
    - Useful for identifying regions where the distribution fits well or poorly
    
    #### Further Reading
    
    - **Q-Q Plots**: [Wikipedia - Q-Q Plot](https://en.wikipedia.org/wiki/Q%E2%80%93Q_plot)
    - **P-P Plots**: [Wikipedia - P-P Plot](https://en.wikipedia.org/wiki/P%E2%80%93P_plot)
    - **CDF Difference**: Related to the Kolmogorov-Smirnov test, which uses the maximum absolute difference between CDFs
    
    ---
    
    ### Combining Multiple Tests: Best Practices
    
    For reliable distribution assessment, use a multi-test approach:
    
    1. **Primary Ranking**: Use AICc to rank distributions
    2. **Visual Inspection**: Check Q-Q, P-P, and CDF Difference plots for systematic patterns
    3. **Frequency Validation**: Use Chi-square p-value to confirm histogram matching
    4. **Tail Assessment**: Use Anderson-Darling when available (especially for tail-sensitive applications)
    5. **Absolute fit**: Check the KS statistic and the corrected p-value; AICc only compares distributions with each other
    
    **Red flags** (consider different distribution):
    - High KS statistic (> 0.20) or low p-value
    - Systematic patterns in Q-Q, P-P, or CDF Difference plots
    - CDF Difference plot deviates significantly from y=0
    - Low Chi-square p-value (< 0.05)
    - Poor visual match in histogram + PDF overlay
    
    **Strong evidence for good fit**:
    - Low KS statistic (< 0.10) with a corrected p-value above 0.05
    - Points align with diagonal in Q-Q and P-P plots
    - CDF Difference plot stays close to y=0 (x-axis)
    - High Chi-square p-value (≥ 0.05)
    - Good visual alignment in histogram + PDF overlay
    - Consistent results across multiple tests
    
    **Remember**: No single test is perfect. Use multiple tests and visual inspection for robust assessment.
    """)

    with st.expander("Distribution Guide: What Each Distribution Fits", expanded=False):
        st.markdown("""
    ### Available Distributions and Their Typical Applications
    
    **1. Normal (Gaussian) Distribution**
    - **What it fits**: Symmetric, bell-shaped data with no skewness
    - **Typical use cases**: Measurement errors, heights/weights of populations, IQ scores, manufacturing tolerances
    - **Characteristics**: Mean = median = mode, defined by mean (μ) and standard deviation (σ)
    - **When to use**: When data appears symmetric and follows the central limit theorem
    
    **2. Lognormal Distribution**
    - **What it fits**: Positively skewed data where the logarithm is normally distributed
    - **Typical use cases**: Income distributions, stock prices, particle sizes, reaction times, insurance claims
    - **Characteristics**: Right-skewed, cannot take negative values, has a long tail to the right
    - **When to use**: When data is multiplicative or has multiplicative errors, often seen in biological and financial data
    
    **3. Exponential Distribution**
    - **What it fits**: Time between events in a Poisson process (constant rate)
    - **Typical use cases**: Time between failures, waiting times, inter-arrival times, radioactive decay
    - **Characteristics**: Memoryless property, constant hazard rate, right-skewed with mode at zero
    - **When to use**: For modeling waiting times or lifetimes when hazard rate is constant
    
    **4. Weibull Distribution**
    - **What it fits**: Flexible distribution for modeling lifetimes and failure rates
    - **Typical use cases**: Reliability analysis, survival analysis, material strength, wind speed data
    - **Characteristics**: Can model increasing, decreasing, or constant failure rates depending on shape parameter
    - **When to use**: When failure rate changes over time, very flexible for lifetime data
    
    **5. Gamma Distribution**
    - **What it fits**: Waiting times and positive continuous data with skewness
    - **Typical use cases**: Queueing systems, rainfall amounts, insurance losses, service times
    - **Characteristics**: Right-skewed, flexible shape depending on parameters, includes exponential as special case
    - **When to use**: For modeling sums of exponential random variables or when data is positively skewed
    
    **6. Beta Distribution**
    - **What it fits**: Probabilities, proportions, and values bounded between 0 and 1 (can be scaled)
    - **Typical use cases**: Success rates, proportions, market share, proportions of time, Bayesian analysis
    - **Characteristics**: Bounded on [0,1] (or scaled), very flexible shape (U-shaped, J-shaped, symmetric, skewed)
    - **When to use**: When data represents proportions or probabilities, or when bounded between two values
    
    **7. Triangular Distribution**
    - **What it fits**: Data with a clear mode and symmetric or asymmetric triangular shape
    - **Typical use cases**: Project management (PERT), expert opinion modeling, bounded uncertainty, simulations with limited data
    - **Characteristics**: Defined by minimum, mode, and maximum values; symmetric when mode is at center
    - **When to use**: When you have limited data but know min, most likely, and max values
    
    **8. Logistic Distribution**
    - **What it fits**: Similar to Normal but with heavier tails (more outliers)
    - **Typical use cases**: Growth models, S-curves, logit models in regression, neural networks (sigmoid), error distributions
    - **Characteristics**: Symmetric, bell-shaped like Normal but with fatter tails; S-shaped cumulative function
    - **When to use**: When data is symmetric but has more extreme values than Normal distribution allows
    
    **9. Generalized Extreme Value (GEV) Distribution**
    - **What it fits**: Extreme values, maxima or minima from large samples
    - **Typical use cases**: Climate extremes (temperature, rainfall), flood levels, financial risk (VaR), material strength, insurance claims
    - **Characteristics**: Flexible family including Gumbel, Fréchet, and Weibull types; handles heavy tails
    - **When to use**: For modeling extreme events, maximum/minimum values, or when data has very heavy tails
    
    **10. Pareto Distribution**
    - **What it fits**: Power law phenomena with many small values and few large values (80/20 rule)
    - **Typical use cases**: Income/wealth distributions, city sizes, website traffic, file sizes, scientific citations, insurance losses
    - **Characteristics**: Heavy-tailed, right-skewed, follows power law; few large values dominate
    - **When to use**: When data shows scale-free properties or follows Pareto principle (80/20 rule)
    
    **11. Uniform Distribution**
    - **What it fits**: Data with constant probability density over a bounded range (no preference for any value)
    - **Typical use cases**: Random number generation, round-robin scheduling, equal probability events, simulation models, bounded uncertainty
    - **Characteristics**: Flat PDF, symmetric, bounded on [loc, loc+scale]; equal probability for all values in range
    - **When to use**: When all values in a range are equally likely, or when modeling bounded uncertainty with no information about preference
    
    **12. Inverse Gaussian Distribution**
    - **What it fits**: Positive right-skewed data, especially lifetimes and first-passage times
    - **Typical use cases**: Lifetime data, first-passage times in Brownian motion, particle physics, reliability analysis, waiting times with drift
    - **Characteristics**: Right-skewed, always positive, has a mode to the left of mean; flexible shape
    - **When to use**: For modeling positive data with right skew, especially when dealing with first-passage times or when Normal/Gamma don't fit well
    
    **13. Burr Distribution**
    - **What it fits**: Heavy-tailed, flexible right-skewed distributions with two shape parameters
    - **Typical use cases**: Income distributions, insurance claims, survival analysis, reliability data with varying tail behavior
    - **Characteristics**: Very flexible family, can model light to very heavy tails; always positive; includes Pareto and Log-Logistic as special cases
    - **When to use**: When you need flexibility in tail behavior, especially for heavy-tailed or power-law-like data. Useful when single-parameter distributions (Pareto, Exponential) don't fit well.
    
    **14. Rayleigh Distribution**
    - **What it fits**: Positive values with right-skewed shape, especially magnitudes or distances
    - **Typical use cases**: Signal processing, wave propagation, wind speed modeling, radar cross-sections, magnitude of complex random variables
    - **Characteristics**: Always positive, right-skewed, one parameter (scale); special case of Weibull with shape=2
    - **When to use**: For modeling positive magnitudes, distances, or when data represents the magnitude of a 2D vector with normally distributed components
    
    **15. Nakagami Distribution**
    - **What it fits**: Positive values with flexible shape, especially signal amplitudes
    - **Typical use cases**: Wireless communications, fading channels, radar systems, modeling amplitude variations in signal processing
    - **Characteristics**: Always positive, flexible shape parameter (ν ≥ 0.5); includes Rayleigh and half-normal as special cases
    - **When to use**: For modeling signal amplitudes in communications, especially when you need more flexibility than Rayleigh distribution
    
    **16. Laplace (Double Exponential) Distribution**
    - **What it fits**: Symmetric data with heavier tails than normal distribution
    - **Typical use cases**: Economics (price changes), engineering (noise modeling), signal processing, Bayesian statistics, robust regression
    - **Characteristics**: Symmetric, bell-shaped but with heavier tails than Normal; defined by location and scale parameters
    - **When to use**: When data is symmetric but has more outliers than Normal distribution allows, or when you need a distribution with exponential tails
    
    **17. Gumbel (Right) Distribution**
    - **What it fits**: Extreme values, maximum values from large samples
    - **Typical use cases**: Extreme value analysis, hydrology (flood levels), meteorology (temperature extremes), material strength, insurance claims
    - **Characteristics**: Right-skewed, models maximum values; special case of GEV when shape parameter → 0
    - **When to use**: For modeling maximum values or extreme events, especially when GEV shape parameter is near zero
    
    **18. Log-Logistic Distribution**
    - **What it fits**: Positive right-skewed data, similar to lognormal but with heavier tails
    - **Typical use cases**: Survival analysis, economics (income, prices), reliability engineering, duration modeling, growth rates
    - **Characteristics**: Always positive, right-skewed, flexible shape; heavier tails than Lognormal; S-shaped hazard function
    - **When to use**: When data is positive and right-skewed but Lognormal doesn't fit well, especially in survival or reliability contexts
    
    **19. Cauchy Distribution**
    - **What it fits**: Heavy-tailed data with undefined mean and variance
    - **Typical use cases**: Physics (resonance phenomena), signal processing, finance (extreme events), robust statistics, outlier modeling
    - **Characteristics**: Symmetric, bell-shaped center but very heavy tails; undefined mean and variance; special case of Student's t with df=1
    - **When to use**: For modeling data with extreme outliers or when mean/variance are not well-defined. Useful for robust statistical methods.
    
    **20. Half-Normal Distribution**
    - **What it fits**: Positive values with normal-like shape (folded normal distribution)
    - **Typical use cases**: Reliability analysis, measurement errors (absolute values), Bayesian statistics, modeling positive deviations
    - **Characteristics**: Always positive, right-skewed; represents absolute value of normally distributed variable; one parameter (scale)
    - **When to use**: When data represents absolute values or positive deviations from a reference, especially when the underlying process is normal
    
    **21. Maxwell Distribution**
    - **What it fits**: Positive values representing speeds or magnitudes in 3D space
    - **Typical use cases**: Physics (molecular speeds in ideal gas), statistical mechanics, particle physics, 3D distance measurements
    - **Characteristics**: Always positive, right-skewed; models speed distribution of particles in 3D; one parameter (scale)
    - **When to use**: For modeling speeds or magnitudes in 3D space, especially in physics applications or when data represents 3D distances
    
    **22. Generalized Pareto Distribution**
    - **What it fits**: Extreme values, tail distributions, peaks-over-threshold data
    - **Typical use cases**: Extreme value modeling, tail risk analysis, insurance (large claims), flood analysis, financial risk (VaR), environmental extremes
    - **Characteristics**: Flexible tail behavior; can model exponential, Pareto, or bounded tails depending on shape parameter; three parameters
    - **When to use**: For modeling extreme values or tail behavior, especially in peaks-over-threshold analysis or when focusing on extreme events
    
    **23. Johnson SU Distribution**
    - **What it fits**: Very flexible distribution that can model many shapes (unbounded)
    - **Typical use cases**: Flexible modeling when other distributions don't fit, data transformation, fitting any continuous distribution shape
    - **Characteristics**: Unbounded, four parameters allowing extreme flexibility; can approximate Normal, Lognormal, and many other shapes
    - **When to use**: When you need maximum flexibility and other distributions don't fit well. Can model symmetric, skewed, or multimodal data (with appropriate parameters)
    
    **24. Johnson SB Distribution**
    - **What it fits**: Very flexible bounded distribution that can model many shapes
    - **Typical use cases**: Flexible bounded modeling, proportions with flexible shape, data on bounded intervals with complex distributions
    - **Characteristics**: Bounded on [loc, loc+scale], four parameters allowing extreme flexibility; can approximate Beta, Uniform, and many other bounded shapes
    - **When to use**: When data is bounded and you need maximum flexibility. Useful when Beta distribution is too restrictive or when bounded data has complex shapes
    
    ### Tips for Choosing a Distribution
    
    - **Check your data shape**: Is it symmetric, right-skewed, or left-skewed?
    - **Consider bounds**: Is your data bounded (e.g., 0 to 1, or always positive)?
    - **Think about the process**: What generates your data? (e.g., sums → Normal, products → Lognormal)
    - **Use automatic fitting**: Let the tool rank distributions by goodness-of-fit
    - **Visual inspection**: Look at how well the curve matches your data points on the plot
    - **KS statistic**: Lower values indicate better fit, but also consider practical interpretability
    """)


# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'data_valid' not in st.session_state:
    st.session_state.data_valid = False


def load_test_data():
    """Load the test dataset."""
    test_path = Path(__file__).parent / "data" / "default_data.csv"
    if test_path.exists():
        df = pd.read_csv(test_path)
        return df['value'].values
    else:
        # Fallback test data
        return np.array([
            69.12, 24.77, 18.15, 6.82, 80.28, 1.76, 108.17, 3.65, 7.34, 3.78,
            1.73, 70.81, 30.46, 0.49, 1.55, 6.42, 11.15, 164, 9.57, 32.45,
            7.19, 62.88, 3.99, 709.22, 211.83, 19.53, 0.37, 9.49, 25.34, 0.09,
            64.96, 0.65, 116.66, 7.27, 11.16, 0.76, 4.93, 30.22, 80.2, 8.88,
            31.26, 151.9, 49.7, 419.89, 197.51, 25.42, 46.1, 15.48, 1.35, 262.52,
            52.86, 19.34, 38.13, 22.67, 4.64, 3.34, 21.93, 0.11, 28.37, 0.44,
            88.97, 410.42, 24.02, 11.23, 80.08, 152.55, 3.53, 18.17, 30.75,
            11.46, 56.22, 0.47, 14.35, 48.4, 14.82, 67.51, 11.68, 108.39, 8.56,
            5.15, 27.48, 351.16, 573.26, 104.2, 24.92, 1.11, 3.69, 14.36, 20.94,
            110.92, 13.19, 2.43, 6.11, 214.99, 121.87, 337.41, 252.68, 17.12,
            717.63, 48.66, 50.41, 11.73, 11.52, 10, 15.28, 1.2, 26.46, 14.65,
            43.58, 81.19, 10.86, 1778, 5.93, 22.81, 99.1, 4.26, 87.72, 9.3,
            3.26, 5.33, 17.57, 198.18, 16.69, 47.76, 5.68, 62.97, 40.84, 80.19,
            14.78, 127.89, 11.28, 14.43, 11.38, 14.77, 2.75, 453.66, 2.8, 8.82, 9.29
        ])


def parse_data_input(text_input, mode='comma'):
    """
    Parse numeric values from text input.
    
    Parameters:
    -----------
    text_input : str
        Input text to parse
    mode : str
        'comma' for comma-separated values, 'tabular' for column/tabular data
        
    Returns:
    --------
    numpy array of parsed values
    """
    values = []
    
    if mode == 'comma':
        # Split by comma and clean
        for item in text_input.split(','):
            item = item.strip()
            if item:
                try:
                    values.append(float(item))
                except ValueError:
                    continue
    else:  # tabular mode
        # Handle tabular data (columns from Excel, tab-separated, whitespace-separated)
        # Split by lines first
        lines = text_input.strip().split('\n')
        for line in lines:
            # Split by whitespace (handles tabs, spaces, etc.)
            items = line.split()
            for item in items:
                item = item.strip().replace(',', '')  # Remove commas that might be in numbers
                if item:
                    try:
                        values.append(float(item))
                    except ValueError:
                        continue
    
    return np.array(values)


def process_uploaded_file(uploaded_file):
    """
    Process uploaded file in various formats (.csv, .txt, .xlsx, .json, .parquet).
    
    Returns:
    --------
    tuple: (DataFrame, None) if successful, (None, error_message) if failed
    """
    try:
        file_extension = uploaded_file.name.lower().split('.')[-1]
        
        # Reset file pointer
        uploaded_file.seek(0)
        
        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension == 'txt':
            # Try CSV first, then fall back to plain text
            try:
                df = pd.read_csv(uploaded_file, sep=None, engine='python')
            except:
                # Read as plain text and parse
                content = uploaded_file.read().decode('utf-8')
                values = parse_data_input(content)
                df = pd.DataFrame({'Value': values})
        elif file_extension in ['xlsx', 'xls']:
            try:
                df = pd.read_excel(uploaded_file)
            except ImportError:
                return None, "Excel support requires 'openpyxl'. Install with: pip install openpyxl"
        elif file_extension == 'json':
            df = pd.read_json(uploaded_file)
        elif file_extension == 'parquet':
            try:
                df = pd.read_parquet(uploaded_file)
            except ImportError:
                return None, "Parquet support requires 'pyarrow'. Install with: pip install pyarrow"
        else:
            return None, f"Unsupported file format: .{file_extension}"
        
        return df, None
    except Exception as e:
        return None, f"Error reading file: {str(e)}"


def clean_data(data_array, remove_non_numeric=True, remove_zeros=False, clip_outliers=False):
    """
    Apply data cleaning options to a numeric array.
    
    Parameters:
    -----------
    data_array : numpy array
        Input numeric data
    remove_non_numeric : bool
        Remove NaN and infinite values
    remove_zeros : bool
        Remove zero values
    clip_outliers : bool
        Clip values above P99 percentile
        
    Returns:
    --------
    numpy array: Cleaned data
    """
    cleaned = data_array.copy()
    
    if remove_non_numeric:
        cleaned = cleaned[np.isfinite(cleaned)]
    
    if remove_zeros:
        cleaned = cleaned[cleaned != 0]
    
    if clip_outliers:
        p99 = np.percentile(cleaned, 99)
        cleaned = np.clip(cleaned, None, p99)
    
    return cleaned


def calculate_statistics(data, p10_is_high=False):
    """Calculate descriptive statistics."""
    # Compute additional shape statistics
    skewness = stats.skew(data)
    kurt = stats.kurtosis(data, fisher=True)  # Fisher=True -> normal dist = 0 baseline
    
    stats_dict = {
        'Minimum': np.min(data),
        'Maximum': np.max(data),
        'Mean': np.mean(data),
        'Mode': data_mode(data),
        'Std Dev': np.std(data),
        'P10': np.percentile(data, 90 if p10_is_high else 10),
        'P50 (Median)': np.percentile(data, 50),
        'P90': np.percentile(data, 10 if p10_is_high else 90),
        'Skewness': skewness,
        'Kurtosis': kurt,
        'Count': len(data)
    }
    return stats_dict


def interpret_ks_statistic(ks_stat):
    """Provide verbal interpretation of KS statistic."""
    if ks_stat < 0.05:
        return "Excellent fit", "The fitted distribution closely matches your data."
    elif ks_stat < 0.10:
        return "Good fit", "The fitted distribution provides a good match to your data."
    elif ks_stat < 0.20:
        return "Acceptable fit", "The fitted distribution reasonably matches your data, but there may be better options."
    else:
        return "Poor fit", "The fitted distribution does not match your data well. Consider trying a different distribution."


def interpret_p_value(p_value):
    """Provide verbal interpretation of the standard KS p-value."""
    if p_value < 0.05:
        return "Poor fit", "The data is unlikely to come from this distribution."
    return "Not rejected", ("Not evidence of a good fit: this p-value is too high when the parameters "
                            "were fitted to the same data.")


def interpret_corrected_p_value(p_value):
    """Provide verbal interpretation of the bootstrap KS p-value."""
    if np.isnan(p_value):
        return "N/A", "Too many of the simulated samples could not be refitted."
    if p_value < 0.05:
        return "Poor fit", "The data is unlikely to come from this distribution."
    return "Consistent with the data", "The test finds no significant mismatch. Other distributions may pass too."


def get_distribution_formula(dist_name, params, formula_type='latex'):
    """Get distribution PDF formula in LaTeX or Excel format."""
    from utils.fitting import format_params
    
    if formula_type == 'latex':
        # Formulas below use y = x - loc, or z = (x - loc) / scale
        loc = f"\\text{{loc}}={params[-2]:.4f}"
        if dist_name == 'Normal':
            return f"$f(x) = \\frac{{1}}{{\\sigma\\sqrt{{2\\pi}}}} e^{{-\\frac{{(x-\\mu)^2}}{{2\\sigma^2}}}}$ where $\\mu={params[0]:.4f}$, $\\sigma={params[1]:.4f}$"
        elif dist_name == 'Lognormal':
            mu_log_val = np.log(params[2]) if params[2] > 0 else 0
            return f"$f(x) = \\frac{{1}}{{ys\\sqrt{{2\\pi}}}} e^{{-\\frac{{(\\ln y - \\mu)^2}}{{2s^2}}}}$ with $y=x-\\text{{loc}}$, where $s={params[0]:.4f}$, $\\mu=\\ln(\\text{{scale}})={mu_log_val:.4f}$, ${loc}$"
        elif dist_name == 'Exponential':
            lambda_val = 1/params[1] if params[1] > 0 else 0
            return f"$f(x) = \\lambda e^{{-\\lambda(x-\\text{{loc}})}}$ where $\\lambda={lambda_val:.4f}$ (rate), loc={params[0]:.4f}"
        elif dist_name == 'Gamma':
            beta_val = 1/params[2] if params[2] > 0 else 0
            return f"$f(x) = \\frac{{\\beta^{{\\alpha}}}}{{\\Gamma(\\alpha)}} y^{{\\alpha-1}} e^{{-\\beta y}}$ with $y=x-\\text{{loc}}$, where $\\alpha={params[0]:.4f}$, $\\beta=1/\\text{{scale}}={beta_val:.4f}$, ${loc}$"
        elif dist_name == 'Beta':
            return f"$f(x) = \\frac{{z^{{\\alpha-1}}(1-z)^{{\\beta-1}}}}{{s\\,B(\\alpha,\\beta)}}$ with $z=(x-\\text{{loc}})/s$, where $\\alpha={params[0]:.4f}$, $\\beta={params[1]:.4f}$, ${loc}$, $s={params[3]:.4f}$"
        elif dist_name == 'Weibull (minimum)':
            return f"$f(x) = \\frac{{c}}{{\\lambda}} \\left(\\frac{{y}}{{\\lambda}}\\right)^{{c-1}} e^{{-(y/\\lambda)^c}}$ with $y=x-\\text{{loc}}$, where $c={params[0]:.4f}$, $\\lambda={params[2]:.4f}$, ${loc}$"
        elif dist_name == 'Logistic':
            return f"$f(x) = \\frac{{e^{{-(x-\\mu)/s}}}}{{s(1+e^{{-(x-\\mu)/s}})^2}}$ where $\\mu={params[0]:.4f}$, $s={params[1]:.4f}$"
        elif dist_name == 'Uniform':
            return f"$f(x) = \\frac{{1}}{{b-a}}$ for $a \\leq x \\leq b$ where $a={params[0]:.4f}$, $b={params[0]+params[1]:.4f}$"
        elif dist_name == 'Inverse Gaussian':
            return f"$f(x) = \\frac{{1}}{{s\\sqrt{{2\\pi z^3}}}} e^{{-\\frac{{(z-\\mu)^2}}{{2\\mu^2 z}}}}$ with $z=(x-\\text{{loc}})/s$, where $\\mu={params[0]:.4f}$, ${loc}$, $s={params[2]:.4f}$"
        elif dist_name == 'Burr':
            return f"$f(x) = \\frac{{cd}}{{s}} z^{{-c-1}} \\left(1+z^{{-c}}\\right)^{{-d-1}}$ with $z=(x-\\text{{loc}})/s$, where $c={params[0]:.4f}$, $d={params[1]:.4f}$, ${loc}$, $s={params[3]:.4f}$"
        elif dist_name == 'Rayleigh':
            return f"$f(x) = \\frac{{y}}{{s^2}} e^{{-y^2/(2s^2)}}$ with $y=x-\\text{{loc}}$, where $s={params[1]:.4f}$, ${loc}$"
        elif dist_name == 'Nakagami':
            nu_val = params[0]
            omega_val = params[2] ** 2
            return f"$f(x) = \\frac{{2\\nu^{{\\nu}}}}{{\\Gamma(\\nu)\\Omega^{{\\nu}}}} y^{{2\\nu-1}} e^{{-\\nu y^2/\\Omega}}$ with $y=x-\\text{{loc}}$, where $\\nu={nu_val:.4f}$, $\\Omega=\\text{{scale}}^2={omega_val:.4f}$, ${loc}$"
        elif dist_name == 'Laplace':
            return f"$f(x) = \\frac{{1}}{{2b}} e^{{-|x-\\mu|/b}}$ where $\\mu={params[0]:.4f}$, $b={params[1]:.4f}$"
        elif dist_name == 'Gumbel (Right)':
            return f"$f(x) = \\frac{{1}}{{s}} e^{{-(x-\\mu)/s}} e^{{-e^{{-(x-\\mu)/s}}}}$ where $\\mu={params[0]:.4f}$, $s={params[1]:.4f}$"
        elif dist_name == 'Log-Logistic':
            return f"$f(x) = \\frac{{(c/s)(y/s)^{{c-1}}}}{{(1+(y/s)^c)^2}}$ with $y=x-\\text{{loc}}$, where $c={params[0]:.4f}$, $s={params[2]:.4f}$, ${loc}$"
        elif dist_name == 'Cauchy':
            return f"$f(x) = \\frac{{1}}{{\\pi s \\left[1 + \\left(\\frac{{x-\\mu}}{{s}}\\right)^2\\right]}}$ where $\\mu={params[0]:.4f}$, $s={params[1]:.4f}$"
        elif dist_name == 'Half-Normal':
            return f"$f(x) = \\frac{{\\sqrt{{2}}}}{{s\\sqrt{{\\pi}}}} e^{{-y^2/(2s^2)}}$ with $y=x-\\text{{loc}}$, where $s={params[1]:.4f}$, ${loc}$"
        elif dist_name == 'Maxwell':
            return f"$f(x) = \\sqrt{{\\frac{{2}}{{\\pi}}}} \\frac{{y^2}}{{s^3}} e^{{-y^2/(2s^2)}}$ with $y=x-\\text{{loc}}$, where $s={params[1]:.4f}$, ${loc}$"
        elif dist_name == 'Generalized Pareto':
            if params[0] != 0:
                return f"$f(x) = \\frac{{1}}{{s}} \\left(1 + c\\frac{{x-\\mu}}{{s}}\\right)^{{-1-1/c}}$ where $c={params[0]:.4f}$, $\\mu={params[1]:.4f}$, $s={params[2]:.4f}$"
            else:
                return f"$f(x) = \\frac{{1}}{{s}} e^{{-(x-\\mu)/s}}$ (exponential limit) where $\\mu={params[1]:.4f}$, $s={params[2]:.4f}$"
        elif dist_name == 'Johnson SU':
            return f"$f(x) = \\frac{{b}}{{s\\sqrt{{2\\pi}}}} \\frac{{1}}{{\\sqrt{{1+((x-\\mu)/s)^2}}}} e^{{-\\frac{{1}}{{2}}(a+b\\sinh^{{-1}}((x-\\mu)/s))^2}}$ where $a={params[0]:.4f}$, $b={params[1]:.4f}$, $\\mu={params[2]:.4f}$, $s={params[3]:.4f}$"
        elif dist_name == 'Johnson SB':
            return f"$f(x) = \\frac{{b}}{{s}} \\frac{{1}}{{\\sqrt{{2\\pi}}}} \\frac{{1}}{{z(1-z)}} e^{{-\\frac{{1}}{{2}}(a+b\\ln(z/(1-z)))^2}}$ where $z=(x-\\mu)/s$, $a={params[0]:.4f}$, $b={params[1]:.4f}$, $\\mu={params[2]:.4f}$, $s={params[3]:.4f}$"
        else:
            return f"PDF formula for {dist_name} (parameters: {format_params(dist_name, params)})"
    else:  # Excel
        # Excel applies a leading minus before ^, so -(a)^2 must be written -((a)^2)
        if dist_name == 'Normal':
            return f"=NORM.DIST(x, {params[0]:.6f}, {params[1]:.6f}, FALSE)"
        elif dist_name == 'Lognormal':
            # Excel LOGNORM.DIST uses mean and std of log(x), not shape
            mu_log = np.log(params[2]) if params[2] > 0 else 0
            sigma_log = params[0] if params[0] > 0 else 1
            return f"=LOGNORM.DIST(x-({params[1]:.6f}), {mu_log:.6f}, {sigma_log:.6f}, FALSE)"
        elif dist_name == 'Exponential':
            if params[1] > 0:
                return f"=EXPON.DIST(x-{params[0]:.6f}, {1/params[1]:.6f}, FALSE)"
            else:
                return "N/A"
        elif dist_name == 'Gamma':
            return f"=GAMMA.DIST(x-({params[1]:.6f}), {params[0]:.6f}, {params[2]:.6f}, FALSE)"
        elif dist_name == 'Beta':
            # Excel BETA.DIST assumes scale [0,1], needs adjustment
            if params[3] > 0:
                return f"=BETA.DIST((x-{params[2]:.6f})/{params[3]:.6f}, {params[0]:.6f}, {params[1]:.6f}, FALSE, 0, 1) / {params[3]:.6f}"
            else:
                return "N/A"
        elif dist_name == 'Weibull (minimum)':
            return f"=WEIBULL.DIST(x-{params[1]:.6f}, {params[0]:.6f}, {params[2]:.6f}, FALSE)"
        elif dist_name == 'Logistic':
            # No direct Excel function, but can use formula
            return f"=EXP(-(x-{params[0]:.6f})/{params[1]:.6f})/({params[1]:.6f}*(1+EXP(-(x-{params[0]:.6f})/{params[1]:.6f}))^2)"
        elif dist_name == 'Uniform':
            return f"=IF(AND(x>={params[0]:.6f}, x<={params[0]+params[1]:.6f}), 1/{params[1]:.6f}, 0)"
        elif dist_name == 'Inverse Gaussian':
            # No direct Excel function
            return f"Excel: No direct function. Use VBA or approximate formula"
        elif dist_name == 'Burr':
            # No direct Excel function
            return f"Excel: No direct function. Use VBA or specialized add-ins"
        elif dist_name == 'Rayleigh':
            # No direct Excel function, but can use formula
            return f"=((x-{params[0]:.6f})/{params[1]:.6f}^2)*EXP(-(((x-{params[0]:.6f})/{params[1]:.6f})^2)/2)"
        elif dist_name == 'Nakagami':
            # No direct Excel function
            return f"Excel: No direct function. Use VBA or approximate with GAMMA.DIST"
        elif dist_name == 'Laplace':
            # No direct Excel function
            return f"=EXP(-ABS(x-{params[0]:.6f})/{params[1]:.6f})/(2*{params[1]:.6f})"
        elif dist_name == 'Gumbel (Right)':
            # No direct Excel function
            return f"=(1/{params[1]:.6f})*EXP(-(x-{params[0]:.6f})/{params[1]:.6f})*EXP(-EXP(-(x-{params[0]:.6f})/{params[1]:.6f}))"
        elif dist_name == 'Log-Logistic':
            # No direct Excel function, but can use formula
            return f"=(({params[0]:.6f}/{params[2]:.6f})*((x-{params[1]:.6f})/{params[2]:.6f})^({params[0]:.6f}-1))/(1+((x-{params[1]:.6f})/{params[2]:.6f})^{params[0]:.6f})^2"
        elif dist_name == 'Cauchy':
            # No direct Excel function
            return f"=1/(PI()*{params[1]:.6f}*(1+((x-{params[0]:.6f})/{params[1]:.6f})^2))"
        elif dist_name == 'Half-Normal':
            # No direct Excel function
            return f"=SQRT(2)/({params[1]:.6f}*SQRT(PI()))*EXP(-((x-{params[0]:.6f})^2)/(2*{params[1]:.6f}^2))"
        elif dist_name == 'Maxwell':
            # No direct Excel function
            return f"=SQRT(2/PI())*((x-{params[0]:.6f})^2)/({params[1]:.6f}^3)*EXP(-((x-{params[0]:.6f})^2)/(2*{params[1]:.6f}^2))"
        elif dist_name == 'Generalized Pareto':
            # No direct Excel function
            if params[0] != 0:
                return f"=(1/{params[2]:.6f})*(1+{params[0]:.6f}*(x-{params[1]:.6f})/{params[2]:.6f})^(-1-1/{params[0]:.6f})"
            else:
                return f"=(1/{params[2]:.6f})*EXP(-(x-{params[1]:.6f})/{params[2]:.6f})"
        elif dist_name == 'Johnson SU':
            # No direct Excel function
            return f"Excel: No direct function. Use VBA or specialized add-ins"
        elif dist_name == 'Johnson SB':
            # No direct Excel function
            return f"Excel: No direct function. Use VBA or specialized add-ins"
        else:
            return f"Excel formula not available for {dist_name}"


def plot_qq_plot(data, dist_func, params, dist_name):
    """Create Q-Q plot (quantiles of data vs quantiles of fitted distribution)."""
    try:
        sorted_data = np.sort(data)
        n = len(sorted_data)
        
        # Theoretical quantiles from fitted distribution
        theoretical_quantiles = dist_func.ppf(plotting_positions(n), *params)
        # Where 95% of samples from this distribution would put each point
        i = np.arange(1, n + 1)
        band_low, band_high = (dist_func.ppf(stats.beta.ppf(q, i, n - i + 1), *params) for q in (0.025, 0.975))
        
        # Remove any infinite or NaN values
        valid_mask = np.isfinite(theoretical_quantiles) & np.isfinite(sorted_data)
        theoretical_quantiles = theoretical_quantiles[valid_mask]
        empirical_quantiles = sorted_data[valid_mask]
        band_low, band_high = band_low[valid_mask], band_high[valid_mask]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.fill_between(theoretical_quantiles, band_low, band_high, color='grey', alpha=0.2, linewidth=0, label='95% band')
        ax.scatter(theoretical_quantiles, empirical_quantiles, alpha=0.7, s=30, color=LINE_COLORS[0])
        
        # Add diagonal line (perfect fit)
        min_val = min(np.min(theoretical_quantiles), np.min(empirical_quantiles))
        max_val = max(np.max(theoretical_quantiles), np.max(empirical_quantiles))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect fit')
        
        ax.set_xlabel('Theoretical Quantiles (Fitted Distribution)', fontsize=12)
        ax.set_ylabel('Empirical Quantiles (Data)', fontsize=12)
        ax.set_title(f'Q-Q Plot: {dist_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    except Exception as e:
        return None


def plot_pp_plot(data, dist_func, params, dist_name):
    """Create P-P plot (empirical CDF vs fitted CDF)."""
    try:
        sorted_data = np.sort(data)
        n = len(sorted_data)
        
        # Empirical CDF
        empirical_cdf = plotting_positions(n)
        
        # Theoretical CDF from fitted distribution
        theoretical_cdf = dist_func.cdf(sorted_data, *params)
        
        # Remove any infinite or NaN values
        valid_mask = np.isfinite(theoretical_cdf) & np.isfinite(empirical_cdf)
        theoretical_cdf = theoretical_cdf[valid_mask]
        empirical_cdf = empirical_cdf[valid_mask]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(theoretical_cdf, empirical_cdf, alpha=0.7, s=30, color=LINE_COLORS[0])
        
        # Add diagonal line (perfect fit)
        ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect fit')
        
        ax.set_xlabel('Theoretical CDF (Fitted Distribution)', fontsize=12)
        ax.set_ylabel('Empirical CDF (Data)', fontsize=12)
        ax.set_title(f'P-P Plot: {dist_name}', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    except Exception as e:
        return None


def plot_histogram_pdf_overlay(data, dist_func, params, dist_name):
    """Create histogram with PDF overlay."""
    try:
        data_min = np.min(data)
        data_max = np.max(data)
        x_range = np.linspace(data_min, data_max, 1000)
        
        # Calculate PDF
        pdf_values = dist_func.pdf(x_range, *params)
        finite = np.isfinite(pdf_values)
        pdf_values = pdf_values[finite]
        x_range = x_range[finite]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot histogram
        ax.hist(data, bins=auto_bins(data), density=True, alpha=0.6, color='coral', label='Empirical Data (Histogram)')
        
        # Plot PDF
        ax.plot(x_range, pdf_values, 'b-', linewidth=2, label=f'{dist_name} (Fitted PDF)')
        
        ax.set_xlabel('Value', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Histogram + PDF Overlay: {dist_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    except Exception as e:
        return None


DIAGNOSTIC_PLOTS = {
    'Q-Q plot': 'plot_qq_plot',
    'P-P plot': 'plot_pp_plot',
    'Histogram+PDF plot': 'plot_histogram_pdf_overlay',
    'CDF Difference plot': 'plot_cdf_difference',
}


@st.cache_data(max_entries=400, show_spinner=False)
def diagnostic_png(kind, data, dist_name, params):
    """Draw one diagnostic plot as PNG bytes. Cached, so a rerun does not redraw it."""
    dist_func = next(d['func'] for d in DISTRIBUTIONS if d['name'] == dist_name)
    fig = globals()[DIAGNOSTIC_PLOTS[kind]](data, dist_func, params, dist_name)
    if fig is None:
        return None
    png = BytesIO()
    fig.savefig(png, format='png', dpi=110)
    plt.close(fig)
    return png.getvalue()


def log_axis_start(data, x_min):
    """Smallest positive x for a log axis, or None if no data is positive."""
    if x_min > 0:
        return x_min
    positive = data[data > 0]
    return np.min(positive) if len(positive) > 0 else None


def set_log_x_axis(fig, x_min, x_max):
    """Give a Plotly figure a log x-axis. Its range and annotations need log10 values."""
    fig.update_xaxes(type="log", range=[np.log10(x_min), np.log10(x_max)])
    for annotation in fig.layout.annotations:
        if annotation.x is not None and annotation.x > 0:
            annotation.x = np.log10(annotation.x)
        else:
            annotation.visible = False


def create_excel_export(data, results, stats_dict, num_distributions=10, p10_is_high=False, ranges=None):
    """
    Create a comprehensive Excel export with multiple sheets, charts, and formatted data.
    
    Parameters:
    -----------
    data : numpy array
        Input data
    results : list
        List of fitted distribution results
    stats_dict : dict
        Descriptive statistics dictionary
    num_distributions : int
        Number of top distributions to include
    p10_is_high : bool
        Percentile convention: P10 is the value exceeded by 10%
    ranges : dict or None
        Results of bootstrap_fit by distribution name, for the Uncertainty sheet
    
    Returns:
    --------
    bytes : Excel file as bytes for download
    """
    if not OPENPYXL_AVAILABLE:
        return None
    
    wb = Workbook()
    wb.remove(wb.active)  # Remove default sheet
    
    # Get top N distributions
    top_results = results[:num_distributions] if len(results) >= num_distributions else results
    
    # Create sheets
    report_sheet = wb.create_sheet("Report", 0)
    data_sheet = wb.create_sheet("Data", 1)
    curves_sheet = wb.create_sheet("Fitted Curves", 2)
    stats_sheet = wb.create_sheet("Statistics", 3)
    quantiles_sheet = wb.create_sheet("Quantiles", 4)
    charts_sheet = wb.create_sheet("Charts", 5)
    
    # Define styles
    header_fill = PatternFill(start_color="1f77b4", end_color="1f77b4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=12)
    title_font = Font(bold=True, size=14, color="1f77b4")
    section_font = Font(bold=True, size=11)
    border_thin = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    center_align = Alignment(horizontal='center', vertical='center')
    right_align = Alignment(horizontal='right', vertical='center')
    
    # ========== REPORT SHEET ==========
    row = 1
    
    # Header
    report_sheet.merge_cells(f'A{row}:E{row}')
    report_sheet[f'A{row}'] = "FitFitFitter - Distribution Analysis Report"
    report_sheet[f'A{row}'].font = title_font
    report_sheet[f'A{row}'].alignment = center_align
    row += 1
    
    report_sheet.merge_cells(f'A{row}:E{row}')
    report_sheet[f'A{row}'] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    report_sheet[f'A{row}'].font = Font(size=10, italic=True)
    report_sheet[f'A{row}'].alignment = center_align
    row += 2
    
    # Data Summary
    report_sheet[f'A{row}'] = "Data Summary"
    report_sheet[f'A{row}'].font = section_font
    row += 1
    
    report_sheet[f'A{row}'] = "Data Points:"
    report_sheet[f'B{row}'] = len(data)
    report_sheet[f'B{row}'].number_format = '#,##0'
    row += 1
    
    report_sheet[f'A{row}'] = "Percentiles:"
    report_sheet[f'B{row}'] = f"P10 is the {'high' if p10_is_high else 'low'} value"
    row += 1
    
    report_sheet[f'A{row}'] = "Data Range:"
    report_sheet[f'B{row}'] = f"{np.min(data):.4f} to {np.max(data):.4f}"
    row += 2
    
    # Descriptive Statistics
    report_sheet[f'A{row}'] = "Descriptive Statistics"
    report_sheet[f'A{row}'].font = section_font
    row += 1
    
    # Create descriptive stats table
    desc_stats = [
        ['Count', stats_dict['Count']],
        ['Mean', stats_dict['Mean']],
        ['Mode', stats_dict['Mode'] if not np.isnan(stats_dict['Mode']) else 'N/A'],
        ['Minimum', stats_dict['Minimum']],
        ['P10', stats_dict['P10']],
        ['P50 (Median)', stats_dict['P50 (Median)']],
        ['P90', stats_dict['P90']],
        ['Maximum', stats_dict['Maximum']],
        ['Std Dev', stats_dict['Std Dev']],
        ['Skewness', stats_dict['Skewness']],
        ['Kurtosis', stats_dict['Kurtosis']],
    ]
    
    report_sheet[f'A{row}'] = "Metric"
    report_sheet[f'B{row}'] = "Value"
    report_sheet[f'A{row}'].font = header_font
    report_sheet[f'A{row}'].fill = header_fill
    report_sheet[f'B{row}'].font = header_font
    report_sheet[f'B{row}'].fill = header_fill
    report_sheet[f'A{row}'].border = border_thin
    report_sheet[f'B{row}'].border = border_thin
    row += 1
    
    for stat_name, stat_value in desc_stats:
        report_sheet[f'A{row}'] = stat_name
        if isinstance(stat_value, (int, float)) and not np.isnan(stat_value):
            report_sheet[f'B{row}'] = stat_value
            if stat_name == 'Count':
                report_sheet[f'B{row}'].number_format = '#,##0'
            else:
                report_sheet[f'B{row}'].number_format = '0.0000'
        else:
            report_sheet[f'B{row}'] = stat_value
        report_sheet[f'A{row}'].border = border_thin
        report_sheet[f'B{row}'].border = border_thin
        if row % 2 == 0:
            report_sheet[f'A{row}'].fill = PatternFill(start_color="F0F0F0", end_color="F0F0F0", fill_type="solid")
            report_sheet[f'B{row}'].fill = PatternFill(start_color="F0F0F0", end_color="F0F0F0", fill_type="solid")
        row += 1
    
    row += 2
    
    # Top Fitted Distributions Table
    report_sheet[f'A{row}'] = f"Top {len(top_results)} Fitted Distributions"
    report_sheet[f'A{row}'].font = section_font
    row += 1
    
    # Table headers
    headers = ['Rank', 'Distribution', 'KS Statistic', 'P-value', 'AICc', 'Chi-square', 'Chi-square p', 'Anderson-Darling', 'Parameters', 'Excel Formula']
    for col_idx, header in enumerate(headers, 1):
        cell = report_sheet.cell(row=row, column=col_idx)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.border = border_thin
        cell.alignment = center_align
    
    row += 1
    
    # Add distribution results
    for idx, result in enumerate(top_results):
        dist_name = result['name']
        ks_stat = result.get('ks_stat', np.nan)
        p_value = result.get('p_value', np.nan)
        aicc_value = result.get('aicc', np.nan)
        chi2_stat = result.get('chi2_stat', np.nan)
        chi2_pvalue = result.get('chi2_pvalue', np.nan)
        ad_stat = result.get('ad_stat', np.nan)
        params = result.get('params', [])
        
        from utils.fitting import format_params
        params_str = format_params(dist_name, params)
        
        # Get Excel formula
        try:
            excel_formula = get_distribution_formula(dist_name, params, 'excel')
            # Check if formula is available (not "N/A" or error messages)
            if excel_formula and "not available" not in excel_formula.lower() and "no direct function" not in excel_formula.lower():
                excel_formula_str = excel_formula.replace("Excel: ", "").strip()
            else:
                excel_formula_str = "N/A"
        except:
            excel_formula_str = "N/A"
        
        values = [
            idx + 1,
            dist_name,
            ks_stat,
            p_value,
            aicc_value,
            chi2_stat,
            chi2_pvalue,
            ad_stat,
            params_str,
            excel_formula_str
        ]
        
        for col_idx, value in enumerate(values, 1):
            cell = report_sheet.cell(row=row, column=col_idx)
            
            # Handle strings (distribution name, parameters)
            if isinstance(value, str):
                cell.value = value
                if value.startswith('='):
                    # Keep the formula as text: x has to be replaced before Excel can use it
                    cell.data_type = 's'
                    cell.quotePrefix = True
            # Handle numeric values
            elif isinstance(value, (int, float)):
                if not np.isnan(value):
                    cell.value = value
                    if col_idx in [3, 4, 7]:  # KS, P-value, Chi-square p
                        cell.number_format = '0.000000'
                    elif col_idx == 5:  # AICc
                        cell.number_format = '0.00'
                    elif col_idx == 6:  # Chi-square stat
                        cell.number_format = '0.0000'
                    else:
                        cell.number_format = '0.0000'
                else:
                    cell.value = 'N/A'
            else:
                cell.value = 'N/A'
            
            cell.border = border_thin
            
            # Set alignment based on column type
            if col_idx == 10:  # Excel Formula column - left align for readability
                cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
            elif col_idx > 2:  # Numeric columns - right align
                cell.alignment = right_align
            else:  # Rank and Distribution name - center align
                cell.alignment = center_align
            
            # Color code based on fit quality
            if col_idx == 3:  # KS Statistic
                if isinstance(value, (int, float)) and not np.isnan(value):
                    if value < 0.05:
                        cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")  # Light green
                    elif value < 0.10:
                        cell.fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")  # Light yellow
                    elif value > 0.20:
                        cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")  # Light red
        
        if row % 2 == 0:
            for col_idx in range(1, len(headers) + 1):
                cell = report_sheet.cell(row=row, column=col_idx)
                if not cell.fill.start_color.index:
                    cell.fill = PatternFill(start_color="F9F9F9", end_color="F9F9F9", fill_type="solid")
        
        # Set row height for Excel formula column to allow wrapping
        report_sheet.row_dimensions[row].height = 45  # Increased height for formula wrapping
        
        row += 1
    
    # Set column widths
    report_sheet.column_dimensions['A'].width = 12
    report_sheet.column_dimensions['B'].width = 25
    report_sheet.column_dimensions['C'].width = 14
    report_sheet.column_dimensions['D'].width = 12
    report_sheet.column_dimensions['E'].width = 12
    report_sheet.column_dimensions['F'].width = 14
    report_sheet.column_dimensions['G'].width = 14
    report_sheet.column_dimensions['H'].width = 18
    report_sheet.column_dimensions['I'].width = 50
    report_sheet.column_dimensions['J'].width = 80  # Excel Formula column
    
    row += 2
    
    # Add notes about Excel formulas and charts
    report_sheet[f'A{row}'] = "Notes:"
    report_sheet[f'A{row}'].font = Font(bold=True, size=10)
    row += 1
    
    report_sheet[f'A{row}'] = "• Excel Formulas: Replace 'x' in the formula with your cell reference (e.g., A1) to calculate PDF values. Formulas marked 'N/A' are not available as direct Excel functions."
    report_sheet[f'A{row}'].font = Font(italic=True, size=9)
    report_sheet.merge_cells(f'A{row}:J{row}')
    row += 1
    
    report_sheet[f'A{row}'] = "• Charts: Interactive charts are available in the 'Fitted Curves' sheet. See cell E2 for CDF comparison and E20 for histogram + PDF overlay."
    report_sheet[f'A{row}'].font = Font(italic=True, size=9)
    report_sheet.merge_cells(f'A{row}:J{row}')
    
    # ========== DATA SHEET ==========
    data_sheet['A1'] = "Raw Data"
    data_sheet['A1'].font = section_font
    data_sheet['B1'] = "Sorted Data"
    data_sheet['B1'].font = section_font
    data_sheet['C1'] = "Empirical CDF"
    data_sheet['C1'].font = section_font
    
    sorted_data = np.sort(data)
    n = len(sorted_data)
    empirical_cdf = np.arange(1, n + 1) / n
    
    for idx in range(n):
        data_sheet.cell(row=idx+2, column=1, value=data[idx])
        data_sheet.cell(row=idx+2, column=2, value=sorted_data[idx])
        data_sheet.cell(row=idx+2, column=3, value=empirical_cdf[idx])
    
    # Add fitted CDF columns
    col = 4
    for result in top_results:
        dist_func = result['dist_func']
        params = result['params']
        dist_name = result['name']
        
        data_sheet.cell(row=1, column=col, value=f"{dist_name} CDF")
        data_sheet.cell(row=1, column=col).font = section_font
        
        try:
            fitted_cdf = dist_func.cdf(sorted_data, *params)
            for idx in range(n):
                val = fitted_cdf[idx] if np.isfinite(fitted_cdf[idx]) else np.nan
                data_sheet.cell(row=idx+2, column=col, value=val)
        except:
            pass
        
        col += 1
    
    # Format data sheet
    for col in range(1, col):
        data_sheet.cell(row=1, column=col).fill = header_fill
        data_sheet.cell(row=1, column=col).font = header_font
        data_sheet.cell(row=1, column=col).border = border_thin
    
    data_sheet.column_dimensions['A'].width = 15
    data_sheet.column_dimensions['B'].width = 15
    data_sheet.column_dimensions['C'].width = 15
    
    # ========== FITTED CURVES SHEET ==========
    # Create comprehensive x range for plotting
    x_min = np.min(data)
    x_max = np.max(data)
    x_range = np.linspace(x_min, x_max, 500)
    
    curves_sheet['A1'] = "X Values"
    curves_sheet['A1'].font = section_font
    curves_sheet['A1'].fill = header_fill
    curves_sheet['A1'].font = header_font
    
    for idx, x_val in enumerate(x_range, 2):
        curves_sheet.cell(row=idx, column=1, value=x_val)
    
    # Add empirical data (interpolate to match x_range length)
    curves_sheet['B1'] = "Empirical CDF (at X)"
    curves_sheet['B1'].font = section_font
    curves_sheet['B1'].fill = header_fill
    curves_sheet['B1'].font = header_font
    
    # Calculate empirical CDF at each x_range point
    empirical_cdf_at_x = np.searchsorted(sorted_data, x_range, side='right') / n
    
    for idx, cdf_val in enumerate(empirical_cdf_at_x, 2):
        curves_sheet.cell(row=idx, column=2, value=cdf_val)
    
    # Add fitted distribution curves
    col = 4
    for result in top_results:
        dist_func = result['dist_func']
        params = result['params']
        dist_name = result['name']
        
        # CDF values
        curves_sheet.cell(row=1, column=col, value=f"{dist_name} CDF")
        curves_sheet.cell(row=1, column=col).font = section_font
        curves_sheet.cell(row=1, column=col).fill = header_fill
        
        # PDF values
        curves_sheet.cell(row=1, column=col+1, value=f"{dist_name} PDF")
        curves_sheet.cell(row=1, column=col+1).font = section_font
        curves_sheet.cell(row=1, column=col+1).fill = header_fill
        
        try:
            # Calculate CDF and PDF for x_range
            fitted_cdf = dist_func.cdf(x_range, *params)
            fitted_pdf = dist_func.pdf(x_range, *params)
            
            for idx, (cdf_val, pdf_val) in enumerate(zip(fitted_cdf, fitted_pdf), 2):
                curves_sheet.cell(row=idx, column=col, value=cdf_val if np.isfinite(cdf_val) else None)
                curves_sheet.cell(row=idx, column=col+1, value=pdf_val if np.isfinite(pdf_val) else None)
        except:
            pass
        
        col += 2
    
    curves_sheet.column_dimensions['A'].width = 15
    curves_sheet.column_dimensions['B'].width = 15
    
    # ========== STATISTICS SHEET ==========
    def number_or_na(value):
        return float(value) if np.isfinite(value) else 'N/A'
    
    stats_sheet['A1'] = "Distribution"
    stats_sheet['B1'] = "KS Statistic"
    stats_sheet['C1'] = "P-value"
    stats_sheet['D1'] = "AICc"
    stats_sheet['E1'] = "Chi-square"
    stats_sheet['F1'] = "Chi-square p"
    stats_sheet['G1'] = "Anderson-Darling"
    
    for col in range(1, 8):
        stats_sheet.cell(row=1, column=col).font = header_font
        stats_sheet.cell(row=1, column=col).fill = header_fill
        stats_sheet.cell(row=1, column=col).border = border_thin
    
    row = 2
    for result in top_results:
        stats_sheet.cell(row=row, column=1, value=result['name'])
        stats_sheet.cell(row=row, column=2, value=number_or_na(result.get('ks_stat', np.nan)))
        stats_sheet.cell(row=row, column=3, value=number_or_na(result.get('p_value', np.nan)))
        stats_sheet.cell(row=row, column=4, value=number_or_na(result.get('aicc', np.nan)))
        stats_sheet.cell(row=row, column=5, value=number_or_na(result.get('chi2_stat', np.nan)))
        stats_sheet.cell(row=row, column=6, value=number_or_na(result.get('chi2_pvalue', np.nan)))
        stats_sheet.cell(row=row, column=7, value=number_or_na(result.get('ad_stat', np.nan)))
        
        for col in range(1, 8):
            cell = stats_sheet.cell(row=row, column=col)
            cell.border = border_thin
            if col > 1:
                cell.number_format = '0.000000'
        
        row += 1
    
    # Add parameter columns
    param_start_col = 8
    for col_idx in range(param_start_col, param_start_col + 10):
        stats_sheet.cell(row=1, column=col_idx, value=f"Param {col_idx - param_start_col + 1}")
        stats_sheet.cell(row=1, column=col_idx).font = header_font
        stats_sheet.cell(row=1, column=col_idx).fill = header_fill
    
    row = 2
    for result in top_results:
        params = result.get('params', [])
        for param_idx, param_val in enumerate(params[:10], 0):
            stats_sheet.cell(row=row, column=param_start_col + param_idx, value=param_val)
            stats_sheet.cell(row=row, column=param_start_col + param_idx).number_format = '0.000000'
        row += 1
    
    # ========== UNCERTAINTY SHEET ==========
    if ranges:
        sheet = wb.create_sheet("Uncertainty")
        sheet.append(["Distribution", "Percentile", "Fit", "Range low", "Range high"])
        for cell in sheet[1]:
            cell.font, cell.fill, cell.border = header_font, header_fill, border_thin
        for name, boot in ranges.items():
            fit = next(result for result in results if result['name'] == name)
            for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
                q = percentile_q(p, p10_is_high)
                sheet.append([name, f"P{p}", float(fit['dist_func'].ppf(q, *fit['params'])),
                              *(float(v) for v in quantile_range(fit['dist_func'], boot, q))])
        sheet.append([])
        sheet.append(["Approximate 90% ranges from 199 refitted simulations. They cover sampling uncertainty only and assume the distribution is right."])
        for column, width in zip("ABCDE", (32, 12, 14, 14, 14)):
            sheet.column_dimensions[column].width = width
    
    # ========== QUANTILES SHEET ==========
    quantiles_sheet['A1'] = "Distribution"
    quantile_labels = ['P10', 'P25', 'P50', 'P75', 'P90', 'Mean', 'Mode', 'Min', 'Max']
    
    for col_idx, label in enumerate(quantile_labels, 2):
        quantiles_sheet.cell(row=1, column=col_idx, value=label)
        quantiles_sheet.cell(row=1, column=col_idx).font = header_font
        quantiles_sheet.cell(row=1, column=col_idx).fill = header_fill
        quantiles_sheet.cell(row=1, column=col_idx).border = border_thin
    
    row = 2
    for result in top_results:
        dist_func = result['dist_func']
        params = result['params']
        dist_name = result['name']
        
        quantiles_sheet.cell(row=row, column=1, value=dist_name)
        quantiles_sheet.cell(row=row, column=1).border = border_thin
        
        try:
            # Calculate quantiles
            p10 = dist_func.ppf(percentile_q(10, p10_is_high), *params)
            p25 = dist_func.ppf(percentile_q(25, p10_is_high), *params)
            p50 = dist_func.ppf(percentile_q(50, p10_is_high), *params)
            p75 = dist_func.ppf(percentile_q(75, p10_is_high), *params)
            p90 = dist_func.ppf(percentile_q(90, p10_is_high), *params)
            mean_val = dist_func.mean(*params)
            
            mode_val = distribution_mode(dist_func, params)
            
            # Min and Max (use distribution support if available)
            try:
                min_val = dist_func.ppf(0.0001, *params) if hasattr(dist_func, 'ppf') else np.nan
                max_val = dist_func.ppf(0.9999, *params) if hasattr(dist_func, 'ppf') else np.nan
            except:
                min_val = np.nan
                max_val = np.nan
            
            values = [p10, p25, p50, p75, p90, mean_val, mode_val, min_val, max_val]
            
            for col_idx, value in enumerate(values, 2):
                cell = quantiles_sheet.cell(row=row, column=col_idx)
                if isinstance(value, (int, float)) and not np.isnan(value):
                    cell.value = value
                    cell.number_format = '0.0000'
                else:
                    cell.value = 'N/A'
                cell.border = border_thin
        except:
            for col_idx in range(2, 11):
                quantiles_sheet.cell(row=row, column=col_idx, value='N/A')
                quantiles_sheet.cell(row=row, column=col_idx).border = border_thin
        
        row += 1
    
    # Set column widths for quantiles sheet
    quantiles_sheet.column_dimensions['A'].width = 25
    for col in range(2, 11):
        quantiles_sheet.column_dimensions[get_column_letter(col)].width = 12
    
    # Freeze panes for better navigation
    report_sheet.freeze_panes = 'A2'
    data_sheet.freeze_panes = 'A2'
    curves_sheet.freeze_panes = 'A2'
    stats_sheet.freeze_panes = 'A2'
    quantiles_sheet.freeze_panes = 'A2'
    
    # ========== ADD EXCEL CHARTS ==========
    # Create a dedicated Charts sheet with properly formatted data
    chart_error_msg = None
    charts_created = False
    
    try:
        # Validate we have data to chart
        if len(x_range) < 2 or len(top_results) == 0:
            raise ValueError("Insufficient data for chart creation")
        
        # Prepare chart data in Charts sheet for better organization
        max_chart_points = len(x_range)
        
        # Calculate empirical CDF at x_range points
        sorted_data = np.sort(data)
        n = len(sorted_data)
        empirical_cdf_at_x = np.searchsorted(sorted_data, x_range[:max_chart_points], side='right') / n
        
        # Write chart data to Charts sheet
        charts_sheet['A1'] = "X Values"
        charts_sheet['B1'] = "Empirical CDF"
        charts_sheet['A1'].font = header_font
        charts_sheet['A1'].fill = header_fill
        charts_sheet['B1'].font = header_font
        charts_sheet['B1'].fill = header_fill
        
        # Write X and empirical CDF data
        for idx in range(max_chart_points):
            row = idx + 2
            x_val = x_range[idx] if idx < len(x_range) else None
            empirical_cdf_val = empirical_cdf_at_x[idx] if idx < len(empirical_cdf_at_x) else None
            
            if x_val is not None and empirical_cdf_val is not None:
                charts_sheet.cell(row=row, column=1, value=x_val)
                charts_sheet.cell(row=row, column=2, value=empirical_cdf_val)
        
        # Write fitted distribution CDF data
        chart_colors = ['4472C4', 'ED7D31', 'A5A5A5', 'FFC000', '5B9BD5']
        num_charts = min(5, len(top_results))
        
        for idx in range(num_charts):
            result = top_results[idx]
            dist_name = result['name']
            dist_func = result['dist_func']
            params = result['params']
            
            # Column for this distribution's CDF
            cdf_col = 3 + idx
            charts_sheet.cell(row=1, column=cdf_col, value=f"{dist_name} CDF")
            charts_sheet.cell(row=1, column=cdf_col).font = header_font
            charts_sheet.cell(row=1, column=cdf_col).fill = header_fill
            
            # Calculate and write CDF values
            try:
                fitted_cdf = dist_func.cdf(x_range[:max_chart_points], *params)
                for data_idx in range(max_chart_points):
                    if data_idx < len(fitted_cdf):
                        cdf_val = fitted_cdf[data_idx] if np.isfinite(fitted_cdf[data_idx]) else None
                        if cdf_val is not None:
                            charts_sheet.cell(row=data_idx+2, column=cdf_col, value=cdf_val)
            except:
                pass
        
        # Chart 1: Cumulative Distribution Chart (on Charts sheet)
        chart1 = ScatterChart()
        chart1.title = "Cumulative Distribution Functions (CDF)"
        chart1.style = 10
        chart1.y_axis.title = 'Cumulative Probability'
        chart1.x_axis.title = 'Value'
        chart1.height = 15
        chart1.width = 20
        
        # Configure axes to show values with proper formatting
        chart1.y_axis.majorGridlines = None
        chart1.x_axis.majorGridlines = None
        
        # Set Y-axis (Cumulative Probability) to 0-1 range
        chart1.y_axis.scaling.min = 0
        chart1.y_axis.scaling.max = 1
        chart1.y_axis.majorUnit = 0.1  # Show ticks every 0.1
        
        # Auto-scale X-axis based on data
        try:
            x_min = np.min(x_range[:max_chart_points])
            x_max = np.max(x_range[:max_chart_points])
            chart1.x_axis.scaling.min = x_min
            chart1.x_axis.scaling.max = x_max
            
            # Set reasonable tick spacing for X-axis
            x_range_size = x_max - x_min
            if x_range_size > 0:
                # Try to show about 5-10 ticks
                tick_spacing = x_range_size / 8
                chart1.x_axis.majorUnit = tick_spacing
        except:
            pass
        
        # Add empirical CDF - ScatterChart needs values parameter explicitly
        x_ref = Reference(charts_sheet, min_col=1, min_row=2, max_row=max_chart_points+1)
        y_empirical = Reference(charts_sheet, min_col=2, min_row=2, max_row=max_chart_points+1)
        series_empirical = Series(values=y_empirical, xvalues=x_ref, title="Empirical CDF")
        chart1.series.append(series_empirical)
        
        # Add fitted distributions
        for idx in range(num_charts):
            result = top_results[idx]
            dist_name = result['name']
            cdf_col = 3 + idx
            
            y_cdf = Reference(charts_sheet, min_col=cdf_col, min_row=2, max_row=max_chart_points+1)
            series_cdf = Series(values=y_cdf, xvalues=x_ref, title=dist_name)
            chart1.series.append(series_cdf)
        
        # Add chart to Charts sheet
        charts_sheet.add_chart(chart1, "A3")
        charts_created = True
        
        # Chart 2: Histogram + PDF Overlay (on Charts sheet)
        # Create histogram data from actual data
        n_bins_hist = auto_bins(data)
        hist_counts, hist_bins = np.histogram(data, bins=n_bins_hist, density=False)
        hist_centers = (hist_bins[:-1] + hist_bins[1:]) / 2
        
        # Add histogram data to Charts sheet (start from column after distributions)
        hist_start_col = 3 + num_charts + 2  # Leave some space
        charts_sheet.cell(row=1, column=hist_start_col, value="Histogram X")
        charts_sheet.cell(row=1, column=hist_start_col+1, value="Histogram Counts")
        charts_sheet.cell(row=1, column=hist_start_col).font = header_font
        charts_sheet.cell(row=1, column=hist_start_col).fill = header_fill
        charts_sheet.cell(row=1, column=hist_start_col+1).font = header_font
        charts_sheet.cell(row=1, column=hist_start_col+1).fill = header_fill
        
        for idx, (center, count) in enumerate(zip(hist_centers, hist_counts), 2):
            charts_sheet.cell(row=idx, column=hist_start_col, value=center)
            charts_sheet.cell(row=idx, column=hist_start_col+1, value=count)
        
        # Add best fit PDF
        if len(top_results) > 0:
            best_result = top_results[0]
            best_dist_func = best_result['dist_func']
            best_params = best_result['params']
            best_name = best_result['name']
            
            charts_sheet.cell(row=1, column=hist_start_col+2, value=f"{best_name} (expected count)")
            charts_sheet.cell(row=1, column=hist_start_col+2).font = header_font
            charts_sheet.cell(row=1, column=hist_start_col+2).fill = header_fill
            
            try:
                pdf_values = best_dist_func.pdf(hist_centers, *best_params)
                # Expected counts per bin
                pdf_scaled = pdf_values * n * (hist_bins[1] - hist_bins[0])
                
                for idx, pdf_val in enumerate(pdf_scaled, 2):
                    if np.isfinite(pdf_val):
                        charts_sheet.cell(row=idx, column=hist_start_col+2, value=pdf_val)
            except:
                pass
        
        # Create histogram + PDF chart
        chart2 = ScatterChart()
        chart2.title = f"Histogram and PDF Overlay - {best_name if len(top_results) > 0 else 'Best Fit'}"
        chart2.style = 10
        chart2.x_axis.title = 'Value'
        chart2.y_axis.title = 'Count per bin'
        chart2.height = 15
        chart2.width = 20
        
        # Configure axes to show values with proper formatting
        chart2.y_axis.majorGridlines = None
        chart2.x_axis.majorGridlines = None
        
        # Auto-scale axes based on data
        try:
            hist_x_min = np.min(hist_centers)
            hist_x_max = np.max(hist_centers)
            hist_y_max = max(np.max(hist_counts), np.nanmax(pdf_scaled)) * 1.1  # Add 10% padding
            
            chart2.x_axis.scaling.min = hist_x_min
            chart2.x_axis.scaling.max = hist_x_max
            chart2.y_axis.scaling.min = 0
            chart2.y_axis.scaling.max = hist_y_max
            
            # Set reasonable tick spacing
            x_range_size = hist_x_max - hist_x_min
            if x_range_size > 0:
                tick_spacing = x_range_size / 8
                chart2.x_axis.majorUnit = tick_spacing
            
            # Set Y-axis tick spacing
            if hist_y_max > 0:
                chart2.y_axis.majorUnit = hist_y_max / 8
        except:
            pass
        
        # Add histogram
        x_hist_ref = Reference(charts_sheet, min_col=hist_start_col, min_row=2, max_row=len(hist_centers)+1)
        y_hist_ref = Reference(charts_sheet, min_col=hist_start_col+1, min_row=2, max_row=len(hist_centers)+1)
        series_hist = Series(values=y_hist_ref, xvalues=x_hist_ref, title="Histogram")
        chart2.series.append(series_hist)
        
        # Add PDF curve
        if len(top_results) > 0:
            y_pdf_ref = Reference(charts_sheet, min_col=hist_start_col+2, min_row=2, max_row=len(hist_centers)+1)
            series_pdf = Series(values=y_pdf_ref, xvalues=x_hist_ref, title=f"{best_name} PDF")
            chart2.series.append(series_pdf)
        
        # Add chart to Charts sheet (below first chart)
        charts_sheet.add_chart(chart2, "A25")
        
        # Set column widths for Charts sheet
        charts_sheet.column_dimensions['A'].width = 15
        charts_sheet.column_dimensions['B'].width = 15
        for col in range(3, 3 + num_charts):
            charts_sheet.column_dimensions[get_column_letter(col)].width = 18
        
    except Exception as e:
        # Store error message for debugging
        chart_error_msg = str(e)
        charts_created = False
    
    # Add disclaimer about charts regardless of creation status
    try:
        disclaimer_row = 50
        report_sheet[f'A{disclaimer_row}'] = "IMPORTANT: Chart Visibility Disclaimer"
        report_sheet[f'A{disclaimer_row}'].font = Font(bold=True, size=11, color="FF0000")
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        report_sheet[f'A{disclaimer_row}'] = "Charts have been created programmatically, but may not display correctly in all Excel versions due to compatibility issues."
        report_sheet[f'A{disclaimer_row}'].font = Font(size=10, color="FF0000")
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        report_sheet[f'A{disclaimer_row}'] = "If charts are not visible:"
        report_sheet[f'A{disclaimer_row}'].font = Font(bold=True, size=10)
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        report_sheet[f'A{disclaimer_row}'] = "1. All chart data is available in the 'Charts' sheet (columns A-B for empirical CDF, columns C+ for fitted distributions, histogram data in later columns)"
        report_sheet[f'A{disclaimer_row}'].font = Font(size=9)
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        report_sheet[f'A{disclaimer_row}'] = "2. You can manually create charts in Excel: Select the data, go to Insert > Charts > Line Chart or Scatter Chart"
        report_sheet[f'A{disclaimer_row}'].font = Font(size=9)
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        report_sheet[f'A{disclaimer_row}'] = "3. Charts are located in the 'Charts' sheet (chart at A3 and A25). All chart data is also in the 'Charts' sheet for manual chart creation."
        report_sheet[f'A{disclaimer_row}'].font = Font(size=9)
        report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
        disclaimer_row += 1
        
        if chart_error_msg:
            report_sheet[f'A{disclaimer_row}'] = f"4. Chart creation error: {chart_error_msg}"
            report_sheet[f'A{disclaimer_row}'].font = Font(italic=True, size=9, color="FF0000")
            report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
            disclaimer_row += 1
        
        if charts_created:
            report_sheet[f'A{disclaimer_row}'] = "Charts were created programmatically. If they don't appear, use the data in 'Fitted Curves' sheet to create charts manually."
            report_sheet[f'A{disclaimer_row}'].font = Font(italic=True, size=9, color="006100")
            report_sheet.merge_cells(f'A{disclaimer_row}:J{disclaimer_row}')
    except:
        pass
    
    # Save to bytes
    output = BytesIO()
    wb.save(output)
    output.seek(0)
    
    return output.getvalue()


def plot_cdf_difference(data, dist_func, params, dist_name):
    """Create CDF Difference plot (theoretical CDF - empirical CDF)."""
    try:
        sorted_data = np.sort(data)
        n = len(sorted_data)
        
        # Empirical CDF: cumulative frequency
        empirical_cdf = plotting_positions(n)
        
        # Theoretical CDF from fitted distribution
        theoretical_cdf = dist_func.cdf(sorted_data, *params)
        
        # Calculate difference: theoretical - empirical
        cdf_difference = theoretical_cdf - empirical_cdf
        
        # Remove any infinite or NaN values
        valid_mask = np.isfinite(cdf_difference) & np.isfinite(sorted_data)
        cdf_difference = cdf_difference[valid_mask]
        sorted_data_valid = sorted_data[valid_mask]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(sorted_data_valid, cdf_difference, 'b-', linewidth=1.5, alpha=0.7, label='CDF Difference')
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Perfect fit (y=0)')
        
        ax.set_xlabel('Value', fontsize=12)
        ax.set_ylabel('CDF Difference (Theoretical - Empirical)', fontsize=12)
        ax.set_title(f'CDF Difference Plot: {dist_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    except Exception as e:
        return None


# Line colours in a fixed, colour-blind-safe order. A distribution keeps its colour
# when the ranking or the number of curves changes.
LINE_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
LINE_DASHES = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot', 'solid', 'dash']
MAX_CURVES = len(LINE_COLORS)


def percentile_q(p, p10_is_high):
    """Cumulative probability of percentile label P<p>, e.g. 10 for P10."""
    return 1 - p / 100 if p10_is_high else p / 100


def auto_bins(data):
    """Histogram bin count from the data (Sturges or Freedman-Diaconis, whichever is finer)."""
    return int(np.clip(len(np.histogram_bin_edges(data, bins='auto')) - 1, 5, 100))


def format_number(value):
    """Format a value with about five significant digits."""
    if value is None or not np.isfinite(value):
        return "N/A"
    if value != 0 and not 1e-3 <= abs(value) < 1e7:
        return f"{value:.4g}"
    digits = 0 if value == 0 else int(np.floor(np.log10(abs(value))))
    return f"{value:,.{max(0, 4 - digits)}f}"


def round_up(value):
    """Round up to a number with one or two significant digits that suits an axis."""
    power = 10.0 ** np.floor(np.log10(value))
    return next(m for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * power >= value * (1 - 1e-9)) * power


def rgba(hex_color, alpha):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


def plot_fits(data, fits, view, title, boot=None):
    """
    Interactive plot of the data and one or more fits.

    Parameters:
    -----------
    fits : list of dicts
        name, dist_func, params and color_index. The first one also gets its
        density, percentile lines and uncertainty band.
    view : dict
        separate, log_scale, x_min, x_max, n_bins, p10_is_high
    boot : dict or None
        Result of bootstrap_fit for the first fit
    """
    sorted_data = np.sort(data)
    x_min = sorted_data[0] if view['x_min'] is None else view['x_min']
    x_max = sorted_data[-1] if view['x_max'] is None else view['x_max']
    log_scale = view['log_scale']
    if log_scale:
        log_start = log_axis_start(sorted_data, x_min)
        if log_start is None or log_start >= x_max:
            st.warning("A log scale needs positive values. Showing a linear axis.")
            log_scale = False
        else:
            x_min = log_start
    space = np.geomspace if log_scale else np.linspace
    x = space(x_min, x_max, 500)

    if view['separate']:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.55, 0.45])
        cumulative, density = dict(row=1, col=1), dict(row=2, col=1)
    else:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        cumulative, density = dict(secondary_y=False), dict(secondary_y=True)

    # Densities go first, so they lie behind the cumulative curves
    in_view = sorted_data[(sorted_data >= x_min) & (sorted_data <= x_max)]
    counts, edges = np.histogram(in_view, bins=space(x_min, x_max, view['n_bins'] + 1))
    heights = counts / (len(data) * np.diff(edges))
    fig.add_trace(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=heights, width=np.diff(edges) * 0.96,
        name='Data (density)', marker_color='rgba(128, 128, 128, 0.35)', customdata=np.column_stack([edges[:-1], edges[1:], counts]),
        hovertemplate='%{customdata[0]:.5g} to %{customdata[1]:.5g}<br>%{customdata[2]} values<extra></extra>'
    ), **density)
    peak = heights.max()

    for i, fit in enumerate(fits if view['separate'] else fits[:1]):
        color = LINE_COLORS[fit['color_index']]
        with np.errstate(all='ignore'):
            pdf = fit['dist_func'].pdf(x, *fit['params'])
        pdf[~np.isfinite(pdf)] = np.nan
        if i == 0 and np.any(pdf > 0):
            # A density can rise without limit at its edge; do not let that flatten the rest
            peak = max(peak, min(np.nanmax(pdf), 3 * peak))
        fig.add_trace(go.Scatter(
            x=x, y=pdf, mode='lines', name=f"{fit['name']} (density)", legendgroup=fit['name'],
            showlegend=not view['separate'],
            line=dict(color=rgba(color, 0.6 if not view['separate'] else 1),
                      width=1 if not view['separate'] else 2, dash=LINE_DASHES[fit['color_index']]),
            fill='tozeroy' if i == 0 else None, fillcolor=rgba(color, 0.12),
            hovertemplate='Value %{x:.5g}<br>Density %{y:.4g}<extra>' + fit['name'] + '</extra>'
        ), **density)

    if boot is not None and fits:
        low, high = exceedance_band(fits[0]['dist_func'], boot, x[::5])
        color = LINE_COLORS[fits[0]['color_index']]
        fig.add_trace(go.Scatter(
            x=np.concatenate([x[::5], x[::5][::-1]]), y=np.concatenate([high, low[::-1]]),
            fill='toself', fillcolor=rgba(color, 0.18), line=dict(width=0), mode='lines',
            name=f"{fits[0]['name']}: approx. 90% range", hoverinfo='skip'
        ), **cumulative)

    shown = (sorted_data >= x_min) & (sorted_data <= x_max)
    fig.add_trace(go.Scatter(
        x=sorted_data[shown], y=1 - plotting_positions(len(sorted_data))[shown], mode='markers', name='Data', cliponaxis=False,
        marker=dict(color='#6b6b6b', size=7, opacity=0.75, line=dict(color='white', width=1)),
        hovertemplate='Value %{x:.5g}<br>Exceeded by %{y:.1%}<extra>Data</extra>'
    ), **cumulative)

    for fit in fits:
        fig.add_trace(go.Scatter(
            x=x, y=fit['dist_func'].sf(x, *fit['params']), mode='lines', name=fit['name'], legendgroup=fit['name'],
            line=dict(color=LINE_COLORS[fit['color_index']], dash=LINE_DASHES[fit['color_index']], width=2),
            hovertemplate='Value %{x:.5g}<br>Exceeded by %{y:.1%}<extra>' + fit['name'] + '</extra>'
        ), **cumulative)

    if fits:
        where = dict(row=1, col=1) if view['separate'] else {}
        for p in (10, 50, 90):
            value = fits[0]['dist_func'].ppf(percentile_q(p, view['p10_is_high']), *fits[0]['params'])
            if np.isfinite(value) and x_min <= value <= x_max:
                fig.add_vline(x=value, line=dict(color='#8a8a8a', width=1, dash='dot'),
                              annotation_text=f"P{p}", annotation_position="top", **where)

    fig.update_xaxes(range=[x_min, x_max])
    if log_scale:
        set_log_x_axis(fig, x_min, x_max)
    fig.update_yaxes(title_text="Probability of exceeding value", range=[-0.02, 1.02], tickformat='.0%', tick0=0, dtick=0.2, **cumulative)
    if view['separate']:
        fig.update_yaxes(title_text="Density", range=[0, peak * 1.08], **density)
    else:
        # Densities use the lower half. A round step puts their ticks on the 20% grid lines.
        step = round_up(2 * peak / 5)
        fig.update_yaxes(title_text="Density", range=[-0.1 * step, 5.1 * step], tick0=0, dtick=step,
                         showgrid=False, **density)
    if view['separate']:
        fig.update_xaxes(title_text="Value", row=2, col=1)
    else:
        fig.update_xaxes(title_text="Value")
    fig.update_layout(
        title=title, hovermode='closest', height=720 if view['separate'] else 540, bargap=0,
        margin=dict(t=80), legend=dict(orientation='h', yanchor='top', y=-0.12 if view['separate'] else -0.16, x=0)
    )
    return fig


@st.cache_data(max_entries=64, show_spinner="Estimating uncertainty...")
def uncertainty(data, dist_name, params):
    """Cached bootstrap of one fit, or None if it could not be done."""
    dist_func = next(d['func'] for d in DISTRIBUTIONS if d['name'] == dist_name)
    return bootstrap_fit(data, dist_func, params)


@st.cache_data(max_entries=64, show_spinner=False)
def best_params(data, dist_name):
    """Cached best-fit parameters of one distribution, or None."""
    return fit_distribution(data, next(d['func'] for d in DISTRIBUTIONS if d['name'] == dist_name))[0]


def show_metrics(items, per_row=4):
    """Show (label, value) pairs as rows of metrics."""
    for start in range(0, len(items), per_row):
        for col, (label, value) in zip(st.columns(per_row), items[start:start + per_row]):
            col.metric(label, value)


def show_shape_help(stats_dict):
    """Explain skewness and kurtosis, with a recommendation for this data."""
    # Show interpretation and recommendations
    with st.expander("Interpretation of Shape Metrics", expanded=False):
        st.markdown("""
        **Skewness** and **Kurtosis** describe the *shape* of your dataset beyond mean and variance.
        
        | Metric | Interpretation | Typical Distribution |
        |:--------|:----------------|:---------------------|
        | **Skewness ≈ 0** | Symmetric distribution | Normal |
        | **Skewness > 0** | Right-skewed (long tail to the right) | Lognormal, Gamma, Weibull |
        | **Skewness < 0** | Left-skewed (long tail to the left) | Beta (left-skewed) |
        | **Kurtosis ≈ 0** | Normal-like tails | Normal |
        | **Kurtosis > 0** | Heavy tails, peaked center | Lognormal, Pareto |
        | **Kurtosis < 0** | Flat or light tails | Uniform, Triangular |
        
        **In short:**  
        - A *high positive skewness* suggests testing right-skewed distributions (e.g. Lognormal, Gamma, or Inverse Gaussian).  
        - A *high kurtosis* value (>3 if Pearson definition) implies heavier tails and potential outliers.  
        - A *negative kurtosis* indicates thinner tails (less variability at extremes), suggesting Uniform or Triangular distributions.
        
        **Heavy-tailed distributions:** Burr, Pareto, GEV, and Inverse Gaussian are useful when your data includes extreme outliers, very long tails, or rare high values.
        """)
        
        # Dynamic recommendations based on skewness
        skewness = stats_dict['Skewness']
        kurtosis = stats_dict['Kurtosis']
        if skewness > 1:
            st.info("💡 **Recommendation:** Your data is strongly right-skewed. Try Lognormal, Gamma, or Inverse Gaussian distributions.")
        elif skewness < -1:
            st.info("💡 **Recommendation:** Your data is left-skewed. Consider Beta or distributions with left-skew capability.")
        elif abs(skewness) < 0.5:
            if kurtosis < -0.5:
                st.info("💡 **Recommendation:** Your data is relatively symmetric with light tails. Normal, Logistic, or Uniform distributions may be good starting points.")
            else:
                st.info("💡 **Recommendation:** Your data is relatively symmetric. Normal or Logistic distributions may be good starting points.")
        else:
            st.info("💡 **Recommendation:** Your data shows moderate skewness. Consider a variety of distributions and compare fits.")


# Sidebar for data input
with st.sidebar:
    st.header("Data Input")
    
    input_method = st.radio(
        "Choose input method:",
        ["Upload File", "Paste Values", "Use Test Data"]
    )
    
    data_input = None
    
    if input_method == "Upload File":
        # Reload last data option
        if 'last_df' in st.session_state and 'last_column' in st.session_state:
            col1, col2 = st.columns([2, 1])
            with col1:
                pass  # Spacer
            with col2:
                if st.button("Reload Last Data", key="reload_last", width="stretch"):
                    st.session_state['reload_requested'] = True
        
        uploaded_file = st.file_uploader(
            "Upload data file",
            type=['csv', 'txt', 'xlsx', 'xls', 'json', 'parquet'],
            help="Supported formats: CSV, TXT, Excel (.xlsx, .xls), JSON, Parquet"
        )
        
        # Handle reload request (when button clicked but no new file uploaded)
        if st.session_state.get('reload_requested', False) and uploaded_file is None:
            df = st.session_state.get('last_df')
            selected_col = st.session_state.get('last_column')
            
            if df is not None and selected_col is not None and selected_col in df.columns:
                raw_data = df[selected_col].values
                data_input = clean_data(raw_data, 
                                      st.session_state.get('clean_non_numeric', True),
                                      st.session_state.get('clean_zeros', False),
                                      st.session_state.get('clip_outliers', False))
                
                if data_input is not None and len(data_input) > 0:
                    st.success(f"Reloaded: {len(data_input)} values from column '{selected_col}'")
                else:
                    st.error("Unable to reload data. Please check cleaning settings.")
                    data_input = None
            else:
                st.warning("Unable to reload last data. Please upload a file.")
                data_input = None
            
            # Clear reload flag
            st.session_state['reload_requested'] = False
        
        elif uploaded_file is not None:
            # Clear reload flag when new file is uploaded
            if 'reload_requested' in st.session_state:
                st.session_state['reload_requested'] = False
            
            # Process file
            df, error_msg = process_uploaded_file(uploaded_file)
            
            if error_msg:
                st.error(f"Error: {error_msg}")
            elif df is not None:
                # Store in session state
                st.session_state['last_df'] = df
                
                # Show preview
                st.subheader("File Preview")
                st.dataframe(df.head(10), width="stretch")
                st.caption(f"Total rows: {len(df)}, Total columns: {len(df.columns)}")
                
                # Smart column detection
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                
                if len(numeric_cols) == 0:
                    st.warning("No numeric columns found in the file. Please ensure your data contains numeric values.")
                    data_input = None
                else:
                    # Column selection
                    selected_col = st.selectbox(
                        "Select numeric column to analyze:",
                        numeric_cols,
                        index=0,
                        key="selected_column",
                        help="Choose which numeric column contains your data for distribution fitting"
                    )
                    
                    # Store selected column
                    st.session_state['last_column'] = selected_col
                    
                    # Extract selected column
                    raw_data = df[selected_col].values
                    initial_count = len(raw_data)
                    
                    # Data cleaning options
                    with st.expander("Data Import Settings", expanded=False):
                        st.markdown("**Cleaning Options:**")
                        remove_non_numeric = st.checkbox(
                            "Remove non-numeric rows",
                            value=True,
                            key="clean_non_numeric",
                            help="Remove NaN, infinite, or invalid numeric values"
                        )
                        remove_zeros = st.checkbox(
                            "Remove zero values",
                            value=False,
                            key="clean_zeros",
                            help="Useful for datasets like porosity where 0 may be invalid"
                        )
                        clip_outliers = st.checkbox(
                            "Clip outliers above P99",
                            value=False,
                            key="clip_outliers",
                            help="Remove extreme outliers by clipping values above the 99th percentile"
                        )
                    
                    # Apply cleaning (always clean, but options control what gets removed)
                    cleaned_data = clean_data(raw_data, remove_non_numeric, remove_zeros, clip_outliers)
                    final_count = len(cleaned_data)
                    
                    if final_count != initial_count:
                        st.info(f"Data cleaning: {initial_count} → {final_count} values ({initial_count - final_count} removed)")
                    
                    if final_count > 0:
                        data_input = cleaned_data
                    else:
                        st.error("All data was removed by cleaning options. Please adjust your settings.")
                        data_input = None
                    
                    if data_input is not None and len(data_input) > 0:
                        st.success(f"Ready to analyze: {len(data_input)} values from column '{selected_col}'")
                    else:
                        data_input = None
    
    elif input_method == "Paste Values":
        paste_format = st.radio(
            "Paste format:",
            ["Comma-separated", "Tabular (Column)"],
            horizontal=True,
            key="paste_format"
        )
        
        if paste_format == "Comma-separated":
            text_input = st.text_area(
                "Paste comma-separated values:",
                height=150,
                placeholder="e.g., 1.5, 2.3, 4.7, 5.1, ..."
            )
            if text_input:
                data_input = parse_data_input(text_input, mode='comma')
                if len(data_input) > 0:
                    st.success(f"Parsed {len(data_input)} values")
        else:  # Tabular
            text_input = st.text_area(
                "Paste tabular data (e.g., column from Excel):",
                height=150,
                placeholder="Paste values in a column format, one per line or separated by tabs/spaces:\n69.12\n24.77\n18.15\n..."
            )
            if text_input:
                data_input = parse_data_input(text_input, mode='tabular')
                if len(data_input) > 0:
                    st.success(f"Parsed {len(data_input)} values from tabular data")
    
    else:  # Use Test Data
        if st.button("Load Test Dataset"):
            data_input = load_test_data()
            st.success(f"Loaded {len(data_input)} test values")
    
    # Validate data
    if data_input is not None:
        data_input = data_input[np.isfinite(data_input)]
        
        # Negative values are valid data, but can also be missing-value codes (e.g. -999)
        n_negative = int(np.sum(data_input < 0))
        if n_negative > 0:
            if st.checkbox(
                f"Leave out negative values ({n_negative} found)",
                value=False,
                key="drop_negative",
                help="Tick this if negative values are missing-value codes such as -999"
            ):
                data_input = data_input[data_input >= 0]
            else:
                st.info(f"{n_negative} negative values are included in the analysis")
        
        if len(data_input) < 10:
            st.error("Need at least 10 valid entries to proceed")
            st.session_state.data_valid = False
        else:
            if not np.array_equal(st.session_state.data, data_input):
                # Fits and slider positions belong to the previous data
                for key in list(st.session_state.keys()):
                    if key in ('fit_results', 'num_curves', 'num_export', 'detail_distribution', 'manual_distribution',
                               'show_uncertainty', 'n_bins', 'auto_x', 'x_min', 'x_max') or key.startswith(('slider_', 'number_')):
                        del st.session_state[key]
            st.session_state.data = data_input
            st.session_state.data_valid = True
            st.info(f"{len(data_input)} valid data points ready")

# Display settings, shared by all tabs
data_ready = st.session_state.data_valid and st.session_state.data is not None
if data_ready:
    data = st.session_state.data
    with st.sidebar:
        st.header("Display")
        p10_is_high = st.radio(
            "Percentile convention",
            ["P10 is the low value", "P10 is the high value"],
            key="percentile_convention",
            help="Low: 10% of values lie below P10 (statistics). High: 10% of values lie above P10 "
                 "(common in petroleum resource reporting). Applies to every P-value label, also in the Excel report."
        ) == "P10 is the high value"
        layout = st.radio("Plot layout", ["Combined", "Separate cumulative and density"], key="plot_layout")
        show_uncertainty = st.checkbox(
            "Show uncertainty ranges",
            value=len(data) <= 2000,
            key="show_uncertainty",
            help="Refits 199 simulated samples for the best fit and the one you select. Off by default above 2,000 values, where it can take several seconds."
        )
        with st.expander("Plot options"):
            log_scale = st.checkbox("Log scale (x-axis)", key="log_scale")
            n_bins = st.number_input("Number of bins", min_value=1, max_value=500, value=auto_bins(data), step=1, key="n_bins",
                                     help="Starts at an automatic choice for your data")
            x_min = x_max = None
            if not st.checkbox("Automatic x-axis range", value=True, key="auto_x"):
                x_min = st.number_input("X-axis min", value=float(np.min(data)), key="x_min")
                x_max = st.number_input("X-axis max", value=float(np.max(data)), key="x_max")
                if x_min >= x_max:
                    st.warning("The x-axis max must be larger than the min. Using the automatic range.")
                    x_min = x_max = None
    view = dict(separate=layout != "Combined", log_scale=log_scale, x_min=x_min, x_max=x_max,
                n_bins=int(n_bins), p10_is_high=p10_is_high)
    stats_dict = calculate_statistics(data, p10_is_high)

tab_data, tab_fit, tab_details, tab_manual, tab_export, tab_help = st.tabs(
    ["Data", "Fit and compare", "Fit details", "Manual fit", "Export", "Help"])

with tab_help:
    show_help()

results = None
if data_ready:
    with tab_data:
        st.header("Descriptive Statistics")
        show_metrics([
            ("Count", f"{stats_dict['Count']:,}"),
            ("Minimum", format_number(stats_dict['Minimum'])),
            ("Mean", format_number(stats_dict['Mean'])),
            ("Maximum", format_number(stats_dict['Maximum'])),
            ("P10", format_number(stats_dict['P10'])),
            ("P50 (Median)", format_number(stats_dict['P50 (Median)'])),
            ("P90", format_number(stats_dict['P90'])),
            ("Mode (smoothed)", format_number(stats_dict['Mode'])),
            ("Standard deviation", format_number(stats_dict['Std Dev'])),
            ("Skewness", f"{stats_dict['Skewness']:.2f}"),
            ("Excess kurtosis", f"{stats_dict['Kurtosis']:.2f}"),
        ])
        st.plotly_chart(plot_fits(data, [], view, "Your data"), width="stretch", key="data_plot")
        show_shape_help(stats_dict)

    with tab_fit:
        if st.button("Fit Distributions", type="primary"):
            with st.spinner("Fitting distributions..."):
                results = rank_distributions(data)
            if results:
                for i, result in enumerate(results):
                    result['color_index'] = i % MAX_CURVES
                st.session_state.fit_results = results
                st.session_state.manual_distribution = results[0]['name']
                fitted = {result['name'] for result in results}
                left_out = [d['name'] for d in DISTRIBUTIONS if d['name'] not in fitted]
                if left_out:
                    st.warning(f"Left out, because no fit covers all the data: {', '.join(left_out)}")
            else:
                st.error("Failed to fit any distributions")

        results = st.session_state.get('fit_results')
        if not results:
            st.info("Click **Fit Distributions** to fit 24 distributions to your data.")
        else:
            col_rank, col_number = st.columns(2)
            rank_by = col_rank.radio(
                "Rank by", ["AICc", "KS statistic"], horizontal=True, key="rank_by",
                help="AICc allows for the number of parameters. The KS statistic does not, so it favours flexible distributions."
            )
            max_shown = min(MAX_CURVES, len(results))
            shown = col_number.number_input("Curves in the plot", min_value=1, max_value=max_shown,
                                            value=min(3, max_shown), step=1, key="num_curves")
            results = sort_results(results, rank_by)
            # Two curves in one plot must not share a colour
            curves, taken = [], set()
            for result in results[:shown]:
                index = result['color_index']
                if index in taken:
                    index = next(i for i in range(MAX_CURVES) if i not in taken)
                taken.add(index)
                curves.append({**result, 'color_index': index})
            best = results[0]
            boot = uncertainty(data, best['name'], best['params']) if show_uncertainty else None
            st.plotly_chart(plot_fits(data, curves, view, f"Best fit: {best['name']}", boot),
                            width="stretch", key="fit_plot")

            q10, q50, q90 = (percentile_q(p, p10_is_high) for p in (10, 50, 90))
            tied = [r for r in results if r['delta'] < 2]
            if len(tied) > 1:
                spread = []
                for label, q in (("P10", q10), ("P50", q50), ("P90", q90)):
                    values = [r['dist_func'].ppf(q, *r['params']) for r in tied]
                    spread.append(f"{label} {format_number(min(values))} to {format_number(max(values))}")
                st.info(f"**{len(tied)} distributions fit practically equally well** (ΔAICc below 2), so the data cannot "
                        f"tell them apart. Across them: {', '.join(spread)}.")

            st.subheader(f"All fits, ranked by {rank_by}")
            table = pd.DataFrame([{
                'Rank': i,
                'Distribution': r['name'],
                'ΔAICc': r['delta'],
                'Weight': 100 * r['weight'],
                'KS': r['ks_stat'],
                'Anderson-Darling': r['ad_stat'],
                'Chi-square p': r['chi2_pvalue'],
                'P10': r['dist_func'].ppf(q10, *r['params']),
                'P50': r['dist_func'].ppf(q50, *r['params']),
                'P90': r['dist_func'].ppf(q90, *r['params']),
                'Parameters': format_params(r['name'], r['params']),
            } for i, r in enumerate(results, 1)])
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                'Distribution': st.column_config.TextColumn(width=210),
                'ΔAICc': st.column_config.NumberColumn(format="%.1f", help="AICc above the best fit. Below 2 is practically tied; above 10 is much worse."),
                'Weight': st.column_config.NumberColumn(format="%.0f%%", help="Relative support among the fitted distributions. Not the probability that the distribution is true."),
                'KS': st.column_config.NumberColumn(format="%.4f", help="Largest gap between the data and the fitted cumulative curve"),
                'Anderson-Darling': st.column_config.NumberColumn(format="%.3f", help="Lower is better, with more weight on the tails"),
                'Chi-square p': st.column_config.NumberColumn(format="%.3f", help="Below 0.05 indicates a poor fit. Empty when there are too few values."),
                **{p: st.column_config.NumberColumn(format="%.5g") for p in ('P10', 'P50', 'P90')},
            })
            st.caption("Open **Fit details** for uncertainty ranges, diagnostic plots and formulas.")

    with tab_details:
        if not results:
            st.info("Fit the distributions first, in the **Fit and compare** tab.")
        else:
            chosen = st.selectbox("Distribution", [r['name'] for r in results], key="detail_distribution")
            result = next(r for r in results if r['name'] == chosen)
            dist_func, params = result['dist_func'], result['params']
            boot = uncertainty(data, chosen, params) if show_uncertainty else None

            st.subheader("Percentiles")
            rows = []
            for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
                q = percentile_q(p, p10_is_high)
                row = {'Percentile': f"P{p}", 'Data': np.percentile(data, 100 * q), 'Fit': dist_func.ppf(q, *params)}
                if boot is not None:
                    row['Range low'], row['Range high'] = quantile_range(dist_func, boot, q)
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format="%.5g") for c in ('Data', 'Fit', 'Range low', 'Range high')})
            if boot is not None:
                st.caption("Approximate 90% range from 199 refitted simulations. It covers sampling uncertainty only: it assumes "
                           f"the {chosen} distribution is right. With few values and three or more parameters it can be too narrow.")
            elif show_uncertainty:
                st.warning("The uncertainty range is not available: too many simulated samples could not be refitted.")

            st.subheader("Goodness of fit")
            ks_label, ks_desc = interpret_ks_statistic(result['ks_stat'])
            if boot is not None:
                p_value, (p_label, p_desc) = boot['p_value'], interpret_corrected_p_value(boot['p_value'])
                p_title = "KS p-value (corrected)"
            else:
                p_value, (p_label, p_desc) = result['p_value'], interpret_p_value(result['p_value'])
                p_title = "KS p-value (uncorrected)"
            show_metrics([
                ("KS statistic", f"{result['ks_stat']:.4f}"),
                (p_title, f"{p_value:.3f}"),
                ("ΔAICc", f"{result['delta']:.1f}"),
                ("AICc", f"{result['aicc']:.1f}"),
                ("Anderson-Darling", "N/A" if np.isnan(result['ad_stat']) else f"{result['ad_stat']:.3f}"),
                ("Chi-square p", "N/A" if np.isnan(result['chi2_pvalue']) else f"{result['chi2_pvalue']:.3f}"),
                ("Mean", format_number(dist_func.mean(*params))),
                ("Mode", format_number(distribution_mode(dist_func, params))),
            ])
            st.caption(f"**KS statistic, {ks_label.lower()}**: {ks_desc}")
            st.caption(f"**P-value, {p_label.lower()}**: {p_desc}")
            st.write(f"**Parameters:** {format_params(chosen, params)}")

            st.subheader("Diagnostic plots")
            diag_cols = [*st.columns(2), *st.columns(2)]
            for diag_col, kind in zip(diag_cols, DIAGNOSTIC_PLOTS):
                with diag_col:
                    png = diagnostic_png(kind, data, chosen, params)
                    if png:
                        st.image(png, width="stretch")
                    else:
                        st.info(f"{kind} not available")
            st.caption("**Q-Q**: points should follow the line and stay mostly inside the band; the ends show the tails. "
                       "**P-P**: the same for probabilities, more sensitive in the middle. "
                       "**CDF difference**: should wander around zero without a clear pattern.")

            st.subheader("Density formula")
            formula_col1, formula_col2 = st.columns(2)
            with formula_col1:
                st.write("**Formula:**")
                st.markdown(get_distribution_formula(chosen, params, 'latex'))
            with formula_col2:
                st.write("**Excel:**")
                st.code(get_distribution_formula(chosen, params, 'excel'), language=None, wrap_lines=True)
                st.caption("Replace x with a cell reference such as A1. The formula includes the fitted location and scale.")

    with tab_manual:
        dist_names = [d['name'] for d in DISTRIBUTIONS]
        selected_dist_name = st.selectbox("Select Distribution:", dist_names, key="manual_distribution")
        selected_dist = next(d['func'] for d in DISTRIBUTIONS if d['name'] == selected_dist_name)
        param_names = get_param_names(selected_dist_name)
        bounds = get_default_bounds(selected_dist_name, data)
        fitted_params = best_params(data, selected_dist_name)
        st.caption("Starts from the best fit. Drag a slider, or type a value to go outside its range.")

        def reset_manual(dist_name=selected_dist_name):
            for key in list(st.session_state.keys()):
                if key.startswith((f"slider_{dist_name}_", f"number_{dist_name}_")):
                    del st.session_state[key]

        def slider_moved(slider_key, number_key):
            st.session_state[number_key] = st.session_state[slider_key]

        def number_typed(slider_key, number_key, low, high):
            st.session_state[slider_key] = min(max(st.session_state[number_key], low), high)

        param_values = []
        for idx, (col, param_name) in enumerate(zip(st.columns(len(param_names)), param_names)):
            low, high = (float(b) for b in bounds[param_name])
            start = (low + high) / 2 if fitted_params is None else float(fitted_params[idx])
            if not low <= start <= high:
                # Widen the slider so that the best fit is on it
                low, high = min(low, start - 0.5 * abs(start)), max(high, start + 0.5 * abs(start))
            slider_key = f"slider_{selected_dist_name}_{param_name}"
            number_key = f"number_{selected_dist_name}_{param_name}"
            for key in (slider_key, number_key):
                if key not in st.session_state:
                    st.session_state[key] = start
            with col:
                st.slider(f"{param_name} (slider)", min_value=low, max_value=high, step=(high - low) / 1000, key=slider_key,
                          on_change=slider_moved, args=(slider_key, number_key))
                param_values.append(float(st.number_input(
                    param_name, step=(high - low) / 200, format="%.6g" if abs(start) >= 1e6 else "%.6f", key=number_key,
                    on_change=number_typed, args=(slider_key, number_key, low, high))))
        param_values = tuple(param_values)
        st.button("Reset to best fit", on_click=reset_manual)

        if not np.all(np.isfinite(selected_dist.cdf(data, *param_values))):
            st.warning("These parameters are not valid for this distribution. The scale and most shape parameters must be positive.")
        else:
            manual_fit = dict(name=selected_dist_name, dist_func=selected_dist, params=param_values, color_index=0)
            st.plotly_chart(plot_fits(data, [manual_fit], view, f"Manual fit: {selected_dist_name}"), width="stretch", key="manual_plot")
            ks_manual, p_manual = stats.kstest(data, lambda x: selected_dist.cdf(x, *param_values))
            aicc_manual = aicc(data, selected_dist, param_values)
            show_metrics([
                ("KS statistic", f"{ks_manual:.4f}"),
                ("KS p-value (uncorrected)", f"{p_manual:.3f}"),
                ("AICc", f"{aicc_manual:.1f}" if np.isfinite(aicc_manual) else "N/A"),
                ("Mean", format_number(selected_dist.mean(*param_values))),
                *[(f"P{p}", format_number(selected_dist.ppf(percentile_q(p, p10_is_high), *param_values))) for p in (10, 50, 90)],
                ("Mode", format_number(distribution_mode(selected_dist, param_values))),
            ])
            if not np.isfinite(aicc_manual):
                st.warning("Some of your data lies outside this distribution, so it has zero probability. AICc is not available.")
            st.caption("**{}** (KS): {}".format(*interpret_ks_statistic(ks_manual)))
            st.caption("**{}** (p-value): {}".format(*interpret_p_value(p_manual)))

    with tab_export:
        if not results:
            st.info("Fit the distributions first, in the **Fit and compare** tab.")
        elif not OPENPYXL_AVAILABLE:
            st.warning("Excel export requires openpyxl. Install with: pip install openpyxl")
        else:
            st.write("The report contains the data, statistics, fitted curves, percentiles, formulas and charts.")
            num_export = st.number_input("Distributions to include", min_value=1, max_value=len(results),
                                         value=min(10, len(results)), step=1, key="num_export")
            ranges = {}
            if show_uncertainty:
                for name in dict.fromkeys([results[0]['name'], chosen]):
                    fit = next(r for r in results if r['name'] == name)
                    boot = uncertainty(data, name, fit['params'])
                    if boot is not None:
                        ranges[name] = boot
                if ranges:
                    st.caption(f"Uncertainty ranges are included for: {', '.join(ranges)}. Pick another distribution under **Fit details** to include it.")
            # The file is built on click. The defaults keep the values shown now.
            st.download_button(
                label="Download Excel Report (BETA)",
                data=lambda data=data, results=results, stats_dict=stats_dict, n=int(num_export), high=p10_is_high, ranges=ranges:
                    create_excel_export(data, results, stats_dict, num_distributions=n, p10_is_high=high, ranges=ranges),
                file_name=f"FitFitFitter_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
            st.caption("The export is in beta: charts may not display correctly in all Excel versions.")
else:
    with tab_data:
        st.info("Please input data using the sidebar to begin analysis.")
        with st.expander("Example Data Format"):
            st.code("""
# One value per line (choose Tabular when pasting):
69.12
24.77
18.15

# Or comma-separated:
69.12, 24.77, 18.15, 6.82, 80.28, 1.76
            """)
    for tab in (tab_fit, tab_details, tab_manual, tab_export):
        with tab:
            st.info("Add data in the sidebar first.")
