"""Evaluates the Excel formulas with Excel's operator precedence and compares them with SciPy."""
import math
import re

import numpy as np
import pytest
from scipy import stats

import app
from utils.fitting import rank_distributions
from tests.test_fitting import TEST_DATA

FUNCTIONS = {
    "NORM.DIST": lambda x, m, s, c: stats.norm.pdf(x, m, s),
    "LOGNORM.DIST": lambda x, m, s, c: stats.lognorm.pdf(x, s, 0, math.exp(m)),
    "EXPON.DIST": lambda x, rate, c: stats.expon.pdf(x, 0, 1 / rate),
    "GAMMA.DIST": lambda x, a, b, c: stats.gamma.pdf(x, a, 0, b),
    "BETA.DIST": lambda x, a, b, c, lo, hi: stats.beta.pdf(x, a, b),
    "WEIBULL.DIST": lambda x, a, b, c: stats.weibull_min.pdf(x, a, 0, b),
    "EXP": math.exp, "ABS": abs, "SQRT": math.sqrt, "PI": lambda: math.pi,
    "AND": lambda *a: all(a), "IF": lambda c, a, b: a if c else b, "FALSE": 0.0,
}
TOKEN = re.compile(r"\d+\.?\d*(?:[eE][+-]?\d+)?|[A-Z][A-Z.]*|x|<=|>=|[-+*/^(),]")


def excel(formula, x):
    """Evaluate. In Excel a leading minus binds tighter than ^, so -2^2 is 4."""
    assert formula.startswith("=")
    tokens = TOKEN.findall(formula)
    assert "".join(tokens) == formula[1:].replace(" ", "")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def binary(operand, ops):
        value = operand()
        while peek() in ops:
            value = ops[take()](value, operand())
        return value

    def compare():
        return binary(add, {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b})

    def add():
        return binary(multiply, {"+": lambda a, b: a + b, "-": lambda a, b: a - b})

    def multiply():
        return binary(power, {"*": lambda a, b: a * b, "/": lambda a, b: a / b})

    def power():
        return binary(unary, {"^": lambda a, b: a ** b})

    def unary():
        if peek() == "-":
            take()
            return -unary()
        token = take()
        if token == "(":
            value = compare()
            assert take() == ")"
            return value
        if token == "x":
            return x
        if token not in FUNCTIONS:
            return float(token)
        if peek() != "(":
            return FUNCTIONS[token]
        take()
        args = []
        while peek() != ")":
            args.append(compare())
            if peek() == ",":
                take()
        take()
        return FUNCTIONS[token](*args)

    value = compare()
    assert pos == len(tokens)
    return value


def test_evaluator_uses_excel_precedence():
    assert excel("=-2^2", 0) == 4
    assert excel("=3-2^2", 0) == -1


@pytest.fixture(scope="module")
def fits():
    return {r["name"]: r for r in rank_distributions(TEST_DATA)}


@pytest.mark.parametrize("name", [
    "Normal", "Lognormal", "Exponential", "Gamma", "Beta", "Weibull (minimum)", "Logistic", "Uniform",
    "Rayleigh", "Laplace", "Gumbel (Right)", "Log-Logistic", "Cauchy", "Half-Normal", "Maxwell",
    "Generalized Pareto",
])
def test_excel_formula_gives_the_fitted_density(fits, name):
    fit = fits[name]
    # Beta can fit with a huge scale here; use simple parameters so rounding does not matter
    params = (2.0, 5.0, 100.0, 1000.0) if name == "Beta" else fit["params"]
    formula = app.get_distribution_formula(name, params, "excel")
    for x in np.percentile(TEST_DATA, [10, 50, 90]):
        assert excel(formula, float(x)) == pytest.approx(fit["dist_func"].pdf(x, *params), rel=1e-3)
