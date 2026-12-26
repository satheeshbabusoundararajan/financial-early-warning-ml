import numpy as np
import pandas as pd
import pytest

from src.associations import (
    annotated_crosstab, correlation_ratio, cramers_v, holm_adjust, rank_biserial, wilson_interval,
)

RNG = np.random.default_rng(0)


def test_cramers_v_perfect_association_is_near_one():
    x = pd.Series([0, 1] * 500)
    assert cramers_v(x, x)["effect"] == pytest.approx(1.0, abs=0.01)


def test_cramers_v_independence_is_near_zero():
    x = pd.Series(RNG.integers(0, 4, 5000))
    y = pd.Series(RNG.integers(0, 2, 5000))
    assert cramers_v(x, y)["effect"] < 0.05


def test_rank_biserial_sign_and_bounds():
    target = pd.Series([0] * 50 + [1] * 50)
    higher_for_positives = pd.Series(np.r_[np.arange(50), np.arange(50) + 100])
    result = rank_biserial(higher_for_positives, target)
    assert result["effect"] == pytest.approx(1.0)
    assert result["univariate_auc"] == pytest.approx(1.0)
    assert rank_biserial(-higher_for_positives, target)["effect"] == pytest.approx(-1.0)


def test_correlation_ratio_extremes():
    categories = pd.Series(["a"] * 10 + ["b"] * 10)
    assert correlation_ratio(categories, pd.Series([1.0] * 10 + [5.0] * 10)) == pytest.approx(1.0)
    assert correlation_ratio(categories, pd.Series(np.tile([1.0, 2.0], 10))) == pytest.approx(0.0)


def test_holm_adjustment_is_monotone_and_bounded():
    p = pd.Series([0.01, 0.04, 0.03, 0.5], index=list("abcd"))
    adjusted = holm_adjust(p)
    assert (adjusted >= p).all() and (adjusted <= 1).all()
    # Hand-computed: a 4*0.01, c 3*0.03, b max(2*0.04, 0.09), d max(1*0.5, 0.09)
    assert adjusted.to_dict() == pytest.approx({"a": 0.04, "b": 0.09, "c": 0.09, "d": 0.5})
    assert adjusted[p.sort_values().index].is_monotonic_increasing


def test_wilson_interval_contains_estimate():
    low, high = wilson_interval(10, 100)
    assert low < 0.10 < high and 0 <= low and high <= 1


def test_annotated_crosstab_percentages_sum_correctly():
    df = pd.DataFrame({"a": [0, 0, 1, 1, 1], "b": [0, 1, 0, 1, 1]})
    long = annotated_crosstab(df, "a", "b")
    assert long["count"].sum() == 5
    assert long.groupby("a")["pct_of_row"].sum().round(6).eq(100).all()
    assert long.groupby("b")["pct_of_column"].sum().round(6).eq(100).all()
    assert long["pct_of_total"].sum() == pytest.approx(100)
