"""ig.kl_divergence computes D_KL(posterior || prior), as documented."""
import numpy as np
import pytest

import integrate as ig


def test_discrete_certain_posterior_with_uniform_prior_is_one():
    # Uniform prior over 4 classes, posterior all class 0:
    # D_KL(post || prior) = log(4), so 1 with log_base=4.
    prior = np.repeat(np.arange(4), 250)
    post = np.zeros(1000, dtype=int)
    assert ig.kl_divergence(prior, post, is_discrete=True, log_base=4) == pytest.approx(1.0, abs=1e-6)


def test_discrete_exact_value():
    prior = np.repeat([0, 1], [500, 500])  # (0.5, 0.5)
    post = np.repeat([0, 1], [900, 100])   # (0.9, 0.1)
    expected = 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5)
    assert ig.kl_divergence(prior, post, is_discrete=True) == pytest.approx(expected, rel=1e-6)


def test_discrete_same_distribution_is_zero():
    x = np.repeat(np.arange(3), 100)
    assert ig.kl_divergence(x, x, is_discrete=True) == pytest.approx(0.0, abs=1e-9)


def test_continuous_gaussians():
    # prior N(0, 1), posterior N(1, 0.5^2):
    # D_KL(post || prior) = log(1/0.5) + (0.5^2 + 1^2)/2 - 1/2 = 0.818
    # (the other direction would be 2.807)
    rng = np.random.default_rng(0)
    prior = rng.normal(0.0, 1.0, 20000)
    post = rng.normal(1.0, 0.5, 20000)
    expected = np.log(2.0) + (0.25 + 1.0) / 2 - 0.5
    assert ig.kl_divergence(prior, post) == pytest.approx(expected, abs=0.05)
    # log_base changes the unit only
    assert ig.kl_divergence(prior, post, log_base=2) == pytest.approx(expected / np.log(2), abs=0.08)


def test_two_dimensional_input_is_per_column():
    prior = np.column_stack([np.repeat([0, 1], [500, 500])] * 2)
    post = np.column_stack([np.repeat([0, 1], [900, 100]), np.repeat([0, 1], [500, 500])])
    kl = ig.kl_divergence(prior, post, is_discrete=True)
    assert kl.shape == (2,)
    assert kl[0] == pytest.approx(0.9 * np.log(1.8) + 0.1 * np.log(0.2), rel=1e-6)
    assert kl[1] == pytest.approx(0.0, abs=1e-9)
