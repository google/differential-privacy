"""Delivery API tests: only PLD builders are public."""

from __future__ import annotations

import importlib
import math
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from dp_accounting.pld import privacy_loss_distribution
from dp_accounting.pld.random_allocation import api
from dp_accounting.pld.random_allocation import definitions
from dp_accounting.pld.random_allocation import distributions


def _simple_realization() -> distributions.PLDRealization:
  return distributions.PLDRealization(
      x_min=0.0,
      step=1.0,
      prob_arr=np.array([0.7, 0.3], dtype=np.float64),
      p_max=0.0,
  )


# Randomized response with privacy loss +/-1 per step.
_RR_P = math.exp(1.0) / (1.0 + math.exp(1.0))


def _rr_realization(step: float) -> distributions.PLDRealization:
  prob_arr = np.zeros(int(round(2.0 / step)) + 1, dtype=np.float64)
  prob_arr[0] = 1.0 - _RR_P
  prob_arr[-1] = _RR_P
  return distributions.PLDRealization(x_min=-1.0, step=step, prob_arr=prob_arr)


def _binom_pmf(n: int, p: float) -> np.ndarray:
  return np.array(
      [math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)]
  )


def _exact_rr_delta(num_steps: int, epsilon: float) -> float:
  # The privacy loss only depends on how many of the steps have likelihood
  # ratio e rather than 1/e, so the deltas can be enumerated exactly.
  ks = np.arange(num_steps + 1)
  loss = np.log((ks * math.e + (num_steps - ks) / math.e) / num_steps)
  others = _binom_pmf(num_steps - 1, 1.0 - _RR_P)
  k_remove = np.zeros(num_steps + 1)
  k_remove[1:] += _RR_P * others
  k_remove[:-1] += (1.0 - _RR_P) * others
  delta_remove = np.sum(
      k_remove * np.maximum(0.0, 1.0 - np.exp(epsilon - loss))
  )
  k_add = _binom_pmf(num_steps, 1.0 - _RR_P)
  delta_add = np.sum(k_add * np.maximum(0.0, 1.0 - np.exp(epsilon + loss)))
  return float(max(delta_remove, delta_add))


class RandomAllocationApiTest(absltest.TestCase):

  def test_gaussian_allocation_pld_returns_dp_accounting_pld(self):
    params = definitions.PrivacyParams(
        sigma=2.0, num_steps=5, num_selected=1, num_epochs=1
    )
    config = definitions.AllocationSchemeConfig(
        value_discretization_interval=0.05, tail_truncation=1e-6
    )

    pld = api.gaussian_allocation_pld(
        params=params,
        config=config,
        bound_type=definitions.BoundType.DOMINATES,
    )

    self.assertIsInstance(
        pld, privacy_loss_distribution.PrivacyLossDistribution
    )

  def test_general_allocation_pld_returns_dp_accounting_pld(self):
    config = definitions.AllocationSchemeConfig(
        value_discretization_interval=0.05, tail_truncation=1e-6
    )

    pld = api.general_allocation_pld(
        num_steps=5,
        num_selected=1,
        num_epochs=1,
        remove_realization=_simple_realization(),
        add_realization=_simple_realization(),
        config=config,
        bound_type=definitions.BoundType.DOMINATES,
    )

    self.assertIsInstance(
        pld, privacy_loss_distribution.PrivacyLossDistribution
    )

  def test_non_pld_exports_are_not_exposed(self):
    package = importlib.import_module(
        "dp_accounting.pld.random_allocation"
    )

    self.assertFalse(hasattr(package, "gaussian_allocation_epsilon_range"))
    self.assertFalse(hasattr(package, "gaussian_distribution"))
    self.assertFalse(hasattr(package, "subsample_pld"))

  def test_general_allocation_rejects_non_realization_inputs(self):
    config = definitions.AllocationSchemeConfig()
    with self.assertRaisesRegex(
        TypeError, "remove_realization must be PLDRealization"
    ):
      api.general_allocation_pld(
          num_steps=2,
          num_selected=1,
          num_epochs=1,
          remove_realization=cast(Any, object()),
          add_realization=_simple_realization(),
          config=config,
      )


class GeneralAllocationDiscretizationTest(parameterized.TestCase):

  @parameterized.parameters(2.0, 1.0, 0.1)
  def test_coarse_realization_uses_configured_discretization(self, step):
    config = definitions.AllocationSchemeConfig(
        value_discretization_interval=1e-3, tail_truncation=1e-12
    )
    exact = _exact_rr_delta(num_steps=3, epsilon=0.5)

    upper, lower = (
        api.general_allocation_pld(
            num_steps=3,
            num_selected=1,
            num_epochs=1,
            remove_realization=_rr_realization(step),
            add_realization=_rr_realization(step),
            config=config,
            bound_type=bound_type,
        )
        for bound_type in (
            definitions.BoundType.DOMINATES,
            definitions.BoundType.IS_DOMINATED,
        )
    )

    self.assertBetween(upper.get_delta_for_epsilon(0.5), exact, exact + 2e-3)
    self.assertBetween(lower.get_delta_for_epsilon(0.5), exact - 2e-3, exact)


if __name__ == "__main__":
  absltest.main()
