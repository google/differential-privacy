# Copyright 2021 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for pld_privacy_accountant."""

import math

from absl.testing import absltest
from absl.testing import parameterized

from dp_accounting import dp_event
from dp_accounting import privacy_accountant
from dp_accounting import privacy_accountant_test
from dp_accounting.pld import pld_privacy_accountant

_REPLACE_ONE_NOT_ALLOWED_MESSAGE = (
    'neighboring_relation must be `ADD_OR_REMOVE_ONE` or `REPLACE_SPECIAL`'
)


class PldPrivacyAccountantTest(privacy_accountant_test.PrivacyAccountantTest,
                               parameterized.TestCase):

  def _make_test_accountants(self):
    return [
        pld_privacy_accountant.PLDAccountant(
            pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE),
        pld_privacy_accountant.PLDAccountant(
            pld_privacy_accountant.NeighborRel.REPLACE_ONE),
        pld_privacy_accountant.PLDAccountant(
            pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL),
    ]

  @parameterized.parameters(
      (
          dp_event.RandomizedResponseDpEvent(0.1, 3),
          pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE,
          'neighboring_relation must be `REPLACE_ONE` or `REPLACE_SPECIAL`',
      ),
      (
          dp_event.LaplaceDpEvent(1.0),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.PoissonSampledDpEvent(0.1, dp_event.LaplaceDpEvent(1.0)),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.DiscreteLaplaceDpEvent(0.1, 1),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.MixtureOfGaussiansDpEvent(1.0, [0.0, 1.0], [0.5, 0.5]),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.PermuteAndFlipDpEvent(1.0),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.PoissonSampledDpEvent(
              0.5, dp_event.EpsilonDeltaDpEvent(1, 0)
          ),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          'neighboring_relation must be `ADD_OR_REMOVE_ONE`',
      ),
      (
          dp_event.PoissonSampledDpEvent(
              0.5, dp_event.EpsilonDeltaDpEvent(1, 0)
          ),
          pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL,
          'neighboring_relation must be `ADD_OR_REMOVE_ONE`',
      ),
      (
          dp_event.ParallelComposedDpEvent(
              [dp_event.GaussianDpEvent(1.0), dp_event.LaplaceDpEvent(1.0)]
          ),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      ),
      (
          dp_event.RandomAllocationDpEvent(
              dp_event.GaussianDpEvent(2.0), 10, 100
          ),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          _REPLACE_ONE_NOT_ALLOWED_MESSAGE,
      )
  )
  def test_composition_errors_for_neighboring_relation(
      self, event, neighboring_relation, error_msg):
    pld_accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    with self.assertRaisesRegex(privacy_accountant.UnsupportedEventError,
                                error_msg):
      pld_accountant.compose(event)

  @parameterized.named_parameters(
      ('replace_one',
       pld_privacy_accountant.NeighborRel.REPLACE_ONE, True),
      ('replace_special',
       pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL, True),
      ('add_or_remove_one',
       pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE, False),
  )
  def test_supports_randomized_response(
      self, neighboring_relation, supports_composition):
    pld_accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    event = dp_event.RandomizedResponseDpEvent(noise_parameter=0.1,
                                               num_buckets=3)
    self.assertEqual(pld_accountant.supports(event), supports_composition)

  @parameterized.named_parameters(
      ('replace_one', pld_privacy_accountant.NeighborRel.REPLACE_ONE),
      ('replace_special', pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL),
  )
  def test_randomized_response_with_single_bucket(self, neighboring_relation):
    accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    accountant.compose(dp_event.RandomizedResponseDpEvent(0.0, 1))
    self.assertEqual(accountant.get_delta(0), 0)
    self.assertEqual(accountant.get_epsilon(0), 0)

  def test_randomized_response_with_zero_noise_parameter(self):
    accountant = pld_privacy_accountant.PLDAccountant(
        pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL)
    accountant.compose(dp_event.RandomizedResponseDpEvent(0.0, 3))
    self.assertEqual(accountant.get_delta(1.0), 1)
    self.assertEqual(accountant.get_epsilon(0.01), math.inf)

  @parameterized.parameters(
      (pld_privacy_accountant.NeighborRel.REPLACE_ONE,
       4 / (3 + math.exp(1)), 4, 1, 1.0),
      (pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL,
       (4 - math.exp(1)) / 3, 4, 1, 1.0),
      (pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL,
       math.exp(-1), 2, 1, 1.0),
      (pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL,
       math.exp(-1), 2, 2, 2.0),
  )
  def test_randomized_response(
      self, neighboring_relation,
      noise_parameter, num_buckets, count, expected_epsilon):
    accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    accountant.compose(
        dp_event.RandomizedResponseDpEvent(noise_parameter, num_buckets), count
    )
    self.assertAlmostEqual(accountant.get_delta(expected_epsilon), 0.0)
    self.assertGreater(accountant.get_delta(expected_epsilon * 0.99), 0.0)

  @parameterized.product(
      event=[
          dp_event.GaussianDpEvent(1.0),
          dp_event.SelfComposedDpEvent(dp_event.GaussianDpEvent(1.0), 6),
          dp_event.ComposedDpEvent(
              [dp_event.GaussianDpEvent(1.0), dp_event.GaussianDpEvent(2.0)]
          ),
          dp_event.PoissonSampledDpEvent(0.1, dp_event.GaussianDpEvent(1.0)),
          dp_event.ComposedDpEvent([
              dp_event.PoissonSampledDpEvent(0.1,
                                             dp_event.GaussianDpEvent(1.0)),
              dp_event.GaussianDpEvent(2.0),
          ]),
          dp_event.ParallelComposedDpEvent(
              [dp_event.GaussianDpEvent(1.0), dp_event.GaussianDpEvent(2.0)]
          ),
      ],
      neighboring_relation=[
          pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE,
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
          pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL,
      ],
  )
  def test_supports_gaussian(self, event, neighboring_relation):
    pld_accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    self.assertTrue(pld_accountant.supports(event))

  def test_poisson_subsampling_laplace_not_supported_for_replace_one(self):
    pld_accountant = pld_privacy_accountant.PLDAccountant(
        pld_privacy_accountant.NeighborRel.REPLACE_ONE)
    event = dp_event.PoissonSampledDpEvent(0.1, dp_event.LaplaceDpEvent(1.0))
    self.assertFalse(pld_accountant.supports(event))

  @parameterized.product(
      unsupported_case=[
          (
              dp_event.UnsupportedDpEvent(),
              'Unsupported event.',
          ),
          (
              dp_event.RandomizedResponseDpEvent(0.0, 2),
              'neighboring_relation must be `REPLACE_ONE` or `REPLACE_SPECIAL`',
          ),
      ],
      nest_fn=[
          lambda event: dp_event.PoissonSampledDpEvent(0.5, event),
          lambda event: dp_event.PoissonSampledDpEvent(
              0.5, dp_event.SelfComposedDpEvent(event, 2)
          ),
          lambda event: dp_event.PoissonSampledDpEvent(
              0.5,
              dp_event.ComposedDpEvent(
                  [dp_event.EpsilonDeltaDpEvent(0.3, 0.01), event]
              ),
          ),
          lambda event: dp_event.PoissonSampledDpEvent(
              0.5, dp_event.PoissonSampledDpEvent(0.2, event)
          ),
          lambda event: dp_event.SelfComposedDpEvent(
              dp_event.PoissonSampledDpEvent(0.5, event), 2
          ),
          lambda event: dp_event.ComposedDpEvent([
              dp_event.EpsilonDeltaDpEvent(0.3, 0.01),
              dp_event.PoissonSampledDpEvent(0.5, event),
          ]),
      ],
  )
  def test_poisson_subsampling_rejects_unsupported_subevent(
      self, unsupported_case, nest_fn
  ):
    unsupported_event, error_message = unsupported_case
    event = nest_fn(unsupported_event)
    accountant = pld_privacy_accountant.PLDAccountant()

    with self.assertRaises(privacy_accountant.UnsupportedEventError) as error:
      accountant.compose(event, count=3)
    self.assertIn(error_message, str(error.exception))
    self.assertEndsWith(
        str(error.exception), f'caused by subevent {unsupported_event}.'
    )

  @parameterized.parameters(
      (pld_privacy_accountant.NeighborRel.REPLACE_ONE, True),
      (pld_privacy_accountant.NeighborRel.REPLACE_SPECIAL, True),
      (pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE, False),
  )
  def test_supports_subsampled_gaussian_and_rr_composition(
      self, neighboring_relation, supports_composition):
    pld_accountant = pld_privacy_accountant.PLDAccountant(neighboring_relation)
    event = dp_event.ComposedDpEvent([
        dp_event.PoissonSampledDpEvent(0.1, dp_event.GaussianDpEvent(1.0)),
        dp_event.RandomizedResponseDpEvent(noise_parameter=0.1, num_buckets=3)
    ])
    self.assertEqual(pld_accountant.supports(event), supports_composition)

  @parameterized.parameters(0, -1)
  def test_non_positive_composition_value_error(self, count):
    event = dp_event.GaussianDpEvent(1.0)
    accountant = pld_privacy_accountant.PLDAccountant()
    with self.assertRaises(ValueError):
      accountant.compose(event, count)

  @parameterized.parameters(
      dp_event.GaussianDpEvent(0),
      dp_event.LaplaceDpEvent(0),
      dp_event.DiscreteLaplaceDpEvent(0, 1),
      dp_event.PoissonSampledDpEvent(0.1, dp_event.GaussianDpEvent(0)),
      dp_event.PoissonSampledDpEvent(0.1, dp_event.LaplaceDpEvent(0)),
      dp_event.MixtureOfGaussiansDpEvent(0, [1, 2], [0.5, 0.5]),
      dp_event.ParallelComposedDpEvent(
          [dp_event.GaussianDpEvent(1.0), dp_event.GaussianDpEvent(0)]
      ),
  )
  def test_additive_noise_mechanisms_with_zero_noise_multiplier(self, event):
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event)
    self.assertEqual(accountant.get_delta(1.0), 1)
    self.assertEqual(accountant.get_epsilon(0.01), math.inf)
    self.assertEqual(accountant.get_true_positive_rates(0.1), 1)
    self.assertEqual(accountant.get_gdp_parameter_estimate(), math.inf)

  @parameterized.parameters(
      dp_event.PoissonSampledDpEvent(0, dp_event.GaussianDpEvent(1)),
      dp_event.PoissonSampledDpEvent(0, dp_event.LaplaceDpEvent(1)),
      dp_event.PoissonSampledDpEvent(0, dp_event.GaussianDpEvent(0)),
      dp_event.PoissonSampledDpEvent(0, dp_event.LaplaceDpEvent(0)),
      dp_event.MixtureOfGaussiansDpEvent(1, [0], [1.0]),
      dp_event.MixtureOfGaussiansDpEvent(0, [0], [1.0]),
  )
  def test_poisson_subsampling_with_zero_probability(self, event):
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event)
    self.assertEqual(accountant.get_delta(0), 0)
    self.assertEqual(accountant.get_epsilon(0), 0)
    self.assertEqual(accountant.get_true_positive_rates(0.5), 0.5)
    self.assertAlmostEqual(accountant.get_gdp_parameter_estimate(), 0)

  def test_epsilon_basic(self):
    event1 = dp_event.EpsilonDeltaDpEvent(epsilon=1.0, delta=0.0)
    event2 = dp_event.EpsilonDeltaDpEvent(epsilon=2.0, delta=0.0)
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event1)
    accountant.compose(event2)
    self.assertEqual(accountant.get_delta(3.0), 0.0)
    self.assertEqual(accountant.get_epsilon(0.0), 3.0)
    self.assertAlmostEqual(
        accountant.get_true_positive_rates(0.1), 0.8286, delta=1e-3
    )
    self.assertAlmostEqual(
        accountant.get_gdp_parameter_estimate(),
        2.358,
        delta=1e-3,
    )

  def test_epsilon_delta_basic(self):
    event1 = dp_event.EpsilonDeltaDpEvent(epsilon=1.0, delta=0.1)
    event2 = dp_event.EpsilonDeltaDpEvent(epsilon=2.0, delta=0.2)
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event1)
    accountant.compose(event2)
    self.assertEqual(accountant.get_delta(3.0), 0.28)
    self.assertEqual(accountant.get_epsilon(0.28), 3.0)
    self.assertAlmostEqual(
        accountant.get_true_positive_rates(0.1), 0.91938, delta=1e-3
    )
    self.assertEqual(accountant.get_gdp_parameter_estimate(), math.inf)

  def test_exponential_mechanism_basic(self):
    event1 = dp_event.ExponentialMechanismDpEvent(1.0)
    event2 = dp_event.ExponentialMechanismDpEvent(2.0)
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event1)
    accountant.compose(event2)
    self.assertEqual(accountant.get_delta(3.0), 0.0)
    self.assertEqual(accountant.get_epsilon(0.0), 3.0)

  def test_permute_and_flip_matches_laplace(self):
    eps = 1.0
    delta = 1e-5
    pf = pld_privacy_accountant.PLDAccountant()
    pf.compose(dp_event.PermuteAndFlipDpEvent(eps))
    lap = pld_privacy_accountant.PLDAccountant()
    lap.compose(dp_event.LaplaceDpEvent(1.0 / eps))
    self.assertAlmostEqual(
        pf.get_epsilon(delta), lap.get_epsilon(delta))

  def test_random_allocation_basic(self):
    event = dp_event.RandomAllocationDpEvent(
        event=dp_event.GaussianDpEvent(noise_multiplier=2.0),
        num_selected=10,
        num_steps=100,
    )
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event)

    exact_epsilon = 2.4265
    exact_delta = 1e-6
    self.assertAlmostEqual(
        accountant.get_delta(exact_epsilon), exact_delta, delta=1e-7)
    self.assertAlmostEqual(
        accountant.get_epsilon(exact_delta), exact_epsilon, delta=1e-3)

  def test_gaussian_basic(self):
    gaussian_event = dp_event.GaussianDpEvent(noise_multiplier=math.sqrt(3))
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(gaussian_event, 1)
    accountant.compose(gaussian_event, 2)

    exact_epsilon = 1
    exact_delta = 0.126936
    exact_tpr_at_0_1_fpr = 0.38914
    exact_mu = 1
    self.assertAlmostEqual(
        accountant.get_delta(exact_epsilon), exact_delta, delta=1e-3)
    self.assertAlmostEqual(
        accountant.get_epsilon(exact_delta), exact_epsilon, delta=1e-3)
    self.assertAlmostEqual(
        accountant.get_true_positive_rates(0.1),
        exact_tpr_at_0_1_fpr,
        delta=1e-3,
    )
    self.assertAlmostEqual(
        accountant.get_gdp_parameter_estimate(), exact_mu, delta=1e-3
    )

  def test_poisson_subsampled_gaussian(self):
    subsampled_gaussian_event = dp_event.PoissonSampledDpEvent(
        0.2, dp_event.GaussianDpEvent(noise_multiplier=0.5))
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(subsampled_gaussian_event, 1)
    accountant.compose(subsampled_gaussian_event, 2)

    exact_epsilon = 1
    expected_delta = 0.15594
    self.assertAlmostEqual(
        accountant.get_delta(exact_epsilon), expected_delta, delta=1e-3)
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), exact_epsilon, delta=1e-3)

  def test_self_composed_subsampled_gaussian(self):
    event = dp_event.SelfComposedDpEvent(
        dp_event.PoissonSampledDpEvent(0.2, dp_event.GaussianDpEvent(0.5)), 3)
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(event)

    exact_epsilon = 1
    expected_delta = 0.15594
    self.assertAlmostEqual(
        accountant.get_delta(exact_epsilon), expected_delta, delta=1e-3)
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), exact_epsilon, delta=1e-3)

  def test_laplace_basic(self):
    first_laplace_event = dp_event.LaplaceDpEvent(noise_multiplier=1)
    second_laplace_event = dp_event.LaplaceDpEvent(noise_multiplier=2)
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(first_laplace_event, 3)
    accountant.compose(second_laplace_event, 2)

    expected_epsilon = 4
    expected_delta = 1e-14  # expected delta is not 0 due to truncation in
    # self composition
    self.assertAlmostEqual(
        accountant.get_delta(expected_epsilon), expected_delta, delta=1e-6)
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), expected_epsilon, delta=1e-6)

  def test_poisson_subsampled_laplace(self):
    subsampled_laplace_event = dp_event.PoissonSampledDpEvent(
        0.2, dp_event.LaplaceDpEvent(noise_multiplier=0.5))
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(subsampled_laplace_event, 1)
    accountant.compose(subsampled_laplace_event, 2)

    exact_epsilon = 2.46964
    expected_delta = 1e-14  # expected delta is not 0 due to truncation in
    # self composition
    self.assertAlmostEqual(
        accountant.get_delta(exact_epsilon), expected_delta, delta=1e-6)
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), exact_epsilon, delta=1e-3)

  def test_discrete_laplace_basic(self):
    first_discrete_laplace_event = dp_event.DiscreteLaplaceDpEvent(
        noise_parameter=1, sensitivity=1
    )
    second_discrete_laplace_event = dp_event.DiscreteLaplaceDpEvent(
        noise_parameter=0.5, sensitivity=1
    )
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(first_discrete_laplace_event, 3)
    accountant.compose(second_discrete_laplace_event, 2)
    expected_epsilon = 4
    expected_delta = 0.0
    self.assertAlmostEqual(
        accountant.get_delta(expected_epsilon), expected_delta, delta=1e-6)
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), expected_epsilon, delta=1e-6)

  def test_mixture_of_gaussians_basic(self):
    first_mog_event = dp_event.MixtureOfGaussiansDpEvent(
        standard_deviation=1.0,
        sensitivities=[0.0, 1.0, 2.0],
        sampling_probs=[0.2, 0.6, 0.2],
    )
    second_mog_event = dp_event.MixtureOfGaussiansDpEvent(
        standard_deviation=2.0,
        sensitivities=[0.0, 2.0, 3.0],
        sampling_probs=[0.33, 0.34, 0.33],
    )
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(first_mog_event, 3)
    accountant.compose(second_mog_event, 2)

    expected_epsilon = 17.193115
    expected_delta = 1e-6
    self.assertAlmostEqual(
        accountant.get_delta(expected_epsilon), expected_delta, delta=1e-12
    )
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), expected_epsilon, delta=1e-6
    )

  def test_truncated_subsampled_gaussian_basic(self):
    first_event = dp_event.TruncatedSubsampledGaussianDpEvent(
        dataset_size=4,
        sampling_probability=0.5,
        truncated_batch_size=2,
        noise_multiplier=1.0,
    )
    second_event = dp_event.TruncatedSubsampledGaussianDpEvent(
        dataset_size=3,
        sampling_probability=0.5,
        truncated_batch_size=2,
        noise_multiplier=1.0,
    )
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(first_event, 3)
    accountant.compose(second_event, 2)

    expected_epsilon = 17.904330
    expected_delta = 1e-6
    self.assertAlmostEqual(
        accountant.get_delta(expected_epsilon), expected_delta, delta=1e-12
    )
    self.assertAlmostEqual(
        accountant.get_epsilon(expected_delta), expected_epsilon, delta=1e-6
    )

  @parameterized.parameters(
      (dp_event.NonPrivateDpEvent(), 1.0, math.inf),
      (dp_event.NoOpDpEvent(), 0.0, 0.0),
      (
          dp_event.EpsilonDeltaDpEvent(epsilon=0.0, delta=0.1),
          0.05,
          0.0,
      ),
      (
          dp_event.EpsilonDeltaDpEvent(epsilon=1.0, delta=0.1),
          0.257952721,
          0.502331471,
      ),
  )
  def test_poisson_subsampled_events(
      self, sub_event, expected_delta, expected_epsilon
  ):
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(dp_event.PoissonSampledDpEvent(0.5, sub_event))
    self.assertAlmostEqual(accountant.get_delta(0.0), expected_delta)
    self.assertAlmostEqual(accountant.get_epsilon(0.1), expected_epsilon)

  @parameterized.named_parameters(
      dict(
          testcase_name='discrete_laplace_batch_3_in_steps_of_1',
          sub_event=dp_event.DiscreteLaplaceDpEvent(
              noise_parameter=0.5, sensitivity=1
          ),
          batch_count=3,
          step_count=1,
      ),
      dict(
          testcase_name='discrete_laplace_batch_6_in_steps_of_2',
          sub_event=dp_event.DiscreteLaplaceDpEvent(
              noise_parameter=0.5, sensitivity=1
          ),
          batch_count=6,
          step_count=2,
      ),
      dict(
          testcase_name='epsilon_delta_batch_3_in_steps_of_1',
          sub_event=dp_event.EpsilonDeltaDpEvent(epsilon=0.5, delta=1e-4),
          batch_count=3,
          step_count=1,
      ),
      dict(
          testcase_name='epsilon_delta_batch_4_in_steps_of_2',
          sub_event=dp_event.EpsilonDeltaDpEvent(epsilon=0.5, delta=1e-4),
          batch_count=4,
          step_count=2,
      ),
  )
  def test_poisson_subsampled_composition_count_matches_repeated_composition(
      self, sub_event, batch_count, step_count
  ):
    """Composing once with `count=n` equals `n/k` composes with `count=k`."""
    subsampled_event = dp_event.PoissonSampledDpEvent(
        sampling_probability=0.2, event=sub_event
    )

    batch_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-2
    )
    batch_accountant.compose(subsampled_event, count=batch_count)

    stepwise_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-2
    )
    for _ in range(batch_count // step_count):
      stepwise_accountant.compose(subsampled_event, count=step_count)

    self.assertAlmostEqual(
        batch_accountant.get_delta(1.0),
        stepwise_accountant.get_delta(1.0),
        delta=1e-6,
    )
    self.assertAlmostEqual(
        batch_accountant.get_epsilon(1e-3),
        stepwise_accountant.get_epsilon(1e-3),
        delta=1e-6,
    )

  def test_contains_non_dp_event(self):
    accountant = pld_privacy_accountant.PLDAccountant()
    accountant.compose(dp_event.NonPrivateDpEvent())
    self.assertTrue(accountant._contains_non_dp_event)
    self.assertEqual(accountant.get_delta(1.0), 1)
    self.assertEqual(accountant.get_epsilon(0.01), math.inf)
    self.assertEqual(accountant.get_true_positive_rates(0.1), 1)
    self.assertEqual(accountant.get_gdp_parameter_estimate(), math.inf)

  def test_parallel_composed_empty(self):
    accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    accountant.compose(dp_event.ParallelComposedDpEvent([]), count=3)
    self.assertEqual(accountant.get_delta(0.0), 0)
    self.assertEqual(accountant.get_epsilon(0.0), 0)

  @parameterized.parameters(
      (
          dp_event.GaussianDpEvent(1.0),
          pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE,
      ),
      (
          dp_event.GaussianDpEvent(1.0),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
      ),
      (
          dp_event.PoissonSampledDpEvent(0.1, dp_event.GaussianDpEvent(0.8)),
          pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE,
      ),
      (
          dp_event.EpsilonDeltaDpEvent(1.0, 1e-5),
          pld_privacy_accountant.NeighborRel.ADD_OR_REMOVE_ONE,
      ),
      (
          dp_event.RandomizedResponseDpEvent(0.2, 4),
          pld_privacy_accountant.NeighborRel.REPLACE_ONE,
      ),
  )
  def test_parallel_composed_single_event(self, event, neighboring_relation):
    parallel_accountant = pld_privacy_accountant.PLDAccountant(
        neighboring_relation, value_discretization_interval=1e-3
    )
    parallel_accountant.compose(dp_event.ParallelComposedDpEvent([event]))
    accountant = pld_privacy_accountant.PLDAccountant(
        neighboring_relation, value_discretization_interval=1e-3
    )
    accountant.compose(event)
    for epsilon in [0.0, 0.5, 1.0, 2.0, 4.0]:
      self.assertAlmostEqual(
          parallel_accountant.get_delta(epsilon), accountant.get_delta(epsilon)
      )
    self.assertAlmostEqual(
        parallel_accountant.get_epsilon(1e-5), accountant.get_epsilon(1e-5)
    )

  def test_parallel_composed_dominates_each_event(self):
    events = [
        dp_event.GaussianDpEvent(1.0),
        dp_event.LaplaceDpEvent(0.7),
        dp_event.PoissonSampledDpEvent(0.2, dp_event.GaussianDpEvent(0.5)),
        dp_event.EpsilonDeltaDpEvent(0.5, 1e-6),
    ]
    parallel_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    parallel_accountant.compose(
        dp_event.ParallelComposedDpEvent(events), count=3
    )
    for event in events:
      accountant = pld_privacy_accountant.PLDAccountant(
          value_discretization_interval=1e-3
      )
      accountant.compose(event, count=3)
      for epsilon in [0.0, 0.5, 1.0, 2.0, 4.0]:
        self.assertGreaterEqual(
            parallel_accountant.get_delta(epsilon),
            accountant.get_delta(epsilon),
        )
      self.assertGreaterEqual(
          parallel_accountant.get_epsilon(1e-3), accountant.get_epsilon(1e-3)
      )

  def test_parallel_composed_count_matches_repeated_composition(self):
    event = dp_event.ParallelComposedDpEvent([
        dp_event.GaussianDpEvent(1.0),
        dp_event.PoissonSampledDpEvent(0.2, dp_event.GaussianDpEvent(0.5)),
    ])
    batch_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    batch_accountant.compose(event, count=4)
    stepwise_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    for _ in range(4):
      stepwise_accountant.compose(event)
    self.assertAlmostEqual(
        batch_accountant.get_delta(1.0),
        stepwise_accountant.get_delta(1.0),
        delta=1e-6,
    )
    self.assertAlmostEqual(
        batch_accountant.get_epsilon(1e-3),
        stepwise_accountant.get_epsilon(1e-3),
        delta=1e-6,
    )

  def test_parallel_composed_nested(self):
    event_a = dp_event.GaussianDpEvent(1.0)
    event_b = dp_event.LaplaceDpEvent(1.0)
    event_c = dp_event.PoissonSampledDpEvent(0.3, dp_event.GaussianDpEvent(0.7))
    nested_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    nested_accountant.compose(
        dp_event.ParallelComposedDpEvent(
            [event_a, dp_event.ParallelComposedDpEvent([event_b, event_c])]
        )
    )
    flat_accountant = pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-3
    )
    flat_accountant.compose(
        dp_event.ParallelComposedDpEvent([event_a, event_b, event_c])
    )
    for epsilon in [0.0, 0.5, 1.0, 2.0, 4.0]:
      self.assertAlmostEqual(
          nested_accountant.get_delta(epsilon),
          flat_accountant.get_delta(epsilon),
      )

  def test_parallel_composed_non_private(self):
    accountant = pld_privacy_accountant.PLDAccountant()
    event = dp_event.ParallelComposedDpEvent(
        [dp_event.GaussianDpEvent(1.0), dp_event.NonPrivateDpEvent()]
    )
    self.assertTrue(accountant.supports(event))
    accountant.compose(event)
    self.assertEqual(accountant.get_delta(1.0), 1)
    self.assertEqual(accountant.get_epsilon(1e-5), math.inf)

  def test_parallel_composed_unsupported_subevent(self):
    accountant = pld_privacy_accountant.PLDAccountant()
    event = dp_event.ParallelComposedDpEvent(
        [dp_event.GaussianDpEvent(1.0), dp_event.UnsupportedDpEvent()]
    )
    self.assertFalse(accountant.supports(event))
    with self.assertRaisesRegex(
        privacy_accountant.UnsupportedEventError, 'caused by subevent'
    ):
      accountant.compose(event)


if __name__ == '__main__':
  absltest.main()
