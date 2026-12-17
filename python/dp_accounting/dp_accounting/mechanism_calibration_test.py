# Copyright 2022, The TensorFlow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Callable
import math

from absl.testing import absltest
from absl.testing import parameterized
import attr
import numpy as np

from dp_accounting import dp_event
from dp_accounting import mechanism_calibration
from dp_accounting import privacy_accountant
from dp_accounting.pld import pld_privacy_accountant


@attr.s(frozen=True, slots=True, auto_attribs=True)
class FakeEvent(dp_event.DpEvent):
  param: float


class FakeAccountant(privacy_accountant.PrivacyAccountant):

  def __init__(
      self,
      value_to_metric: Callable[[float], float] = lambda x: x,
      value_to_tprs: Callable[[float, np.ndarray], np.ndarray] | None = None,
  ):
    super().__init__(privacy_accountant.NeighboringRelation.ADD_OR_REMOVE_ONE)
    self._value = 0.0
    self._value_to_metric = value_to_metric
    self._value_to_tprs = value_to_tprs
    self.last_kwargs = {}

  def _maybe_compose(
      self, event: dp_event.DpEvent, count: int, do_compose: bool
  ) -> privacy_accountant.PrivacyAccountant.CompositionErrorDetails | None:
    if not isinstance(event, FakeEvent):
      return self.CompositionErrorDetails(
          invalid_event=event, error_message='Expected FakeEvent.'
      )
    self._value = event.param
    return None

  def get_epsilon(self, target_delta: float) -> float:
    self.last_kwargs = {'target_delta': target_delta}
    return self._value_to_metric(self._value)

  def get_gdp_parameter_estimate(
      self,
      approximation_parameter: float = 1e-12,
      deltas: np.ndarray | None = None,
  ) -> float:
    self.last_kwargs = {
        'approximation_parameter': approximation_parameter,
        'deltas': deltas,
    }
    return self._value_to_metric(self._value)

  def get_true_positive_rates(
      self,
      false_positive_rates: float | np.ndarray,
      deltas: np.ndarray | None = None,
  ) -> float | np.ndarray:
    self.last_kwargs = {'deltas': deltas}
    assert self._value_to_tprs is not None
    return self._value_to_tprs(
        self._value, np.asarray(false_positive_rates, dtype=float)
    )


class MechanismCalibrationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('identity', lambda x: x, 2.0),
      ('4_minus_x', lambda x: 4 - x, 2.0),
      ('square', np.square, np.sqrt(2)),
      ('cbrt', np.cbrt, 8.0),
      ('cubic', lambda x: (x - 5) ** 3 + 2, 5),
      ('trig_one', lambda x: np.cos(x / 3) + 2, 3 * np.pi / 2),
      ('trig_two', lambda x: np.sin(x - 5) + (x + 3) / 4, 5),
      ('trig_three', lambda x: (13 - x) / 4 - np.sin(x - 5), 5),
      ('decreasing_with_inf', lambda x: math.inf if x < 1.0 else 4.0 / x, 2.0),
  )
  def test_basic_inversion(self, eps_fn, expected):

    value = mechanism_calibration.calibrate_dp_mechanism(
        make_fresh_accountant=lambda: FakeAccountant(eps_fn),
        make_event_from_param=FakeEvent,
        target_epsilon=2,
        target_delta=0,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 10),
        tol=1e-12,
    )

    self.assertIsInstance(value, float)
    self.assertAlmostEqual(value, expected)

    accountant = FakeAccountant(eps_fn)
    accountant.compose(FakeEvent(value))
    epsilon = accountant.get_epsilon(0)
    self.assertLessEqual(epsilon, 2)

  @parameterized.named_parameters(
      ('neg_one_pos_one', lambda x: -1 if x < 0 else 1),
      ('pos_one_neg_one', lambda x: 1 if x < 0 else -1),
      ('sawtooth', lambda x: x - 1 if x < 0 else x + 1),
      ('neg_sawtooth', lambda x: -2 - x if x < 0 else 2 - x),
      ('x_plus_two', lambda x: x + 2 if x < 0 else x - 2),
      ('neg_one_minus_x', lambda x: 1 - x if x < 0 else -1 - x),
  )
  def test_discontinuous(self, eps_fn):
    value = mechanism_calibration.calibrate_dp_mechanism(
        make_fresh_accountant=lambda: FakeAccountant(eps_fn),
        make_event_from_param=FakeEvent,
        target_epsilon=0,
        target_delta=0,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(-1, 1),
        tol=1e-12,
    )

    self.assertIsInstance(value, float)
    self.assertAlmostEqual(value, 0)

    accountant = FakeAccountant(eps_fn)
    accountant.compose(FakeEvent(value))
    epsilon = accountant.get_epsilon(0)
    self.assertLessEqual(epsilon, 0)

  @parameterized.named_parameters(
      ('x_minus_2', lambda x: x - 2, 0),
      ('x_minus_2_1', lambda x: x - 2.1, -0.1),
      ('x_minus_2_9', lambda x: x - 2.9, -0.9),
      ('2_minus_x', lambda x: 2 - x, 0),
      ('1_9_minus_x', lambda x: 1.9 - x, -0.1),
      ('1_1_minus_x', lambda x: 1.1 - x, -0.9),
  )
  def test_discrete(self, eps_fn, expected_eps):
    value = mechanism_calibration.calibrate_dp_mechanism(
        make_fresh_accountant=lambda: FakeAccountant(eps_fn),
        make_event_from_param=FakeEvent,
        target_epsilon=0,
        target_delta=0,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
        discrete=True,
    )

    self.assertIsInstance(value, int)
    self.assertEqual(value, 2)

    accountant = FakeAccountant(eps_fn)
    accountant.compose(FakeEvent(value))
    epsilon = accountant.get_epsilon(0)
    self.assertAlmostEqual(epsilon, expected_eps)

  @parameterized.named_parameters(
      ('identity', lambda x: x, -1, -0.5),
      ('neg_x', lambda x: -x, -1, -0.5),
      ('exp_minus_2', lambda x: np.exp(x) - 2, 0, 0.1),
      ('1_minus_sqrt_x', lambda x: 1 - np.sqrt(x), 0, 0.1),
      ('log_minus_20', lambda x: np.log(x) - 20, 0, 1),
      ('log_plus_20', lambda x: np.log(x) + 20, 0, 1),
  )
  def test_search_for_explicit_bracket_interval(
      self, epsilon_gap, lower, guess
  ):
    interval = mechanism_calibration._search_for_explicit_bracket_interval(
        mechanism_calibration.LowerEndpointAndGuess(lower, guess),
        epsilon_gap,
    )
    lower_value = epsilon_gap(interval.endpoint_1)
    upper_value = epsilon_gap(interval.endpoint_2)
    self.assertLessEqual(lower_value * upper_value, 0)

  @parameterized.named_parameters(
      ('bad_on_right', lambda x: np.log((1.5 - x) / 1.4)),  #  zero at 0.1.
      ('bad_on_left', lambda x: 1 / (x - 0.5) - 1 / 20),  # zero at 20.5.
  )
  def test_search_for_explicit_bracket_interval_bad_on_one_side(
      self, epsilon_gap
  ):
    interval = mechanism_calibration._search_for_explicit_bracket_interval(
        mechanism_calibration.LowerEndpointAndGuess(0, 1),
        epsilon_gap,
    )
    lower_value = epsilon_gap(interval.endpoint_1)
    upper_value = epsilon_gap(interval.endpoint_2)
    self.assertLessEqual(lower_value * upper_value, 0)

  def test_raises_unknown_bracket_interval_type(self):
    class UnknownBracketInterval(mechanism_calibration.BracketInterval):
      pass

    with self.assertRaisesRegex(TypeError, 'Unrecognized bracket_interval'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0,
          bracket_interval=UnknownBracketInterval(),
      )

  @parameterized.named_parameters(
      ('square', np.square, np.sqrt),
      ('cbrt', np.cbrt, lambda x: x**3),
      ('80th_power', lambda x: x**80, lambda x: x ** (1 / 80)),
      ('80th_root', lambda x: x ** (1 / 80), lambda x: x**80),
      (
          'cos',
          lambda x: np.cos(np.pi / 2 * x),
          lambda x: 2 / np.pi * np.arccos(x),
      ),
  )
  def test_bisect_finds_root_with_negative_value(self, function, inv_function):
    # Repeat the test many times to ensure negative value always returned.
    repetitions = 20
    generator = np.random.default_rng(seed=0xBAD5EED)
    for target in generator.uniform(size=repetitions):
      root = mechanism_calibration._bisect(
          lambda x, target=target: function(x) - target, 0, 1, 1e-12
      )
      expected = inv_function(target)
      self.assertAlmostEqual(root, expected)
      self.assertLessEqual(function(root), target)

  @parameterized.named_parameters(
      ('both_positive', lambda x: 1),
      ('both_negative', lambda x: -1),
  )
  def test_bisect_raises_values_same_sign(self, function):
    with self.assertRaisesRegex(ValueError, 'opposite signs'):
      mechanism_calibration._bisect(function, 0, 1, 1e-12)

  def test_raises_mfa_not_callable(self):
    with self.assertRaisesRegex(
        TypeError, 'make_fresh_accountant must be callable'
    ):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant='not a callable',  # pyrefly: ignore[bad-argument-type]
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  def test_raises_mefp_not_callable(self):
    with self.assertRaisesRegex(
        TypeError, 'make_event_from_param must be callable'
    ):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param='not a callable',  # pyrefly: ignore[bad-argument-type]
          target_epsilon=1.0,
          target_delta=0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  def test_raises_target_epsilon_negative(self):
    with self.assertRaisesRegex(ValueError, 'nonnegative'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=-1.0,
          target_delta=0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  def test_raises_target_delta_out_of_range(self):
    with self.assertRaisesRegex(ValueError, 'in range'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=0.0,
          target_delta=-0.1,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

    with self.assertRaisesRegex(ValueError, 'in range'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=0.0,
          target_delta=1.1,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  def test_bad_bracket_interval(self):
    with self.assertRaisesRegex(ValueError, 'did not bracket a solution'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(2, 5),
      )

    with self.assertRaisesRegex(ValueError, 'did not bracket a solution'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(-2, 0),
      )

    with self.assertRaisesRegex(ValueError, 'must be less than'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.LowerEndpointAndGuess(2, 0),
      )

  def test_negative_tol(self):
    with self.assertRaisesRegex(ValueError, 'tol'):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.LowerEndpointAndGuess(0, 1),
          tol=-1,
      )

  def test_no_bracket_interval_found(self):
    with self.assertRaises(mechanism_calibration.NoBracketIntervalFoundError):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(lambda x: x),
          make_event_from_param=FakeEvent,
          target_epsilon=1.0e10,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.LowerEndpointAndGuess(0, 1),
      )

  def test_nonempty_accountant(self):
    def make_fresh_accountant():
      accountant = FakeAccountant(lambda x: x)
      accountant.compose(FakeEvent(1.0))
      return accountant

    with self.assertRaises(mechanism_calibration.NonEmptyAccountantError):
      mechanism_calibration.calibrate_dp_mechanism(
          make_fresh_accountant=make_fresh_accountant,
          make_event_from_param=FakeEvent,
          target_epsilon=0.5,
          target_delta=0.0,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 1),
      )

  # All three calibration functions delegate to the shared _calibrate_mechanism
  # helper, so verifying that each forwards shared and accountant-specific
  # arguments implies the calibrate_dp_mechanism solver tests above apply to the
  # other methods too.
  @parameterized.named_parameters(
      (
          'dp',
          lambda **kw: mechanism_calibration.calibrate_dp_mechanism(
              target_epsilon=2.5, target_delta=1e-6, **kw
          ),
          {'target_delta': 1e-6},
      ),
      (
          'gdp',
          lambda **kw: mechanism_calibration.calibrate_gdp_mechanism(
              target_mu=2.5,
              approximation_parameter=1e-9,
              deltas=np.array([1e-10, 0.5]),
              **kw,
          ),
          {
              'approximation_parameter': 1e-9,
              'deltas': np.array([1e-10, 0.5]),
          },
      ),
      (
          'tpr_fpr',
          lambda **kw: mechanism_calibration.calibrate_tpr_fpr_mechanism(
              false_positive_rates=0.1,
              target_true_positive_rates=0.35,
              deltas=np.array([0.0, 0.5]),
              **kw,
          ),
          {'deltas': np.array([0.0, 0.5])},
      ),
  )
  def test_forwards_shared_calibration_args(
      self, calibrate_fn, expected_kwargs
  ):
    created = []

    def make_accountant():
      accountant = FakeAccountant(
          value_to_metric=lambda x: x,
          value_to_tprs=lambda x, f: np.minimum(1.0, f + 0.1 * x),
      )
      created.append(accountant)
      return accountant

    bracket = mechanism_calibration.ExplicitBracketInterval(0, 5)

    value = calibrate_fn(
        make_fresh_accountant=make_accountant,
        make_event_from_param=FakeEvent,
        bracket_interval=bracket,
        discrete=True,
    )
    self.assertIsInstance(value, int)
    self.assertEqual(value, 2)
    self.assertEqual(created[-1].last_kwargs.keys(), expected_kwargs.keys())
    for key, expected in expected_kwargs.items():
      np.testing.assert_array_equal(created[-1].last_kwargs[key], expected)

    with self.assertRaisesRegex(ValueError, 'tol'):
      calibrate_fn(
          make_fresh_accountant=make_accountant,
          make_event_from_param=FakeEvent,
          bracket_interval=bracket,
          tol=-1,
      )

    with self.assertRaisesRegex(ValueError, 'did not bracket'):
      calibrate_fn(
          make_fresh_accountant=make_accountant,
          make_event_from_param=FakeEvent,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(3, 5),
      )

    def make_nonempty():
      accountant = make_accountant()
      accountant.compose(FakeEvent(1.0))
      return accountant

    with self.assertRaises(mechanism_calibration.NonEmptyAccountantError):
      calibrate_fn(
          make_fresh_accountant=make_nonempty,
          make_event_from_param=FakeEvent,
          bracket_interval=bracket,
      )

  @parameterized.named_parameters(
      ('scalar_point', 0.1, 0.3, 2.0),
      ('single_point', [0.1], [0.3], 2.0),
      ('first_point_binding', [0.1, 0.2], [0.3, 0.6], 2.0),
      ('second_point_binding', [0.1, 0.2], [0.5, 0.4], 2.0),
  )
  def test_calibrate_tpr_fpr_mechanism(self, fprs, target_tprs, expected):
    created = []
    deltas = np.array([0.0, 0.5])
    tpr_fn = lambda x, f: np.minimum(1.0, f + 0.1 * x)

    def make_accountant():
      acc = FakeAccountant(value_to_tprs=tpr_fn)
      created.append(acc)
      return acc

    value = mechanism_calibration.calibrate_tpr_fpr_mechanism(
        make_fresh_accountant=make_accountant,
        make_event_from_param=FakeEvent,
        false_positive_rates=fprs,
        target_true_positive_rates=target_tprs,
        deltas=deltas,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
        tol=1e-12,
    )

    self.assertIsInstance(value, float)
    self.assertAlmostEqual(value, expected)
    actual = tpr_fn(value, np.atleast_1d(np.asarray(fprs, dtype=float)))
    self.assertTrue(np.all(actual <= np.atleast_1d(np.asarray(target_tprs))))
    np.testing.assert_array_equal(created[-1].last_kwargs['deltas'], deltas)

  @parameterized.named_parameters(
      ('negative_mu', -0.1, 1e-12, None, 'nonnegative'),
      ('nan_mu', float('nan'), 1e-12, None, 'nonnegative'),
      ('negative_approx', 1.0, -0.1, None, 'in range'),
      ('zero_approx', 1.0, 0.0, None, 'in range'),
      ('zero_approx_with_deltas', 1.0, 0.0, np.array([0.0, 0.5]), 'in range'),
      ('approx_gt_one', 1.0, 1.1, None, 'in range'),
      ('nan_approx', 1.0, float('nan'), None, 'in range'),
      (
          'deltas_min_too_large',
          1.0,
          1e-12,
          np.array([1e-6, 1.0]),
          'min\\(deltas\\)',
      ),
  )
  def test_calibrate_gdp_mechanism_invalid_args(
      self, target_mu, approx_param, deltas, error_regex
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      mechanism_calibration.calibrate_gdp_mechanism(
          make_fresh_accountant=FakeAccountant,
          make_event_from_param=FakeEvent,
          target_mu=target_mu,
          approximation_parameter=approx_param,
          deltas=deltas,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  @parameterized.named_parameters(
      ('not_1d', [[0.1]], [[0.2]], '1D'),
      ('empty', [], [], 'non-empty'),
      ('mismatched_length', [0.1, 0.2], [0.3], 'same length'),
      ('fpr_negative', [-0.1], [0.2], 'false_positive_rates must be in range'),
      ('fpr_zero', [0.0], [0.2], 'false_positive_rates must be in range'),
      ('fpr_one', [1.0], [1.0], 'false_positive_rates must be in range'),
      ('fpr_gt_one', [1.1], [1.0], 'false_positive_rates must be in range'),
      (
          'fpr_nan',
          [float('nan')],
          [0.5],
          'false_positive_rates must be in range',
      ),
      (
          'tpr_negative',
          [0.1],
          [-0.1],
          'target_true_positive_rates must be in range',
      ),
      (
          'tpr_gt_one',
          [0.1],
          [1.1],
          'target_true_positive_rates must be in range',
      ),
      (
          'tpr_nan',
          [0.1],
          [float('nan')],
          'target_true_positive_rates must be in range',
      ),
      ('tpr_lt_fpr', [0.5], [0.4], 'at least the corresponding'),
  )
  def test_calibrate_tpr_fpr_mechanism_invalid_args(
      self, fprs, target_tprs, error_regex
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      mechanism_calibration.calibrate_tpr_fpr_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(
              value_to_tprs=lambda x, f: f
          ),
          make_event_from_param=FakeEvent,
          false_positive_rates=fprs,
          target_true_positive_rates=target_tprs,
          bracket_interval=mechanism_calibration.ExplicitBracketInterval(0, 5),
      )

  @parameterized.named_parameters(
      ('0d', np.array(0.0), 'non-empty 1D'),
      ('2d', np.array([[0.0, 0.5]]), 'non-empty 1D'),
      ('empty', np.array([]), 'non-empty 1D'),
      ('negative', np.array([-0.1, 0.5]), 'deltas must be'),
      ('gt_one', np.array([0.0, 1.1]), 'deltas must be'),
      ('nan', np.array([0.0, float('nan')]), 'deltas must be'),
  )
  def test_invalid_deltas(self, deltas, error_regex):
    bracket = mechanism_calibration.ExplicitBracketInterval(0, 5)
    with self.assertRaisesRegex(ValueError, error_regex):
      mechanism_calibration.calibrate_gdp_mechanism(
          make_fresh_accountant=FakeAccountant,
          make_event_from_param=FakeEvent,
          target_mu=1.0,
          deltas=deltas,
          bracket_interval=bracket,
      )
    with self.assertRaisesRegex(ValueError, error_regex):
      mechanism_calibration.calibrate_tpr_fpr_mechanism(
          make_fresh_accountant=lambda: FakeAccountant(
              value_to_tprs=lambda x, f: f
          ),
          make_event_from_param=FakeEvent,
          false_positive_rates=0.1,
          target_true_positive_rates=0.5,
          deltas=deltas,
          bracket_interval=bracket,
      )

  def test_calibrate_gdp_mechanism_with_pld_accountant(self):
    make_accountant = lambda: pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-2
    )
    deltas = np.logspace(-6, 0, num=20)
    tol = 1e-2
    sigma = mechanism_calibration.calibrate_gdp_mechanism(
        make_fresh_accountant=make_accountant,
        make_event_from_param=dp_event.GaussianDpEvent,
        target_mu=1.0,
        approximation_parameter=1e-5,
        deltas=deltas,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(
            0.5, 5.0
        ),
        tol=tol,
    )
    mu = (
        make_accountant()
        .compose(dp_event.GaussianDpEvent(sigma))
        .get_gdp_parameter_estimate(approximation_parameter=1e-5, deltas=deltas)
    )
    self.assertLessEqual(mu, 1.0)
    smaller_sigma_mu = (
        make_accountant()
        .compose(dp_event.GaussianDpEvent(sigma - 2 * tol))
        .get_gdp_parameter_estimate(approximation_parameter=1e-5, deltas=deltas)
    )
    self.assertGreater(smaller_sigma_mu, 1.0)

  def test_calibrate_tpr_fpr_mechanism_with_pld_accountant(self):
    make_accountant = lambda: pld_privacy_accountant.PLDAccountant(
        value_discretization_interval=1e-2
    )
    deltas = np.concatenate(([0.0], np.logspace(-6, 0, num=20)))
    fprs = np.array([0.05, 0.2])
    target_tprs = np.array([0.3, 0.6])
    tol = 1e-2
    sigma = mechanism_calibration.calibrate_tpr_fpr_mechanism(
        make_fresh_accountant=make_accountant,
        make_event_from_param=dp_event.GaussianDpEvent,
        false_positive_rates=fprs,
        target_true_positive_rates=target_tprs,
        deltas=deltas,
        bracket_interval=mechanism_calibration.ExplicitBracketInterval(
            0.5, 5.0
        ),
        tol=tol,
    )
    tprs = (
        make_accountant()
        .compose(dp_event.GaussianDpEvent(sigma))
        .get_true_positive_rates(fprs, deltas=deltas)
    )
    self.assertTrue(np.all(tprs <= target_tprs))
    smaller_sigma_tprs = (
        make_accountant()
        .compose(dp_event.GaussianDpEvent(sigma - 2 * tol))
        .get_true_positive_rates(fprs, deltas=deltas)
    )
    self.assertTrue(np.any(smaller_sigma_tprs > target_tprs))


if __name__ == '__main__':
  absltest.main()
