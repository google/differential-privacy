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
"""Library for calibration of differentially private mechanisms.

Algorithms to optimize some quantity while remaining within a specified privacy
budget.
"""

from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar

import attr
import numpy as np
from scipy import optimize

from dp_accounting import dp_event
from dp_accounting import privacy_accountant


class _ComposableAccountant(Protocol):
  """Protocol for accountants supporting `ledger` and `compose`."""

  @property
  def ledger(self) -> dp_event.DpEvent:
    ...

  def compose(self, event: dp_event.DpEvent, count: int = 1) -> Any:
    ...


class GdpAccountant(_ComposableAccountant, Protocol):
  """Protocol for accountants supporting approximate mu-GDP estimation."""

  def get_gdp_parameter_estimate(
      self,
      approximation_parameter: float = 1e-12,
      deltas: np.ndarray | None = None,
  ) -> float:
    ...


class TprFprAccountant(_ComposableAccountant, Protocol):
  """Protocol for accountants supporting TPR-FPR upper-bound computation."""

  def get_true_positive_rates(
      self,
      false_positive_rates: float | np.ndarray,
      deltas: np.ndarray | None = None,
  ) -> float | np.ndarray:
    ...


_AccountantT = TypeVar('_AccountantT', bound=_ComposableAccountant)


class BracketInterval:
  """Base class for ways of specifying the search interval."""


@attr.s(frozen=True, slots=True, auto_attribs=True)
class ExplicitBracketInterval(BracketInterval):
  endpoint_1: float
  endpoint_2: float


@attr.s(frozen=True, slots=True, auto_attribs=True)
class LowerEndpointAndGuess(BracketInterval):
  lower_endpoint: float
  initial_guess: float


class NoBracketIntervalFoundError(Exception):
  """Error raised when explicit bracket interval cannot be found."""


class NonEmptyAccountantError(Exception):
  """Error raised when result of make_fresh_accountant has nonempty ledger."""


def _search_for_explicit_bracket_interval(
    bracket_interval: LowerEndpointAndGuess,
    gap_fn: Callable[[float], float],
) -> ExplicitBracketInterval:
  """Explores exponentially sized intervals to find an explicit bracket.

  Args:
    bracket_interval: A LowerEndpointAndGuess which will be expanded to find an
      explicit interval.
    gap_fn: Function computing the privacy metric at the provided value minus
      the target. It is assumed that this function is monotonic with respect to
      its parameter, otherwise the search could fail.

  Returns:
    A valid ExplicitBracketInterval.

  Raises:
    ValueError: if `bracket_interval.lower_endpoint` is not less than
      `bracket_interval.initial_guess`.
    NoBracketIntervalFoundError: if no valid bracketing interval is found
      within a factor of 2**30 of the initial guess.
  """

  endpoint = bracket_interval.lower_endpoint
  guess = bracket_interval.initial_guess
  if endpoint >= guess:
    raise ValueError(
        f'bracket_interval.lower_endpoint ({endpoint}) must be less than '
        f'bracket_interval.initial_guess ({guess}).'
    )

  scale = guess - endpoint
  upper = lower = guess
  search_up = search_down = True
  next_upper_value = next_lower_value = gap_fn(guess)
  orig_sign = np.sign(next_upper_value)
  up_power = down_power = 0

  while search_up or search_down:
    # Try searching in whichever direction we haven't exhausted. If both are
    # unexhausted, prefer the direction with the smaller gap.
    up_better = np.abs(next_upper_value) <= np.abs(next_lower_value)
    if search_up and (up_better or not search_down):
      up_power += 1
      next_upper = endpoint + scale * (2**up_power)
      if up_power >= 30:
        search_up = False
      try:
        next_upper_value = gap_fn(next_upper)
        if np.isnan(next_upper_value):
          raise ValueError('Got NaN for privacy gap.')
        elif np.sign(next_upper_value) != orig_sign:
          return ExplicitBracketInterval(upper, next_upper)
        upper = next_upper
      except Exception:  # pylint: disable=broad-except
        search_up = False
    else:
      down_power -= 1
      next_lower = endpoint + scale * (2**down_power)
      if down_power <= -30:
        search_down = False
      try:
        next_lower_value = gap_fn(next_lower)
        if np.isnan(next_lower_value):
          raise ValueError('Got NaN for privacy gap.')
        elif np.sign(next_lower_value) != orig_sign:
          return ExplicitBracketInterval(next_lower, lower)
        lower = next_lower
      except Exception:  # pylint: disable=broad-except
        search_down = False

  raise NoBracketIntervalFoundError(
      'Unable to find bracketing interval within 2**30 of initial guess. '
      'Consider providing an ExplicitBracketInterval.'
  )


def _bisect(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    tol: float,
    lower_value: float | None = None,
    upper_value: float | None = None,
) -> float:
  """Bisection search to find approximate root with non-positive value.

  Args:
    function: Function to find approximate root of. Conceptually, the function
      should be continuous, although really the only requirement is that it has
      opposite signs at the endpoints.
    lower: Lower endpoint.
    upper: Upper endpoint.
    tol: Terminate when endpoints are within tol of each other.
    lower_value: Value at lower endpoint.
    upper_value: Value at upper endpoint.

  Returns:
    A point with non-positive value within tol of root.

  Raises:
    ValueError: If values at lower and upper do not have opposite signs.
  """
  if lower_value is None:
    lower_value = function(lower)
  if upper_value is None:
    upper_value = function(upper)

  if lower_value == 0:
    return lower
  if upper_value == 0:
    return upper

  if lower_value * upper_value > 0:
    raise ValueError('Values must have opposite signs.')

  if upper - lower <= tol:
    return lower if lower_value < 0 else upper

  middle = (lower + upper) / 2
  middle_value = function(middle)

  if middle_value == 0:
    return middle
  elif lower_value * middle_value < 0:
    return _bisect(function, lower, middle, tol, lower_value, middle_value)
  else:
    return _bisect(function, middle, upper, tol, middle_value, upper_value)


def _calibrate_mechanism(
    make_fresh_accountant: Callable[[], _AccountantT],
    make_event_from_param: Callable[[Any], dp_event.DpEvent],
    compute_gap: Callable[[_AccountantT], float],
    bracket_interval: BracketInterval | None = None,
    discrete: bool = False,
    tol: float | None = None,
) -> float | int:
  """Searches for an optimal parameter where `compute_gap` is non-positive.

  Args:
    make_fresh_accountant: A callable returning a fresh, empty accountant.
    make_event_from_param: A callable mapping a parameter value (float, or int
      if `discrete` is True) to a `DpEvent`.
    compute_gap: A callable mapping a composed accountant to a signed gap that
      is non-positive iff the privacy constraint is satisfied.
    bracket_interval: A BracketInterval specifying the search interval. If None,
      searches for a non-negative bracket starting from [0, 1].
    discrete: Whether the parameter is restricted to integer values.
    tol: Tolerance in parameter space.

  Returns:
    A parameter value within `tol` of the root with non-positive gap (an int if
    `discrete` is True, otherwise a float).
  """
  if not callable(make_fresh_accountant):
    raise TypeError(
        'make_fresh_accountant must be callable. '
        f'found {type(make_fresh_accountant)}.'
    )

  if not callable(make_event_from_param):
    raise TypeError(
        'make_event_from_param must be callable. '
        f'found {type(make_event_from_param)}.'
    )

  if bracket_interval is None:
    bracket_interval = LowerEndpointAndGuess(0, 1)

  def gap_fn(x: float) -> float:
    if discrete:
      x = round(x)
    event = make_event_from_param(x)
    accountant = make_fresh_accountant()
    if not isinstance(accountant.ledger, dp_event.NoOpDpEvent):
      raise NonEmptyAccountantError()
    accountant.compose(event)
    return compute_gap(accountant)

  if isinstance(bracket_interval, LowerEndpointAndGuess):
    interval = _search_for_explicit_bracket_interval(bracket_interval, gap_fn)
  elif isinstance(bracket_interval, ExplicitBracketInterval):
    interval = bracket_interval
    if interval.endpoint_1 >= interval.endpoint_2:
      raise ValueError(
          f'bracket_interval.endpoint_1 ({interval.endpoint_1}) must be less'
          f' than bracket_interval.endpoint_2 ({interval.endpoint_2}).'
      )
  else:
    raise TypeError(
        f'Unrecognized bracket_interval type: {type(bracket_interval)}'
    )

  if tol is None:
    interval_width = interval.endpoint_2 - interval.endpoint_1
    tol = 1.0 if discrete else 1e-6 * interval_width
  elif discrete:
    tol = max(tol, 1.0)
  elif tol <= 0:
    raise ValueError(f'tol must be positive. Found {tol}.')

  try:
    root, result = optimize.brentq(
        gap_fn,
        interval.endpoint_1,
        interval.endpoint_2,
        xtol=tol,
        full_output=True,
    )
  except ValueError as err:
    raise ValueError(
        '`brentq` raised ValueError. This often means the supplied bracket '
        f'interval {interval} did not bracket a solution.'
    ) from err

  if not result.converged:
    root = None
  else:
    # We need to ensure that gap is not positive, guaranteeing the returned
    # parameter gives no less privacy than was requested. Since gap_fn can be
    # expensive to compute, we first try values near the returned root.
    # Considering brentq's contract that there exists a root within tol of the
    # returned value, in most cases adding +/- tol will suffice.
    if gap_fn(root) > 0:
      if gap_fn(root + tol) < 0:
        root += tol
      elif gap_fn(root - tol) < 0:
        root -= tol
      else:
        root = None

  if root is None:
    # Fallback to custom bisection that guarantees root with non-positive value.
    root = _bisect(gap_fn, interval.endpoint_1, interval.endpoint_2, tol)

  if discrete:
    root = round(root)

  return root


def calibrate_dp_mechanism(
    make_fresh_accountant: Callable[[], privacy_accountant.PrivacyAccountant],
    make_event_from_param: Callable[[Any], dp_event.DpEvent],
    target_epsilon: float,
    target_delta: float,
    bracket_interval: BracketInterval | None = None,
    discrete: bool = False,
    tol: float | None = None,
) -> float | int:
  r"""Searches for optimal mechanism parameter value within privacy budget.

  The procedure searches over the space of parameters by creating, for each
  sample value, a DpEvent representing the mechanism generated from that value,
  and a freshly initialized PrivacyAccountant. Then the accountant is applied to
  the event to determine its epsilon at the target delta. Brent's method is used
  to determine the value of the parameter at which the target epsilon is
  achieved.

  Args:
    make_fresh_accountant: A callable with no parameters that returns an
      initialized PrivacyAccountant. The accountants that are returned across
      multiple calls are assumed to be initialized identically. It is an error
      for the initialized accountant's `ledger` property to return anything
      besides `NoOpDpEvent`.
    make_event_from_param: A callable that takes a parameter value (a float, or
      an int if `discrete` is True) as an argument and creates a `DpEvent`
      representing the mechanism defined using that value.
    target_epsilon: The target epsilon value.
    target_delta: The target delta value.
    bracket_interval: A BracketInterval used to determine the upper and lower
      endpoints of the interval within which Brent's method will search. If
      None, searches for a non-negative bracket starting from [0, 1].
    discrete: A bool determining whether the parameter is continuous or discrete
      valued. If True, the parameter is assumed to take only integer values.
      Concretely, `discrete=True` has three effects. 1) ints, not floats are
      passed to `make_event_from_param`. 2) The minimum optimization tolerance
      is 0.5. 3) An integer is returned.
    tol: The tolerance, in parameter space. If the maximum (or minimum) value of
      the parameter that meets the privacy requirements is x*,
      calibrate_dp_mechanism is guaranteed to return a value x such that \|x -
      x*\| <= tol. If `None`, tol is set to 1e-6 times the bracket interval
      width for continuous parameters or 1.0 for discrete parameters.

  Returns:
    A value of the parameter within tol of the optimum subject to the privacy
    constraint. If discrete=True, the returned value will be an integer.
    Otherwise it will be a float.

  Raises:
    NoBracketIntervalFoundError: if bracket_interval is LowerEndpointAndGuess
      and no upper bound can be found within a factor of 2**30 of the original
      guess.
    NonEmptyAccountantError: if make_fresh_accountant returns an accountant with
      nonempty ledger.
  """
  if target_epsilon < 0:
    raise ValueError(
        f'target_epsilon must be nonnegative. Found {target_epsilon}.'
    )

  if not 0 <= target_delta <= 1:
    raise ValueError(
        f'target_delta must be in range [0, 1]. Found {target_delta}.'
    )

  return _calibrate_mechanism(
      make_fresh_accountant=make_fresh_accountant,
      make_event_from_param=make_event_from_param,
      compute_gap=lambda acc: acc.get_epsilon(target_delta) - target_epsilon,
      bracket_interval=bracket_interval,
      discrete=discrete,
      tol=tol,
  )


def _validate_deltas(deltas: np.ndarray) -> np.ndarray:
  """Validates that `deltas` is a non-empty 1D array with values in [0, 1]."""
  deltas_arr = np.asarray(deltas, dtype=float)
  if deltas_arr.ndim != 1 or deltas_arr.size == 0:
    raise ValueError('deltas must be a non-empty 1D array.')
  if not np.all((0 <= deltas_arr) & (deltas_arr <= 1)):
    raise ValueError(f'deltas must be in range [0, 1]. Found {deltas_arr}.')
  return deltas_arr


def calibrate_gdp_mechanism(
    make_fresh_accountant: Callable[[], GdpAccountant],
    make_event_from_param: Callable[[Any], dp_event.DpEvent],
    target_mu: float,
    approximation_parameter: float = 1e-12,
    deltas: np.ndarray | None = None,
    bracket_interval: BracketInterval | None = None,
    discrete: bool = False,
    tol: float | None = None,
) -> float | int:
  r"""Searches for optimal mechanism parameter value within a mu-GDP budget.

  Uses `get_gdp_parameter_estimate` on the accountant (e.g., `PLDAccountant`) to
  find a parameter value whose upper-bounding approximate mu-GDP parameter is at
  most `target_mu` at the given `approximation_parameter`.

  Args:
    make_fresh_accountant: A callable with no parameters that returns a freshly
      initialized `GdpAccountant` (e.g., `PLDAccountant`). It is an error for
      the initialized accountant's `ledger` property to return anything besides
      `NoOpDpEvent`.
    make_event_from_param: A callable that takes a parameter value (a float, or
      an int if `discrete` is True) as an argument and creates a `DpEvent`
      representing the mechanism defined using that value.
    target_mu: The target (non-negative) approximate mu-GDP parameter.
    approximation_parameter: Parameter d passed to `get_gdp_parameter_estimate`,
      such that the TPR-FPR curve of the mechanism is upper bounded by the
      mu-GDP TPR-FPR curve plus d. Must be in `(0, 1]`.
    deltas: Optional non-empty 1D array of deltas in `[0, 1]` passed to
      `get_gdp_parameter_estimate`, with `min(deltas) <=
      approximation_parameter`. If `None`, the accountant's default grid is
      used.
    bracket_interval: A BracketInterval used to determine the upper and lower
      endpoints of the search interval. If `None`, searches for a non-negative
      bracket starting from `[0, 1]`.
    discrete: Whether the parameter is restricted to integer values. See
      `calibrate_dp_mechanism` for details.
    tol: The tolerance, in parameter space. If `None`, `tol` is set to 1e-6
      times the bracket interval width for continuous parameters or 1.0 for
      discrete parameters.

  Returns:
    A value of the parameter within `tol` of the optimum subject to the mu-GDP
    constraint. If `discrete=True`, returns an int; otherwise returns a float.

  Raises:
    NoBracketIntervalFoundError: if `bracket_interval` is
      `LowerEndpointAndGuess` and no valid bracket can be found within a factor
      of 2**30 of the original guess.
    NonEmptyAccountantError: if `make_fresh_accountant` returns an accountant
      with a nonempty ledger.
    ValueError: if `target_mu`, `approximation_parameter`, or `deltas` is
      invalid.
  """
  if not target_mu >= 0:
    raise ValueError(f'target_mu must be nonnegative. Found {target_mu}.')

  if not 0 < approximation_parameter <= 1:
    raise ValueError(
        'approximation_parameter must be in range (0, 1]. '
        f'Found {approximation_parameter}.'
    )

  if deltas is not None:
    deltas = _validate_deltas(deltas)
    if np.min(deltas) > approximation_parameter:
      raise ValueError(
          'deltas must satisfy min(deltas) <= approximation_parameter '
          f'({approximation_parameter}).'
      )

  def compute_gap(accountant: GdpAccountant) -> float:
    mu = accountant.get_gdp_parameter_estimate(
        approximation_parameter=approximation_parameter, deltas=deltas
    )
    return float(mu) - target_mu

  return _calibrate_mechanism(
      make_fresh_accountant=make_fresh_accountant,
      make_event_from_param=make_event_from_param,
      compute_gap=compute_gap,
      bracket_interval=bracket_interval,
      discrete=discrete,
      tol=tol,
  )


def calibrate_tpr_fpr_mechanism(
    make_fresh_accountant: Callable[[], TprFprAccountant],
    make_event_from_param: Callable[[Any], dp_event.DpEvent],
    false_positive_rates: float | Sequence[float] | np.ndarray,
    target_true_positive_rates: float | Sequence[float] | np.ndarray,
    deltas: np.ndarray | None = None,
    bracket_interval: BracketInterval | None = None,
    discrete: bool = False,
    tol: float | None = None,
) -> float | int:
  r"""Searches for optimal mechanism parameter satisfying TPR-FPR bounds.

  Uses `get_true_positive_rates` on the accountant (e.g., `PLDAccountant`) to
  find a parameter value such that, for every index `i`, the upper bound on the
  mechanism's true positive rate at `false_positive_rates[i]` is at most
  `target_true_positive_rates[i]`.

  Note that when using `PLDAccountant`, the bounds are computed assuming the DP
  guarantees are symmetric (i.e., taking the worse of the two epsilons in both
  directions), which gives a valid but potentially pessimistic upper bound for
  asymmetric mechanisms.

  Args:
    make_fresh_accountant: A callable with no parameters that returns a freshly
      initialized `TprFprAccountant` (e.g., `PLDAccountant`). It is an error for
      the initialized accountant's `ledger` property to return anything besides
      `NoOpDpEvent`.
    make_event_from_param: A callable that takes a parameter value (a float, or
      an int if `discrete` is True) as an argument and creates a `DpEvent`
      representing the mechanism defined using that value.
    false_positive_rates: A scalar float or non-empty 1D sequence or array of
      false positive rates in `(0, 1)`.
    target_true_positive_rates: A scalar float or non-empty 1D sequence or array
      of target upper bounds on the true positive rates in `[0, 1]`, of the same
      length as `false_positive_rates`. Each entry must be at least the
      corresponding entry in `false_positive_rates`.
    deltas: Optional non-empty 1D array of deltas in `[0, 1]` passed to
      `get_true_positive_rates`. If `None`, the accountant's default grid is
      used.
    bracket_interval: A BracketInterval used to determine the upper and lower
      endpoints of the search interval. If `None`, searches for a non-negative
      bracket starting from `[0, 1]`.
    discrete: Whether the parameter is restricted to integer values. See
      `calibrate_dp_mechanism` for details.
    tol: The tolerance, in parameter space. If `None`, `tol` is set to 1e-6
      times the bracket interval width for continuous parameters or 1.0 for
      discrete parameters.

  Returns:
    A value of the parameter within `tol` of the optimum subject to all TPR-FPR
    constraints. If `discrete=True`, returns an int; otherwise returns a float.

  Raises:
    NoBracketIntervalFoundError: if `bracket_interval` is
      `LowerEndpointAndGuess` and no valid bracket can be found within a factor
      of 2**30 of the original guess.
    NonEmptyAccountantError: if `make_fresh_accountant` returns an accountant
      with a nonempty ledger.
    ValueError: if `false_positive_rates` or `target_true_positive_rates` are
      not scalar or 1D, are empty, have different lengths, have any FPR outside
      `(0, 1)`, have any target TPR outside `[0, 1]`, or have any target TPR
      smaller than the corresponding FPR; or if `deltas` is not a non-empty 1D
      array with values in `[0, 1]`.
  """
  fprs = np.atleast_1d(np.asarray(false_positive_rates, dtype=float))
  target_tprs = np.atleast_1d(
      np.asarray(target_true_positive_rates, dtype=float)
  )

  if fprs.ndim != 1 or target_tprs.ndim != 1:
    raise ValueError(
        'false_positive_rates and target_true_positive_rates must be scalar'
        ' or 1D.'
    )
  if fprs.size == 0:
    raise ValueError(
        'false_positive_rates and target_true_positive_rates must be non-empty.'
    )
  if fprs.shape != target_tprs.shape:
    raise ValueError(
        'false_positive_rates and target_true_positive_rates must have the '
        f'same length. Found {fprs.size} and {target_tprs.size}.'
    )
  if not np.all((0 < fprs) & (fprs < 1)):
    raise ValueError(
        f'false_positive_rates must be in range (0, 1). Found {fprs}.'
    )
  if not np.all((0 <= target_tprs) & (target_tprs <= 1)):
    raise ValueError(
        'target_true_positive_rates must be in range [0, 1]. '
        f'Found {target_tprs}.'
    )
  if np.any(target_tprs < fprs):
    raise ValueError(
        'Each target true positive rate must be at least the corresponding '
        'false positive rate.'
    )
  if deltas is not None:
    deltas = _validate_deltas(deltas)

  def compute_gap(accountant: TprFprAccountant) -> float:
    tprs = np.asarray(
        accountant.get_true_positive_rates(fprs, deltas=deltas), dtype=float
    )
    return float(np.max(tprs - target_tprs))

  return _calibrate_mechanism(
      make_fresh_accountant=make_fresh_accountant,
      make_event_from_param=make_event_from_param,
      compute_gap=compute_gap,
      bracket_interval=bracket_interval,
      discrete=discrete,
      tol=tol,
  )
