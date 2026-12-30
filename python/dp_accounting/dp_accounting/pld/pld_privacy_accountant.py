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
"""Privacy accountant that uses Privacy Loss Distributions."""

import math
import numbers

import numpy as np

from dp_accounting import dp_event
from dp_accounting import privacy_accountant
from dp_accounting.pld import common
from dp_accounting.pld import privacy_loss_distribution
from dp_accounting.pld.random_allocation import api as random_allocation_api
from dp_accounting.pld.random_allocation import definitions as random_allocation_definitions

NeighborRel = privacy_accountant.NeighboringRelation
CompositionErrorDetails = (
    privacy_accountant.PrivacyAccountant.CompositionErrorDetails
)
PLD = privacy_loss_distribution


class PLDAccountant(privacy_accountant.PrivacyAccountant):
  """Privacy accountant that uses Privacy Loss Distributions."""

  def __init__(
      self,
      neighboring_relation: NeighborRel = NeighborRel.ADD_OR_REMOVE_ONE,
      value_discretization_interval: float = 1e-4,
  ):
    super().__init__(neighboring_relation)
    self._contains_non_dp_event = False
    self._pld = PLD.identity(
        value_discretization_interval=value_discretization_interval
    )
    self._value_discretization_interval = value_discretization_interval

  def _maybe_compose(
      self, event: dp_event.DpEvent, count: int, do_compose: bool
  ) -> CompositionErrorDetails | None:
    if isinstance(event, dp_event.NoOpDpEvent):
      return None
    elif isinstance(event, dp_event.NonPrivateDpEvent):
      if do_compose:
        self._contains_non_dp_event = True
      return None
    elif isinstance(event, dp_event.SelfComposedDpEvent):
      return self._maybe_compose(event.event, event.count * count, do_compose)
    elif isinstance(event, dp_event.ComposedDpEvent):
      for e in event.events:
        result = self._maybe_compose(e, count, do_compose)
        if result is not None:
          return result
      return None
    elif isinstance(event, dp_event.ParallelComposedDpEvent):
      plds = []
      for e in event.events:
        sub_accountant = PLDAccountant(
            neighboring_relation=self.neighboring_relation,
            value_discretization_interval=self._value_discretization_interval,
        )
        # Each record may fall in a different part in each of the `count`
        # repetitions, so the dominating PLD of a single application is
        # self-composed `count` times.
        # pylint: disable=protected-access
        composition_error = sub_accountant._maybe_compose(
            e, count=1, do_compose=do_compose
        )
        if composition_error is not None:
          return composition_error
        if do_compose:
          if sub_accountant._contains_non_dp_event:
            self._contains_non_dp_event = True
            return None
          plds.append(sub_accountant._pld)
        # pylint: enable=protected-access
      if plds:
        parallel_pld = PLD.parallel_compose(
            plds, self._value_discretization_interval
        ).self_compose(count)
        self._pld = self._pld.compose(parallel_pld)
      return None
    elif isinstance(event, dp_event.EpsilonDeltaDpEvent):
      if do_compose:
        self._pld = self._pld.compose(
            PLD.from_privacy_parameters(
                privacy_parameters=common.DifferentialPrivacyParameters(
                    epsilon=event.epsilon, delta=event.delta
                ),
                value_discretization_interval=self._value_discretization_interval,
            ).self_compose(count)
        )
      return None
    elif isinstance(event, dp_event.RandomizedResponseDpEvent):
      if self.neighboring_relation not in [
          NeighborRel.REPLACE_ONE,
          NeighborRel.REPLACE_SPECIAL,
      ]:
        error_msg = (
            'neighboring_relation must be `REPLACE_ONE` or '
            '`REPLACE_SPECIAL` for `RandomizedResponseDpEvent`. Found '
            f'{self._neighboring_relation}.'
        )
        return CompositionErrorDetails(
            invalid_event=event, error_message=error_msg
        )
      if do_compose:
        if event.num_buckets == 1:
          # This is a NoOp event, even when noise_parameter is zero.
          pass
        elif event.noise_parameter == 0:
          self._contains_non_dp_event = True
        else:
          rr_pld = PLD.from_randomized_response(
              noise_parameter=event.noise_parameter,
              num_buckets=event.num_buckets,
              value_discretization_interval=self._value_discretization_interval,
              neighboring_relation=self._neighboring_relation,
          ).self_compose(count)
          self._pld = self._pld.compose(rr_pld)
      return None
    elif isinstance(event, dp_event.GaussianDpEvent):
      if do_compose:
        if event.noise_multiplier == 0:
          self._contains_non_dp_event = True
        else:
          gaussian_pld = PLD.from_gaussian_mechanism(
              standard_deviation=event.noise_multiplier / math.sqrt(count),
              value_discretization_interval=self._value_discretization_interval,
              neighboring_relation=self.neighboring_relation,
          )
          self._pld = self._pld.compose(gaussian_pld)
      return None
    elif isinstance(event, dp_event.LaplaceDpEvent):
      if self.neighboring_relation not in [
          NeighborRel.ADD_OR_REMOVE_ONE,
          NeighborRel.REPLACE_SPECIAL,
      ]:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                '`REPLACE_SPECIAL` for `LaplaceDpEvent`. Found '
                f'{self._neighboring_relation}.'
            ),
        )
      if do_compose:
        if event.noise_multiplier == 0:
          self._contains_non_dp_event = True
        else:
          laplace_pld = PLD.from_laplace_mechanism(
              parameter=event.noise_multiplier,
              value_discretization_interval=self._value_discretization_interval,
          ).self_compose(count)
          self._pld = self._pld.compose(laplace_pld)
      return None
    elif isinstance(event, dp_event.DiscreteLaplaceDpEvent):
      if self.neighboring_relation not in [
          NeighborRel.ADD_OR_REMOVE_ONE,
          NeighborRel.REPLACE_SPECIAL,
      ]:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                '`REPLACE_SPECIAL` for `DiscreteLaplaceDpEvent`. Found '
                f'{self._neighboring_relation}.'
            ),
        )
      if do_compose:
        if event.noise_parameter == 0:
          self._contains_non_dp_event = True
        else:
          discrete_laplace_pld = PLD.from_discrete_laplace_mechanism(
              parameter=event.noise_parameter,
              sensitivity=event.sensitivity,
              value_discretization_interval=self._value_discretization_interval,
          ).self_compose(count)
          self._pld = self._pld.compose(discrete_laplace_pld)
      return None
    elif isinstance(event, dp_event.MixtureOfGaussiansDpEvent):
      if self.neighboring_relation not in [
          NeighborRel.ADD_OR_REMOVE_ONE,
          NeighborRel.REPLACE_SPECIAL,
      ]:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                '`REPLACE_SPECIAL` for `MixtureOfGaussiansDpEvent`. Found '
                f'{self._neighboring_relation}.'
            ),
        )
      if do_compose:
        if len(event.sensitivities) == 1 and event.sensitivities[0] == 0.0:
          pass
        elif event.standard_deviation == 0:
          self._contains_non_dp_event = True
        else:
          mog_pld = PLD.from_mixture_gaussian_mechanism(
              standard_deviation=event.standard_deviation,
              sensitivities=event.sensitivities,
              sampling_probs=event.sampling_probs,
              value_discretization_interval=self._value_discretization_interval,
          ).self_compose(count)
          self._pld = self._pld.compose(mog_pld)
      return None
    elif isinstance(event, dp_event.ExponentialMechanismDpEvent):
      if do_compose:
        if event.epsilon < 0:
          raise ValueError(f'epsilon must be >= 0. Got {event.epsilon}')
      if do_compose:
        # We use a worst-case PLD for any epsilon-DP mechanism, which is a
        # (loose) upper bound for the PLD of the exponental mechanism.
        eps_dp_pld = PLD.from_privacy_parameters(
            privacy_parameters=common.DifferentialPrivacyParameters(
                epsilon=event.epsilon, delta=0
            ),
            value_discretization_interval=self._value_discretization_interval,
        ).self_compose(count)
        self._pld = self._pld.compose(eps_dp_pld)
      return None
    elif isinstance(event, dp_event.PermuteAndFlipDpEvent):
      # Neighboring relation restriction follows LaplaceDpEvent, since
      # permute-and-flip delegates to PLD.from_laplace_mechanism.
      if self.neighboring_relation not in [
          NeighborRel.ADD_OR_REMOVE_ONE,
          NeighborRel.REPLACE_SPECIAL,
      ]:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                '`REPLACE_SPECIAL` for `PermuteAndFlipDpEvent`. Found '
                f'{self._neighboring_relation}.'
            ),
        )
      if do_compose:
        if event.epsilon < 0:
          raise ValueError(f'epsilon must be >= 0. Got {event.epsilon}')
        if event.epsilon == 0:
          pass  # NoOp: zero epsilon means infinite noise.
        else:
          # Permute-and-flip has the same privacy loss distribution as the
          # Laplace mechanism with parameter 1/epsilon.
          pf_pld = PLD.from_laplace_mechanism(
              parameter=1.0 / event.epsilon,
              value_discretization_interval=self._value_discretization_interval,
          ).self_compose(count)
          self._pld = self._pld.compose(pf_pld)
      return None
    elif isinstance(event, dp_event.PoissonSampledDpEvent):
      if isinstance(event.event, dp_event.GaussianDpEvent):
        if do_compose:
          if event.sampling_probability == 0:
            pass
          elif event.event.noise_multiplier == 0:
            self._contains_non_dp_event = True
          else:
            subsampled_gaussian_pld = PLD.from_gaussian_mechanism(
                standard_deviation=event.event.noise_multiplier,
                value_discretization_interval=self._value_discretization_interval,
                sampling_prob=event.sampling_probability,
                neighboring_relation=self.neighboring_relation,
            ).self_compose(count)
            self._pld = self._pld.compose(subsampled_gaussian_pld)
        return None
      elif isinstance(event.event, dp_event.LaplaceDpEvent):
        if self.neighboring_relation not in [
            NeighborRel.ADD_OR_REMOVE_ONE,
            NeighborRel.REPLACE_SPECIAL,
        ]:
          return CompositionErrorDetails(
              invalid_event=event,
              error_message=(
                  'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                  '`REPLACE_SPECIAL` for `PoissonSampledDpEvent` of a '
                  f'`LaplaceDpEvent`. Found {self._neighboring_relation}.'
              ),
          )
        if do_compose:
          if event.sampling_probability == 0:
            pass
          elif event.event.noise_multiplier == 0:
            self._contains_non_dp_event = True
          else:
            subsampled_laplace_pld = PLD.from_laplace_mechanism(
                parameter=event.event.noise_multiplier,
                value_discretization_interval=self._value_discretization_interval,
                sampling_prob=event.sampling_probability,
            ).self_compose(count)
            self._pld = self._pld.compose(subsampled_laplace_pld)
        return None
      elif self.neighboring_relation != NeighborRel.ADD_OR_REMOVE_ONE:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` '
                'for `PoissonSampledDpEvent` of a non-Gaussian/Laplace '
                f'mechanism. Found {self._neighboring_relation}.'
            ),
        )
      else:
        sub_accountant = PLDAccountant(
            neighboring_relation=self.neighboring_relation,
            value_discretization_interval=self._value_discretization_interval,
        )
        # The sub-accountant is only used to obtain the PLD of a *single*
        # application of the base mechanism, hence `count=1`. Subsampling is
        # applied to that single-application PLD below, and only the resulting
        # subsampled PLD is self-composed `count` times.
        # pylint: disable=protected-access
        composition_error = sub_accountant._maybe_compose(
            event.event, count=1, do_compose=do_compose
        )
        if composition_error is not None:
          return composition_error
        if do_compose:
          if sub_accountant._contains_non_dp_event:
            self._contains_non_dp_event = True
            return None
          sampled_pld = sub_accountant._pld.apply_poisson_sampling(
              sampling_probability=event.sampling_probability,
              value_discretization_interval=self._value_discretization_interval,
          ).self_compose(count)
          self._pld = self._pld.compose(sampled_pld)
        # pylint: enable=protected-access
        return None
    elif isinstance(event, dp_event.TruncatedSubsampledGaussianDpEvent):
      if do_compose:
        if (
            event.sampling_probability == 0
            or event.truncated_batch_size == 0
            or event.dataset_size == 0
        ):
          pass
        elif event.noise_multiplier == 0:
          self._contains_non_dp_event = True
        else:
          truncated_subsampled_gaussian_pld = PLD.from_truncated_subsampled_gaussian_mechanism(
              dataset_size=event.dataset_size,
              sampling_probability=event.sampling_probability,
              truncated_batch_size=event.truncated_batch_size,
              noise_multiplier=event.noise_multiplier,
              value_discretization_interval=self._value_discretization_interval,
              neighboring_relation=self.neighboring_relation,
          ).self_compose(
              count
          )
          self._pld = self._pld.compose(truncated_subsampled_gaussian_pld)
      return None
    elif isinstance(event, dp_event.RandomAllocationDpEvent):
      if self.neighboring_relation is NeighborRel.REPLACE_ONE:
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'neighboring_relation must be `ADD_OR_REMOVE_ONE` or '
                '`REPLACE_SPECIAL` for `RandomAllocationDpEvent`. Found '
                f'{self._neighboring_relation}.'
            ),
        )
      if not isinstance(event.event, dp_event.GaussianDpEvent):
        return CompositionErrorDetails(
            invalid_event=event,
            error_message=(
                'Subevent of `RandomAllocationDpEvent` must be '
                f'`GaussianDpEvent`. Found {event.event}.'
            ),
        )
      if do_compose:
        if event.num_selected == 0:
          pass
        elif event.event.noise_multiplier == 0:
          self._contains_non_dp_event = True
        else:
          params = random_allocation_definitions.PrivacyParams(
              sigma=event.event.noise_multiplier,
              num_steps=event.num_steps,
              num_selected=event.num_selected,
          )
          config = random_allocation_definitions.AllocationSchemeConfig(
              value_discretization_interval=self._value_discretization_interval,
          )
          alloc_pld = random_allocation_api.gaussian_allocation_pld(
              params, config
          )
          self._pld = self._pld.compose(alloc_pld.self_compose(count))
      return None
    else:
      # Unsupported event (including `UnsupportedDpEvent`).
      return CompositionErrorDetails(
          invalid_event=event, error_message='Unsupported event.'
      )

  def get_epsilon(self, target_delta: float) -> float:
    if self._contains_non_dp_event:
      return math.inf
    return self._pld.get_epsilon_for_delta(target_delta)

  def get_delta(self, target_epsilon: float) -> float:
    if self._contains_non_dp_event:
      return 1
    return self._pld.get_delta_for_epsilon(target_epsilon)

  def get_true_positive_rates(
      self,
      false_positive_rates: float | np.ndarray,
      deltas: np.ndarray | None = None,
  ) -> float | np.ndarray:
    """Computes an upper bound on the true positive rate (TPR).

    In particular, each (epsilon, delta) pair implied by the PLD also implies an
    upper bound on the TPR for a given false positive rate (FPR). This function
    computes this upper bound for a range of deltas (either user-specified, or a
    default range) and then returns the minimum TPR across all deltas. See
    Section 3.1 of the supplementary material for details.

    Note that this implementation reports a TPR-FPR curve which is symmetric
    with respect to the line y=1-x, which is not true for the true TPR-FPR curve
    for asymmetric mechanisms (e.g., subsampled Gaussian under add-remove). In
    this case the curve is still a valid upper bound on the true TPR-FPR curve,
    but perhaps overly pessimistic.

    Args:
      false_positive_rates: the FPR or list of FPRs at which to compute the TPR.
      deltas: the list of deltas to use for the computation. If None, the
        default deltas `np.logspace(np.log10(1e-13), np.log10(1), num=3000)` and
        0 will be used. A denser and wider range of deltas will yield a more
        accurate estimate, at the cost of increased run-time.

    Returns:
      A float or array of floats representing the upper bound on the TPR at the
      given FPR or list of FPRs.
    """
    if self._contains_non_dp_event:
      if isinstance(false_positive_rates, numbers.Number):
        return 1.0
      else:
        return np.ones_like(false_positive_rates)
    return self._pld.get_true_positive_rates(false_positive_rates, deltas)

  def get_gdp_parameter_estimate(
      self,
      approximation_parameter: float = 1e-12,
      deltas: np.ndarray | None = None,
  ) -> float:
    """Computes an upper-bounding estimate of the approximate mu-GDP parameter.

    Specifically, we upper bound the true positive rate (TPR) as a piecewise
    linear function of the false positive rate (FPR) given by
    `min_i (exp(epsilon_i) * x + delta_i)`, find the corners `(x, y)` of this
    function, and then find the minimum mu such that `Phi(mu + Phi^{-1}(x)) +
    approximation_parameter >= y` at all corners.

    Args:
      approximation_parameter: Parameter d such that the TPR-FPR curve of the
        mechanism is upper bounded by the mu-GDP TPR-FPR curve plus d. Must be
        in `(0, 1]`.
      deltas: The list of deltas to use for the computation. If provided, must
        be non-empty and satisfy `min(deltas) <= approximation_parameter`. If
        None, the default deltas `np.logspace(np.log10(0.1 *
        approximation_parameter), 0.0, num=3000)` together with
        `approximation_parameter` will be used. A denser and wider range of
        deltas will reduce pessimism of the estimate, at the cost of increased
        run-time.

    Returns:
      The estimated mu-GDP parameter.
    """
    if self._contains_non_dp_event:
      return math.inf
    return self._pld.get_gdp_parameter_estimate(approximation_parameter, deltas)
