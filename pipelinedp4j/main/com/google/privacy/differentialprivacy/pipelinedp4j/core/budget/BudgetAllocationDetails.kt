/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.privacy.differentialprivacy.pipelinedp4j.core.budget

/**
 * Sealed class representing the details of a budget allocation for different differential privacy
 * mechanisms.
 *
 * Each subclass contains only the parameters relevant to that mechanism.
 *
 * NOTE: This class is NOT part of the public API and is not intended for direct use by end-users of
 * the library. It is declared public only so it can be shared across separate internal build
 * targets (`core/budget`, `core`, and `api`) to pass budget allocation details from [DpEngine] to
 * backend-specific API implementations (e.g., BeamApi, SparkApi).
 *
 * Extend this class if you need to propagate more details about the budget allocation from DPEngine
 * to the backend-specific API implementations in the API package (e.g. BeamApi, etc.).
 */
sealed class BudgetAllocationDetails {
  /**
   * Budget allocation details for Gaussian mechanism used for aggregation.
   *
   * Uses both epsilon and delta.
   */
  data class GaussianAggregationAllocation(val epsilon: Double, val delta: Double) :
    BudgetAllocationDetails()

  /**
   * Budget allocation details for Laplace mechanism used for aggregation.
   *
   * Uses only epsilon.
   */
  data class LaplaceAggregationAllocation(val epsilon: Double) : BudgetAllocationDetails()

  /**
   * Budget allocation details for pre-aggregation partition selection.
   *
   * Uses both epsilon and delta.
   */
  data class PreAggregationPartitionSelectionAllocation(val epsilon: Double, val delta: Double) :
    BudgetAllocationDetails()

  /**
   * Budget allocation details for post-aggregation partition selection.
   *
   * Only uses delta.
   */
  data class PostAggregationPartitionSelectionAllocation(val delta: Double) :
    BudgetAllocationDetails()
}
