//
// Copyright 2020 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

package dpagg

import (
	"fmt"
	"math"
)

// LargestRepresentableDelta is the largest delta we could support in 64 bit precision, approximately equal to one.
var LargestRepresentableDelta = 1 - math.Pow(2, -53)

// meetsInt64Threshold reports whether an integer-rounded noisy result meets
// threshold + preThresholdOffset. Adding 0.5 before taking the ceiling accounts
// for nearest-integer noise rounding (math.Round) in AddNoiseInt64's
// granularity < 1 path, ensuring every kept integer k satisfies
// k - 0.5 >= threshold + preThresholdOffset without float64 precision loss or
// int64 overflow wraparound.
func meetsInt64Threshold(result int64, threshold float64, preThresholdOffset int64) bool {
	if math.IsNaN(threshold) || preThresholdOffset < 0 || threshold >= float64(math.MaxInt64) {
		return false
	}
	if threshold < float64(math.MinInt64) {
		// threshold < -2^63 cannot be converted to int64, but a large preThresholdOffset
		// (up to 2^63 - 1) can still push threshold + preThresholdOffset above MinInt64
		// when -2^64 < threshold < -2^63. At or below -2^64, ceil(threshold + offset + 0.5)
		// <= MinInt64 for every valid int64 preThresholdOffset, so every result passes.
		if threshold <= 2*float64(math.MinInt64) {
			return true
		}
		// For -2^64 < threshold < -2^63, threshold - (-2^63) is exact by Sterbenz's
		// Lemma and is an exact negative int64 (<= -2048), so offset cannot overflow.
		offset := preThresholdOffset + int64(threshold-float64(math.MinInt64)) + 1
		if offset <= 0 {
			return true
		}
		return result >= math.MinInt64+offset
	}
	var dpThresh int64
	// Avoid naive threshold + 0.5, which can lose the +0.5 margin in float64
	// (e.g., at 0.5 + 2^-53 or for |threshold| >= 2^52). For |threshold| < 2^52,
	// both math.Floor(threshold) and floor + 0.5 are exact in float64.
	if math.Abs(threshold) < 1<<52 {
		floor := math.Floor(threshold)
		if threshold > floor+0.5 {
			dpThresh = int64(floor) + 2
		} else {
			dpThresh = int64(floor) + 1
		}
	} else {
		// Every float64 with 2^52 <= |threshold| < 2^63 is already an exact integer,
		// so ceil(threshold + 0.5) = threshold + 1 without lossy float64 addition.
		dpThresh = int64(threshold) + 1
	}
	if dpThresh > math.MaxInt64-preThresholdOffset {
		return false
	}
	return result >= dpThresh+preThresholdOffset
}

// ClampFloat64 clamps e within lower and upper, such that lower is returned
// if e < lower, and upper is returned if e > upper. Otherwise, e is returned.
func ClampFloat64(e, lower, upper float64) (float64, error) {
	if math.IsNaN(lower) || math.IsNaN(upper) {
		return 0, fmt.Errorf("bounds must not be NaN, got lower = %v, upper = %v", lower, upper)
	}
	if lower > upper {
		return 0, fmt.Errorf("lower must be less than or equal to upper, got lower = %v, upper = %v", lower, upper)
	}
	if math.IsNaN(e) || math.IsInf(e, 0) {
		return lower, nil
	}
	if e > upper {
		return upper, nil
	}
	if e < lower {
		return lower, nil
	}
	return e, nil
}

// ClampInt64 clamps e within lower and upper.
// Returns lower if e < lower.
// Returns upper if e > upper.
func ClampInt64(e, lower, upper int64) (int64, error) {
	if lower > upper {
		return 0, fmt.Errorf("lower must be less than or equal to upper, got lower = %v, upper = %v", lower, upper)
	}
	if e > upper {
		return upper, nil
	}
	if e < lower {
		return lower, nil
	}
	return e, nil
}
