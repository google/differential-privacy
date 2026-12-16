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
	"math"
	"testing"

	"github.com/google/differential-privacy/go/v4/noise"
)

func TestClampFloat64(t *testing.T) {
	for _, tc := range []struct {
		desc         string
		valueToClamp float64
		lower        float64
		upper        float64
		want         float64
		wantErr      bool
	}{
		{
			desc:         "Equal bounds, value is equal to bound",
			valueToClamp: 1,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Equal bounds, value is less than bound",
			valueToClamp: -1,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Equal bounds, value is greater than bound",
			valueToClamp: 2,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Negative bounds, value is inside bounds",
			valueToClamp: -2,
			lower:        -3,
			upper:        -1,
			want:         -2,
		},
		{
			desc:         "Negative bounds, value is equal to upper bound",
			valueToClamp: -1,
			lower:        -3,
			upper:        -1,
			want:         -1,
		},
		{
			desc:         "Negative bounds, value is equal to lower bound",
			valueToClamp: -3,
			lower:        -3,
			upper:        -1,
			want:         -3,
		},
		{
			desc:         "Negative bounds, value is less than lower bound",
			valueToClamp: -4,
			lower:        -3,
			upper:        -1,
			want:         -3,
		},
		{
			desc:         "Negative bounds, value is greater than upper bound",
			valueToClamp: 0,
			lower:        -3,
			upper:        -1,
			want:         -1,
		},
		{
			desc:         "Positive bounds, value is inside bounds",
			valueToClamp: 2,
			lower:        0,
			upper:        3,
			want:         2,
		},
		{
			desc:         "Positive bounds, value is equal to upper bound",
			valueToClamp: 2,
			lower:        0,
			upper:        2,
			want:         2,
		},
		{
			desc:         "Positive bounds, value is equal to lower bound",
			valueToClamp: 0,
			lower:        0,
			upper:        2,
			want:         0,
		},
		{
			desc:         "Positive bounds, value is less than lower bound",
			valueToClamp: -4,
			lower:        0,
			upper:        1,
			want:         0,
		},
		{
			desc:         "Positive bounds, value is greater than upper bound",
			valueToClamp: 4,
			lower:        0,
			upper:        2,
			want:         2,
		},
		{
			desc:         "Incorrect bounds, lower > upper",
			valueToClamp: 4,
			lower:        5,
			upper:        2,
			want:         0,
			wantErr:      true,
		},
	} {
		got, err := ClampFloat64(tc.valueToClamp, tc.lower, tc.upper)
		if (err != nil) != tc.wantErr {
			t.Errorf("With %s, got=%v error, wantErr=%t", tc.desc, err, tc.wantErr)
		}

		if !approxEqual(got, tc.want) {
			t.Errorf("ClampFloat64: when %s got %v, want %v", tc.desc, got, tc.want)
		}
	}
}

func TestClampInt64(t *testing.T) {
	for _, tc := range []struct {
		desc         string
		valueToClamp int64
		lower        int64
		upper        int64
		want         int64
		wantErr      bool
	}{
		{
			desc:         "Equal bounds, value is equal to bound",
			valueToClamp: 1,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Equal bounds, value is less than bound",
			valueToClamp: -1,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Equal bounds, value is greater than bound",
			valueToClamp: 2,
			lower:        1,
			upper:        1,
			want:         1,
		},
		{
			desc:         "Negative bounds, value is inside bounds",
			valueToClamp: -2,
			lower:        -3,
			upper:        -1,
			want:         -2,
		},
		{
			desc:         "Negative bounds, value is equal to upper bound",
			valueToClamp: -1,
			lower:        -3,
			upper:        -1,
			want:         -1,
		},
		{
			desc:         "Negative bounds, value is equal to lower bound",
			valueToClamp: -3,
			lower:        -3,
			upper:        -1,
			want:         -3,
		},
		{
			desc:         "Negative bounds, value is less than lower bound",
			valueToClamp: -4,
			lower:        -3,
			upper:        -1,
			want:         -3,
		},
		{
			desc:         "Negative bounds, value is greater than upper bound",
			valueToClamp: 0,
			lower:        -3,
			upper:        -1,
			want:         -1,
		},
		{
			desc:         "Positive bounds, value is inside bounds",
			valueToClamp: 2,
			lower:        0,
			upper:        3,
			want:         2,
		},
		{
			desc:         "Positive bounds, value is equal to upper bound",
			valueToClamp: 2,
			lower:        0,
			upper:        2,
			want:         2,
		},
		{
			desc:         "Positive bounds, value is equal to lower bound",
			valueToClamp: 0,
			lower:        0,
			upper:        2,
			want:         0,
		},
		{
			desc:         "Positive bounds, value is less than lower bound",
			valueToClamp: -4,
			lower:        0,
			upper:        1,
			want:         0,
		},
		{
			desc:         "Positive bounds, value is greater than upper bound",
			valueToClamp: 4,
			lower:        0,
			upper:        2,
			want:         2,
		},
		{
			desc:         "Incorrect bounds, lower > upper",
			valueToClamp: 4,
			lower:        5,
			upper:        2,
			want:         0,
			wantErr:      true,
		},
	} {
		got, err := ClampInt64(tc.valueToClamp, tc.lower, tc.upper)
		if (err != nil) != tc.wantErr {
			t.Errorf("With %s, got=%v error, wantErr=%t", tc.desc, err, tc.wantErr)
		}
		if got != tc.want {
			t.Errorf("ClampFloat64: when %s got %v, want %v", tc.desc, got, tc.want)
		}
	}
}

func TestMeetsInt64Threshold(t *testing.T) {
	belowMinInt64 := math.Nextafter(float64(math.MinInt64), math.Inf(-1))
	largestBelowMaxInt64 := math.Nextafter(float64(math.MaxInt64), 0)

	tests := []struct {
		name               string
		result             int64
		threshold          float64
		preThresholdOffset int64
		want               bool
	}{
		{name: "fractional_4_9_dropped", result: 5, threshold: 4.9, want: false},
		{name: "fractional_4_9_kept", result: 6, threshold: 4.9, want: true},
		{name: "exact_half_dropped", result: 0, threshold: 0.5, want: false},
		{name: "exact_half_kept", result: 1, threshold: 0.5, want: true},
		{name: "half_plus_ulp_dropped", result: 1, threshold: 0.5 + math.Exp2(-53), want: false},
		{name: "half_plus_ulp_kept", result: 2, threshold: 0.5 + math.Exp2(-53), want: true},
		{name: "neg_half_plus_ulp_dropped", result: 0, threshold: -0.5 + math.Exp2(-53), want: false},
		{name: "neg_half_plus_ulp_kept", result: 1, threshold: -0.5 + math.Exp2(-53), want: true},
		{name: "pow52_even_dropped", result: 1 << 52, threshold: 1 << 52, want: false},
		{name: "pow52_even_kept", result: (1 << 52) + 1, threshold: 1 << 52, want: true},
		{name: "pow53_dropped", result: 1 << 53, threshold: 1 << 53, want: false},
		{name: "pow53_kept", result: (1 << 53) + 1, threshold: 1 << 53, want: true},
		{name: "max_int64_overflow_dropped", result: math.MaxInt64, threshold: float64(math.MaxInt64), want: false},
		{name: "pos_inf_dropped", result: math.MaxInt64, threshold: math.Inf(1), want: false},
		{name: "nan_fails_closed", result: math.MaxInt64, threshold: math.NaN(), want: false},
		{name: "prethreshold_overflow_dropped", result: math.MaxInt64, threshold: largestBelowMaxInt64, preThresholdOffset: 1023, want: false},
		{name: "prethreshold_max_boundary_kept", result: math.MaxInt64, threshold: largestBelowMaxInt64, preThresholdOffset: 1022, want: true},
		{name: "neg_inf_kept", result: math.MinInt64, threshold: math.Inf(-1), preThresholdOffset: math.MaxInt64, want: true},
		{name: "below_min_int64_large_prethreshold_dropped", result: math.MinInt64 + 1, threshold: belowMinInt64, preThresholdOffset: 2049, want: false},
		{name: "below_min_int64_large_prethreshold_kept", result: math.MinInt64 + 2, threshold: belowMinInt64, preThresholdOffset: 2049, want: true},
		{name: "below_min_int64_negative_offset_kept", result: math.MinInt64, threshold: belowMinInt64, preThresholdOffset: 2046, want: true},
		{name: "below_min_int64_max_prethreshold_dropped", result: -2049, threshold: belowMinInt64, preThresholdOffset: math.MaxInt64, want: false},
		{name: "below_min_int64_max_prethreshold_kept", result: -2048, threshold: belowMinInt64, preThresholdOffset: math.MaxInt64, want: true},
		{name: "neg_two_pow64_max_prethreshold_kept", result: math.MinInt64, threshold: 2 * float64(math.MinInt64), preThresholdOffset: math.MaxInt64, want: true},
		{name: "above_neg_two_pow64_max_prethreshold_dropped", result: math.MinInt64 + 2047, threshold: math.Nextafter(2*float64(math.MinInt64), 0), preThresholdOffset: math.MaxInt64, want: false},
		{name: "above_neg_two_pow64_max_prethreshold_kept", result: math.MinInt64 + 2048, threshold: math.Nextafter(2*float64(math.MinInt64), 0), preThresholdOffset: math.MaxInt64, want: true},
		{name: "negative_prethreshold_offset_fails_closed", result: 10, threshold: 1, preThresholdOffset: -1, want: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := meetsInt64Threshold(tc.result, tc.threshold, tc.preThresholdOffset); got != tc.want {
				t.Errorf("meetsInt64Threshold(%d, %g, %d) = %t, want %t", tc.result, tc.threshold, tc.preThresholdOffset, got, tc.want)
			}
		})
	}
}

// Regression test verifying that integer-rounded real noise (Laplace and Gaussian)
// respects thresholdDelta across Count, BoundedSumInt64, and PreAggSelectPartition
// (with MaxPartitionsContributed > 3). Parameters are chosen so that the unadjusted
// ceil(threshold) exceeds thresholdDelta by >6 standard deviations while the
// adjusted ceil(threshold + 0.5) sits >10 standard deviations below thresholdDelta.
func TestThresholdingRespectsDeltaWithRealNoise(t *testing.T) {
	t.Run("Laplace_CountPreThresholdedResult", func(t *testing.T) {
		const (
			trials         = 20000
			epsilon        = 5.0
			thresholdDelta = 0.0034
		)
		kept := 0
		for i := 0; i < trials; i++ {
			c, err := NewCount(&CountOptions{
				Epsilon:                  epsilon,
				MaxPartitionsContributed: 1,
				Noise:                    noise.Laplace(),
			})
			if err != nil {
				t.Fatalf("NewCount() failed: %v", err)
			}
			if err := c.Increment(); err != nil {
				t.Fatalf("Increment() failed: %v", err)
			}
			res, err := c.PreThresholdedResult(1, thresholdDelta)
			if err != nil {
				t.Fatalf("PreThresholdedResult() failed: %v", err)
			}
			if res != nil {
				kept++
			}
		}
		if rate := float64(kept) / trials; rate > thresholdDelta {
			t.Errorf("empirical keep rate = %.5f (%d/%d), exceeds thresholdDelta = %.4f", rate, kept, trials, thresholdDelta)
		}
	})

	t.Run("Gaussian_CountThresholdedResult", func(t *testing.T) {
		const (
			trials         = 10000
			epsilon        = 5.0
			noiseDelta     = 0.005
			thresholdDelta = 0.003
		)
		kept := 0
		for i := 0; i < trials; i++ {
			c, err := NewCount(&CountOptions{
				Epsilon:                  epsilon,
				Delta:                    noiseDelta,
				MaxPartitionsContributed: 1,
				Noise:                    noise.Gaussian(),
			})
			if err != nil {
				t.Fatalf("NewCount() failed: %v", err)
			}
			if err := c.Increment(); err != nil {
				t.Fatalf("Increment() failed: %v", err)
			}
			res, err := c.ThresholdedResult(thresholdDelta)
			if err != nil {
				t.Fatalf("ThresholdedResult() failed: %v", err)
			}
			if res != nil {
				kept++
			}
		}
		if rate := float64(kept) / trials; rate > thresholdDelta {
			t.Errorf("empirical keep rate = %.5f (%d/%d), exceeds thresholdDelta = %.4f", rate, kept, trials, thresholdDelta)
		}
	})

	t.Run("Gaussian_PreAggSelectPartition_L0GreaterThan3", func(t *testing.T) {
		const (
			users                    = 5000
			maxPartitionsContributed = 4
			epsilon                  = 5.0
			totalDelta               = 0.0268 // split equally: noiseDelta = thresholdDelta = 0.0134
			thresholdDelta           = totalDelta / 2
		)
		usersWithReleasedPartition := 0
		for u := 0; u < users; u++ {
			releasedAny := false
			for p := 0; p < maxPartitionsContributed; p++ {
				sp, err := NewPreAggSelectPartition(&PreAggSelectPartitionOptions{
					Epsilon:                  epsilon,
					Delta:                    totalDelta,
					MaxPartitionsContributed: maxPartitionsContributed,
				})
				if err != nil {
					t.Fatalf("NewPreAggSelectPartition() failed: %v", err)
				}
				if err := sp.Increment(); err != nil {
					t.Fatalf("Increment() failed: %v", err)
				}
				keep, err := sp.ShouldKeepPartition()
				if err != nil {
					t.Fatalf("ShouldKeepPartition() failed: %v", err)
				}
				if keep {
					releasedAny = true
				}
			}
			if releasedAny {
				usersWithReleasedPartition++
			}
		}
		if rate := float64(usersWithReleasedPartition) / users; rate > thresholdDelta {
			t.Errorf("empirical user release rate = %.5f (%d/%d), exceeds thresholdDelta = %.4f", rate, usersWithReleasedPartition, users, thresholdDelta)
		}
	})

	t.Run("Laplace_BoundedSumInt64ThresholdedResult", func(t *testing.T) {
		const (
			trials         = 20000
			epsilon        = 5.0
			thresholdDelta = 0.0034
		)
		kept := 0
		for i := 0; i < trials; i++ {
			bs, err := NewBoundedSumInt64(&BoundedSumInt64Options{
				Epsilon:                  epsilon,
				MaxPartitionsContributed: 1,
				Lower:                    0,
				Upper:                    1,
				Noise:                    noise.Laplace(),
			})
			if err != nil {
				t.Fatalf("NewBoundedSumInt64() failed: %v", err)
			}
			if err := bs.Add(1); err != nil {
				t.Fatalf("Add() failed: %v", err)
			}
			res, err := bs.ThresholdedResult(thresholdDelta)
			if err != nil {
				t.Fatalf("ThresholdedResult() failed: %v", err)
			}
			if res != nil {
				kept++
			}
		}
		if rate := float64(kept) / trials; rate > thresholdDelta {
			t.Errorf("empirical keep rate = %.5f (%d/%d), exceeds thresholdDelta = %.4f", rate, kept, trials, thresholdDelta)
		}
	})
}
