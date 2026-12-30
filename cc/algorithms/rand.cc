//
// Copyright 2019 Google LLC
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

#include "algorithms/rand.h"

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "openssl/rand.h"

namespace differential_privacy {
namespace {
// We usually expect DBL_MANT_DIG to be 53.
static_assert(DBL_MANT_DIG < 64,
              "Double mantissa must have less than 64 bits.");
static_assert(sizeof(double) == sizeof(uint64_t) &&
                  std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::radix == 2,
              "double representation is not IEEE 754 binary64.");
const constexpr int kMantDigits = DBL_MANT_DIG - 1;
const constexpr uint64_t kMantissaMask = (uint64_t{1} << kMantDigits) - 1ULL;

constexpr size_t kThreadLocalBufferSize = 16384;

// Number of forks between the original process and this one. A forked child gets
// a copy of the parent's buffer, so it must not use the bytes left in it:
// otherwise both processes would add the same noise.
std::atomic<uint64_t> fork_count{0};

void RegisterForkHandler() {
#if defined(__unix__) || defined(__APPLE__)
  static const int zero_on_success = pthread_atfork(
      /*prepare=*/nullptr, /*parent=*/nullptr, /*child=*/[] {
        fork_count.fetch_add(1, std::memory_order_relaxed);
      });
  CHECK(zero_on_success == 0)
      << "pthread_atfork is expected to return 0 on success, but returned "
      << zero_on_success;
#endif
}

class RandomByteBuffer {
 public:
  explicit RandomByteBuffer(size_t buffer_size)
      : current_index_(buffer_size), buffer_(buffer_size) {
    CHECK_GE(buffer_size, sizeof(SecureURBG::result_type));
    RegisterForkHandler();
  }

  RandomByteBuffer(const RandomByteBuffer&) = delete;
  RandomByteBuffer& operator=(const RandomByteBuffer&) = delete;

  SecureURBG::result_type Next() {
    if (current_index_ + sizeof(SecureURBG::result_type) > buffer_.size() ||
        fork_count_ != fork_count.load(std::memory_order_relaxed)) {
      RefreshBuffer();
    }
    size_t old_index = current_index_;
    current_index_ += sizeof(SecureURBG::result_type);
    SecureURBG::result_type result;
    std::memcpy(&result, buffer_.data() + old_index,
                sizeof(SecureURBG::result_type));
    return result;
  }

 private:
  void RefreshBuffer() {
    const int one_on_success = RAND_bytes(buffer_.data(), buffer_.size());
    CHECK(one_on_success == 1)
        << "Error during buffer refresh: OpenSSL's RAND_byte is expected to "
           "return 1 on success, but returned "
        << one_on_success;
    current_index_ = 0;
    fork_count_ = fork_count.load(std::memory_order_relaxed);
  }

  // The current index in the cache.
  size_t current_index_;
  // The value of fork_count when the buffer was last refreshed.
  uint64_t fork_count_ = 0;
  std::vector<uint8_t> buffer_;
};
}  // namespace

double UniformDouble() {
  uint64_t uint_64_number = SecureURBG::GetInstance()();
  // A random integer of Uniform[0, 2^kMantDigits).
  uint64_t i = uint_64_number & kMantissaMask;

  // Instead of throwing the leading 12 bits away, we use them to create
  // geometric random number.
  uint64_t j = uint_64_number >> kMantDigits;

  // exponent is the number of leading zeros in the first 11 bits plus one.
  uint64_t exponent = absl::countl_zero(j) - kMantDigits + 1;

  // Extra geometric sampling is needed only when the leading 11 bits are all 0.
  if (j == 0) {
    exponent += Geometric() - 1;
  }

  j = (uint64_t{1023} - exponent) << kMantDigits;
  if (ABSL_PREDICT_FALSE(exponent >= 1023)) {
    // Denormalized value. Extremely improbable.
    j = 0;
  }
  // Addition instead of bitwise or since the carry overflow increments the
  // floating point exponent, which is exactly what we want.
  i += j;
  double r;
  std::memcpy(&r, &i, sizeof(r));
  return r;
}

uint64_t Geometric() {
  uint64_t result = 1;
  uint64_t r = 0;
  while (r == 0 && result < 1023) {
    r = SecureURBG::GetInstance()();
    result += absl::countl_zero(r);
  }
  return result;
}

SecureURBG& SecureURBG::GetInstance() {
  static SecureURBG instance;
  return instance;
}

SecureURBG::result_type SecureURBG::operator()() {
  thread_local RandomByteBuffer buffer(kThreadLocalBufferSize);
  return buffer.Next();
}
}  // namespace differential_privacy
