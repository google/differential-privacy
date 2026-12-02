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

#ifndef DIFFERENTIAL_PRIVACY_ALGORITHMS_RAND_H_
#define DIFFERENTIAL_PRIVACY_ALGORITHMS_RAND_H_

#include <cstdint>
#include <limits>

namespace differential_privacy {

// Generates a double-valued random number of Uniform[0, 1). This has the same
// distribution as generating a uniform real r in (0, 1) and then returning the
// largest double value less than or equal to r.
double UniformDouble();

// geometric returns a number randomly picked from a geometric distribution of
// parameter 0.5. Will not exceed 1025.
uint64_t Geometric();

// Cryptographically secure uniform random bit generator.
// SecureURBG is a stateless, thread-safe singleton backed by a per-thread
// random byte buffer, so references returned by GetInstance() may be safely
// shared across threads and fibers.
class SecureURBG {
 public:
  using result_type = uint64_t;
  static SecureURBG& GetInstance();

  SecureURBG(const SecureURBG&) = delete;
  SecureURBG& operator=(const SecureURBG&) = delete;

  static constexpr result_type(min)() {
    return (std::numeric_limits<result_type>::min)();
  }
  static constexpr result_type(max)() {
    return (std::numeric_limits<result_type>::max)();
  }
  result_type operator()();

 private:
  constexpr SecureURBG() = default;
  ~SecureURBG() = default;
};
}  // namespace differential_privacy

#endif  // DIFFERENTIAL_PRIVACY_ALGORITHMS_RAND_H_
