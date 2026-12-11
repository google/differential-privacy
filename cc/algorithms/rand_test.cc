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
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

namespace differential_privacy {
namespace {
const int sample_size = 1000000;
const double tolerance = 0.01;

// This test asserts the mean and variance of the samples.
class RandTest : public ::testing::Test {
 public:
  template <typename T>
  static void MeanAndVar(T (*rng)(), double* mean, double* var) {
    std::vector<T> samples(sample_size);
    for (int i = 0; i < sample_size; i++) {
      samples[i] = rng();
    }
    *mean = std::accumulate(samples.begin(), samples.end(), 0.0) / sample_size;
    *var = std::accumulate(samples.begin(), samples.end(), 0.0,
                           [mean](double x, double y) {
                             return x + std::pow(y - *mean, 2);
                           }) /
           (sample_size - 1);
  }

  template <typename T>
  static void RunTest(T (*rng)(), double expected_mean, double expected_var) {
    double mean, var;
    MeanAndVar(rng, &mean, &var);
    // Assert relative difference between sampled mean/variance and actual
    // mean/variance is smaller than epsilon_.
    EXPECT_LT(std::fabs(mean - expected_mean), tolerance * expected_mean);
    EXPECT_LT(std::fabs(var - expected_var), tolerance * expected_var);
  }
};

TEST_F(RandTest, UniformDouble) {
  RunTest(UniformDouble, /*expected_mean=*/0.5, /*expected_var=*/1.0 / 12.0);
}

TEST_F(RandTest, Geometric) {
  RunTest(Geometric, /*expected_mean=*/2, /*expected_var=*/2);
}

#if defined(__unix__) || defined(__APPLE__)
TEST(SecureURBGTest, ForkedProcessesDrawDifferentValues) {
  // Fill the buffer, so that the child process gets a copy of unused bytes.
  SecureURBG::GetInstance()();

  int fds[2];
  ASSERT_EQ(pipe(fds), 0);
  const pid_t pid = fork();
  ASSERT_NE(pid, -1);
  if (pid == 0) {
    const uint64_t value = SecureURBG::GetInstance()();
    const bool ok = write(fds[1], &value, sizeof(value)) == sizeof(value);
    _exit(ok ? 0 : 1);
  }
  const uint64_t parent_value = SecureURBG::GetInstance()();

  int status;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  uint64_t child_value;
  ASSERT_EQ(read(fds[0], &child_value, sizeof(child_value)),
            sizeof(child_value));
  close(fds[0]);
  close(fds[1]);

  EXPECT_NE(parent_value, child_value);
}
#endif

}  // namespace
}  // namespace differential_privacy
