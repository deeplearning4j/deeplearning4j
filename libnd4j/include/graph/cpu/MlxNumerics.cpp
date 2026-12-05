/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxNumerics.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <mlx/mlx.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <string>

namespace mx = mlx::core;

namespace sd {
namespace graph {
namespace mlxnumerics {

namespace {

// MLX's one numeric process knob (mlx/utils.h env::enable_tf32: get_var("MLX_ENABLE_TF32", 1), parsed with atoi and
// cached in a function-local static at the first float32 GEMM evaluation).
constexpr const char* kTf32Variable = "MLX_ENABLE_TF32";

// The float32 matmul that proves what the process holds. left = 1 + 2^-12 and right = 1, both [E, E] with E = 128:
// every prefix sum m * (1 + 2^-12), m <= E, has at most 20 significant bits, so any correct float32 GEMM (any
// summation order, with or without FMA) returns exactly E * (1 + 2^-12) = 128 + 2^-5. A GEMM that reads its operands
// at TF32 (10 explicit mantissa bits; 2^-12 is below half of the 2^-10 spacing at 1.0, so both truncation and
// rounding give 1.0) returns exactly E.
constexpr mx::ShapeElem kProbeExtent = 128;
constexpr float kProbeLeft = 1.000244140625f;
constexpr float kProbeRight = 1.0f;
constexpr float kProbeExact = 128.03125f;
constexpr float kProbeTf32 = 128.0f;

std::mutex stateMutex;
std::atomic<bool> ready{false};
// Written under stateMutex before `ready` is published, read after `ready` is seen.
bool optionAtLatch = false;
bool tf32AtLatch = false;
std::string latchedDescription;
// Set when the probe finds a reduced-precision float32 contraction: the process may be running TF32 and cannot be repaired.
std::string permanentFailure;

[[noreturn]] void raise(const std::string& message) {
  safeSetErrorContext(1, message.c_str());
  throw NumericsError(message);
}

std::string deviceLabel(const mx::Stream& stream) {
  return std::string(stream.device.type == mx::Device::cpu ? "cpu" : "gpu") + ":" + std::to_string(stream.device.index);
}

const char* boolText(bool value) { return value ? "true" : "false"; }

// Sets `name` only when the process environment has no such variable; never replaces a value the user supplied.
bool setVariableIfAbsent(const char* name, const char* value) {
#if defined(_WIN32)
  return _putenv_s(name, value) == 0;
#else
  return ::setenv(name, value, 0) == 0;
#endif
}

// The empty string when every element of `stream`'s float32 matmul of the probe operands is exactly kProbeExact,
// otherwise what the first differing element held.
std::string probeFloat32Matmul(const mx::Stream& stream) {
  const mx::Shape shape{kProbeExtent, kProbeExtent};
  const mx::array left = mx::full(shape, kProbeLeft, mx::float32, stream);
  const mx::array right = mx::full(shape, kProbeRight, mx::float32, stream);
  mx::array product = mx::matmul(left, right, stream);
  mx::eval(product);
  const float* values = product.data<float>();
  const size_t count = static_cast<size_t>(kProbeExtent) * static_cast<size_t>(kProbeExtent);
  for (size_t i = 0; i < count; ++i) {
    if (values[i] == kProbeExact) continue;
    return "element " + std::to_string(i) + " is " + std::to_string(values[i]);
  }
  return std::string();
}

// The first call: decides the variable MLX will read, then proves the process holds the requested reading.
void configure(const mx::Stream& stream, bool requested) {
  const char* present = std::getenv(kTf32Variable);
  bool tf32 = requested;
  std::string source;
  if (present == nullptr) {
    const char* value = requested ? "1" : "0";
    if (!setVariableIfAbsent(kTf32Variable, value)) {
      raise(std::string("MLX numerics: setting ") + kTf32Variable + "=" + value + " failed (errno " +
            std::to_string(errno) + "), so MLX would read its own default, TF32 ON");
    }
    source = std::string(kTf32Variable) + "=" + value + " set from mlxTf32Enabled=" + boolText(requested);
  } else {
    // The user's own value stands: it is an explicit statement about MLX, made before MLX read it.
    tf32 = std::atoi(present) != 0;
    if (requested && !tf32) {
      raise(std::string("MLX numerics: mlxTf32Enabled is true (ND4J_MLX_TF32 / Environment.setMlxTf32Enabled) but ") +
            kTf32Variable + "=" + present +
            " is set in the process environment, and MLX reads that variable once. Unset it or make the two agree.");
    }
    source = std::string(kTf32Variable) + "=" + present + " found in the process environment";
  }

  std::string proof;
  if (tf32) {
    proof = "TF32 permitted, float32 matmul probe skipped";
  } else {
    const std::string defect = probeFloat32Matmul(stream);
    if (!defect.empty()) {
      permanentFailure =
          "MLX numerics: TF32 was not requested (mlxTf32Enabled=" + std::string(boolText(requested)) + ", " + source +
          ") but a float32 matmul on " + deviceLabel(stream) + " is not exact float32: " + defect + ", exact float32 is " +
          std::to_string(kProbeExact) + " and the TF32 reading of these operands is " + std::to_string(kProbeTf32) +
          ". MLX reads " + kTf32Variable +
          " once, at its first float32 GEMM, so this process evaluated one before the lane applied the variable (or runs "
          "a reduced-precision float32 GEMM for another reason). Start the process with " +
          kTf32Variable + "=0 and no MLX evaluation ahead of the lane.";
      raise(permanentFailure);
    }
    proof = "float32 matmul probe exact on " + deviceLabel(stream);
  }

  optionAtLatch = requested;
  tf32AtLatch = tf32;
  latchedDescription = std::string("TF32 ") + (tf32 ? "on" : "off") + " (" + source + "); " + proof;
  sd_verbose("MLX numerics: %s\n", latchedDescription.c_str());
}

// MLX holds the value it was latched with. A request that differs from it, and from the option the latch was made
// under, cannot take effect.
void verifyOption(bool requested) {
  if (requested == optionAtLatch || requested == tf32AtLatch) return;
  raise(std::string("MLX numerics: mlxTf32Enabled changed from ") + boolText(optionAtLatch) + " to " +
        boolText(requested) + " after MLX latched " + kTf32Variable + " (" + latchedDescription +
        "). MLX reads it once per process, so the change cannot take effect: set the option before the first MLX use, "
        "or restart the process.");
}

}  // namespace

void ensureConfigured(const mx::Stream& stream) {
  const bool requested = sd::Environment::getInstance().dsp().mlxTf32Enabled();
  if (ready.load(std::memory_order_acquire)) {
    verifyOption(requested);
    return;
  }
  std::lock_guard<std::mutex> lock(stateMutex);
  if (!permanentFailure.empty()) raise(permanentFailure);
  if (ready.load(std::memory_order_acquire)) {
    verifyOption(requested);
    return;
  }
  configure(stream, requested);
  ready.store(true, std::memory_order_release);
}

}  // namespace mlxnumerics
}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
