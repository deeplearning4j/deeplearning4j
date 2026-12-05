/* ******************************************************************************
 *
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

#include <array/DataTypeUtils.h>
#include <graph/reference/LeafDisplacement.h>
#include <system/common.h>

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// The scope the calling thread is inside, or null. Thread-local so a scope on
// one thread is invisible to every other thread and to every later call.
thread_local LeafDisplacementScope* g_activeLeafDisplacement = nullptr;

// `value` moved |steps| lattice steps toward +infinity (steps > 0) or
// -infinity (steps < 0). Stops at the last normal value rather than stepping
// into infinity, zero or a subnormal; a value that is not normal is returned
// unchanged.
template <typename T>
T movedAcrossLattice(T value, int steps) {
  if (!std::isnormal(value)) return value;
  const T toward = steps > 0 ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity();
  const int count = steps > 0 ? steps : -steps;
  for (int step = 0; step < count; ++step) {
    const T next = std::nextafter(value, toward);
    if (!std::isnormal(next)) break;
    value = next;
  }
  return value;
}

}  // namespace

LeafDisplacementScope::LeafDisplacementScope(const ExprNode* base, size_t count, std::vector<int> steps)
    : base_(base), count_(count), steps_(std::move(steps)), hit_(count, 0), previous_(g_activeLeafDisplacement) {
  if (steps_.size() != count_) THROW_EXCEPTION("LeafDisplacementScope: steps must hold one entry per scoped node");
  g_activeLeafDisplacement = this;
}

LeafDisplacementScope::~LeafDisplacementScope() { g_activeLeafDisplacement = previous_; }

RefValue LeafDisplacementScope::displace(RefValue result, const ExprNode& node, DataType compute) {
  // std::less orders unrelated pointers totally, so a node of some other graph
  // is rejected here without ever forming a cross-array difference.
  const std::less<const ExprNode*> before;
  const ExprNode* address = &node;
  if (before(address, base_) || !before(address, base_ + count_)) return result;
  const size_t slot = static_cast<size_t>(address - base_);
  hit_[slot] = 1;
  const int steps = steps_[slot];
  if (steps == 0) return result;
  if (compute != DataType::FLOAT32 && compute != DataType::DOUBLE)
    THROW_EXCEPTION((std::string("LeafDisplacementScope: a libm leaf computes in FLOAT32 or DOUBLE, got ") +
                     DataTypeUtils::asString(compute))
                        .c_str());
  if (result.type != compute)
    THROW_EXCEPTION("LeafDisplacementScope: the leaf's result is not held in the lane's compute type");
  // An element that is not a finite normal value keeps its exact bits: the
  // exact special-value rules, not a tolerance, judge a NaN, an infinity, a
  // zero or a subnormal.
  for (uint64_t& element : result.bits) {
    const double decoded = refDecodeFloat(element, compute);
    if (compute == DataType::FLOAT32) {
      const float value = static_cast<float>(decoded);
      if (!std::isnormal(value)) continue;
      element = refEncodeFloat(static_cast<double>(movedAcrossLattice<float>(value, steps)), compute);
    } else {
      if (!std::isnormal(decoded)) continue;
      element = refEncodeFloat(movedAcrossLattice<double>(decoded, steps), compute);
    }
  }
  return result;
}

RefValue displaceDeclaredLeaf(RefValue result, const ExprNode& node, DataType compute) {
  LeafDisplacementScope* scope = g_activeLeafDisplacement;
  if (scope == nullptr) return result;
  return scope->displace(std::move(result), node, compute);
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
