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

//
// @author raver119@gmail.com
//
#include <array/ConstantDescriptor.h>
#include <array/DataTypeUtils.h>
#include <helpers/ModularHasher.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace sd {
namespace {
// ModularHasher hashes double object representations, not numerical values.
// Use the same key identity for NaN payloads and the two signed zeros.
uint64_t constantValueBits(const double &value) {
  static_assert(sizeof(double) == sizeof(uint64_t), "ConstantDescriptor requires 64-bit doubles");
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
}  // namespace

ConstantDescriptor::ConstantDescriptor(double *values, int length) {
  for (int e = 0; e < length; e++) _floatValues.emplace_back(values[e]);
}

ConstantDescriptor::ConstantDescriptor(LongType const *values, int length) {
  for (int e = 0; e < length; e++) _integerValues.emplace_back(values[e]);
}

ConstantDescriptor::ConstantDescriptor(std::initializer_list<double> values) { _floatValues = values; }

ConstantDescriptor::ConstantDescriptor(std::vector<LongType> &values) { _integerValues = values; }

ConstantDescriptor::ConstantDescriptor(std::vector<double> &values) { _floatValues = values; }

// equal to operator
bool ConstantDescriptor::operator==(const ConstantDescriptor &other) const {
  if (_integerValues != other._integerValues || _floatValues.size() != other._floatValues.size()) return false;
  for (std::size_t e = 0; e < _floatValues.size(); ++e) {
    if (constantValueBits(_floatValues[e]) != constantValueBits(other._floatValues[e])) return false;
  }
  return true;
}

// less than operator
bool ConstantDescriptor::operator<(const ConstantDescriptor &other) const {
  // Lexicographic bit ordering is a strict order even for NaNs. Cache-key
  // equivalence must be identical for ordered and unordered map implementations.
  for (std::size_t e = 0; e < _floatValues.size() && e < other._floatValues.size(); ++e) {
    const auto left = constantValueBits(_floatValues[e]);
    const auto right = constantValueBits(other._floatValues[e]);
    if (left != right) return left < right;
  }
  if (_floatValues.size() != other._floatValues.size()) return _floatValues.size() < other._floatValues.size();
  return _integerValues < other._integerValues;
}

bool ConstantDescriptor::isInteger() const { return !_integerValues.empty(); }

bool ConstantDescriptor::isFloat() const { return !_floatValues.empty(); }

const std::vector<LongType> &ConstantDescriptor::integerValues() const { return _integerValues; }

const std::vector<double> &ConstantDescriptor::floatValues() const { return _floatValues; }

LongType ConstantDescriptor::length() const {
  return isInteger() ? _integerValues.size() : isFloat() ? _floatValues.size() : 0L;
}
}  // namespace sd

namespace std {
size_t hash<sd::ConstantDescriptor>::operator()(const sd::ConstantDescriptor &k) const {
  uint64_t hash = sd::helpers::detail::ModularHasher::hash_scalar(k.isInteger());

  // Hash the appropriate vector based on type
  if (k.isInteger()) {
    hash = sd::helpers::detail::ModularHasher::hash_vector(k.integerValues(), hash);
  } else {
    hash = sd::helpers::detail::ModularHasher::hash_vector(k.floatValues(), hash);
  }

  return hash;

}
}  // namespace std
