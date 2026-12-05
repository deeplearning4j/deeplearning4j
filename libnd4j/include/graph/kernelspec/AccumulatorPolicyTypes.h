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
#ifndef LIBND4J_ACCUMULATOR_POLICY_TYPES_H
#define LIBND4J_ACCUMULATOR_POLICY_TYPES_H

#include <array/DataType.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <type_traits>

namespace sd {
namespace kernelspec {

// FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32 (MatmulContract.h), stated once for runtime and
// compile-time callers: DOUBLE when a storage is DOUBLE, FLOAT32 for every other storage.
// floatAccumulatorOf's DOUBLE_OR_FLOAT32 case returns doubleOrFloat32Accumulator, and every kernel
// that names this accumulator as a C++ type uses DoubleOrFloat32AccT, so the two cannot disagree.
// The policy's codomain is exactly SD_NATIVE_FLOAT_TYPES (types.h): a launch that dispatches on the
// resolved accumulator selects over that list.
constexpr DataType doubleOrFloat32Accumulator(DataType storage) {
  return storage == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
}

// The accumulator of a computation reading every storage in `storages`: DOUBLE when any of them
// resolves to DOUBLE, FLOAT32 otherwise.
inline DataType doubleOrFloat32Accumulator(std::initializer_list<DataType> storages) {
  for (DataType storage : storages)
    if (doubleOrFloat32Accumulator(storage) == DataType::DOUBLE) return DataType::DOUBLE;
  return DataType::FLOAT32;
}

// Compile-time form over the C++ storage types a kernel is instantiated for.
template <typename... Ts>
struct DoubleOrFloat32Accumulator {
  using type = float;
};

template <typename T, typename... Rest>
struct DoubleOrFloat32Accumulator<T, Rest...> {
  using type = typename std::conditional<std::is_same<typename std::remove_cv<T>::type, double>::value, double,
                                         typename DoubleOrFloat32Accumulator<Rest...>::type>::type;
};

template <typename... Ts>
using DoubleOrFloat32AccT = typename DoubleOrFloat32Accumulator<Ts...>::type;

// FloatAccumulatorPolicy::EXACT_DOUBLE_OR_FLOAT32 (MatmulContract.h), stated once for runtime and
// compile-time callers: the narrower native float type that holds every value of the storage exactly.
// DOUBLE for DOUBLE and for the integers wider than FLOAT32's 24-bit significand (INT32, UINT32, INT64,
// UINT64: a position or index past 2^24 would round on conversion to float), FLOAT32 for every other
// storage (HALF, BFLOAT16, FLOAT32, the FP8 formats, BOOL and the 8/16-bit integers convert exactly). For a
// computation that converts integer operand values into its float arithmetic, DOUBLE_OR_FLOAT32 would
// round those values before the first operation. Codomain exactly SD_NATIVE_FLOAT_TYPES (types.h).
constexpr DataType exactDoubleOrFloat32Accumulator(DataType storage) {
  return storage == DataType::DOUBLE || storage == DataType::INT32 || storage == DataType::UINT32 ||
                 storage == DataType::INT64 || storage == DataType::UINT64
             ? DataType::DOUBLE
             : DataType::FLOAT32;
}

// The accumulator of a computation reading every storage in `storages`: DOUBLE when any of them
// resolves to DOUBLE, FLOAT32 otherwise.
inline DataType exactDoubleOrFloat32Accumulator(std::initializer_list<DataType> storages) {
  for (DataType storage : storages)
    if (exactDoubleOrFloat32Accumulator(storage) == DataType::DOUBLE) return DataType::DOUBLE;
  return DataType::FLOAT32;
}

// Compile-time form: a C++ storage type float cannot hold exactly is double itself or an integral
// type with more value digits than float's significand.
template <typename T>
struct HeldExactlyInFloat32 {
  using Bare = typename std::remove_cv<T>::type;
  static constexpr bool value =
      !std::is_same<Bare, double>::value &&
      !(std::is_integral<Bare>::value && std::numeric_limits<Bare>::digits > std::numeric_limits<float>::digits);
};

template <typename... Ts>
struct ExactDoubleOrFloat32Accumulator {
  using type = float;
};

template <typename T, typename... Rest>
struct ExactDoubleOrFloat32Accumulator<T, Rest...> {
  using type = typename std::conditional<!HeldExactlyInFloat32<T>::value, double,
                                         typename ExactDoubleOrFloat32Accumulator<Rest...>::type>::type;
};

template <typename... Ts>
using ExactDoubleOrFloat32AccT = typename ExactDoubleOrFloat32Accumulator<Ts...>::type;

// The two forms agree on the C++ type of every integer storage (types.h: INT8 int8_t, INT16 int16_t,
// INT32 int32_t, INT64 LongType, and their unsigned counterparts).
static_assert(std::is_same<ExactDoubleOrFloat32AccT<int8_t, uint8_t, int16_t, uint16_t, bool>, float>::value,
              "8/16-bit integers and BOOL are held exactly in FLOAT32");
static_assert(std::is_same<ExactDoubleOrFloat32AccT<int32_t>, double>::value &&
                  std::is_same<ExactDoubleOrFloat32AccT<uint32_t>, double>::value &&
                  std::is_same<ExactDoubleOrFloat32AccT<long long>, double>::value &&
                  std::is_same<ExactDoubleOrFloat32AccT<unsigned long long>, double>::value,
              "32/64-bit integers need DOUBLE, as exactDoubleOrFloat32Accumulator states");
static_assert(exactDoubleOrFloat32Accumulator(DataType::INT32) == DataType::DOUBLE &&
                  exactDoubleOrFloat32Accumulator(DataType::UINT64) == DataType::DOUBLE &&
                  exactDoubleOrFloat32Accumulator(DataType::INT16) == DataType::FLOAT32 &&
                  exactDoubleOrFloat32Accumulator(DataType::HALF) == DataType::FLOAT32,
              "runtime form of EXACT_DOUBLE_OR_FLOAT32");

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_ACCUMULATOR_POLICY_TYPES_H
