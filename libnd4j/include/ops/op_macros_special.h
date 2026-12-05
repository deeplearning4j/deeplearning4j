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

#pragma once
#ifndef OP_MACROS_SPECIAL_H_
#define OP_MACROS_SPECIAL_H_

#include "op_types.h"
#include <math/templatemath.h>

namespace simdOps {

// The operand type a reduce3 element op computes in -- the KernelSpec
// signatures' compute rule: a floating X in X itself (NATIVE_FLOAT), an integer
// or BOOL X in the output's aggregate type (OUTPUT_AGGREGATE). A difference of
// two unsigned or narrow signed operands, or an epsilon, never narrows into X.
template <typename X, typename Inter>
using Reduce3OperandType = std::conditional_t<std::is_integral_v<X>, Inter, X>;

// =============================================================================
// SAFE DIVISION OPERATION MACROS
// =============================================================================

/**
 * @brief Declares a safe division operation with proper SIMD handling
 */
#define DECLARE_SAFE_DIVISION_OP(OP_NAME, CONDITION)                                           \
  template <typename X, typename Y, typename Z>                                                \
  class OP_NAME {                                                                              \
   private:                                                                                    \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2) {                                                 \
      return CONDITION ? static_cast<Z>(0) : sd::math::sd_divide<X COMMA Y COMMA Z>(d1, d2);            \
    }                                                                                          \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2, Z* params) {                                      \
      return CONDITION ? static_cast<Z>(0) : sd::math::sd_divide<X COMMA Y COMMA Z>(d1, d2);            \
    }                                                                                          \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1) {                                                       \
      return static_cast<Z>(d1);                                                              \
    }                                                                                          \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y* params) {                                            \
      return params[0] == static_cast<Y>(0) ? static_cast<Z>(0) : sd::math::sd_divide<X COMMA Y COMMA Z>(d1, params[0]); \
    }                                                                                          \
    static SD_HOST_DEVICE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }                                 \
    static SD_HOST_DEVICE Z op_simd(X d1, Y d2, Z* params) { return op_logic(d1, d2, params); }              \
    static SD_HOST_DEVICE Z op_simd(X d1) { return op_logic(d1); }                                           \
    static SD_HOST_DEVICE Z op_simd(X d1, Y* params) { return op_logic(d1, params); }                        \
                                                                                               \
   public:                                                                                     \
    static SD_HOST_DEVICE Z op(X d1, Y d2) {                                                                  \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, d2);                                                              \
      else return op_simd(d1, d2);                                                            \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1, Y d2, Z* params) {                                                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, d2, params);                                                      \
      else return op_simd(d1, d2, params);                                                    \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1) {                                                                        \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1);                                                                  \
      else return op_simd(d1);                                                                \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1, Y* params) {                                                             \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, params);                                                          \
      else return op_simd(d1, params);                                                        \
    }                                                                                          \
    SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(1); }                          \
  };

// =============================================================================
// FLOOR/TRUNCATE DIVISION OPERATION MACROS
// =============================================================================

/**
 * @brief Declares a floor division operation with proper SIMD handling
 */
// The double quotient this macro floors can be +-inf or NaN (a zero divisor)
// or an integer outside Z's range (e.g. INT_MIN / -1 widened through double),
// and a raw static_cast of either into an integer Z is undefined behaviour in
// C++. sd::sd_cast is the project's own saturating float/double -> integer
// conversion (types/saturating_cast.h: NaN -> 0, +-inf/out-of-range -> the
// nearest representable Z bound) and is used here instead, at the one point
// the double domain narrows back to Z, so FloorDiv is defined everywhere the
// int form traps.
#define DECLARE_FLOOR_DIVISION_OP(OP_NAME, FLOOR_FUNC)                                        \
  template <typename X, typename Y, typename Z>                                               \
  class OP_NAME {                                                                             \
   private:                                                                                   \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2) {                                                \
      auto divResult = sd::math::sd_divide<X COMMA Y COMMA double>(d1, d2);                             \
      return sd::sd_cast<double COMMA Z>(sd::math::FLOOR_FUNC<double COMMA double>(divResult));                      \
    }                                                                                         \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2, Z* params) {                                     \
      auto divResult = sd::math::sd_divide<X COMMA Y COMMA double>(d1, d2);                             \
      return sd::sd_cast<double COMMA Z>(sd::math::FLOOR_FUNC<double COMMA double>(divResult));                      \
    }                                                                                         \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1) {                                                      \
      return sd::sd_cast<X COMMA Z>(sd::math::FLOOR_FUNC<X COMMA X>(d1));                                                  \
    }                                                                                         \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y* params) {                                           \
      auto divResult = sd::math::sd_divide<X COMMA Y COMMA double>(d1, params[0]);                      \
      return sd::sd_cast<double COMMA Z>(sd::math::FLOOR_FUNC<double COMMA double>(divResult));                      \
    }                                                                                         \
    static SD_HOST_DEVICE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }                                \
    static SD_HOST_DEVICE Z op_simd(X d1, Y d2, Z* params) { return op_logic(d1, d2, params); }             \
    static SD_HOST_DEVICE Z op_simd(X d1) { return op_logic(d1); }                                          \
    static SD_HOST_DEVICE Z op_simd(X d1, Y* params) { return op_logic(d1, params); }                       \
                                                                                              \
   public:                                                                                    \
    static SD_HOST_DEVICE Z op(X d1, Y d2) {                                                                 \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, d2);                                                             \
      else return op_simd(d1, d2);                                                           \
    }                                                                                         \
    static SD_HOST_DEVICE Z op(X d1, Y d2, Z* params) {                                                      \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, d2, params);                                                     \
      else return op_simd(d1, d2, params);                                                   \
    }                                                                                         \
    static SD_HOST_DEVICE Z op(X d1) {                                                                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1);                                                                 \
      else return op_simd(d1);                                                               \
    }                                                                                         \
    static SD_HOST_DEVICE Z op(X d1, Y* params) {                                                            \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return op_logic(d1, params);                                                         \
      else return op_simd(d1, params);                                                       \
    }                                                                                         \
    SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(1); }                          \
  };

// =============================================================================
// MODULO OPERATION MACROS
// =============================================================================

/**
 * @brief Declares a modulo operation with proper SIMD handling
 */
#define DECLARE_MODULO_OP(OP_NAME, MOD_OPERATION) \
template <typename X, typename Y, typename Z> \
class OP_NAME { \
 public: \
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2) { return MOD_OPERATION; } \
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) { return MOD_OPERATION; } \
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1) { return static_cast<Z>(d1); } \
  SD_OP_DEF static SD_HOST_DEVICE Z op(X d1, Y *params) { return MOD_OPERATION##_PARAMS; } \
  SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(0); } \
};

/**
 * @brief Declares an operation that supports both binary and unary forms with proper SIMD handling
 */
#define DECLARE_MULTI_OP_SIMD_SAFE(OP_NAME, BINARY_OP, BINARY_PARAMS_OP, UNARY_OP, UNARY_PARAMS_OP) \
  template <typename X, typename Z>                                                            \
  class OP_NAME {                                                                              \
   private:                                                                                    \
    SD_HOST_DEVICE SD_INLINE static  Z binary_op_logic(X d1, X d2) {                                          \
      BINARY_OP                                                                                \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Z binary_params_op_logic(X d1, X d2, X* params) {                        \
      BINARY_PARAMS_OP                                                                         \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Z unary_op_logic(X d1) {                                                 \
      UNARY_OP                                                                                 \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Z unary_params_op_logic(X d1, X* params) {                               \
      UNARY_PARAMS_OP                                                                          \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TX> binary_op_simd(TX d1, TX d2) {          \
      return binary_op_logic(d1, d2);                                                         \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TX> binary_op_simd(TX d1, TX d2) {        \
      return binary_op_logic(d1, d2);                                                         \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TX> binary_params_op_simd(TX d1, TX d2, TX* params) { \
      return binary_params_op_logic(d1, d2, params);                                          \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TX> binary_params_op_simd(TX d1, TX d2, TX* params) { \
      return binary_params_op_logic(d1, d2, params);                                          \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TX> unary_op_simd(TX d1) {                  \
      return unary_op_logic(d1);                                                              \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TX> unary_op_simd(TX d1) {                \
      return unary_op_logic(d1);                                                              \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TX> unary_params_op_simd(TX d1, TX* params) { \
      return unary_params_op_logic(d1, params);                                               \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TZ = Z>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TX> unary_params_op_simd(TX d1, TX* params) { \
      return unary_params_op_logic(d1, params);                                               \
    }                                                                                          \
                                                                                               \
   public:                                                                                     \
    no_op_exec_special_bool no_op_exec_special_bool_cuda;                                     \
                                                                                               \
    static SD_HOST_DEVICE Z op(X d1, X d2) {                                                                 \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return binary_op_logic(d1, d2);                                                       \
      else                                                                                     \
        return binary_op_simd(d1, d2);                                                        \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Z op(X d1, X d2, X* params) {                                                      \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return binary_params_op_logic(d1, d2, params);                                        \
      else                                                                                     \
        return binary_params_op_simd(d1, d2, params);                                         \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Z op(X d1) {                                                                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return unary_op_logic(d1);                                                            \
      else                                                                                     \
        return unary_op_simd(d1);                                                             \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Z op(X d1, X* params) {                                                            \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return unary_params_op_logic(d1, params);                                             \
      else                                                                                     \
        return unary_params_op_simd(d1, params);                                              \
    }                                                                                          \
  };

#define DECLARE_BINARY_SIMD_SAFE_OP(OP_NAME, OPERATION)                                             \
  template <typename X, typename Y, typename Z>                                                 \
  class OP_NAME {                                                                               \
   private:                                                                                     \
    SD_HOST_DEVICE SD_INLINE static Z op_logic(X d1, Y d2, Z* params) {                        \
      if constexpr (any_my_string_v<X, Y, Z>) {                                                \
        return static_cast<Z>(d1);  /* For non-arithmetic types, just return cast of first value */ \
      } else {                                                                                  \
        OPERATION                                                                               \
      }                                                                                         \
    }                                                                                           \
                                                                                                \
    template<typename TX = X, typename TY = Y, typename TZ = Z>                                \
    SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TX COMMA TY> op_simd(TX d1, TY d2, TZ* params) { \
      return op_logic(d1, d2, params);                                                         \
    }                                                                                           \
                                                                                                \
    template<typename TX = X, typename TY = Y, typename TZ = Z>                                \
    SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TX COMMA TY> op_simd(TX d1, TY d2, TZ* params) { \
      return op_logic(d1, d2, params);                                                         \
    }                                                                                           \
                                                                                                \
   public:                                                                                      \
    no_op_exec_special no_op_exec_special_cuda;                                                \
                                                                                                \
    static SD_HOST_DEVICE Z op(X d1, Y d2, Z* params) {                                        \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                    \
                    simdOps::is_simd_unsupported_argument_type<Y>::value)                      \
        return op_logic(d1, d2, params);                                                       \
      else                                                                                      \
        return op_simd(d1, d2, params);                                                        \
    }                                                                                           \
  };


/**
 * @brief DECLARE_MIXED_ACCUMULATION_SIMD_SAFE_OP macro
 * Add this to op_macros_reduce.h
 *
 * This macro creates mixed accumulation operations with proper SIMD handling
 * Used for reduce operations that need custom merge/update/postProcess logic
 */
#define DECLARE_MIXED_ACCUMULATION_SIMD_SAFE_OP(OP_NAME, OP_LOGIC, REDUCE_TYPE_VAL, STARTING_VAL, MERGE_OP, UPDATE_OP, POST_PROCESS) \
  template <typename X, typename Z>                                                             \
  class OP_NAME {                                                                               \
   private:                                                                                     \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Z* params) {                                             \
      OP_LOGIC                                                                                  \
    }                                                                                           \
                                                                                                \
    SD_HOST_DEVICE SD_INLINE static  Z merge_logic(Z old, Z opOutput, Z* extraParams) {                        \
      return MERGE_OP;                                                                          \
    }                                                                                           \
                                                                                                \
    SD_HOST_DEVICE SD_INLINE static  Z update_logic(Z old, Z opOutput, Z* extraParams) {                       \
      return UPDATE_OP;                                                                         \
    }                                                                                           \
                                                                                                \
    SD_HOST_DEVICE SD_INLINE static  Z postProcess_logic(Z reduction, sd::LongType n, Z* extraParams) {        \
      return POST_PROCESS;                                                                      \
    }                                                                                           \
                                                                                                \
    template<typename TX = X, typename TZ = Z>                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TX> op_simd(TX d1, TZ* params) {             \
      return op_logic(d1, params);                                                             \
    }                                                                                           \
                                                                                                \
    template<typename TX = X, typename TZ = Z>                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TX> op_simd(TX d1, TZ* params) {           \
      return op_logic(d1, params);                                                             \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TZ> merge_simd(TZ old, TZ opOutput, TZ* extraParams) { \
      return merge_logic(old, opOutput, extraParams);                                          \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TZ> merge_simd(TZ old, TZ opOutput, TZ* extraParams) { \
      return merge_logic(old, opOutput, extraParams);                                          \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TZ> update_simd(TZ old, TZ opOutput, TZ* extraParams) { \
      return update_logic(old, opOutput, extraParams);                                         \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TZ> update_simd(TZ old, TZ opOutput, TZ* extraParams) { \
      return update_logic(old, opOutput, extraParams);                                         \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TZ COMMA TZ> postProcess_simd(TZ reduction, sd::LongType n, TZ* extraParams) { \
      return postProcess_logic(reduction, n, extraParams);                                     \
    }                                                                                           \
                                                                                                \
    template<typename TZ = Z>                                                                  \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TZ COMMA TZ> postProcess_simd(TZ reduction, sd::LongType n, TZ* extraParams) { \
      return postProcess_logic(reduction, n, extraParams);                                     \
    }                                                                                           \
                                                                                                \
   public:                                                                                      \
    no_op_exec_special_accumulation no_op_exec_special_accumulation_cuda                       \
    const static  functions::ReduceType reduceType = functions::ReduceType::REDUCE_TYPE_VAL;    \
   static const bool requiresSpecial = false;                                                                                                                                   \
    using InterType = Z;                                                                        \
                                                                                                \
    static SD_HOST_DEVICE X startingValue(const X* input) { return STARTING_VAL; }                            \
                                                                                                \
    static SD_HOST_DEVICE Z op(X d1, Z* extraParams) {                                                        \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                      \
        return op_logic(d1, extraParams);                                                      \
      else                                                                                      \
        return op_simd(d1, extraParams);                                                       \
    }                                                                                           \
                                                                                                \
    template<typename U = X, typename V = Z>                                                   \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<U COMMA V>, Z>::type op(X d1, X* extraParams) { \
      return op(d1, reinterpret_cast<Z*>(extraParams));                                        \
    }                                                                                           \
                                                                                                \
    static SD_HOST_DEVICE SD_INLINE Z merge(Z old, Z opOutput, Z* extraParams) {                                        \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                        \
        return merge_logic(old, opOutput, extraParams);                                        \
      else                                                                                      \
        return merge_simd(old, opOutput, extraParams);                                         \
    }                                                                                           \
                                                                                                \
    static SD_HOST_DEVICE SD_INLINE Z update(Z old, Z opOutput, Z* extraParams) {                                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                        \
        return update_logic(old, opOutput, extraParams);                                       \
      else                                                                                      \
        return update_simd(old, opOutput, extraParams);                                        \
    }                                                                                           \
                                                                                                \
    template<typename T>                                                                       \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<T COMMA Z>, Z>::type update(T old, Z opOutput, Z* extraParams) { \
      return update(static_cast<Z>(old), opOutput, extraParams);                              \
    }                                                                                          \
                                                                                                \
    template<typename T>                                                                       \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<T COMMA Z>, Z>::type update(Z old, T opOutput, Z* extraParams) { \
      return update(old, static_cast<Z>(opOutput), extraParams);                              \
    }                                                                                          \
                                                                                                \
    template<typename T, typename U>                                                          \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<T COMMA Z> && !std::is_same_v<U COMMA Z>, Z>::type update(T old, U opOutput, Z* extraParams) { \
      return update(static_cast<Z>(old), static_cast<Z>(opOutput), extraParams);              \
    }                                                                                          \
                                                                                                \
    template<typename U = X, typename V = Z>                                                  \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<U COMMA V>, Z>::type update(Z old, Z opOutput, X* extraParams) { \
      return update(old, opOutput, reinterpret_cast<Z*>(extraParams));                       \
    }                                                                                          \
                                                                                                \
    static SD_HOST_DEVICE  SD_INLINE Z postProcess(Z reduction, sd::LongType n, Z* extraParams) {                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)                       \
        return postProcess_logic(reduction, n, extraParams);                                  \
      else                                                                                     \
        return postProcess_simd(reduction, n, extraParams);                                   \
    }                                                                                          \
                                                                                                \
    template<typename T>                                                                       \
    static SD_HOST_DEVICE  SD_INLINE typename std::enable_if<!std::is_same_v<T COMMA Z>, Z>::type postProcess(T reduction, sd::LongType n, Z* extraParams) { \
      return postProcess(static_cast<Z>(reduction), n, extraParams);                          \
    }                                                                                          \
                                                                                                \
    template<typename U = X, typename V = Z>                                                  \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<U COMMA V>, Z>::type postProcess(Z reduction, sd::LongType n, X* extraParams) { \
      return postProcess(reduction, n, reinterpret_cast<Z*>(extraParams));                    \
    }                                                                                          \
                                                                                                \
    template<typename T, typename U = X, typename V = Z>                                      \
    static SD_HOST_DEVICE SD_INLINE typename std::enable_if<!std::is_same_v<T COMMA Z> && !std::is_same_v<U COMMA V>, Z>::type postProcess(T reduction, sd::LongType n, X* extraParams) { \
      return postProcess(static_cast<Z>(reduction), n, reinterpret_cast<Z*>(extraParams));    \
    }                                                                                          \
  };


// =============================================================================
// BOOLEAN/LOGICAL OPERATION MACROS
// =============================================================================

/**
 * @brief Declares a boolean operation with proper SIMD handling
 */
/**
 * @brief Fixed version of DECLARE_BOOLEAN_OP_WITH_TYPE_SAFETY macro
 * Add this to op_macros_special.h or op_macros_reduce.h
 */
/**
 * @brief DECLARE_BOOLEAN_OP_WITH_TYPE_SAFETY macro with atomic operations
 * This is for EqualsWithEps which uses epsilon comparison and has boolean logic
 */
#define DECLARE_BOOLEAN_OP_WITH_TYPE_SAFETY(OP_NAME, OPERATION, STARTING_VAL) \
template <typename X, typename Z> \
class OP_NAME { \
 public: \
  /* The op's own result is always an exact 0/1 flag, so widening only     */ \
  /* matters for the AND-fold across elements landing in storage precision */ \
  /* repeatedly; keep it consistent with the other REDUCE3_OPS members.    */ \
  using InterType = typename AggregateType<Z>::type; \
  using OperandType = Reduce3OperandType<X, InterType>; \
 private: \
  SD_HOST_DEVICE SD_INLINE static Z op_logic(X d1, X d2, Z *extraParamsRef) { \
    OperandType eps = static_cast<OperandType>(extraParamsRef[2]); \
    auto result = OPERATION; \
    return static_cast<Z>(result); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Z opAtomic_logic(X d1, X d2, Z *extraParamsRef) { \
    /* Boolean operations with epsilon don't need special atomic handling */ \
    /* since they don't modify extraParamsRef, just read from it */ \
    return op_logic(d1, d2, extraParamsRef); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static InterType opInter_logic(X d1, X d2, InterType *extraParamsRef) { \
    OperandType eps = static_cast<OperandType>(extraParamsRef[2]); \
    auto result = OPERATION; \
    return static_cast<InterType>(result); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static InterType opAtomicInter_logic(X d1, X d2, InterType *extraParamsRef) { \
    return opInter_logic(d1, d2, extraParamsRef); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Z startingValue_logic(const X *input) { \
    return static_cast<Z>(STARTING_VAL); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Z postProcess_logic(Z reduction, sd::LongType n, Z *extraParamsRef) { \
    return reduction; \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Z update_logic(Z old, Z opOutput, Z *extraParamsRef) { \
    return static_cast<Z>(static_cast<bool>(opOutput) && static_cast<bool>(old) ? 1 : 0); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Z merge_logic(Z old, Z opOutput, Z *extraParamsRef) { \
    return update_logic(old, opOutput, extraParamsRef); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TX> op_simd(TX d1, TX d2, TZ *extraParamsRef) { \
    return op_logic(d1, d2, extraParamsRef); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TX> op_simd(TX d1, TX d2, TZ *extraParamsRef) { \
    return op_logic(d1, d2, extraParamsRef); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TX> opAtomic_simd(TX d1, TX d2, TZ *extraParamsRef) { \
    return opAtomic_logic(d1, d2, extraParamsRef); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TX> opAtomic_simd(TX d1, TX d2, TZ *extraParamsRef) { \
    return opAtomic_logic(d1, d2, extraParamsRef); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TX> startingValue_simd(const TX *input) { \
    return startingValue_logic(input); \
  } \
  \
  template<typename TX = X, typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TX> startingValue_simd(const TX *input) { \
    return startingValue_logic(input); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TZ> postProcess_simd(TZ reduction, sd::LongType n, TZ *extraParamsRef) { \
    return postProcess_logic(reduction, n, extraParamsRef); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TZ> postProcess_simd(TZ reduction, sd::LongType n, TZ *extraParamsRef) { \
    return postProcess_logic(reduction, n, extraParamsRef); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TZ> update_simd(TZ old, TZ opOutput, TZ *extraParamsRef) { \
    return update_logic(old, opOutput, extraParamsRef); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TZ> update_simd(TZ old, TZ opOutput, TZ *extraParamsRef) { \
    return update_logic(old, opOutput, extraParamsRef); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TZ COMMA TZ> merge_simd(TZ old, TZ opOutput, TZ *extraParamsRef) { \
    return merge_logic(old, opOutput, extraParamsRef); \
  } \
  \
  template<typename TZ = Z> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TZ COMMA TZ> merge_simd(TZ old, TZ opOutput, TZ *extraParamsRef) { \
    return merge_logic(old, opOutput, extraParamsRef); \
  } \
  \
 public: \
  static const int extraParamsLen = 0; \
  static SD_HOST_DEVICE X *generateExtraParams() { return nullptr; } \
  static SD_HOST_DEVICE void finalizeExtraParams(X *extraParamsRef) {} \
  static SD_HOST_DEVICE void aggregateExtraParams(Z *extraParamsTotal, Z *extraParamsLocal) {} \
  \
  static SD_HOST_DEVICE Z startingValue(const X *input) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return startingValue_logic(input); \
    else \
      return startingValue_simd(input); \
  } \
  \
  static SD_HOST_DEVICE Z postProcess(Z reduction, sd::LongType n, Z *extraParamsRef) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value) \
      return postProcess_logic(reduction, n, extraParamsRef); \
    else \
      return postProcess_simd(reduction, n, extraParamsRef); \
  } \
  \
  static SD_HOST_DEVICE Z op(X d1, X d2, Z *extraParamsRef) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return op_logic(d1, d2, extraParamsRef); \
    else \
      return op_simd(d1, d2, extraParamsRef); \
  } \
  \
  SD_DEVICE static Z opAtomic(X d1, X d2, Z *extraParamsRef) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return opAtomic_logic(d1, d2, extraParamsRef); \
    else \
      return opAtomic_simd(d1, d2, extraParamsRef); \
  } \
  \
  static SD_HOST_DEVICE Z update(Z old, Z opOutput, Z *extraParamsRef) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value) \
      return update_logic(old, opOutput, extraParamsRef); \
    else \
      return update_simd(old, opOutput, extraParamsRef); \
  } \
  \
  static SD_HOST_DEVICE Z merge(Z old, Z opOutput, Z *extraParamsRef) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value) \
      return merge_logic(old, opOutput, extraParamsRef); \
    else \
      return merge_simd(old, opOutput, extraParamsRef); \
  } \
  \
  static SD_HOST_DEVICE void aggregateExtraParamsInter(InterType *extraParamsTotal, InterType *extraParamsLocal) {} \
  static SD_HOST_DEVICE InterType startingValueInter(const X *input) { \
    return static_cast<InterType>(STARTING_VAL); \
  } \
  static SD_HOST_DEVICE InterType opInter(X d1, X d2, InterType *extraParamsRef) { \
    return opInter_logic(d1, d2, extraParamsRef); \
  } \
  SD_DEVICE static InterType opAtomicInter(X d1, X d2, InterType *extraParamsRef) { \
    return opAtomicInter_logic(d1, d2, extraParamsRef); \
  } \
  static SD_HOST_DEVICE InterType updateInter(InterType old, InterType opOutput, InterType *extraParamsRef) { \
    return static_cast<InterType>(static_cast<bool>(opOutput) && static_cast<bool>(old) ? 1 : 0); \
  } \
  static SD_HOST_DEVICE InterType mergeInter(InterType old, InterType opOutput, InterType *extraParamsRef) { \
    return updateInter(old, opOutput, extraParamsRef); \
  } \
  static SD_HOST_DEVICE Z postProcessInter(InterType reduction, sd::LongType n, InterType *extraParamsRef) { \
    return static_cast<Z>(reduction); \
  } \
};


/**
 * @brief Declares a distance operation with bool support and proper SIMD handling
 */
/**
 * @brief Fixed version of DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT macro
 * Add this to op_macros_special.h
 */
/**
 * @brief Declares a distance operation with bool support and proper SIMD handling
 */
/**
 * @brief Fixed version of DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT macro
 * Add this to op_macros_special.h
 */
/**
 * @brief Fixed version of DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT macro with opAtomic support
 * Add this to op_macros_special.h
 */
#define DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT(OP_NAME, BOOL_LOGIC, NORMAL_LOGIC, STARTING_VAL, POST_PROCESS) \
  template <typename X, typename Y>                                                            \
  class OP_NAME {                                                                              \
   public:                                                                                      \
    /* HALF/BFLOAT16 accumulate and store partials in float (AggregateType<Y>), */ \
    /* narrowing to Y only at the final postProcessInter store.                  */ \
    using InterType = typename AggregateType<Y>::type;                                         \
    using OperandType = Reduce3OperandType<X, InterType>;                                      \
   private:                                                                                    \
    SD_HOST_DEVICE SD_INLINE static  Y op_logic(X d1, X d2, Y* extraParamsRef) {                              \
      if constexpr (std::is_same_v<X COMMA bool>) {                                           \
        return static_cast<Y>(BOOL_LOGIC);                                                    \
      } else {                                                                                 \
        return static_cast<Y>(NORMAL_LOGIC);                                                  \
      }                                                                                        \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Y startingValue_logic(const X* input) {                                  \
      return static_cast<Y>(STARTING_VAL);                                                    \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Y postProcess_logic(Y reduction, sd::LongType n, Y* extraParamsRef) {    \
      return static_cast<Y>(POST_PROCESS);                                                     \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Y update_logic(Y old, Y opOutput, Y* extraParamsRef) {                   \
      return old + opOutput;                                                                   \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Y merge_logic(Y old, Y opOutput, Y* extraParamsRef) {                    \
      return update_logic(old, opOutput, extraParamsRef);                                     \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static  Y opAtomic_logic(X d1, X d2, Y* extraParamsRef) {                        \
      return op_logic(d1, d2, extraParamsRef);                                                \
    }                                                                                          \
                                                                                               \
    /* InterType-accumulating siblings: the BOOL_LOGIC/NORMAL_LOGIC/POST_PROCESS  */ \
    /* expressions are pasted unchanged, with the enclosing function's own cast  */ \
    /* target changed from Y to InterType directly (a class template parameter  */ \
    /* cannot be locally shadowed -- GCC/Clang reject `using Y = InterType;` as  */ \
    /* an error -- so these functions widen by declaring InterType-typed        */ \
    /* parameters/return and casting the pasted text's result to InterType      */ \
    /* instead of Y). BOOL_LOGIC/NORMAL_LOGIC/STARTING_VAL never reference Y    */ \
    /* literally (they operate on X-typed d1/d2 or are dtype-free constants);   */ \
    /* only EuclideanDistance's POST_PROCESS does (sd_sqrt<Y,Y>), and its ops.h */ \
    /* invocation spells that as sd_sqrt<InterType,InterType> for exactly this  */ \
    /* reason.                                                                  */ \
    SD_HOST_DEVICE SD_INLINE static InterType opInter_logic(X d1, X d2, InterType* extraParamsRef) { \
      if constexpr (std::is_same_v<X COMMA bool>) {                                           \
        return static_cast<InterType>(BOOL_LOGIC);                                            \
      } else {                                                                                 \
        return static_cast<InterType>(NORMAL_LOGIC);                                          \
      }                                                                                        \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static InterType startingValueInter_logic(const X* input) {       \
      return static_cast<InterType>(STARTING_VAL);                                            \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static InterType postProcessInter_logic(InterType reduction, sd::LongType n, InterType* extraParamsRef) { \
      return static_cast<InterType>(POST_PROCESS);                                             \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static InterType updateInter_logic(InterType old, InterType opOutput, InterType* extraParamsRef) { \
      return old + opOutput;                                                                   \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static InterType mergeInter_logic(InterType old, InterType opOutput, InterType* extraParamsRef) { \
      return updateInter_logic(old, opOutput, extraParamsRef);                                \
    }                                                                                          \
                                                                                               \
    SD_HOST_DEVICE SD_INLINE static InterType opAtomicInter_logic(X d1, X d2, InterType* extraParamsRef) { \
      return opInter_logic(d1, d2, extraParamsRef);                                           \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TX> op_simd(TX d1, TX d2, TY* extraParamsRef) { \
      return op_logic(d1, d2, extraParamsRef);                                                \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TX> op_simd(TX d1, TX d2, TY* extraParamsRef) { \
      return op_logic(d1, d2, extraParamsRef);                                                \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TX> startingValue_simd(const TX* input) {   \
      return startingValue_logic(input);                                                      \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TX> startingValue_simd(const TX* input) { \
      return startingValue_logic(input);                                                      \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TY> postProcess_simd(TY reduction, sd::LongType n, TY* extraParamsRef) { \
      return postProcess_logic(reduction, n, extraParamsRef);                                 \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TY> postProcess_simd(TY reduction, sd::LongType n, TY* extraParamsRef) { \
      return postProcess_logic(reduction, n, extraParamsRef);                                 \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TY> update_simd(TY old, TY opOutput, TY* extraParamsRef) { \
      return update_logic(old, opOutput, extraParamsRef);                                     \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TY> update_simd(TY old, TY opOutput, TY* extraParamsRef) { \
      return update_logic(old, opOutput, extraParamsRef);                                     \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TY> merge_simd(TY old, TY opOutput, TY* extraParamsRef) { \
      return merge_logic(old, opOutput, extraParamsRef);                                      \
    }                                                                                          \
                                                                                               \
    template<typename TY = Y>                                                                 \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TY> merge_simd(TY old, TY opOutput, TY* extraParamsRef) { \
      return merge_logic(old, opOutput, extraParamsRef);                                      \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_safe<TY COMMA TX> opAtomic_simd(TX d1, TX d2, TY* extraParamsRef) { \
      return opAtomic_logic(d1, d2, extraParamsRef);                                          \
    }                                                                                          \
                                                                                               \
    template<typename TX = X, typename TY = Y>                                                \
    SD_HOST_DEVICE SD_INLINE static  enable_if_simd_unsafe<TY COMMA TX> opAtomic_simd(TX d1, TX d2, TY* extraParamsRef) { \
      return opAtomic_logic(d1, d2, extraParamsRef);                                          \
    }                                                                                          \
                                                                                               \
   public:                                                                                     \
    static  const int extraParamsLen = 0;                                                      \
    static SD_HOST_DEVICE X *generateExtraParams() { return nullptr; }                                       \
    static SD_HOST_DEVICE void finalizeExtraParams(X *extraParamsRef) {}                                     \
    static SD_HOST_DEVICE void aggregateExtraParams(Y *extraParamsTotal, Y *extraParamsLocal) {}             \
                                                                                               \
    static SD_HOST_DEVICE Y startingValue(const X* input) {                                                  \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return startingValue_logic(input);                                                    \
      else                                                                                     \
        return startingValue_simd(input);                                                     \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Y postProcess(Y reduction, sd::LongType n, Y* extraParamsRef) {                    \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<Y>::value)                     \
        return postProcess_logic(reduction, n, extraParamsRef);                              \
      else                                                                                     \
        return postProcess_simd(reduction, n, extraParamsRef);                               \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Y op(X d1, X d2, Y* extraParamsRef) {                                              \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return op_logic(d1, d2, extraParamsRef);                                              \
      else                                                                                     \
        return op_simd(d1, d2, extraParamsRef);                                               \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Y update(Y old, Y opOutput, Y* extraParamsRef) {                                   \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value)                       \
        return update_logic(old, opOutput, extraParamsRef);                                   \
      else                                                                                     \
        return update_simd(old, opOutput, extraParamsRef);                                    \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE Y merge(Y old, Y opOutput, Y* extraParamsRef) {                                    \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value)                       \
        return merge_logic(old, opOutput, extraParamsRef);                                    \
      else                                                                                     \
        return merge_simd(old, opOutput, extraParamsRef);                                     \
    }                                                                                          \
                                                                                               \
    SD_DEVICE static Y opAtomic(X d1, X d2, Y* extraParamsRef) {                                             \
      if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value ||                     \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                     \
        return opAtomic_logic(d1, d2, extraParamsRef);                                        \
      else                                                                                     \
        return opAtomic_simd(d1, d2, extraParamsRef);                                         \
    }                                                                                          \
                                                                                               \
    static SD_HOST_DEVICE void aggregateExtraParamsInter(InterType *extraParamsTotal, InterType *extraParamsLocal) {} \
    static SD_HOST_DEVICE InterType startingValueInter(const X* input) {                                     \
      return startingValueInter_logic(input);                                                 \
    }                                                                                          \
    static SD_HOST_DEVICE InterType opInter(X d1, X d2, InterType* extraParamsRef) {                         \
      return opInter_logic(d1, d2, extraParamsRef);                                           \
    }                                                                                          \
    static SD_HOST_DEVICE InterType updateInter(InterType old, InterType opOutput, InterType* extraParamsRef) { \
      return updateInter_logic(old, opOutput, extraParamsRef);                                \
    }                                                                                          \
    static SD_HOST_DEVICE InterType mergeInter(InterType old, InterType opOutput, InterType* extraParamsRef) { \
      return mergeInter_logic(old, opOutput, extraParamsRef);                                 \
    }                                                                                          \
    static SD_HOST_DEVICE Y postProcessInter(InterType reduction, sd::LongType n, InterType* extraParamsRef) { \
      return static_cast<Y>(postProcessInter_logic(reduction, n, extraParamsRef));             \
    }                                                                                          \
    SD_DEVICE static InterType opAtomicInter(X d1, X d2, InterType* extraParamsRef) {                        \
      return opAtomicInter_logic(d1, d2, extraParamsRef);                                     \
    }                                                                                          \
  };


/**
 * @brief Declares a squared subtract operation with proper SIMD handling
 */
/**
 * @brief Declares a squared subtract operation with proper SIMD handling
 */
#define DECLARE_SQUARED_SUBTRACT_OP(OP_NAME, SUBTRACT_FUNC)                                     \
  template <typename X, typename Y, typename Z>                                                 \
  class OP_NAME {                                                                              \
   private:                                                                                    \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2) {                                                  \
      Z diff = sd::math::SUBTRACT_FUNC<X COMMA Y COMMA Z>(d1, d2);                            \
      return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff);                             \
    }                                                                                          \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2, Z *params) {                                       \
      Z diff = sd::math::SUBTRACT_FUNC<X COMMA Y COMMA Z>(d1, d2);                            \
      return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff);                             \
    }                                                                                          \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1) { return static_cast<Z>(d1); }                           \
    SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y *params) {                                             \
      Z diff = sd::math::SUBTRACT_FUNC<X COMMA Y COMMA Z>(d1, params[0]);                     \
      return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff);                             \
    }                                                                                          \
    SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }                        \
    SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y d2, Z *params) { return op_logic(d1, d2, params); }     \
    SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1) { return op_logic(d1); }                                  \
    SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y *params) { return op_logic(d1, params); }               \
                                                                                               \
   public:                                                                                     \
    static SD_HOST_DEVICE Z op(X d1, Y d2) {                                                                  \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                    \
                    simdOps::is_simd_unsupported_argument_type<Y>::value)                      \
        return op_logic(d1, d2);                                                              \
      else return op_simd(d1, d2);                                                            \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) {                                                       \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                    \
                    simdOps::is_simd_unsupported_argument_type<Y>::value)                      \
        return op_logic(d1, d2, params);                                                      \
      else return op_simd(d1, d2, params);                                                    \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1) {                                                                        \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                      \
        return op_logic(d1);                                                                  \
      else return op_simd(d1);                                                                \
    }                                                                                          \
    static SD_HOST_DEVICE Z op(X d1, Y *params) {                                                             \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                      \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                    \
                    simdOps::is_simd_unsupported_argument_type<Y>::value)                      \
        return op_logic(d1, params);                                                          \
      else return op_simd(d1, params);                                                        \
    }                                                                                          \
    SD_OP_DEF static SD_HOST_DEVICE X startingValue() { return static_cast<X>(0.f); }                         \
  };

/**
 * @brief Declares a squared reverse subtract operation with proper SIMD handling
 */
#define DECLARE_SQUARED_REVERSE_SUBTRACT_OP(OP_NAME, SUBTRACT_FUNC) \
template <typename X, typename Y, typename Z> \
class OP_NAME { \
 private: \
  SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2) { \
    Z diff = sd::math::SUBTRACT_FUNC<Y COMMA X COMMA Z>(d2, d1); \
    return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff); \
  } \
  SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y d2, Z *params) { \
    Z diff = sd::math::SUBTRACT_FUNC<Y COMMA X COMMA Z>(d2, d1); \
    return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff); \
  } \
  SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1) { return static_cast<Z>(d1); } \
  SD_HOST_DEVICE SD_INLINE static  Z op_logic(X d1, Y *params) { \
    Z diff = sd::math::SUBTRACT_FUNC<Y COMMA X COMMA Z>(params[0], d1); \
    return sd::math::sd_multiply<Z COMMA Z COMMA Z>(diff, diff); \
  } \
  SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); } \
  SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y d2, Z *params) { return op_logic(d1, d2, params); } \
  SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1) { return op_logic(d1); } \
  SD_OP_DEF static SD_HOST_DEVICE Z op_simd(X d1, Y *params) { return op_logic(d1, params); } \
 \
 public: \
  static SD_HOST_DEVICE Z op(X d1, Y d2) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value || \
                  simdOps::is_simd_unsupported_argument_type<Y>::value) \
      return op_logic(d1, d2); \
    else \
      return op_simd(d1, d2); \
  } \
  static SD_HOST_DEVICE Z op(X d1, Y d2, Z *params) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value || \
                  simdOps::is_simd_unsupported_argument_type<Y>::value) \
      return op_logic(d1, d2, params); \
    else \
      return op_simd(d1, d2, params); \
  } \
  static SD_HOST_DEVICE Z op(X d1) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return op_logic(d1); \
    else \
      return op_simd(d1); \
  } \
  static SD_HOST_DEVICE Z op(X d1, Y *params) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value || \
                  simdOps::is_simd_unsupported_argument_type<Y>::value) \
      return op_logic(d1, params); \
    else \
      return op_simd(d1, params); \
  } \
  static SD_HOST_DEVICE X startingValue() { return static_cast<X>(0.f); } \
};


#define DECLARE_NOT_SIMD_SAFE(OP_NAME, BINARY_OP, BINARY_PARAMS_OP, UNARY_PARAMS_OP) \
  template <typename X, typename Z>                                         \
  class OP_NAME {                                                           \
   private:                                                                 \
    static SD_HOST_DEVICE SD_INLINE Z binary_op_logic(X d1, X d2) { BINARY_OP }           \
    static SD_HOST_DEVICE SD_INLINE Z binary_params_op_logic(X d1, X d2, X* params) { BINARY_PARAMS_OP } \
    static SD_HOST_DEVICE SD_INLINE Z unary_params_op_logic(X d1, X* params) { UNARY_PARAMS_OP } \
    static SD_HOST_DEVICE SD_INLINE Z binary_op_simd(X d1, X d2) { return binary_op_logic(d1, d2); } \
    static SD_HOST_DEVICE SD_INLINE Z binary_params_op_simd(X d1, X d2, X* params) { return binary_params_op_logic(d1, d2, params); } \
    static SD_HOST_DEVICE SD_INLINE Z unary_params_op_simd(X d1, X* params) { return unary_params_op_logic(d1, params); } \
                                                                            \
   public:                                                                  \
    no_op_exec_special_bool no_op_exec_special_bool_cuda                    \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, X d2) {                                              \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)     \
        return binary_op_logic(d1, d2);                                    \
      else                                                                  \
        return binary_op_simd(d1, d2);                                      \
    }                                                                       \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, X d2, X* params) {                                   \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)     \
        return binary_params_op_logic(d1, d2, params);                     \
      else                                                                  \
        return binary_params_op_simd(d1, d2, params);                       \
    }                                                                       \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, X* params) {                                         \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value)     \
        return unary_params_op_logic(d1, params);                          \
      else                                                                  \
        return unary_params_op_simd(d1, params);                            \
    }                                                                       \
  };

#define DECLARE_POWER_OP(OP_NAME, POWER_FUNC)                                                                       \
  template <typename X, typename Y, typename Z>                                                                   \
  class OP_NAME {                                                                                                 \
   private:                                                                                                       \
    static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Z* params) { return sd::math::POWER_FUNC<X, X, Z>(d1, params[0]); }          \
    static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2) { return sd::math::POWER_FUNC<X, Y, Z>(d1, d2); }                       \
    static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1, Y d2, Z* params) { return sd::math::POWER_FUNC<X, Y, Z>(d1, d2); }            \
    static SD_HOST_DEVICE SD_INLINE Z op_logic(X d1) { return d1; }                                                               \
    static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Z* params) { return op_logic(d1, params); }                                             \
    static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y d2) { return op_logic(d1, d2); }                                                      \
    static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1, Y d2, Z* params) { return op_logic(d1, d2, params); }                                   \
    static SD_HOST_DEVICE SD_INLINE Z op_simd(X d1) { return op_logic(d1); }                                                                \
                                                                                                                  \
   public:                                                                                                        \
    no_op_exec_special no_op_exec_special_cuda;                                                                   \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, Z* params) {                                                                                \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                                          \
                    simdOps::is_simd_unsupported_argument_type<X>::value) return op_logic(d1, params);              \
      else return op_simd(d1, params);                                                                            \
    }                                                                                                             \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2) {                                                                                     \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                                          \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                                        \
                    simdOps::is_simd_unsupported_argument_type<Y>::value) return op_logic(d1, d2);                  \
      else return op_simd(d1, d2);                                                                                \
    }                                                                                                             \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, Y d2, Z* params) {                                                                          \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                                          \
                    simdOps::is_simd_unsupported_argument_type<X>::value ||                                        \
                    simdOps::is_simd_unsupported_argument_type<Y>::value) return op_logic(d1, d2, params);          \
      else return op_simd(d1, d2, params);                                                                        \
    }                                                                                                             \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1) {                                                                                           \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                                          \
                    simdOps::is_simd_unsupported_argument_type<X>::value) return op_logic(d1);                      \
      else return op_simd(d1);                                                                                    \
    }                                                                                                             \
  };


/**
 * @brief DECLARE_HAMMING_DISTANCE_OP_WITH_BOOL_SUPPORT macro with atomic operations
 * This is for SimpleHammingDistance which has simpler logic and no extraParams modifications
 */
#define DECLARE_HAMMING_DISTANCE_OP_WITH_BOOL_SUPPORT(OP_NAME, BOOL_LOGIC, NORMAL_LOGIC, STARTING_VAL) \
template <typename X, typename Y> \
class OP_NAME { \
 public: \
  /* postProcess divides the running mismatch count by n, so a long input  */ \
  /* needs float accumulation -- bf16 cannot represent counts past ~256.   */ \
  using InterType = typename AggregateType<Y>::type; \
 private: \
  SD_HOST_DEVICE SD_INLINE static Y op_logic(X d1, X d2, Y *extraParams) { \
    if constexpr (std::is_same_v<X COMMA bool>) { \
      return static_cast<Y>(BOOL_LOGIC); \
    } else { \
      return static_cast<Y>(NORMAL_LOGIC); \
    } \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static Y opAtomic_logic(X d1, X d2, Y *extraParams) { \
    /* Hamming distance atomic operation is same as regular operation */ \
    /* since it doesn't modify extraParams */ \
    return op_logic(d1, d2, extraParams); \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static InterType opInter_logic(X d1, X d2, InterType *extraParams) { \
    if constexpr (std::is_same_v<X COMMA bool>) { \
      return static_cast<InterType>(BOOL_LOGIC); \
    } else { \
      return static_cast<InterType>(NORMAL_LOGIC); \
    } \
  } \
  \
  SD_HOST_DEVICE SD_INLINE static InterType opAtomicInter_logic(X d1, X d2, InterType *extraParams) { \
    return opInter_logic(d1, d2, extraParams); \
  } \
  \
  template<typename TX = X, typename TY = Y> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TY COMMA TX> op_simd(TX d1, TX d2, TY *extraParams) { \
    return op_logic(d1, d2, extraParams); \
  } \
  \
  template<typename TX = X, typename TY = Y> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TY COMMA TX> op_simd(TX d1, TX d2, TY *extraParams) { \
    return op_logic(d1, d2, extraParams); \
  } \
  \
  template<typename TX = X, typename TY = Y> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_safe<TY COMMA TX> opAtomic_simd(TX d1, TX d2, TY *extraParams) { \
    return opAtomic_logic(d1, d2, extraParams); \
  } \
  \
  template<typename TX = X, typename TY = Y> \
  SD_HOST_DEVICE SD_INLINE static enable_if_simd_unsafe<TY COMMA TX> opAtomic_simd(TX d1, TX d2, TY *extraParams) { \
    return opAtomic_logic(d1, d2, extraParams); \
  } \
  \
 public: \
  static const int extraParamsLen = 0; \
  static SD_HOST_DEVICE X *generateExtraParams() { return nullptr; } \
  static SD_HOST_DEVICE void finalizeExtraParams(X *extraParams) {} \
  static SD_HOST_DEVICE Y startingValue(const X *input) { return static_cast<Y>(STARTING_VAL); } \
  static SD_HOST_DEVICE Y postProcess(Y reduction, sd::LongType n, Y *extraParams) { \
    return static_cast<Y>(reduction / n); \
  } \
  \
  static SD_HOST_DEVICE Y op(X d1, X d2, Y *extraParams) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return op_logic(d1, d2, extraParams); \
    else \
      return op_simd(d1, d2, extraParams); \
  } \
  \
  SD_DEVICE static Y opAtomic(X d1, X d2, Y *extraParams) { \
    if constexpr (simdOps::is_simd_unsupported_return_type<Y>::value || \
                  simdOps::is_simd_unsupported_argument_type<X>::value) \
      return opAtomic_logic(d1, d2, extraParams); \
    else \
      return opAtomic_simd(d1, d2, extraParams); \
  } \
  \
  static SD_HOST_DEVICE void aggregateExtraParams(Y *extraParamsTotal, Y *extraParamsLocal) {} \
  static SD_HOST_DEVICE Y update(Y old, Y opOutput, Y *extraParams) { return old + opOutput; } \
  static SD_HOST_DEVICE Y merge(Y old, Y opOutput, Y *extraParams) { \
    return update(old, opOutput, extraParams); \
  } \
  \
  static SD_HOST_DEVICE void aggregateExtraParamsInter(InterType *extraParamsTotal, InterType *extraParamsLocal) {} \
  static SD_HOST_DEVICE InterType startingValueInter(const X *input) { return static_cast<InterType>(STARTING_VAL); } \
  static SD_HOST_DEVICE InterType opInter(X d1, X d2, InterType *extraParams) { \
    return opInter_logic(d1, d2, extraParams); \
  } \
  SD_DEVICE static InterType opAtomicInter(X d1, X d2, InterType *extraParams) { \
    return opAtomicInter_logic(d1, d2, extraParams); \
  } \
  static SD_HOST_DEVICE InterType updateInter(InterType old, InterType opOutput, InterType *extraParams) { return old + opOutput; } \
  static SD_HOST_DEVICE InterType mergeInter(InterType old, InterType opOutput, InterType *extraParams) { \
    return updateInter(old, opOutput, extraParams); \
  } \
  static SD_HOST_DEVICE Y postProcessInter(InterType reduction, sd::LongType n, InterType *extraParams) { \
    return static_cast<Y>(reduction / static_cast<InterType>(n)); \
  } \
};

#define DECLARE_UNARY_CLIPPING_OP(OP_NAME, CLIPPING_LOGIC)                                         \
  template <typename X>                                                                            \
  class OP_NAME {                                                                                  \
   private:                                                                                        \
    static SD_HOST_DEVICE SD_INLINE X op_logic(X d1, X *params) { CLIPPING_LOGIC }                               \
    static SD_HOST_DEVICE SD_INLINE X op_simd(X d1, X *params) { return op_logic(d1, params); }                            \
                                                                                                   \
   public:                                                                                         \
    no_op_exec_special_same no_op_exec_special_same_cuda;                                          \
    static SD_HOST_DEVICE SD_INLINE X op(X d1, X *params) {                                                                \
      if constexpr (simdOps::is_simd_unsupported_return_type<X>::value)                            \
        return op_logic(d1, params);                                                              \
      else                                                                                         \
        return op_simd(d1, params);                                                                \
    }                                                                                              \
  };



#define DECLARE_XOR_SIMD_SAFE(OP_NAME, BINARY_OP, BINARY_PARAMS_OP, UNARY_OP)                       \
  template <typename X, typename Z>                                                                 \
  class OP_NAME {                                                                                   \
   private:                                                                                         \
    static SD_HOST_DEVICE SD_INLINE Z binary_op_logic(X d1, X d2) { BINARY_OP }                                   \
    static SD_HOST_DEVICE SD_INLINE Z binary_params_op_logic(X d1, X d2, X* params) { BINARY_PARAMS_OP }          \
    static SD_HOST_DEVICE SD_INLINE Z unary_op_logic(X d1) { UNARY_OP }                                           \
    static SD_HOST_DEVICE SD_INLINE Z binary_op_simd(X d1, X d2) { return binary_op_logic(d1, d2); }                        \
    static SD_HOST_DEVICE SD_INLINE Z binary_params_op_simd(X d1, X d2, X* params) { return binary_params_op_logic(d1, d2, params); } \
    static SD_HOST_DEVICE SD_INLINE Z unary_op_simd(X d1) { return unary_op_logic(d1); }                                    \
                                                                                                   \
   public:                                                                                         \
    no_op_exec_special_bool no_op_exec_special_bool_cuda;                                          \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, X d2) {                                                                      \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                           \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                           \
        return binary_op_logic(d1, d2);                                                           \
      else                                                                                         \
        return binary_op_simd(d1, d2);                                                             \
    }                                                                                              \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1, X d2, X* params) {                                                           \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                           \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                           \
        return binary_params_op_logic(d1, d2, params);                                            \
      else                                                                                         \
        return binary_params_op_simd(d1, d2, params);                                              \
    }                                                                                              \
    static SD_HOST_DEVICE SD_INLINE Z op(X d1) {                                                                            \
      if constexpr (simdOps::is_simd_unsupported_return_type<Z>::value ||                           \
                    simdOps::is_simd_unsupported_argument_type<X>::value)                           \
        return unary_op_logic(d1);                                                                \
      else                                                                                         \
        return unary_op_simd(d1);                                                                  \
    }                                                                                              \
  };


} // namespace simdOps

#endif // OP_MACROS_SPECIAL_H_