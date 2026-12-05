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

#ifndef LIBND4J_X86_CPU_FEATURES_H
#define LIBND4J_X86_CPU_FEATURES_H

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace sd {

// Portable runtime F16C detection on x86-64.
// Older GCC (e.g. GCC 8 on AlmaLinux 8 compat) and Android NDK Clang do not
// accept "f16c" in __builtin_cpu_supports(), so query CPUID leaf 1 directly:
// ECX bit 27 = OSXSAVE, ECX bit 29 = F16C.
inline bool cpuSupportsF16c() {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = []() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
      return false;
    }
    constexpr unsigned int kCpuidEcxOsxsave = 1u << 27;
    constexpr unsigned int kCpuidEcxF16c = 1u << 29;
    return (ecx & kCpuidEcxOsxsave) != 0u && (ecx & kCpuidEcxF16c) != 0u;
  }();
  return supported;
#else
  return false;
#endif
}

}  // namespace sd

#endif  // LIBND4J_X86_CPU_FEATURES_H
