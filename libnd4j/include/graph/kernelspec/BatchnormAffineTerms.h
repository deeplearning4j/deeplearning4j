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
// Which of gamma / beta a resolved batchnorm-family NORM/1 call carries. Native batchnorm takes them independently
// (the applyScale / applyOffset iArgs); NormContract.cpp's SUPPLIED_MOMENTS decode stores the two flags as
// contract scalars 1 and 2, and projectNormRegion (NormRegion.cpp) projects them as the affine_terms attribute,
// passed through by every batchnorm mapping normRegionMapping builds. Without it a three-parameter call (exactly one
// of gamma / beta) is ambiguous. Every vendor batchnorm primitive (oneDNN, cuDNN, MIOpen, ACL) reads it here.
//
// A new header kept out of NormRegion.h so adding it recompiles only its includers.
//
#ifndef LIBND4J_KERNELSPEC_BATCHNORMAFFINETERMS_H
#define LIBND4J_KERNELSPEC_BATCHNORMAFFINETERMS_H

#include <graph/kernelspec/KernelLaneTables.h>

#include <cstddef>
#include <string>

namespace sd {
namespace kernelspec {

// The projected attribute: INTEGERS {applyScale, applyOffset}, each 0 or 1.
inline constexpr const char* kBatchnormAffineTermsAttribute = "affine_terms";

// The decoded terms. Operands are x, mean, variance, then gamma if present, then beta if present.
struct BatchnormAffineTerms {
  std::string reason;
  bool gain = false;
  bool offset = false;
  bool ok() const { return reason.empty(); }
  // The operand index of gamma / beta, -1 when the call carries none.
  int gammaOperand() const { return gain ? 3 : -1; }
  int betaOperand() const { return offset ? (gain ? 4 : 3) : -1; }
};

// The call's affine_terms, checked against its operand count. `reason` is non-empty when the attribute is absent,
// malformed, or disagrees with `operands` (a vendor declines with it; run() throws it).
BatchnormAffineTerms decodeBatchnormAffineTerms(const ResolvedProgramCall& call, size_t operands);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_BATCHNORMAFFINETERMS_H
