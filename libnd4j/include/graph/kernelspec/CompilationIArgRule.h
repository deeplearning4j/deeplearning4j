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

// The runtime-IArg projection (ADR-0126 runtime state, ADR-0194 runtime shape values) as a value: which IArg ordinals
// of a dispatch carry a value of the kernel interface rather than of the compiled program, and the class each keeps.
// kernelspec::compilationIArgRule(dispatch) (RowDispatch.h) is the ONE place the rule is derived and
// CompilationIArgRule::apply the ONE place it is applied; compilationIArgs(dispatch, live) is the two composed. The
// rule needs no RowDispatch, so a plan slot holds it (graph::SlotPhase) and the plan's segment key projects with it.

#ifndef LIBND4J_KERNELSPEC_COMPILATION_IARG_RULE_H
#define LIBND4J_KERNELSPEC_COMPILATION_IARG_RULE_H

#include <system/common.h>

#include <vector>

namespace sd {
namespace kernelspec {

struct CompilationIArgRule {
  // STEP_SEED: a positive sampling seed keeps class 1, a context seed class 0. -1: none.
  int seedIArg = -1;
  // GENERATED_OFFSET: always class 0. -1: none.
  int generatedOffsetIArg = -1;
  // ADR-0194 SHAPE_TABLE size arguments: a positive value keeps its index-width class only.
  std::vector<int> shapeTableIArgs;
  // The iArgs a MAP program reads only as runtime integral scalars (RowDispatch::IntegralScalarSource::valueOnly,
  // ruling 4551550c): each keeps its index-width class only (0, or the first value past the narrow range).
  std::vector<int> valueIArgs;
  // ADR-0194 BOUND_WORDS: the leading tArgs a scalarBoundCompareInputs row (clipbyvalue) reads as runtime words.
  // Each keeps only its ordinal (0, 1: still the ascending pair the row's tArg form requires), so the bounds
  // never enter a compiled program's identity while every other tArg does. 0: none.
  int boundTArgs = 0;
  // TOKEN_PARAMS: runtime-staged token sampler/filter parameters.
  // tokenTopKIArg (>= 0): topK IArg ordinal; normalized to class 1 when 0 < topK < tokenTopKVocab, else 0.
  int tokenTopKIArg = -1;
  LongType tokenTopKVocab = 0;
  // 0=none, 1=TOKEN_SAMPLER(SAMPLE), 2=TOKEN_FILTER(PENALTIES), 3=TOKEN_FILTER(TYPICAL_P), 4=TOKEN_FILTER(XTC).
  uint8_t tokenTArgClass = 0;
  bool tokenAccIsDouble = false;

  // No IArg or tArg is a runtime value: the projection is the identity.
  bool identity() const {
    return seedIArg < 0 && generatedOffsetIArg < 0 && shapeTableIArgs.empty() && valueIArgs.empty() &&
           boundTArgs == 0 && tokenTopKIArg < 0 && tokenTArgClass == 0;
  }
  // `iArgs` in place: every runtime-value ordinal replaced by its class (RowDispatchRuntimeState.cpp).
  void apply(std::vector<LongType>& iArgs) const;
  // `tArgs` in place: every BOUND_WORDS bound replaced by its ordinal (RowDispatchRuntimeState.cpp).
  void applyTArgs(std::vector<double>& tArgs) const;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COMPILATION_IARG_RULE_H
