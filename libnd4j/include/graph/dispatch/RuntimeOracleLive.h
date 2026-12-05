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

// The live evaluations behind three runtime oracles (kernelspec/RuntimeOracles.h) whose bodies live with the code
// they share: rowCallOutputs and nativeRowSampleOutputType with the sample-instance and binding code
// (dispatch/impl/RowDispatchDescribe.cpp), nativeDtypeMask with the coverage census (dispatch/impl/KernelLaneCoverage.cpp).
// They record nothing:
// - impl/RuntimeOracles.cpp records the answer of each around them;
// - the replay asks them directly.

#ifndef LIBND4J_DISPATCH_RUNTIMEORACLELIVE_H
#define LIBND4J_DISPATCH_RUNTIMEORACLELIVE_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

bool evaluateRowCallOutputs(const SlotDescriptor& call, const std::vector<SlotOperand>& operands,
                            std::vector<SlotOperand>& outputs, std::string& reason);

// The native call a row's sample at one dtype makes (RowDispatchDescribe.cpp's sample builder): the op, every slot
// argument, and each input's type and shape, as far as the builder got before native answered. Native's answer is a
// function of this call, not of the row's name, so the nativeRowSampleOutputType oracle's query carries it. Two rows
// that share a name but make different calls ask different questions:
// - a retyped copy (KernelLaneCoverage.cpp's output-type probes set an iArg default to another type code);
// - a row whose signatures moved the probe's input types while it was being registered (KernelSpec.cpp's
//   synthesizeNativeIntegralSignatures, then resolveComputedIntegralDescription).
struct NativeSampleCallIdentity {
  LongType opHash = 0;
  int legacyOpType = 0;
  int legacyOpNum = -1;
  std::vector<LongType> iArgs;
  // IEEE-754 bit patterns: exact, and a NaN argument equals itself.
  std::vector<uint64_t> tArgBits;
  std::vector<uint8_t> bArgs;
  std::vector<DataType> dArgs;
  std::vector<std::string> sArgs;
  std::vector<DataType> inputTypes;
  std::vector<std::vector<LongType>> inputShapes;

  bool operator==(const NativeSampleCallIdentity& other) const {
    return opHash == other.opHash && legacyOpType == other.legacyOpType && legacyOpNum == other.legacyOpNum &&
           iArgs == other.iArgs && tArgBits == other.tArgBits && bArgs == other.bArgs && dArgs == other.dArgs &&
           sArgs == other.sArgs && inputTypes == other.inputTypes && inputShapes == other.inputShapes;
  }
  bool operator!=(const NativeSampleCallIdentity& other) const { return !(*this == other); }
};

// The type native writes output 0 at for `row`'s sample at `dtype` (UNKNOWN when native refuses it), and in `call`
// the call that sample made.
DataType evaluateNativeRowSampleOutputType(const KernelSpec& row, DataType dtype, NativeSampleCallIdentity& call);

// What a native dtype mask was derived from (evaluateNativeDtypeMask). The nativeDtypeMask oracle's query is this, so
// replay re-derives the answer from the same source rather than from whichever row was asked:
// - NONE: no native source. A non-legacy row without a descriptor hash (a transient row) admits nothing; a hash no
//   registered op answers to admits nothing until one does.
// - LEGACY: a LEGACY row's (family, opNum) tuple, which is all the legacy family table and the wrapper's converted
//   inputs read.
// - REGISTERED: the registry row of the op's descriptor hash, by its registered name. Every row of that op (its
//   copies, its interned programs) is answered from that one row's samples, and a registered row never changes.
// - UNREGISTERED: the asked row itself, which no registry row stands for (a row the registry has not taken yet); its
//   content can still move, so the question is each swept dtype's sample call (one per kernelDTypeBitNames() entry
//   that names a dtype, in that order).
struct NativeDtypeMaskQuestion {
  enum class Source : int { NONE = 0, LEGACY = 1, REGISTERED = 2, UNREGISTERED = 3 };
  Source source = Source::NONE;
  LongType descriptorHash = 0;
  int legacyFamily = 0;
  int legacyOpNum = -1;
  // REGISTERED: the registered row's name; UNREGISTERED: the asked row's.
  std::string rowName;
  // UNREGISTERED only.
  std::vector<NativeSampleCallIdentity> calls;
};

// Every KernelDTypeMask bit native admits for `row` (KernelLaneCoverage.h's kernelCoverageNativeDtypeMask, which is
// this), and in `question` what it was derived from.
uint32_t evaluateNativeDtypeMask(const KernelSpec& row, NativeDtypeMaskQuestion& question);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_RUNTIMEORACLELIVE_H
