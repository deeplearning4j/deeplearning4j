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

#ifndef LIBND4J_KERNELSPEC_CTCREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_CTCREGIONMAPPING_H

#include <graph/kernelspec/CtcContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// ADR-0159 Section 3p: the CTC/1 mapping builder and its one shared decode, for a CTC VendorPrimitive that takes the
// logits as log-probabilities, as the op does. No lane registers one: cuDNN's cudnnCTCLoss_v8 applies a softmax, and
// reaching native's result from it took a native edit of the vendor's loss and gradient, which a delegation never
// makes (ADR-0184; CtcContract.h states the difference).
//
// The projected attribute vocabulary (dispatchProgramMetadata's CTC case writes these; "constraint" names are
// matched at resolution AND projected onto the call, since resolution does not forward a constraint by itself; the
// shared dispatch tail's input_{shape,strides,order,storage}_0..3 and output_*_0 are projected as well):
//   ctc_op           {CtcOpKind}                                                  (constraint)
//   compute_type     {logitType}                                                  (constraint)
//   storage_type     {logitType}                                                  (constraint)
//   ctc_extents      {batch, maxFrames, classes, maxLabels}
//   ctc_blank        {rawBlank, blank}       (blank = normalizeCtcBlankIndex(rawBlank, classes))
//   ctc_index_types  {labelType, inputLengthType, labelLengthType}
//   ctc_normalization {CtcInputNormalization}
//   ctc_results      {emptyLossIsNegativeInfinity, zeroGradientOutsideFrames}
// Operands bind in the native op's order (ctc_loss: labels, logits, labelLengths, inputLengths); the
// length arrays stay device operands (never value-baked), so a CTC/1 call is capture-safe by
// construction and a vendor that needs host lengths (MIOpen's miopenCTCLoss) cannot be admitted.
namespace sd {
namespace kernelspec {

ProgramApiMapping ctcRegionMapping(const std::string& api, const std::string& entry, int revision,
                                   DataType storage, CtcOpKind op, ProgramRoute route = ProgramRoute::DELEGATE);

// The call's region as a CtcContract; `reason` is non-empty when the projected attributes do not
// state a complete region.
CtcContract decodeCtcRegion(const ResolvedProgramCall& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CTCREGIONMAPPING_H
