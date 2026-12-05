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

#ifndef LIBND4J_KERNELSPEC_EPILOGUECONTRACTS_H
#define LIBND4J_KERNELSPEC_EPILOGUECONTRACTS_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

// EpilogueDescriptor (EpilogueDescriptor.h) over the central contracts and
// rows: the classification of MatmulProgram / ConvolutionContract epilogues,
// the projection of a family onto ProgramApiMapping attributes, and the
// row-derived predicates a fusion pass admits an epilogue chain from. Kept
// apart from the light descriptor header so eager vendor consumers do not pay
// for the contract headers.
namespace sd {
namespace kernelspec {

// The epilogue of a MATMUL program: INPUT(0) is the primary accumulator and,
// for a program whose parameters are epilogue-only (MatmulProgram::
// epilogueParams, xw_plus_b), the parameter right after every pass result and
// extra accumulator is the bias. A program with a left prologue, reduce passes
// or extra accumulators is a composite and never one vendor epilogue.
EpilogueDescriptor classifyMatmulProgramEpilogue(const MatmulProgram& program, const std::vector<double>& scalars);
EpilogueDescriptor classifyMatmulContractEpilogue(const MatmulContract& contract);

// (A CONVOLUTION row's own row-authored epilogue -- causal_conv1d's gate, a
// temporal convolution's coded activation -- is never a fusion producer's
// epilogue: isDenseConvRow excludes such rows, and a dense convolution's
// fused members reach its vendor primitive through the plan's offer
// (MatmulEpilogueBinding.h), not through its contract.)

// The family as ProgramApiMapping attributes, so a delegation lane's mapping
// projects (or constrains) them like any other semantic attribute:
//   epilogue_family      INTEGERS {EpilogueFamily ordinal}
//   epilogue_linear      REALS    {alpha, hasBetaTerm, betaTerm}
//   epilogue_bias        INTEGERS {bias}
//   epilogue_activation  INTEGERS {EpilogueActivation}
//   epilogue_parameters  REALS    {activationScale, clampLow, clampHigh, activationAlpha}
//   epilogue_numerics    INTEGERS {numerics, activationNumerics}
//   epilogue_pick        INTEGERS {hazards, nanWinner, tieWinner, clampNan}
//   epilogue_residual    INTEGERS {EpilogueResidual, residualNumerics}
// Empty for an unrecognised descriptor. Lists only ever grow at the end.
std::vector<ProgramAttribute> epilogueProgramAttributes(const EpilogueDescriptor& descriptor);

// ── row-derived fusion predicates (no op names) ─────────────────────────────

// A MATMUL row whose ABI is exactly one dense two-operand GEMM with the
// ordinary transpose/alpha/beta arguments: GEMM expansion, no row-authored
// epilogue, and no bias / counted-axis / operand-list / packed-weight /
// rms-prologue / fixed-GEMM / mixed-storage argument convention.
bool isDenseGemmRow(const KernelSpec* row);

// A MATMUL row that is one dense GEMM plus its OWN bias operand (the ABI's
// biasInput, required), whose row-authored epilogue classifies as exactly
// BIAS over an identity linear part (xw_plus_b: storageRound(acc) + bias).
// Such a producer has already applied its bias, so its fused chain starts at
// the next member (EpilogueProducer::BIASED_MATMUL), exactly like a
// convolution that consumed its own bias operand.
bool isBiasedGemmRow(const KernelSpec* row);

// A forward CONVOLUTION row whose output is one GEMM-shaped convolution a
// vendor convolution primitive computes, with its optional bias as operand 2
// (describeConvolutionBindings) and no row-authored epilogue: the plain,
// depthwise and transposed expansions. Excluded: causal_conv1d (its own
// sigmoid-gate epilogue), separable (the bias operand position depends on
// the pointwise operand's rank), pooling, im2col/col2im and every gradient.
bool isDenseConvRow(const KernelSpec* row);

// A per-element row whose body is exactly INPUT(0) + INPUT(1).
bool isBiasAddRow(const KernelSpec* row);

// A forward (inference-direction) batchnorm row -- NormRegion.h's
// classifyNormRegionKind(row) == NormRegionKind::BATCHNORM, never
// BATCHNORM_BP. The EpilogueProducer::NORM fusion candidate (FusionPass.cpp's
// NORM_ACTIVATION pass) is admitted only from such a row: the row's own
// gamma/beta already serve as the chain's affine part, so the chain never
// carries a BIAS or RESIDUAL member, only ACTIVATION.
bool isDenseNormRow(const KernelSpec* row);

// The row's scalar values for one invocation (its tArgs), in SCALAR_PARAM
// order; false with `reason` set when the invocation cannot bind them.
bool rowScalarValues(const KernelSpec& row, const double* tArgs, int numTArgs, std::vector<double>& values,
                     std::string& reason);

// The activation an activation row computes for one invocation (its body
// classified with the invocation's scalar values), or an unrecognised
// descriptor naming why.
EpilogueDescriptor classifyActivationRow(const KernelSpec* row, const double* tArgs, int numTArgs);
// The same for an invocation with one tensor input held in `storage`: a row
// whose remaining inputs the invocation binds from tArgs (clipbyvalue's
// bounds, a legacy scalar op's operand -- bindKernelExprTArgInputs) reads
// them as those constants. Rows binding nothing behave as above.
EpilogueDescriptor classifyActivationRow(const KernelSpec* row, const double* tArgs, int numTArgs,
                                         DataType storage);

// The same over a dispatched MAP row (ProgramIdioms.h mapRootNode), for
// delegation lanes that hold RowDispatch values.
EpilogueDescriptor classifyActivationDispatch(const RowDispatch& dispatch);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EPILOGUECONTRACTS_H
