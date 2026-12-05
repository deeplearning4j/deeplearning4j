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
#include <graph/kernelspec/EpilogueContracts.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/ProgramIdioms.h>

namespace sd {
namespace kernelspec {

namespace {

ProgramAttribute integers(const char* name, std::vector<LongType> values) {
  ProgramAttribute attribute;
  attribute.name = name;
  attribute.kind = ProgramAttribute::Kind::INTEGERS;
  attribute.integers = std::move(values);
  return attribute;
}

ProgramAttribute reals(const char* name, std::vector<double> values) {
  ProgramAttribute attribute;
  attribute.name = name;
  attribute.kind = ProgramAttribute::Kind::REALS;
  attribute.reals = std::move(values);
  return attribute;
}

}  // namespace

namespace {

// classifyMatmulProgramEpilogue with the program's one epilogue parameter named as either the bias or (an
// eager GEMM reading its caller-supplied output) the prior output C.
EpilogueDescriptor classifyMatmulProgramEpilogueAs(const MatmulProgram& program, const std::vector<double>& scalars,
                                                   bool parameterIsPriorOutput) {
  EpilogueDescriptor d;
  if (!program.ok()) {
    d.reason = program.error;
    return d;
  }
  if (program.hasLeftPrologue() || !program.passes.empty() || program.extraAccumulators != 0) {
    d.reason = "a contraction with a left prologue, K-axis passes or extra accumulators is a composite region, "
               "not one vendor epilogue";
    return d;
  }
  if (!program.hasEpilogue()) return d;  // the bare accumulator
  EpilogueOperands operands;
  operands.accumulator = 0;
  if (program.epilogueParams()) {
    if (program.numParams != 1) {
      d.reason = "an epilogue with " + std::to_string(program.numParams) + " parameters is not one bias";
      return d;
    }
    // Epilogue parameters bind after every pass result and extra accumulator
    // (none here): INPUT(1) is the bias, or the prior output C.
    if (parameterIsPriorOutput) {
      operands.prior = 1;
    } else {
      operands.bias = 1;
    }
  }
  return classifyEpilogueGraph(program.epilogue, operands, scalars);
}

}  // namespace

EpilogueDescriptor classifyMatmulProgramEpilogue(const MatmulProgram& program, const std::vector<double>& scalars) {
  return classifyMatmulProgramEpilogueAs(program, scalars, false);
}

EpilogueDescriptor classifyMatmulContractEpilogue(const MatmulContract& contract) {
  if (!contract.supported()) {
    EpilogueDescriptor d;
    d.reason = contract.reason;
    return d;
  }
  // An eager GEMM whose nonzero beta reads its caller-supplied output: that output is the epilogue's one
  // parameter (matmulGemmPriorOutputProgram), never a bias.
  return classifyMatmulProgramEpilogueAs(contract.program, contract.scalars, contract.priorOutputInput >= 0);
}

std::vector<ProgramAttribute> epilogueProgramAttributes(const EpilogueDescriptor& d) {
  if (!d.recognised()) return {};
  std::vector<ProgramAttribute> attributes = {integers("epilogue_family", {static_cast<LongType>(epilogueFamily(d))}),
          reals("epilogue_linear", {d.alpha, d.hasBetaTerm ? 1.0 : 0.0, d.betaTerm}),
          integers("epilogue_bias", {d.bias ? 1 : 0}),
          integers("epilogue_activation", {static_cast<LongType>(d.activation)}),
          reals("epilogue_parameters", {d.activationScale, d.clampLow, d.clampHigh, d.activationAlpha,
                                        d.clampLowCompare, d.clampHighCompare}),
          integers("epilogue_numerics", {static_cast<LongType>(d.numerics), static_cast<LongType>(d.activationNumerics)}),
          integers("epilogue_pick", {static_cast<LongType>(d.activationPick.hazards), d.activationPick.nanWinner,
                                     d.activationPick.tieWinner, static_cast<LongType>(d.clampNan)}),
          integers("epilogue_residual",
                   {static_cast<LongType>(d.residual), static_cast<LongType>(d.residualNumerics)})};
  // Additive: only a prior-output epilogue carries it, so every existing mapping keeps its exact attribute
  // list and the strict "omits semantic attribute" rule keeps a mapping that never projects it off such a
  // region.
  if (d.priorOutput) attributes.push_back(reals("epilogue_prior", {1.0, d.priorScale}));
  return attributes;
}

bool isDenseGemmRow(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::MATMUL || row->matmulExpansion != MatmulExpansion::GEMM)
    return false;
  const MatmulArgSpec& a = row->matmulArgs;
  return row->matmulEpilogue.empty() && a.biasInput < 0 && !a.axesFromIArgs && !a.operandLists &&
         a.packedWeightFormatIArg < 0 && !a.rmsNormContractions && !a.optionalBias && a.leftRowDims == 0 &&
         !a.mixedStorage && !a.fixedGemm;
}

bool isBiasedGemmRow(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::MATMUL || row->matmulExpansion != MatmulExpansion::GEMM ||
      row->matmulEpilogue.empty())
    return false;
  const MatmulArgSpec& a = row->matmulArgs;
  if (a.biasInput < 0 || a.optionalBias || a.axesFromIArgs || a.operandLists || a.packedWeightFormatIArg >= 0 ||
      a.rmsNormContractions || a.leftRowDims != 0 || a.mixedStorage || a.fixedGemm)
    return false;
  const EpilogueDescriptor own = classifyMatmulProgramEpilogue(matmulProgramOf(*row), {});
  return own.recognised() && own.bias && own.activation == EpilogueActivation::NONE &&
         own.residual == EpilogueResidual::NONE && own.linearIdentity();
}

bool isDenseConvRow(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::CONVOLUTION || row->convolutionCausal ||
      row->convolutionEpilogue)
    return false;
  switch (row->convolutionExpansion) {
    case ConvolutionExpansion::CONV_IM2COL_GEMM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM:
      return true;
    default:
      return false;
  }
}

bool isBiasAddRow(const KernelSpec* row) { return metaIsAdditiveBody(row); }

bool isDenseNormRow(const KernelSpec* row) {
  if (row == nullptr) return false;
  NormRegionKind kind;
  if (!classifyNormRegionKind(*row, &kind).empty()) return false;
  return kind == NormRegionKind::BATCHNORM;
}

bool rowScalarValues(const KernelSpec& row, const double* tArgs, int numTArgs, std::vector<double>& values,
                     std::string& reason) {
  values.clear();
  values.reserve(row.scalars.size());
  for (const ScalarParamSpec& scalar : row.scalars) {
    double value = 0.0;
    if (!resolveScalarParam(scalar, tArgs, numTArgs, value, reason)) return false;
    values.push_back(value);
  }
  return true;
}

EpilogueDescriptor classifyActivationRow(const KernelSpec* row, const double* tArgs, int numTArgs) {
  EpilogueDescriptor d;
  if (row == nullptr) {
    d.reason = "the op has no row";
    return d;
  }
  if (row->category != KernelCategory::UNARY_ELEMENTWISE || row->body.empty()) {
    d.reason = row->name + " is not a unary per-element row with a body";
    return d;
  }
  std::vector<double> scalars;
  std::string reason;
  if (!rowScalarValues(*row, tArgs, numTArgs, scalars, reason)) {
    d.reason = row->name + ": " + reason;
    return d;
  }
  return classifyActivationBody(row->body, scalars);
}

EpilogueDescriptor classifyActivationRow(const KernelSpec* row, const double* tArgs, int numTArgs,
                                         DataType storage) {
  if (row == nullptr || row->body.empty() || kernelExprTArgInputCount(row, 1, numTArgs) == 0)
    return classifyActivationRow(row, tArgs, numTArgs);
  EpilogueDescriptor d;
  // One tensor input, the rest bound from tArgs: the row's own per-element
  // body over constants (kernelExprTArgInputs, as every lane binds them).
  if (row->category != KernelCategory::UNARY_ELEMENTWISE && row->category != KernelCategory::BINARY_ELEMENTWISE) {
    d.reason = row->name + " is not a per-element row";
    return d;
  }
  if (storage == DataType::UNKNOWN) {
    d.reason = row->name + ": its tArg-bound inputs need the storage type, which is unknown";
    return d;
  }
  const std::string rejection = kernelExprTArgInputRejection(row, 1, tArgs, numTArgs);
  if (!rejection.empty()) {
    d.reason = rejection;
    return d;
  }
  const KernelExprTArgInputs bound = bindKernelExprTArgInputs(row, {storage}, storage, tArgs, numTArgs);
  if (static_cast<int>(bound.values.size()) + 1 != row->numInputs) {
    d.reason = row->name + " binds " + std::to_string(bound.values.size()) + " of its " +
               std::to_string(row->numInputs - 1) + " non-element inputs from tArgs";
    return d;
  }
  for (DataType type : bound.types) {
    // A bound value held in a wider type than the element is not the
    // storage-rounded constant the activation descriptor states.
    if (type != storage) {
      d.reason = row->name + " binds a tArg input as " + DataTypeUtils::asString(type) + ", not the element's " +
                 DataTypeUtils::asString(storage);
      return d;
    }
  }
  std::vector<double> scalars;
  std::string reason;
  if (!rowScalarValues(*row, tArgs, numTArgs, scalars, reason)) {
    d.reason = row->name + ": " + reason;
    return d;
  }
  std::vector<std::pair<int, double>> inputs;
  for (size_t k = 0; k < bound.values.size(); ++k) inputs.emplace_back(static_cast<int>(k) + 1, bound.values[k]);
  // A compare row's compare words (KernelSpec::scalarBoundCompareInputs: body inputs numInputs + k).
  for (size_t k = 0; k < bound.compares.size() && k < row->scalarBoundCompareInputs.size(); ++k)
    inputs.emplace_back(row->scalarBoundCompareInputs[k], bound.compares[k]);
  return classifyActivationBody(row->body, scalars, inputs);
}

EpilogueDescriptor classifyActivationDispatch(const RowDispatch& dispatch) {
  EpilogueDescriptor d;
  // The row-level idiom surface (ProgramIdioms.h): only a MAP row's own body.
  if (mapRootNode(dispatch) == nullptr || dispatch.programSpec == nullptr) {
    d.reason = "the dispatch is not a MAP row with a body";
    return d;
  }
  // Inputs the MAP binds as constants (clipbyvalue's tArg bounds) are the
  // classifier's bound inputs, held in the element's storage exactly as
  // classifyActivationRow requires.
  const KernelExprMapPlan& map = dispatch.map;
  std::vector<std::pair<int, double>> bound;
  std::vector<int> valueBaked;
  // A value-baked input reading the same stream as an earlier one (clipbyvalue's tensor-form compare words alias
  // their bound tensors, planKernelExprMap): the matcher sees that earlier input.
  std::vector<std::pair<int, int>> aliases;
  for (size_t i = 0; i < map.inputs.size(); ++i) {
    if (map.inputs[i].valueBaked) {
      bool aliased = false;
      for (int earlier : valueBaked)
        if (map.inputs[static_cast<size_t>(earlier)].stream == map.inputs[i].stream) {
          aliases.emplace_back(static_cast<int>(i), earlier);
          aliased = true;
          break;
        }
      if (aliased) continue;
      // Real tensor operand (clipbyvalue's dynamic min/max): no value to
      // check against the element's storage here -- that is a run-time fact
      // the vendor primitive itself checks against the real NDArray, not a
      // classification-time one.
      valueBaked.push_back(static_cast<int>(i));
      continue;
    }
    if (!map.inputs[i].bound) continue;
    const DataType held = i < map.invocation.inputs.size() ? map.invocation.inputs[i] : DataType::UNKNOWN;
    if (held != map.invocation.storage) {
      d.reason = dispatch.programSpec->name + " binds input " + std::to_string(i) + " as " +
                 DataTypeUtils::asString(held) + ", not the element's " +
                 DataTypeUtils::asString(map.invocation.storage);
      return d;
    }
    bound.emplace_back(static_cast<int>(i), map.inputs[i].constant);
  }
  return classifyActivationBody(dispatch.programSpec->body, dispatch.scalars, bound, valueBaked, aliases);
}

}  // namespace kernelspec
}  // namespace sd
