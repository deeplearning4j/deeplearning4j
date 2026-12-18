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
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/EinsumContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MatmulGemmFlags.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <ops/declarable/helpers/matmul.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {

// Exactly HALF/BFLOAT16 (ElementTypeTable.h's float kind at 16 bits): the two
// FP8 formats are also narrow floats but have no native GEMM path here.
bool narrowFloat(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.isFloat() && info.storageBits == 16;
}
// Every float the element table knows at 16 bits or wider: FLOAT32, DOUBLE
// and narrowFloat's HALF/BFLOAT16, excluding the two FP8 formats.
bool floatStorage(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.isFloat() && info.storageBits >= 16;
}

std::string typeName(DataType type) { return DataTypeUtils::asString(type); }

// Whether storage `from`, cast to `via` and then loaded into the accumulator
// `acc`, holds what the direct load of `from` into `acc` holds for every
// value: no cast, a cast to the accumulator type itself, or a float widening.
bool castLoadsExactly(DataType from, DataType via, DataType acc) {
  if (from == via || via == acc) return true;
  return DataTypeUtils::isR(from) && DataTypeUtils::isR(via) &&
         DataTypeUtils::sizeOf(from) < DataTypeUtils::sizeOf(via);
}

// native is the oracle: every float combination -- a typed-BLAS product (the
// homogeneous DOUBLE or FLOAT32 path, or HALF/BFLOAT16 contracted against
// their own type with AggregateType accumulation), a mixed float/narrow/
// integer combination with no typed BLAS path, or an all-integer one --
// computes in native's own generic compute type
// (sd::ops::helpers::mixedGemmComputeType, matmul.h): DOUBLE when any operand
// OR the output is DOUBLE, FLOAT32 for any other floating operand, INT64 when
// every operand is an integer. MmulHelper's mixed-storage paths (CPU
// MmulHelper.cpp mmulMxM/mmulMxV/dot, CUDA MmulHelper.cu the same three plus
// mmulNxN) cast every operand to that type, contract there and assign the
// result into the output -- so a DOUBLE product IS narrowed into a FLOAT/HALF/
// BFLOAT16 output once (fused_attention_projection's FLOAT activations times
// DOUBLE weights), and a FLOAT product widened into a DOUBLE output -- and the
// mixed GEMV (matmul.h ProductAccumulator) accumulates in the same
// AggregateType of the promoted triple. This rejects no combination native
// computes; it used to reject every DOUBLE-mixed one.
//
// The one case mixedGemmComputeType must NOT be asked to decide is a
// uniform-dtype, all-integer contract (a == b == z, neither operand real).
// native's MmulHelper::mmulMxM only falls through to the generic mixed-
// storage cast-and-recurse path (which is what mixedGemmComputeType models)
// when the operand storage types actually differ; a uniform dtype dispatches
// usualGemm<T, T, T> directly, whose accumulator is
// simdOps::AggregateType<T>::type (FloatAccumulatorPolicy::NATIVE_AGGREGATE):
// INT8/INT16 accumulate in INT32, UINT8/UINT16 in UINT32, and the 32/64-bit
// integers in themselves, never at mixedGemmComputeType's INT64; reporting
// INT64 here would claim a wider accumulator than native ever computes in.
DataType gemmAccumulator(DataType a, DataType b, DataType z) {
  if (a == b && b == z && !DataTypeUtils::isR(a))
    return floatAccumulatorOf(a, FloatAccumulatorPolicy::NATIVE_AGGREGATE);
  return sd::ops::helpers::mixedGemmComputeType(a, b, z);
}

}  // namespace

// See FloatAccumulatorPolicy's doc comments (MatmulContract.h) for the exact
// call site each policy replaces; this is the one place each rule is written.
// Declared in MatmulContract.h and called from other TUs, so it must not sit
// in the anonymous namespace around it.
DataType floatAccumulatorOf(DataType storage, FloatAccumulatorPolicy policy) {
  switch (policy) {
    case FloatAccumulatorPolicy::WIDEN_HALF_BF16:
      // narrowFloat is {HALF, BFLOAT16} and isFp8StorageType is {FLOAT8, FLOAT8_E5M2};
      // KernelSpec computes arithmetic in FLOAT32 over every sub-32-bit float storage
      // (bindLaneTypes's CENTRAL_COMPUTE_TYPE rule), while leaving integers, BOOL,
      // FLOAT32 and DOUBLE unchanged (unlike DataTypeUtils::accumulatorType, which also
      // widens narrow integers to INT32/UINT32).
      return (narrowFloat(storage) || isFp8StorageType(storage)) ? DataType::FLOAT32 : storage;
    case FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32:
      // Deliberately not DataTypeUtils::accumulatorType (ADR-0166): this
      // policy sends every non-DOUBLE storage, including BOOL and integers,
      // to FLOAT32, whereas accumulatorType leaves BOOL/>=32-bit integers at
      // their own identity. AccumulatorPolicyTypes.h holds the one statement of the rule, shared
      // with the kernels that name this accumulator as a C++ type (DoubleOrFloat32AccT).
      return doubleOrFloat32Accumulator(storage);
    case FloatAccumulatorPolicy::EXACT_DOUBLE_OR_FLOAT32:
      // AccumulatorPolicyTypes.h holds the one statement of the rule, shared with
      // the kernels that name it as a C++ type (ExactDoubleOrFloat32AccT).
      return exactDoubleOrFloat32Accumulator(storage);
    case FloatAccumulatorPolicy::INTEGER_PROMOTING:
      // floatStorage (DOUBLE/FLOAT32/HALF/BFLOAT16) takes its held-as type;
      // the two FP8 formats take FLOAT32, the carrier native runs an FP8 call
      // on (Fp8LegalizedCall.h: each FP8 operand converted exactly, the op at
      // the carrier, each FP8 output rounded once) -- an FP8 code is a UINT8
      // byte, but its value is a float, and a lane widening it into an integral
      // compute type reads only its truth (0 / 1);
      // INT32/UINT32/INT64/UINT64 (>=32-bit integers) stay themselves; every
      // other storage -- BOOL and the narrower integers -- promotes to INT32
      // (ElementTypeTable.h facts).
      // Deliberately not DataTypeUtils::accumulatorType (ADR-0166): that
      // function widens narrow integers by same-signedness (INT8->INT32,
      // UINT8->UINT32), not unconditionally to INT32 as this policy does,
      // and it widens narrow floats to FLOAT32 rather than their held-as type.
      if (floatStorage(storage)) return elementTypeInfo(storage).heldAs;
      if (isFp8StorageType(storage)) return DataType::FLOAT32;
      if (elementTypeInfo(storage).isInteger() && elementTypeInfo(storage).valueBits >= 32) return storage;
      return DataType::INT32;
    case FloatAccumulatorPolicy::NATIVE_AGGREGATE:
      // The one accumulator-property source (ADR-0166), which simdOps::AggregateType
      // (op_types.h) mirrors at compile time -- FP8 included.
      return DataTypeUtils::accumulatorType(storage);
  }
  return storage;
}

namespace {

// matmul (generic/blas/matmul.cpp): iArgs transposeA, transposeB, transZ,
// arithmetic; tArgs alpha, beta.
bool gemmIArg(const LongType* iArgs, int numIArgs, int k) {
  return numIArgs > k && iArgs != nullptr && iArgs[k] != 0;
}

double gemmAlpha(const double* tArgs, int numTArgs) { return numTArgs > 0 && tArgs != nullptr ? tArgs[0] : 1.0; }

double gemmBeta(const double* tArgs, int numTArgs) { return numTArgs > 1 && tArgs != nullptr ? tArgs[1] : 0.0; }

// The two checks matmulArgumentsReason reads from the call's arguments.
std::string gemmArgumentsReason(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                MatmulLaneCapabilities capabilities) {
  // Two independent gates (MatmulContract.h): SERIAL_K admits the K-order,
  // EVALUATES_EPILOGUE separately admits a nonzero beta.
  // A SERIAL_K lane still needs the epilogue capability below -- SERIAL_K
  // is not itself a license to receive beta; alpha/beta are always the
  // ordinary epilogue (matmulSlotProgram), never a lane-owned one.
  if (gemmIArg(iArgs, numIArgs, 3) && !hasMatmulLaneCapability(capabilities, MatmulLaneCapabilities::SERIAL_K))
    return "matmul's SERIAL_FMA arithmetic fixes a serial K order no vendor contraction keeps";
  const double beta = gemmBeta(tArgs, numTArgs);
  if (beta != 0.0 && !hasMatmulLaneCapability(capabilities, MatmulLaneCapabilities::EVALUATES_EPILOGUE))
    return "matmul requires the shared typed alpha/beta epilogue";
  return std::string();
}

// matmul_bp (generic/blas/matmul.cpp): iArgs transX, transY, transZ; tArg0
// alpha. Shared by every lane's describeMatmulBackwardProgram call below --
// never re-derived per lane.
bool matmulBackwardArgs(const SlotDescriptor& slot, bool& transX, bool& transY, bool& transZ, double& alpha,
                        std::string& reason) {
  const LongType* iArgs = slot.iArgs.data();
  const int numIArgs = static_cast<int>(slot.iArgs.size());
  if (gemmIArg(iArgs, numIArgs, 3)) {
    reason = "matmul_bp SERIAL_FMA is an inference-only arithmetic contract";
    return false;
  }
  // generic/blas/matmul.cpp defaults each omitted flag independently to 0.
  transX = gemmIArg(iArgs, numIArgs, 0);
  transY = gemmIArg(iArgs, numIArgs, 1);
  transZ = gemmIArg(iArgs, numIArgs, 2);
  alpha = gemmAlpha(slot.tArgs.data(), static_cast<int>(slot.tArgs.size()));
  return true;
}

}  // namespace

std::string matmulArgumentsReason(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                  MatmulLaneCapabilities capabilities) {
  return gemmArgumentsReason(iArgs, numIArgs, tArgs, numTArgs, capabilities);
}

// The "matmul" row's own call: every consumer that dispatches a GEMM part
// (matmul_bp / xw_plus_b_bp's independent GEMM parts, a RowGraph "matmul"
// node) states it here, never by hand.
bool matmulBackwardSyntheticSlot(bool transA, bool transB, bool transOut, double alpha, SlotDescriptor& gemm,
                                 std::string& reason) {
  return rowCallSlot("matmul", {transA ? 1 : 0, transB ? 1 : 0, transOut ? 1 : 0}, {alpha}, {}, gemm, reason);
}

bool rowCallSlot(const std::string& rowName, const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                 const std::vector<bool>& bArgs, SlotDescriptor& call, std::string& reason) {
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(rowName);
  if (row == nullptr) {
    reason = "a RowGraph node requires the shared '" + rowName + "' row, which is not registered";
    return false;
  }
  if (row->identity == KernelIdentityKind::NATIVE_FUSED) {
    reason = "a RowGraph node names the fused-chain member row '" + rowName +
             "', which is called only through fused_elementwise_chain with its member code";
    return false;
  }
  // The called op's declaration, read through the runtime oracles (RuntimeOracles.h).
  const OpDefinitionFacts op = opDefinitionFactsByHash(row->descriptorHash);
  call = SlotDescriptor();
  call.opHash = row->descriptorHash;
  call.opName = op.found && !op.name.empty() ? op.name : row->name;
  call.legacyFamily = row->legacyFamily;
  call.legacyOpNum = row->legacyOpNum;
  call.opTraits = op.found ? op.traits : row->traits;
  call.flags.structuralIArgCount = op.found ? op.structuralIArgs : -1;
  call.iArgs = iArgs;
  call.tArgs = tArgs;
  call.bArgs.reserve(bArgs.size());
  for (const bool b : bArgs) call.bArgs.push_back(b ? 1 : 0);
  call.sArgs = row->sampleStringArgs;
  return true;
}

// The "reduce_sum" row's own call over one axis: xw_plus_b_bp's dLdb part and
// a staged PEFT row's REDUCE member part state it here.
bool reduceSumAxisKeepDimsSyntheticSlot(int axis, bool keepDims, SlotDescriptor& reduceCall, std::string& reason) {
  return rowCallSlot("reduce_sum", {static_cast<LongType>(axis)}, {}, {keepDims}, reduceCall, reason);
}

DataType matmulGemmAccumulator(DataType a, DataType b, DataType z) { return gemmAccumulator(a, b, z); }

bool describeMatmulBackwardProgram(const SlotDescriptor& slot, MatmulBackwardProgram& program) {
  program.reason.clear();
  for (auto& stage : program.presentations)
    stage[0] = stage[1] = MatmulOperandPresentation::AS_IS;
  auto decline = [&](std::string why) {
    program.reason = std::move(why);
    return false;
  };
  const KernelSpec* row = slotRow(slot);
  if (row == nullptr || row->category != KernelCategory::MATMUL || !row->matmulBackwardPair)
    return decline("the op has no MATMUL backward-pair row");
  if (slot.inputs.size() != 3 || slot.outputs.size() != 2)
    return decline(row->name + " takes 3 inputs (x, y, gradOut) and 2 outputs (dLdx, dLdy), the slot wires " +
                   std::to_string(slot.inputs.size()) + " and " + std::to_string(slot.outputs.size()));
  bool transX = false, transY = false, transZ = false;
  double alpha = 1.0;
  if (!matmulBackwardArgs(slot, transX, transY, transZ, alpha, program.reason)) return false;
  const int xRank = static_cast<int>(slot.inputs[0].shape.size());
  const int yRank = static_cast<int>(slot.inputs[1].shape.size());
  const int epsRank = static_cast<int>(slot.inputs[2].shape.size());
  const std::string ranks = "x rank " + std::to_string(xRank) + ", y rank " + std::to_string(yRank) +
                            ", gradOut rank " + std::to_string(epsRank);
  // generic/blas/matmul.cpp's matmul_bp, case by case.
  if (epsRank == 0)
    return decline(row->name + "'s rank-0 gradOut takes native's scalar-product gradient, not a CONTRACT pair (" +
                   ranks + ")");
  if ((xRank == 2 && yRank > 2) || (xRank > 2 && yRank == 2))
    return decline(row->name + " of a rank-2 operand against a batched one sums its gradient over the batch "
                               "(native's batchSummedGradient), not a CONTRACT pair (" + ranks + ")");
  const bool yVector = yRank == 1, xVector = xRank == 1;
  if (yVector && (xRank != 2 || epsRank != 1))
    return decline(row->name + " of a rank-1 y is a CONTRACT pair only against a rank-2 x with a rank-1 gradOut (" +
                   ranks + ")");
  if (xVector && (yRank != 2 || epsRank != 1))
    return decline(row->name + " of a rank-1 x is a CONTRACT pair only against a rank-2 y with a rank-1 gradOut (" +
                   ranks + ")");
  // dLdx: matmul(eps, y, transZ, !transY, transX); for a rank-1 y, eps as an
  // [M,1] column times y as a [1,K] row (y read as a [K,1] column, transposed).
  if (!matmulBackwardSyntheticSlot(yVector ? false : transZ, yVector ? true : !transY, transX, alpha,
                                   program.contractions[0], program.reason))
    return false;
  // dLdy: matmul(x, eps, !transX, transZ, transY); for a rank-1 x, x as a
  // [K,1] column (read as a [1,K] row, transposed) times eps as a [1,N] row.
  if (!matmulBackwardSyntheticSlot(xVector ? true : !transX, xVector ? false : transZ, transY, alpha,
                                   program.contractions[1], program.reason))
    return false;
  if (yVector) program.presentations[0][0] = program.presentations[0][1] = MatmulOperandPresentation::COLUMN;
  if (xVector) program.presentations[1][0] = program.presentations[1][1] = MatmulOperandPresentation::ROW;
  return true;
}

// Single source of xw_plus_b_bp's transpose recipe (MatmulContract.h doc
// comment on the declaration). dLdx(logical) = gradOut . w(logical)^T;
// dLdw(logical) = x(logical)^T . gradOut -- the standard untransposed-
// forward matmul backward, expressed over the PHYSICAL (stored) x/w/dLdx/
// dLdw: a stored-transposed operand is read transposed (folded into
// transRight for w's dLdx read, transLeft for x's dLdw read) and a
// stored-transposed output is written transposed (transOut), numerically
// identical to transpose()-view-then-untransposed-GEMM.
XwPlusBBackwardRecipe xwPlusBBackwardRecipe(bool xTransposed, bool wTransposed) {
  XwPlusBBackwardRecipe recipe;
  recipe.dLdxTransLeft = false;
  recipe.dLdxTransRight = !wTransposed;
  recipe.dLdxTransOut = xTransposed;
  recipe.dLdwTransLeft = !xTransposed;
  recipe.dLdwTransRight = false;
  recipe.dLdwTransOut = wTransposed;
  return recipe;
}

bool describeMatmulComposedReduceProgram(const SlotDescriptor& slot, MatmulComposedReduceProgram& program) {
  program.reason.clear();
  auto decline = [&](std::string why) {
    program.reason = std::move(why);
    return false;
  };
  const KernelSpec* row = slotRow(slot);
  if (row == nullptr || row->category != KernelCategory::MATMUL || !row->matmulComposedReducePair)
    return decline("the op has no MATMUL composed-reduce row");
  if (slot.inputs.size() != 4 || slot.outputs.size() != 3)
    return decline(row->name + " takes 4 inputs (x, w, b, gradOut) and 3 outputs (dLdx, dLdw, dLdb), the slot "
                               "wires " + std::to_string(slot.inputs.size()) + " and " +
                               std::to_string(slot.outputs.size()));
  const int xRank = static_cast<int>(slot.inputs[0].shape.size());
  const int wRank = static_cast<int>(slot.inputs[1].shape.size());
  const int gradOutRank = static_cast<int>(slot.inputs[3].shape.size());
  if (xRank != 2 || wRank != 2 || gradOutRank != 2)
    return decline(row->name + " needs x, weights and gradOut at rank 2 (x rank " + std::to_string(xRank) +
                   ", weights rank " + std::to_string(wRank) + ", gradOut rank " + std::to_string(gradOutRank) + ")");
  // xw_plus_b_bp's own iArg(0)/iArg(1) ("x transposed" / "weights
  // transposed"): whether x/w/dLdx/dLdw are stored already-transposed.
  const bool xTransposed = !slot.iArgs.empty() && slot.iArgs[0] == 1;
  const bool wTransposed = slot.iArgs.size() > 1 && slot.iArgs[1] == 1;
  // Single source of the recipe (xwPlusBBackwardRecipe, MatmulContract.h):
  // the synthetic-slot path derives transA/transB/transOut from the
  // xTransposed/wTransposed facts instead of re-deriving them by hand.
  const XwPlusBBackwardRecipe recipe = xwPlusBBackwardRecipe(xTransposed, wTransposed);
  if (!matmulBackwardSyntheticSlot(/*transA=*/recipe.dLdxTransLeft, /*transB=*/recipe.dLdxTransRight,
                                   /*transOut=*/recipe.dLdxTransOut, /*alpha=*/1.0, program.dLdxGemm, program.reason))
    return false;
  if (!matmulBackwardSyntheticSlot(/*transA=*/recipe.dLdwTransLeft, /*transB=*/recipe.dLdwTransRight,
                                   /*transOut=*/recipe.dLdwTransOut, /*alpha=*/1.0, program.dLdwGemm, program.reason))
    return false;
  // dLdb = REDUCE_SUM(gradOut, axis 0, keepDims=true) -- native's own
  // dLdz->reduceAlongDimension(reduce::Sum, {0}); this synthetic reduce_sum
  // slot models it directly by requesting keepDims=true itself.
  if (!reduceSumAxisKeepDimsSyntheticSlot(0, true, program.dLdbReduce, program.reason)) return false;
  return true;
}

void MatmulBackwardProgram::presentOperand(int part, int operand, SlotOperand& op) const {
  if (part < 0 || part > 1 || operand < 0 || operand > 1)
    THROW_EXCEPTION("MatmulBackwardProgram::presentOperand: stage operand out of range");
  const MatmulOperandPresentation presentation = presentations[part][operand];
  if (presentation == MatmulOperandPresentation::AS_IS) return;
  const size_t rank = op.shape.size();
  if (rank != 1 || op.strides.size() != 1) {
    const std::string message = "MatmulBackwardProgram::presentOperand: stage " + std::to_string(part) +
                                " presents operand " + std::to_string(operand) + " of rank " + std::to_string(rank) +
                                ", but the program was described for a rank-1 operand there";
    THROW_EXCEPTION(message.c_str());
  }
  // generic/blas/matmul.cpp reshapes the vector in 'c' order: [L,1] or [1,L]
  // over the same elements, so its one stride carries over.
  const LongType length = op.shape[0];
  const LongType stride = op.strides[0];
  const bool column = presentation == MatmulOperandPresentation::COLUMN;
  op.shape = {column ? length : 1, column ? 1 : length};
  op.strides = {column ? stride : length * stride, stride};
  op.order = 'c';
}

std::string matmulArgumentsReason(const SlotDescriptor& slot, MatmulLaneCapabilities capabilities) {
  const KernelSpec* row = slotRow(slot);
  if (row && row->matmulArgs.fixedGemm) return {};
  if (row && (row->matmulArgs.axesFromIArgs || row->matmulArgs.operandLists || row->matmulArgs.biasInput >= 0 ||
              row->matmulArgs.packedWeightFormatIArg >= 0 || row->matmulArgs.rmsNormContractions)) return {};
  if (metaMatmulExpansion(row) != MatmulExpansion::GEMM) return std::string();
  return gemmArgumentsReason(slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), slot.tArgs.data(),
                             static_cast<int>(slot.tArgs.size()), capabilities);
}

MatmulProgram matmulProgramOf(const KernelSpec& row, int numInputs) {
  // Without its optional bias the row is the bare stored product.
  if (row.matmulArgs.optionalBias && numInputs == row.matmulArgs.biasInput) return matmulGemmProgram(1.0, 0.0);
  return matmulProgramOf(row);
}

MatmulProgram matmulSlotProgram(const KernelSpec& row, const SlotDescriptor& slot) {
  if (row.matmulArgs.fixedGemm) {
    const bool hasBias = row.matmulArgs.biasInput >= 0 &&
                         static_cast<int>(slot.inputs.size()) > row.matmulArgs.biasInput &&
                         !(row.name == "row_parallel_linear" && !slot.iArgs.empty() && slot.iArgs[0] > 1);
    return hasBias ? matmulProgramOf(row) : matmulGemmProgram(1.0, 0.0);
  }
  if (row.matmulArgs.axesFromIArgs || row.matmulArgs.operandLists || row.matmulArgs.biasInput >= 0)
    return matmulProgramOf(row, static_cast<int>(slot.inputs.size()));
  if (row.matmulExpansion == MatmulExpansion::GEMM) {
    const int numTArgs = static_cast<int>(slot.tArgs.size());
    return matmulGemmProgram(gemmAlpha(slot.tArgs.data(), numTArgs), gemmBeta(slot.tArgs.data(), numTArgs));
  }
  return matmulProgramOf(row);
}

std::vector<double> matmulGemmScalars(double alpha, double beta, DataType computeType) {
  std::vector<double> scalars;
  if (alpha != 1.0) scalars.push_back(alpha);
  if (beta != 0.0) {
    // Immutable-argument constant folding belongs here, once for every lane.
    // Use native's OWN separately-rounded primitive AFTER the AccT cast:
    // a finite DOUBLE beta overflowing FLOAT32 produces NaN, never +0.
    // Keep -0 as an explicit addend, not an algebraic identity elision.
    if (computeType == DataType::FLOAT32)
      scalars.push_back(static_cast<double>(ops::helpers::matmulMultiply(static_cast<float>(beta), 0.0f)));
    else if (computeType == DataType::DOUBLE)
      scalars.push_back(ops::helpers::matmulMultiply(beta, 0.0));
    else scalars.push_back(beta);
  }
  return scalars;
}

MatmulProgram matmulGemmProgram(double alpha, double beta, DataType computeType) {
  MatmulProgram program;
  const bool alphaActive = alpha != 1.0, betaActive = beta != 0.0;
  // The element table's (ElementTypeTable.h) float kind at >=32 bits is
  // exactly {FLOAT32, DOUBLE}.
  const ElementTypeInfo& computeInfo = elementTypeInfo(computeType);
  const bool boundCompute = computeInfo.isFloat() && computeInfo.storageBits >= 32;
  // Native reads a freshly zeroed framework output. beta*+0 is exactly a
  // signed-zero or NaN constant, but may be folded ONLY after AccT is known.
  // UNKNOWN retains the explicit MUL so no structurally-probed lane guesses
  // a width. Both forms preserve the separately-rounded alpha product/add.
  program.epilogue = exprGraphOf([=](ExprGraph& g) {
    Expr value = g.input(0);
    int scalar = 0;
    if (alphaActive) value = value * g.scalarParam(scalar++);
    if (betaActive) {
      Expr term = g.scalarParam(scalar);
      if (!boundCompute) term = term * g.c(0.0);
      value = value + term;
    }
    return value;
  });
  program.enforceEpiloguePolicy(boundCompute ? computeType : DataType::UNKNOWN);
  return program;
}

bool matmulGemmFlags(const KernelSpec* row, const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                     MatmulGemmFlags& flags) {
  flags = MatmulGemmFlags();
  if (row == nullptr || row->category != KernelCategory::MATMUL || row->matmulExpansion != MatmulExpansion::GEMM)
    return false;
  // Rows with their own argument convention (counted axes, operand lists, a bias, packed weights, a norm
  // prologue, row dims, an einsum equation) carry a GEMM expansion, but none of their iArgs or tArgs is a
  // GEMM flag: describeMatmulContract decodes them in their own branches above its GEMM case.
  const MatmulArgSpec& spec = row->matmulArgs;
  if (spec.axesFromIArgs || spec.operandLists || (spec.biasInput >= 0 && !spec.fixedGemm) ||
      spec.packedWeightFormatIArg >= 0 || spec.rmsNormContractions || spec.leftRowDims > 0 || row->einsumContraction)
    return false;
  // Native mmul(A, B, C, 1, 0) reads no argument: whatever the call carries, the flags are the defaults.
  if (spec.fixedGemm) return true;
  flags.transposeA = gemmIArg(iArgs, numIArgs, 0);
  flags.transposeB = gemmIArg(iArgs, numIArgs, 1);
  flags.transposeZ = gemmIArg(iArgs, numIArgs, 2);
  flags.serialFma = gemmIArg(iArgs, numIArgs, 3);
  flags.alpha = gemmAlpha(tArgs, numTArgs);
  flags.beta = gemmBeta(tArgs, numTArgs);
  return true;
}

bool matmulGemmFlags(const SlotDescriptor& slot, MatmulGemmFlags& flags) {
  const KernelSpec* row = slotRow(slot);
  if (row != nullptr && row->matmulArgs.fixedGemm && row->matmulArgs.biasInput >= 0 &&
      static_cast<int>(slot.inputs.size()) > row->matmulArgs.biasInput &&
      !(row->name == "row_parallel_linear" && !slot.iArgs.empty() && slot.iArgs[0] > 1)) {
    flags = MatmulGemmFlags();
    return false;
  }
  return matmulGemmFlags(row, slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), slot.tArgs.data(),
                         static_cast<int>(slot.tArgs.size()), flags);
}

// A row without GEMM flags (a fixed GEMM included) never reaches
// generic/blas/matmul.cpp's beta. != 0 also holds for NaN/Inf: a non-finite
// beta still reads (and poisons the result with) the output's current
// content, exactly as native does.
bool matmulGemmFlagsReadPriorOutput(bool decoded, const MatmulGemmFlags& flags) {
  return decoded && flags.beta != 0.0;
}

bool matmulReadsPriorOutput(const SlotDescriptor& slot) {
  MatmulGemmFlags flags;
  const bool decoded = matmulGemmFlags(slot, flags);
  return matmulGemmFlagsReadPriorOutput(decoded, flags);
}

std::vector<double> matmulGemmPriorOutputScalars(double alpha, double beta) {
  std::vector<double> scalars;
  if (alpha != 1.0) scalars.push_back(alpha);
  scalars.push_back(beta);
  return scalars;
}

MatmulProgram matmulGemmPriorOutputProgram(double alpha, DataType computeType, bool serialFma = false) {
  MatmulProgram program;
  const bool alphaActive = alpha != 1.0;
  // The output's current element is the program's one epilogue parameter
  // (MatmulProgram::epilogueParams): bound after the accumulator, read at
  // the output's own coordinates. MmulHelper's generic GEMM computes
  // alpha*acc + beta*z with each product rounded in AccT before the sum
  // (cpu/MmulHelper.cpp usualGemm); SERIAL_FMA (matmulSerialElement,
  // matmul.h:109) combines beta*z + alpha*acc with one fused multiply-add.
  program.numParams = 1;
  program.epilogue = exprGraphOf([=](ExprGraph& g) {
    Expr value = g.input(0);
    int scalar = 0;
    if (alphaActive) value = value * g.scalarParam(scalar++);
    if (serialFma) return g.ternary(ExprOp::FMA, g.scalarParam(scalar), g.input(1), value);
    return value + g.scalarParam(scalar) * g.input(1);
  });
  // The element table's (ElementTypeTable.h) float kind at >=32 bits is
  // exactly {FLOAT32, DOUBLE}.
  const ElementTypeInfo& computeInfo = elementTypeInfo(computeType);
  const bool boundCompute = computeInfo.isFloat() && computeInfo.storageBits >= 32;
  program.enforceEpiloguePolicy(boundCompute ? computeType : DataType::UNKNOWN);
  return program;
}

int matmulOperandListPairs(int numInputs) {
  // alpha, beta, then two equal, non-empty matrix lists.
  if (numInputs < 4 || (numInputs - 2) % 2 != 0) return 0;
  return (numInputs - 2) / 2;
}

MatmulBiasTransposes matmulBiasTransposes(const std::vector<LongType>& iArgs) {
  // generic/nn/xw_plus_b.cpp: INT_ARG(k) == 1, an absent iArg false.
  const auto flag = [&](size_t k) { return iArgs.size() > k && iArgs[k] == 1; };
  MatmulBiasTransposes transposes;
  transposes.transposeA = flag(0);
  transposes.transposeB = flag(1);
  transposes.reverseOutputAxes = flag(2);
  return transposes;
}

MatmulContract describeMatmulContract(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                      DataType outputType, MatmulLaneCapabilities capabilities) {
  MatmulContract c;
  c.outputType = outputType;
  c.row = slotRow(slot);
  if (c.row == nullptr || c.row->category != KernelCategory::MATMUL) {
    c.reason = "the op has no MATMUL row";
    return c;
  }
  const KernelSpec& row = *c.row;
  c.arguments = row.matmulArgs;
  c.biasInput = row.matmulArgs.biasInput;
  // Trailing inputs an eager executor wired with its caller-supplied
  // outputs' current contents (graph::SlotFlags::priorOutputInputs). Only an
  // op that reads its output may carry them; the contract never guesses.
  const int priorInputs = slot.flags.priorOutputInputs;
  const int numInputs = static_cast<int>(slot.inputs.size());
  const int numOutputs = static_cast<int>(slot.outputs.size());
  if (priorInputs != 0 && (priorInputs != numOutputs || priorInputs != 1 || !matmulReadsPriorOutput(slot))) {
    c.reason = row.name + " is wired " + std::to_string(priorInputs) +
               " prior-output operand(s), but its op reads no prior content of its one output";
    return c;
  }
  if (c.arguments.axesFromIArgs || c.arguments.operandLists || c.biasInput >= 0) {
    auto reject = [&](const std::string& why) { c.reason = why; return c; };
    const std::vector<LongType>& iArgs = slot.iArgs;
    const LongType numIArgs = static_cast<LongType>(iArgs.size());
    const auto bArg = [&](size_t k) { return slot.bArgs.size() > k && slot.bArgs[k] != 0; };
    const int n = numInputs;
    if (inputTypes.size() != static_cast<size_t>(n)) return reject("missing contraction operand dtypes");
    if (c.arguments.operandLists) {
      const int pairs = matmulOperandListPairs(n);
      if (pairs == 0 || numOutputs != pairs)
        return reject("operand-list contraction requires alpha, beta, paired A/B lists and one output per pair");
      if (numIArgs < 2) return reject("operand-list contraction requires transpose flags");
      if ((iArgs[0] != 0 && iArgs[0] != 1) || (iArgs[1] != 0 && iArgs[1] != 1))
        return reject("operand-list transpose flags must be 0 or 1");
      for (int i = 2; i < n; ++i)
        if (inputTypes[static_cast<size_t>(i)] != inputTypes[2])
          return reject("operand-list matrices must share one dtype");
      if (outputType != inputTypes[2]) return reject("operand-list output must share its matrices' dtype");
      c.alphaInput = 0;
      c.betaInput = 1;
      c.transposeA = iArgs[0] == 1;
      c.transposeB = iArgs[1] == 1;
      for (int i = 0; i < pairs; ++i) {
        c.leftInputs.push_back(2 + i);
        c.rightInputs.push_back(2 + pairs + i);
      }
      c.operandInputs = {c.leftInputs[0], c.rightInputs[0]};
    } else {
      // row_parallel_linear (llm_ops.cpp) adds its third bias input only when tpSize <= 1
      // (iArg 0 absent or <= 1); when tpSize > 1, Java adds bias after AllReduce.
      const bool rowParallelSkipBias =
          row.name == "row_parallel_linear" && c.biasInput >= 0 && n > c.biasInput && !iArgs.empty() && iArgs[0] > 1;
      const bool absentBias = c.biasInput >= 0 && c.arguments.optionalBias && (n == c.biasInput || rowParallelSkipBias);
      if ((n != (c.biasInput >= 0 ? 3 : 2) && !absentBias) || numOutputs != 1)
        return reject("contraction operand count disagrees with the row convention");
      if (absentBias) c.biasInput = -1;
      c.operandInputs = {0, 1};
      if (c.arguments.axesFromIArgs) {
        if (numIArgs < 2) return reject("tensor contraction requires two counted axis lists");
        const LongType leftCount = iArgs[0];
        if (leftCount < 0 || leftCount > numIArgs - 2) return reject("invalid left contraction-axis count");
        const LongType rightCount = iArgs[static_cast<size_t>(leftCount + 1)];
        if (rightCount != leftCount || leftCount + rightCount + 2 != numIArgs)
          return reject("contraction-axis lists have unequal or invalid lengths");
        c.leftAxes.assign(iArgs.begin() + 1, iArgs.begin() + 1 + leftCount);
        c.rightAxes.assign(iArgs.begin() + leftCount + 2, iArgs.end());
        c.reverseLeftAxes = bArg(0);
        c.reverseRightAxes = bArg(1);
        c.reverseOutputAxes = bArg(2);
      } else if (c.arguments.leftRowDims == 0 && !c.arguments.fixedGemm) {
        const MatmulBiasTransposes transposes = matmulBiasTransposes(iArgs);
        c.transposeA = transposes.transposeA;
        c.transposeB = transposes.transposeB;
        c.reverseOutputAxes = transposes.reverseOutputAxes;
      }
    }
    const auto left = inputTypes[static_cast<size_t>(c.operandInputs[0])];
    const auto right = inputTypes[static_cast<size_t>(c.operandInputs[1])];
    if (c.arguments.operandLists) {
      c.accumulatorType = gemmAccumulator(left, right, outputType);
    } else if (c.arguments.mixedStorage) {
      // MmulHelper's mixed GEMM reads each operand in its own storage. The bias
      // is cast to the output type, which a lane reproduces by loading it into
      // the accumulator and rounding it to storage: exact unless that load
      // rounds and the output is narrower than the accumulator.
      c.accumulatorType = gemmAccumulator(left, right, outputType);
      if (c.accumulatorType == DataType::UNKNOWN) return reject("unsupported contraction compute dtype");
      if (c.biasInput >= 0) {
        const DataType bias = inputTypes[static_cast<size_t>(c.biasInput)];
        const DataType acc = c.accumulatorType;
        const bool loadsExactly = bias == acc || (DataTypeUtils::isR(bias) && DataTypeUtils::isR(acc) &&
                                                  DataTypeUtils::sizeOf(bias) < DataTypeUtils::sizeOf(acc));
        if (!loadsExactly && outputType != acc)
          return reject(row.name + " casts its " + typeName(bias) + " bias to " + typeName(outputType) +
                        ", which loading it into " + typeName(acc) + " first rounds differently");
      }
    } else {
      // tensormmul.cpp and xw_plus_b.cpp cast mismatched operands to their
      // pairwise result type and contract that pair; xw_plus_b then casts
      // the bias to it as well. A lane loads each operand's own storage into
      // the accumulator, so a cast that rounds differently is declined.
      const DataType contracted = left == right ? left : DataTypeUtils::pickPairwiseResultType(left, right);
      c.accumulatorType = gemmAccumulator(contracted, contracted, outputType);
      if (c.accumulatorType == DataType::UNKNOWN) return reject("unsupported contraction compute dtype");
      for (DataType type : {left, right}) {
        if (!castLoadsExactly(type, contracted, c.accumulatorType))
          return reject(row.name + " casts " + typeName(type) + " to " + typeName(contracted) +
                        " before contracting in " + typeName(c.accumulatorType) +
                        ", a rounding its program does not state");
      }
      if (c.biasInput >= 0) {
        const DataType bias = inputTypes[static_cast<size_t>(c.biasInput)];
        // When the row's epilogue explicitly states storageRound(g.input(1)) and outputType == contracted,
        // loading bias into the accumulator without rounding first reproduces native's cast to outputType.
        bool epilogueRoundsBias = false;
        if (outputType == contracted && !row.matmulEpilogue.empty()) {
          const auto& nodes = row.matmulEpilogue.nodes();
          for (const ExprNode& n : nodes) {
            if (n.op == ExprOp::STORAGE_ROUND && n.a >= 0 &&
                static_cast<size_t>(n.a) < nodes.size() &&
                nodes[static_cast<size_t>(n.a)].op == ExprOp::INPUT &&
                nodes[static_cast<size_t>(n.a)].index == 1) {
              epilogueRoundsBias = true;
              break;
            }
          }
        }
        const bool biasLoadsExactlyIntoAcc =
            bias == c.accumulatorType ||
            (DataTypeUtils::isR(bias) && DataTypeUtils::isR(c.accumulatorType) &&
             DataTypeUtils::sizeOf(bias) < DataTypeUtils::sizeOf(c.accumulatorType));
        if (!(epilogueRoundsBias && biasLoadsExactlyIntoAcc) &&
            !castLoadsExactly(bias, contracted, c.accumulatorType))
          return reject(row.name + " casts " + typeName(bias) + " to " + typeName(contracted) +
                        " before contracting in " + typeName(c.accumulatorType) +
                        ", a rounding its program does not state");
      }
    }
    if (c.accumulatorType == DataType::UNKNOWN) return reject("unsupported contraction compute dtype");
    c.program = matmulGemmProgram(1.0, 0.0, c.accumulatorType);
    if (c.arguments.operandLists) {
      c.listEpilogue = row.matmulEpilogue;
      if (c.listEpilogue.empty()) return reject("operand-list contraction has no row-authored epilogue");
    }
    if (c.biasInput >= 0) {
      c.numParams = c.program.numParams = 1;
      c.operandInputs = {0, c.biasInput, 1};
      c.program.epilogue = row.matmulEpilogue;
      if (c.program.epilogue.empty()) return reject("bias contraction has no row-authored epilogue");
    }
    return c;
  }
  if (row.einsumContraction) {
    // (ADR-0141 Sec 1): einsum has no ROW-fixed GEMM shape --
    // only the exact two-operand, no-physical-permute case
    // (EinsumPairwiseRoles::isPlainBatchedGemm, EinsumContract.h) reduces to
    // one GEMM this contract can model; every other arity/equation shape
    // declines here with EinsumContract's own per-slot reason, never as a
    // silent "no MATMUL program" the way an ordinary NONE-expansion row
    // would via matmulSlotProgram below.
    const EinsumContract ec = describeEinsumContract(slot, inputTypes, outputType);
    if (!ec.reducesToPlainGemm()) {
      c.reason = ec.reason.empty() ? (row.name + " does not reduce to one GEMM: its equation needs " +
                                       (ec.supported() ? "an operand or output permute this contract does not model"
                                                        : "a decomposition this contract does not model"))
                                    : ec.reason;
      return c;
    }
    c.numParams = 0;
    c.numRights = 1;
    const size_t wired = 2;
    if (inputTypes.size() != wired || numInputs != static_cast<int>(wired) || numOutputs != 1) {
      c.reason = row.name + " two-operand GEMM form takes 2 inputs and one output, the slot wires " +
                 std::to_string(numInputs) + " and " + std::to_string(numOutputs);
      return c;
    }
    c.operandInputs = {0, 1};
    c.transposeA = false;
    c.transposeB = false;
    c.kind = MatmulProgramKind::TILED_DOT;
    c.alpha = 1.0;
    c.beta = 0.0;
    c.accumulatorType = gemmAccumulator(inputTypes[0], inputTypes[1], outputType);
    if (c.accumulatorType == DataType::UNKNOWN) {
      // einsum's two-operand GEMM is MmulHelper::mmul (helpers/impl/einsum.cpp), so its accumulator is
      // gemmAccumulator's native rule; only a dtype native's GEMM has no compute type for reaches here.
      c.reason = row.name + " has no native GEMM compute type for " + typeName(inputTypes[0]) + " x " +
                 typeName(inputTypes[1]) + " -> " + typeName(outputType);
      return c;
    }
    c.scalars = matmulGemmScalars(c.alpha, c.beta, c.accumulatorType);
    c.program = matmulGemmProgram(c.alpha, c.beta, c.accumulatorType);
    // The element table's (ElementTypeTable.h) float kind at >=32 bits is
    // exactly {FLOAT32, DOUBLE}.
    {
      const ElementTypeInfo& accInfo = elementTypeInfo(c.accumulatorType);
      if (accInfo.isFloat() && accInfo.storageBits >= 32) c.program.enforceEpiloguePolicy(c.accumulatorType);
    }
    return c;
  }
  c.program = matmulSlotProgram(row, slot);
  if (!c.program.ok()) {
    c.reason = c.program.error;
    return c;
  }
  c.numParams = c.program.numParams;
  c.numRights = 1 + c.program.extraAccumulators;
  const size_t wired = static_cast<size_t>(1 + c.numParams + c.numRights);
  const size_t presented = wired + static_cast<size_t>(priorInputs);
  if (inputTypes.size() != presented || numInputs != static_cast<int>(presented) || numOutputs != 1) {
    c.reason = row.name + " takes " + std::to_string(wired) + " inputs" +
               (priorInputs != 0 ? " plus its prior output" : "") + " and one output, the slot wires " +
               std::to_string(numInputs) + " and " + std::to_string(numOutputs);
    return c;
  }
  for (size_t k = 0; k < wired; ++k) c.operandInputs.push_back(static_cast<int>(k));
  const DataType a = inputTypes[0];

  switch (row.matmulExpansion) {
    case MatmulExpansion::NONE:
      // matmulProgramOf rejected it above.
      break;
    case MatmulExpansion::GEMM: {
      c.reason = matmulArgumentsReason(slot, capabilities);
      if (!c.reason.empty()) return c;
      MatmulGemmFlags flags;
      if (!matmulGemmFlags(slot, flags)) {
        c.reason = row.name + " takes no two-operand GEMM arguments";
        return c;
      }
      c.transposeA = flags.transposeA;
      c.transposeB = flags.transposeB;
      if (flags.transposeZ) {
        // transZ: MmulHelper multiplies input 1 by input 0, each presented
        // with the other's transpose negated, and accumulates in input 1's
        // storage.
        c.operandInputs = {1, 0};
        const bool transposeA = c.transposeA;
        c.transposeA = !c.transposeB;
        c.transposeB = !transposeA;
      }
      c.kind = flags.serialFma ? MatmulProgramKind::SERIAL_FMA : MatmulProgramKind::TILED_DOT;
      if (c.kind == MatmulProgramKind::SERIAL_FMA &&
          !ops::helpers::matmulSerialStorageSupported(inputTypes[static_cast<size_t>(c.operandInputs[0])],
                                                     inputTypes[static_cast<size_t>(c.operandInputs[1])], outputType)) {
        c.reason = row.name + " SERIAL_FMA storage tuple is not supported by the native contract";
        return c;
      }
      c.alpha = flags.alpha;
      c.beta = flags.beta;
      c.accumulatorType = gemmAccumulator(inputTypes[static_cast<size_t>(c.operandInputs[0])],
                                          inputTypes[static_cast<size_t>(c.operandInputs[1])], outputType);
      // Rebuild with the known AccT so beta*+0 folds once on the host with
      // native's primitive; the unbound program leaves that MUL to each
      // lane's constant folder, which may drop the zero's sign. numParams
      // and extraAccumulators are unchanged, so the wiring check holds.
      c.scalars = matmulGemmScalars(c.alpha, c.beta, c.accumulatorType);
      c.program = matmulGemmProgram(c.alpha, c.beta, c.accumulatorType);
      if (priorInputs != 0) {
        // A caller-supplied output: beta multiplies its current content, not
        // the +0 a framework-allocated output holds (matmulReadsPriorOutput
        // guarantees beta != 0 here).
        const int prior = static_cast<int>(wired);
        if (inputTypes[static_cast<size_t>(prior)] != outputType) {
          c.reason = row.name + " prior-output operand holds " + typeName(inputTypes[static_cast<size_t>(prior)]) +
                     ", not the output's " + typeName(outputType);
          return c;
        }
        c.priorOutputInput = prior;
        c.scalars = matmulGemmPriorOutputScalars(c.alpha, c.beta);
        c.program = matmulGemmPriorOutputProgram(c.alpha, c.accumulatorType,
                                                 c.kind == MatmulProgramKind::SERIAL_FMA);
        c.numParams = c.program.numParams;
        // Role order: the left operand, the epilogue parameter, the right.
        c.operandInputs.insert(c.operandInputs.begin() + 1, prior);
      }
      break;
    }
    case MatmulExpansion::RMS_NORM_LINEAR: {
      // rms_norm_linear (llm_ops.cpp): epsilon is tArg 0, 1e-6f without; the
      // output has the input's type; the row math and the GEMM run in
      // AggregateType<promote_type3<T, G, W>> (helpers::rmsNormLinear).
      const double eps = !slot.tArgs.empty() ? slot.tArgs[0] : static_cast<double>(1e-6f);
      if (!std::isfinite(eps) || eps < 0) {
        c.reason = "epsilon " + std::to_string(eps) + " is not finite and nonnegative";
        return c;
      }
      c.scalars.push_back(eps);
      for (DataType type : inputTypes) {
        if (!floatStorage(type)) {
          c.reason = row.name + " takes floating operands, not " + typeName(type);
          return c;
        }
      }
      if (outputType != a) {
        c.reason = row.name + " stores the input's type " + typeName(a) + ", not " + typeName(outputType);
        return c;
      }
      // ADR-0166: every inputTypes entry is already proven floatStorage above, so
      // DataTypeUtils::accumulatorType on the pairwise-folded join gives the identical
      // DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer the hand-rolled anyDouble loop
      // computed, through the one canonical join instead of a local copy.
      {
        DataType joinedType = inputTypes[0];
        for (size_t idx = 1; idx < inputTypes.size(); ++idx)
          joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, inputTypes[idx]);
        c.accumulatorType = DataTypeUtils::accumulatorType(joinedType);
      }
      // The contraction is native's ordinary GEMM at every dtype: rmsNormLinear_
      // (helpers/cpu/rms_norm.cpp) calls MmulHelper::mmul, which runs host BLAS (dgemm for
      // DOUBLE, sgemm for FLOAT32) -- never matmulSerial. So the kind stays TILED_DOT for
      // DOUBLE too. GEMM's own SERIAL_FMA comes from its iArg 3 (native's serial matmul
      // flag, the gemmIArg branch above), never from the storage dtype.
      break;
    }
    case MatmulExpansion::FUSED_GEMM_SWIGLU: {
      // fused_gemm_swiglu (llm_ops.cpp): iArg[0] != 0 selects transposeB ([N, K] weights)
      // with bit-exact SERIAL_FMA accumulation, handled by native tryFusedGemmSwiGLUSerialFma.
      if (!slot.iArgs.empty() && slot.iArgs[0] != 0) {
        c.reason = row.name + " transposeB serial-FMA mode uses native fused helper";
        return c;
      }
      // fused_gemm_swiglu (llm_ops.cpp): gate and up are each MmulHelper's
      // x x W into the output's type, which is the input's.
      if (outputType != a) {
        c.reason = row.name + " stores the input's type " + typeName(a) + ", not " + typeName(outputType);
        return c;
      }
      if (row.matmulArgs.rmsNormContractions) {
        const double epsilon = !slot.tArgs.empty() ? slot.tArgs[0] : 1e-5;
        if (!std::isfinite(epsilon) || epsilon < 0) {
          c.reason = "normalization epsilon is not finite and nonnegative";
          return c;
        }
        c.scalars.push_back(epsilon);
        for (DataType type : inputTypes) {
          if (!floatStorage(type)) { c.reason = "normalized contractions require floating operands"; return c; }
        }
        // ADR-0166: every inputTypes entry is proven floatStorage just above, so
        // DataTypeUtils::accumulatorType on the pairwise-folded join gives the identical
        // DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer the hand-rolled anyDouble loop
        // computed, through the one canonical join instead of a local copy.
        {
          DataType joinedType = inputTypes[0];
          for (size_t idx = 1; idx < inputTypes.size(); ++idx)
            joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, inputTypes[idx]);
          c.accumulatorType = DataTypeUtils::accumulatorType(joinedType);
        }
        break;
      }
      c.accumulatorType = gemmAccumulator(a, inputTypes[static_cast<size_t>(1 + c.numParams)], outputType);
      for (int j = 1; j < c.numRights && c.accumulatorType != DataType::UNKNOWN; ++j) {
        if (gemmAccumulator(a, inputTypes[static_cast<size_t>(1 + c.numParams + j)], outputType) != c.accumulatorType)
          c.accumulatorType = DataType::UNKNOWN;
      }
      break;
    }
  }
  // GEMM's program and scalars are built in its own case, once AccT is known: the folded
  // beta*+0 form for a framework-allocated output, matmulGemmPriorOutputProgram for a
  // caller-supplied one. Rebuilding them here replaced the prior-output form with the fold
  // while priorOutputInput and numParams still named the z operand, so beta read +0, not z.
  // The element table's (ElementTypeTable.h) float kind at >=32 bits is
  // exactly {FLOAT32, DOUBLE}.
  {
    const ElementTypeInfo& accInfo = elementTypeInfo(c.accumulatorType);
    if (accInfo.isFloat() && accInfo.storageBits >= 32) c.program.enforceEpiloguePolicy(c.accumulatorType);
  }
  if (c.accumulatorType == DataType::UNKNOWN) {
    const std::vector<DataType> roleTypes = c.operandsOf(inputTypes);
    std::string operands = typeName(roleTypes[0]);
    for (size_t k = 1; k < roleTypes.size(); ++k) operands += " x " + typeName(roleTypes[k]);
    c.reason = row.name + " computes " + operands + " -> " + typeName(outputType) +
               " in its first operand's storage, not as one product of a wider type";
  }
  return c;
}

MatmulContractionLayout describeMatmulContractionLayout(const MatmulContract& contract,
                                                       const std::vector<LongType>& leftShape,
                                                       const std::vector<LongType>& rightShape) {
  MatmulContractionLayout layout;
  auto reject = [&](const std::string& why) { layout.reason = why; return layout; };
  if (!contract.supported() || !contract.arguments.axesFromIArgs)
    return reject("no counted-axis contraction contract");
  if (contract.leftAxes.size() != contract.rightAxes.size()) return reject("unequal contraction-axis counts");
  auto axes = [&](const std::vector<LongType>& raw, int rank, bool reverse, std::vector<int>& normalized) {
    std::vector<bool> seen(static_cast<size_t>(rank), false);
    for (LongType axis : raw) {
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return false;
      const int original = reverse ? rank - 1 - static_cast<int>(axis) : static_cast<int>(axis);
      if (seen[static_cast<size_t>(original)]) return false;
      seen[static_cast<size_t>(original)] = true;
      normalized.push_back(original);
    }
    return true;
  };
  std::vector<int> leftAxes, rightAxes, leftFree, rightFree;
  if (!axes(contract.leftAxes, static_cast<int>(leftShape.size()), contract.reverseLeftAxes, leftAxes) ||
      !axes(contract.rightAxes, static_cast<int>(rightShape.size()), contract.reverseRightAxes, rightAxes))
    return reject("tensor contraction axis is out of range or repeated");
  auto freeAxes = [](int rank, bool reverse, const std::vector<int>& contracted, std::vector<int>& free) {
    for (int i = 0; i < rank; ++i) {
      const int axis = reverse ? rank - 1 - i : i;
      if (std::find(contracted.begin(), contracted.end(), axis) == contracted.end()) free.push_back(axis);
    }
  };
  freeAxes(static_cast<int>(leftShape.size()), contract.reverseLeftAxes, leftAxes, leftFree);
  freeAxes(static_cast<int>(rightShape.size()), contract.reverseRightAxes, rightAxes, rightFree);
  for (size_t i = 0; i < leftAxes.size(); ++i)
    if (leftShape[static_cast<size_t>(leftAxes[i])] != rightShape[static_cast<size_t>(rightAxes[i])])
      return reject("tensor contraction paired-axis extents differ");
  auto product = [](const std::vector<LongType>& shape, const std::vector<int>& dims, LongType& result) {
    result = 1;
    for (int axis : dims) {
      const LongType extent = shape[static_cast<size_t>(axis)];
      if (extent < 0 || (extent > 0 && result > std::numeric_limits<LongType>::max() / extent)) return false;
      result *= extent;
    }
    return true;
  };
  LongType m, n, k;
  if (!product(leftShape, leftFree, m) || !product(rightShape, rightFree, n) || !product(leftShape, leftAxes, k))
    return reject("tensor contraction shape product overflows");
  if (n > 0 && m > std::numeric_limits<LongType>::max() / n)
    return reject("tensor contraction output element count overflows");
  layout.leftPermutation = leftFree;
  layout.leftPermutation.insert(layout.leftPermutation.end(), leftAxes.begin(), leftAxes.end());
  layout.rightPermutation = rightAxes;
  layout.rightPermutation.insert(layout.rightPermutation.end(), rightFree.begin(), rightFree.end());
  layout.leftMatrixShape = {m, k};
  layout.rightMatrixShape = {k, n};
  for (int a : leftFree) layout.contractionShape.push_back(leftShape[static_cast<size_t>(a)]);
  for (int a : rightFree) layout.contractionShape.push_back(rightShape[static_cast<size_t>(a)]);
  layout.outputShape = layout.contractionShape;
  for (int i = 0; i < static_cast<int>(layout.outputShape.size()); ++i)
    layout.outputPermutation.push_back(contract.reverseOutputAxes ? static_cast<int>(layout.outputShape.size()) - 1 - i : i);
  if (contract.reverseOutputAxes) std::reverse(layout.outputShape.begin(), layout.outputShape.end());
  return layout;
}

MatmulMatrixLayout describeMatmulMatrixLayout(const MatmulContract& contract,
                                              const std::vector<std::vector<LongType>>& operandShapes,
                                              const std::vector<LongType>& outputShape) {
  MatmulMatrixLayout layout;
  auto reject = [&](const std::string& why) { layout.reason = why; return layout; };
  if (!contract.supported()) return reject(contract.reason);
  if (contract.row == nullptr) return reject("the contract has no MATMUL row");
  if (contract.arguments.operandLists) return reject("an operand-list contraction is one product per pair");
  const int numParams = contract.numParams;
  if (operandShapes.size() != static_cast<size_t>(1 + numParams + contract.numRights))
    return reject("the matrix layout takes every role-ordered operand shape");
  auto extent = [](const std::vector<LongType>& shape, const std::vector<int>& dims) {
    LongType total = 1;
    for (int d : dims) total *= shape[static_cast<size_t>(d)];
    return total;
  };
  auto dims = [](int begin, int end) {
    std::vector<int> range;
    for (int d = begin; d < end; ++d) range.push_back(d);
    return range;
  };
  auto all = [&](const std::vector<LongType>& shape) { return dims(0, static_cast<int>(shape.size())); };
  // The row's bias convention fixes the geometry whether or not an optional
  // bias is wired.
  const bool bias = contract.arguments.biasInput >= 0;
  for (const auto& shape : operandShapes) {
    if (extent(shape, all(shape)) == 0)
      return reject(bias ? "native " + contract.row->name + " is not one product for an empty operand"
                         : "an empty contraction runs natively, as describeMatmulLayout's does");
  }
  if (extent(outputShape, all(outputShape)) == 0) return reject("an empty output has nothing to contract");
  const std::vector<LongType>& leftShape = operandShapes.front();
  const std::vector<LongType>& rightShape = operandShapes[static_cast<size_t>(1 + numParams)];
  const int leftRank = static_cast<int>(leftShape.size());
  const int outputRank = static_cast<int>(outputShape.size());
  if (contract.arguments.axesFromIArgs) {
    const MatmulContractionLayout tensor = describeMatmulContractionLayout(contract, leftShape, rightShape);
    if (!tensor.supported()) return reject(tensor.reason);
    const auto contracted = static_cast<std::ptrdiff_t>(contract.leftAxes.size());
    const auto& lp = tensor.leftPermutation;
    const auto& rp = tensor.rightPermutation;
    layout.left = {std::vector<int>(lp.begin(), lp.end() - contracted), std::vector<int>(lp.end() - contracted, lp.end())};
    layout.right = {std::vector<int>(rp.begin(), rp.begin() + contracted), std::vector<int>(rp.begin() + contracted, rp.end())};
    if (outputShape == tensor.outputShape) {
      // Output dimension p holds contraction dimension outputPermutation[p]:
      // the left operand's free dimensions are the rows, the right's the
      // columns, each in contraction order.
      std::vector<int> outputDim(tensor.outputPermutation.size());
      for (size_t p = 0; p < tensor.outputPermutation.size(); ++p)
        outputDim[static_cast<size_t>(tensor.outputPermutation[p])] = static_cast<int>(p);
      const size_t freeLeft = layout.left.rows.size();
      for (size_t q = 0; q < outputDim.size(); ++q) (q < freeLeft ? layout.output.rows : layout.output.cols).push_back(outputDim[q]);
    } else if (outputRank != 0 || extent(tensor.outputShape, all(tensor.outputShape)) != 1) {
      return reject("tensormmul's output is not its free extents");
    }
  } else if (bias && contract.arguments.leftRowDims > 0) {
    // fused_llm_ops: x [rows..., K...] as [prod(rows), prod(K)], w a matrix,
    // the output x's rows by N.
    const int rows = contract.arguments.leftRowDims;
    const std::string& name = contract.row->name;
    if (leftRank <= rows) return reject(name + "'s x has no dims past its " + std::to_string(rows) + " row dims");
    if (rightShape.size() != 2) return reject(name + "'s weight is not a matrix");
    if (outputRank != rows + 1) return reject(name + "'s output is not x's row dims by N");
    for (int d = 0; d < rows; ++d)
      if (outputShape[static_cast<size_t>(d)] != leftShape[static_cast<size_t>(d)])
        return reject(name + "'s output rows disagree with x");
    layout.left = {dims(0, rows), dims(rows, leftRank)};
    layout.right = {{0}, {1}};
    layout.output = {dims(0, rows), {rows}};
  } else if (bias && !contract.arguments.fixedGemm) {
    // xw_plus_b.cpp: x and z as [prod(leading), last] (z reshaped to x's
    // leading product), then each transpose flag; w is a matrix.
    if (leftRank < 2) return reject("xw_plus_b's x has rank below 2");
    if (rightShape.size() != 2) return reject("xw_plus_b's w is not a matrix");
    if (outputRank < 2 || (leftRank == 2 && outputRank != 2)) return reject("xw_plus_b's output reshapes to no matrix");
    if (leftRank > 2 && extent(outputShape, dims(0, outputRank - 1)) != extent(leftShape, dims(0, leftRank - 1)))
      return reject("xw_plus_b's output does not reshape to x's leading product");
    layout.left = {dims(0, leftRank - 1), {leftRank - 1}};
    layout.right = {{0}, {1}};
    layout.output = {dims(0, outputRank - 1), {outputRank - 1}};
    if (contract.transposeA) std::swap(layout.left.rows, layout.left.cols);
    if (contract.transposeB) std::swap(layout.right.rows, layout.right.cols);
    if (contract.reverseOutputAxes) std::swap(layout.output.rows, layout.output.cols);
  } else {
    // The flatten layout: x[.., K] as [prod(leading), K], every right operand [K, P], the output x's leading dims
    // by P, the rows unravelling C-order. A composite expansion row (the CPU ops' reshape) states it for x of
    // rank >= 2. A fixed GEMM -- native mmul(A, B, C, 1, 0), with no transpose or scaling argument -- states it
    // for any x of rank >= 1: MmulHelper multiplies the one rank-2 weight [K, N] against every leading dim of x
    // in C order, and a vector x gives a vector. Every other GEMM row's batched layout is describeMatmulLayout's.
    const bool fixedGemm = contract.arguments.fixedGemm;
    if (!fixedGemm && contract.row->matmulExpansion == MatmulExpansion::GEMM)
      return reject("a GEMM row's batched layout is describeMatmulLayout's");
    if (fixedGemm && rightShape.size() != 2) return reject("fixed GEMM's weight is not a [K, N] matrix");
    if (leftRank < (fixedGemm ? 1 : 2) || outputRank != leftRank)
      return reject(fixedGemm ? "fixed GEMM's x needs rank >= 1 and the output x's rank"
                              : "x needs rank >= 2 and the output x's rank");
    for (int d = 0; d + 1 < leftRank; ++d)
      if (outputShape[static_cast<size_t>(d)] != leftShape[static_cast<size_t>(d)])
        return reject("the output's rows disagree with x");
    layout.left = {dims(0, leftRank - 1), {leftRank - 1}};
    layout.right = {{0}, {1}};
    layout.output = {dims(0, outputRank - 1), {outputRank - 1}};
  }
  layout.m = extent(leftShape, layout.left.rows);
  layout.k = extent(leftShape, layout.left.cols);
  layout.n = extent(rightShape, layout.right.cols);
  for (int j = 0; j < contract.numRights; ++j) {
    const auto& shape = operandShapes[static_cast<size_t>(1 + numParams + j)];
    if (shape.size() != rightShape.size() || extent(shape, layout.right.rows) != layout.k ||
        extent(shape, layout.right.cols) != layout.n)
      return reject("right operand " + std::to_string(j) + " is not [K, N] of one N");
  }
  if (extent(outputShape, layout.output.rows) != layout.m || extent(outputShape, layout.output.cols) != layout.n)
    return reject("the output is not [M, N]");
  const bool epilogueParams = contract.program.epilogueParams();
  for (int p = 0; p < numParams; ++p) {
    const auto& shape = operandShapes[static_cast<size_t>(1 + p)];
    if (epilogueParams) {
      // addiRowVector's row vector: every dimension but the last is 1.
      if (shape.empty() || shape.back() != layout.n || extent(shape, all(shape)) != layout.n)
        return reject("parameter " + std::to_string(p) + " is not a row vector of N elements");
    } else if (shape.size() != 1 || shape[0] != layout.k) {
      return reject("parameter " + std::to_string(p) + " is not [K]");
    }
  }
  return layout;
}

std::string matmulBatchedPresentationReason(const MatmulContract& contract,
                                            const std::vector<std::vector<LongType>>& operandShapes,
                                            const std::vector<LongType>& outputShape) {
  if (!contract.supported()) return contract.reason;
  if (!contract.arguments.axesFromIArgs && contract.arguments.biasInput < 0) return "";
  const MatmulMatrixLayout layout = describeMatmulMatrixLayout(contract, operandShapes, outputShape);
  if (!layout.supported()) return layout.reason;
  const std::string& name = contract.row->name;
  if (contract.reverseOutputAxes) return "native " + name + " stores its product transposed";
  const int leftRank = static_cast<int>(operandShapes.front().size());
  const int outputRank = static_cast<int>(outputShape.size());
  auto dims = [](int begin, int end) {
    std::vector<int> range;
    for (int d = begin; d < end; ++d) range.push_back(d);
    return range;
  };
  if (contract.transposeA && leftRank != 2)
    return "native " + name + " transposes x's flattened matrix, not its last two axes";
  const MatmulMatrixView left = contract.transposeA ? MatmulMatrixView{{1}, {0}}
                                                    : MatmulMatrixView{dims(0, leftRank - 1), {leftRank - 1}};
  if (layout.left.rows != left.rows || layout.left.cols != left.cols)
    return "native " + name + " contracts x over axes other than its last";
  const MatmulMatrixView right = contract.transposeB ? MatmulMatrixView{{1}, {0}} : MatmulMatrixView{{0}, {1}};
  for (int j = 0; j < contract.numRights; ++j) {
    if (operandShapes[static_cast<size_t>(1 + contract.numParams + j)].size() != 2 || layout.right.rows != right.rows ||
        layout.right.cols != right.cols)
      return "native " + name + " contracts a right operand that is not a [K, N] matrix";
  }
  // The row vector broadcasts against the output only within its rank.
  for (int p = 0; contract.program.epilogueParams() && p < contract.numParams; ++p)
    if (operandShapes[static_cast<size_t>(1 + p)].size() > outputShape.size())
      return "native " + name + "'s row vector has more dimensions than its output";
  if (outputRank != leftRank || layout.output.rows != dims(0, outputRank - 1) ||
      layout.output.cols != std::vector<int>{outputRank - 1})
    return "native " + name + "'s output is not x's leading dims by N";
  for (int d = 0; !contract.transposeA && d + 1 < leftRank; ++d)
    if (outputShape[static_cast<size_t>(d)] != operandShapes.front()[static_cast<size_t>(d)])
      return "native " + name + "'s output is not x's leading dims by N";
  return "";
}

// One GEMM dimension from a describeMatmulMatrixLayout view group. The
// group's dimensions unravel C-order, so they address memory with ONE stride
// exactly when each dimension's stride is the next inner non-unit dimension's
// stride times that dimension's extent (a unit extent is never indexed past
// 0). An empty group is extent 1, stride 0.
static bool collapseMatmulViewGroup(const SlotOperand& operand, const std::vector<int>& group, LongType& extent,
                                    LongType& stride) {
  extent = 1;
  stride = 0;
  LongType span = 0;  // stride * extent of the dimensions folded so far
  for (auto it = group.rbegin(); it != group.rend(); ++it) {
    const LongType size = operand.shape.at(static_cast<size_t>(*it));
    if (size == 1) continue;
    const LongType dimStride = operand.strides.at(static_cast<size_t>(*it));
    if (extent == 1) {
      stride = dimStride;
    } else if (dimStride != span) {
      return false;
    }
    extent *= size;
    span = dimStride * size;
  }
  return true;
}

// A counted-axis contraction (tensormmul) the batched presentation does not
// compute -- a multi-axis or leading-axis contraction, or a reversed output --
// is still the ONE [M, K] x [K, N] -> [M, N] product describeMatmulMatrixLayout
// names. Each view group (the contracted dimensions into K, the free
// dimensions into M and N, the output's into M and N) becomes one strided
// GEMM dimension when it collapses. A group that does not collapse (a view
// whose grouped dimensions are not nested in memory) is declined, together
// with `presentation`, the reason the batched form does not compute it.
static MatmulLayout describeCollapsedContractionLayout(const MatmulContract& contract,
                                                       const std::vector<SlotOperand>& roleShapes,
                                                       const std::vector<std::vector<LongType>>& roleExtents,
                                                       const SlotOperand& outputShape,
                                                       const std::vector<LongType>& outputExtents,
                                                       const std::string& presentation) {
  MatmulLayout layout;
  auto reject = [&](const std::string& reason) {
    layout.reason = reason;
    return layout;
  };
  if (contract.numParams != 0 || contract.numRights != 1) return reject(presentation);
  const MatmulMatrixLayout matrix = describeMatmulMatrixLayout(contract, roleExtents, outputExtents);
  if (!matrix.supported()) return reject(matrix.reason);
  const SlotOperand& a = roleShapes[0];
  const SlotOperand& b = roleShapes[1];
  LongType m = 0, k = 0, rightK = 0, n = 0, outputM = 0, outputN = 0;
  if (!collapseMatmulViewGroup(a, matrix.left.rows, m, layout.leftMStride) ||
      !collapseMatmulViewGroup(a, matrix.left.cols, k, layout.leftKStride) ||
      !collapseMatmulViewGroup(b, matrix.right.rows, rightK, layout.rightKStride) ||
      !collapseMatmulViewGroup(b, matrix.right.cols, n, layout.rightNStride) ||
      !collapseMatmulViewGroup(outputShape, matrix.output.rows, outputM, layout.outputMStride) ||
      !collapseMatmulViewGroup(outputShape, matrix.output.cols, outputN, layout.outputNStride))
    return reject(presentation + ", and its grouped dimensions do not collapse to one stride each");
  if (k != rightK || m != outputM || n != outputN || m != matrix.m || k != matrix.k || n != matrix.n)
    return reject("tensor contraction view groups disagree with its [M, K] x [K, N] product");
  layout.m = m;
  layout.k = k;
  layout.n = n;
  return layout;
}

MatmulLayout describeMatmulLayout(const MatmulContract& contract, const std::vector<SlotOperand>& inputs,
                                 const std::vector<SlotOperand>& outputs) {
  MatmulLayout layout;
  auto reject = [&](const std::string& reason) {
    layout.reason = reason;
    return layout;
  };
  if (!contract.supported()) return reject(contract.reason);
  if (inputs.size() < contract.operandInputs.size() || outputs.empty())
    return reject("matmul layout requires every input and output shape");
  for (const SlotOperand& operand : inputs)
    if (operand.strides.size() != operand.shape.size()) return reject("matmul input stride metadata is unavailable");
  const SlotOperand& output = outputs.front();
  if (output.strides.size() != output.shape.size()) return reject("matmul output stride metadata is unavailable");
  const std::vector<SlotOperand> shapes = contract.operandsOf(inputs);
  if (contract.arguments.axesFromIArgs || contract.arguments.biasInput >= 0) {
    std::vector<std::vector<LongType>> roleShapes;
    for (const SlotOperand& operand : shapes) roleShapes.push_back(operand.shape);
    const std::string presentation = matmulBatchedPresentationReason(contract, roleShapes, output.shape);
    if (!presentation.empty()) {
      if (!contract.arguments.axesFromIArgs) return reject(presentation);
      return describeCollapsedContractionLayout(contract, shapes, roleShapes, output, output.shape, presentation);
    }
  }
  const SlotOperand& a = shapes[0];
  const SlotOperand& b = shapes[static_cast<size_t>(1 + contract.numParams)];
  const int ar = static_cast<int>(a.shape.size()), br = static_cast<int>(b.shape.size());
  const int zr = static_cast<int>(output.shape.size());
  if (ar < 1 || br < 1) return reject("matmul does not contract scalar operands");
  // A row whose op writes an empty contraction's output (MatmulArgSpec::emptyContractionFills) never reaches here
  // with one: describeMatmul states it as a FILL first.
  if (a.elements() == 0 || b.elements() == 0 || output.elements() == 0)
    return reject(contract.row->name + " leaves an empty-contraction output unwritten natively");
  const auto sizeAt = [](const SlotOperand& operand, int axis) { return operand.shape[static_cast<size_t>(axis)]; };
  const auto strideAt = [](const SlotOperand& operand, int axis) { return operand.strides[static_cast<size_t>(axis)]; };
  layout.leftVector = ar == 1;
  layout.rightVector = br == 1;
  const int ak = ar == 1 ? 0 : ar - (contract.transposeA ? 2 : 1);
  const int bk = br == 1 ? 0 : br - (contract.transposeB ? 1 : 2);
  const int am = ar - (contract.transposeA ? 1 : 2);
  const int bn = br - (contract.transposeB ? 2 : 1);
  layout.k = sizeAt(a, ak);
  layout.m = ar == 1 ? 1 : sizeAt(a, am);
  layout.n = br == 1 ? 1 : sizeAt(b, bn);
  if (layout.k != sizeAt(b, bk)) return reject("matmul contracting extents disagree");
  layout.leftKStride = strideAt(a, ak);
  layout.rightKStride = strideAt(b, bk);
  if (ar > 1) layout.leftMStride = strideAt(a, am);
  if (br > 1) layout.rightNStride = strideAt(b, bn);
  // Native ordinary GEMM supports equal-rank batches, unequal-rank batches
  // (right-aligned NumPy/ONNX broadcasting), and size-1 batch broadcasting;
  // rank-one vector forms remove their output matrix axis.
  if ((ar == 1 || br == 1) && (ar > 2 || br > 2))
    return reject("native vector matmul requires the other operand's rank at most two");
  const int batchRank = std::max(0, std::max(ar, br) - 2);
  const int matrixRank = (ar > 1 ? 1 : 0) + (br > 1 ? 1 : 0);
  // Native dot also accepts a length-one vector output.
  if (ar == 1 && br == 1) {
    if (output.elements() != 1 || zr > 1) return reject("matmul dot output must be scalar or length one");
  } else if (zr != batchRank + matrixRank) {
    return reject("matmul output rank does not match its matrix/vector axes");
  }
  int zAxis = batchRank;
  if (ar > 1) {
    if (sizeAt(output, zAxis) != layout.m) return reject("matmul output M extent disagrees");
    layout.outputMStride = strideAt(output, zAxis++);
  }
  if (br > 1) {
    if (sizeAt(output, zAxis) != layout.n) return reject("matmul output N extent disagrees");
    layout.outputNStride = strideAt(output, zAxis);
  }
  const int aBatchRank = std::max(0, ar - 2);
  const int bBatchRank = std::max(0, br - 2);
  const int aBatchOffset = batchRank - aBatchRank;
  const int bBatchOffset = batchRank - bBatchRank;
  for (int d = 0; d < batchRank; ++d) {
    const LongType extent = sizeAt(output, d);
    const LongType da = d >= aBatchOffset ? sizeAt(a, d - aBatchOffset) : 1;
    const LongType db = d >= bBatchOffset ? sizeAt(b, d - bBatchOffset) : 1;
    const LongType expected = (da == 0 || db == 0) ? 0 : std::max(da, db);
    if ((da != db && da != 1 && db != 1) || extent != expected)
      return reject("matmul batch extents disagree");
    layout.batchShape.push_back(extent);
    layout.leftBatchStrides.push_back((d >= aBatchOffset && da > 1) ? strideAt(a, d - aBatchOffset) : 0);
    layout.rightBatchStrides.push_back((d >= bBatchOffset && db > 1) ? strideAt(b, d - bBatchOffset) : 0);
    layout.outputBatchStrides.push_back(strideAt(output, d));
  }
  return layout;
}

MatmulVectorPromotion promoteMatmulVectorOperands(const std::vector<LongType>& leftShape,
                                                  const std::vector<LongType>& rightShape,
                                                  const std::vector<LongType>& outputShape) {
  MatmulVectorPromotion out;
  out.leftShape = leftShape;
  out.rightShape = rightShape;
  out.outputShape = outputShape;
  if (leftShape.size() == 1) {
    out.leftShape = {1, leftShape[0]};
    out.outputShape.insert(out.outputShape.begin(), 1);
    out.squeezeLeftAxis = true;
  }
  if (rightShape.size() == 1) {
    out.rightShape = {rightShape[0], 1};
    out.outputShape.push_back(1);
    out.squeezeRightAxis = true;
  }
  return out;
}

}  // namespace kernelspec
}  // namespace sd
