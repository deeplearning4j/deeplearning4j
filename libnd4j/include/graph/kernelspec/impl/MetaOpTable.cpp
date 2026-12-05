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

#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace kernelspec {

const KernelSpec* metaArgumentBodyRow(const KernelSpec* row) {
  if (!row || row->argumentBody.empty()) return row;
  // One view per row for the process, never freed, named `<row>|argumentBody` (ADR-0194 section 6d, R-1). A view's
  // address is a RowDispatch::programSpec and its name an intern-key parent, so it must outlive every plan: the
  // former thread_local views died with their thread while those still named them.
  static std::mutex mutex;
  static std::unordered_map<const KernelSpec*, KernelSpec*>* const views =
      new std::unordered_map<const KernelSpec*, KernelSpec*>();
  std::lock_guard<std::mutex> lock(mutex);
  auto found = views->find(row);
  if (found != views->end()) return found->second;
  KernelSpec* view = new KernelSpec(*row);
  view->body = row->argumentBody;
  view->argumentBody = ExprGraph{};
  view->hasBody = true;
  try {
    registerProgramIdentity(view, programIdentityName(row) + "|argumentBody");
  } catch (...) {
    delete view;
    throw;
  }
  views->emplace(row, view);
  return view;
}

const KernelSpec* metaOpRow(LongType opHash, int legacyFamily, int legacyOpNum) {
  return resolveKernelSpec(opHash, legacyFamily, legacyOpNum);
}

KernelCategory metaCategory(LongType opHash, int legacyFamily, int legacyOpNum, int tensorInputs,
                            int numTArgs) {
  const KernelSpec* row = metaOpRow(opHash, legacyFamily, legacyOpNum);
  if (row == nullptr) return KernelCategory::UNSUPPORTED;
  // LegacyScalarOp and LegacyScalarBoolOp read their scalar operand, row input
  // 1, from tArg 0 when the slot binds one tensor. Only when ONE tensor stream remains: a
  // 3-input binary row with one scalar-bound input (axpy's alpha) still reads two streams.
  if (row->category == KernelCategory::BINARY_ELEMENTWISE &&
      row->numInputs - kernelExprTArgInputCount(row, tensorInputs, numTArgs) == 1)
    return KernelCategory::UNARY_ELEMENTWISE;
  return row->category;
}

int metaReadCount(LongType opHash, int legacyFamily, int legacyOpNum, int tensorInputs, int numTArgs) {
  const KernelSpec* row = metaOpRow(opHash, legacyFamily, legacyOpNum);
  if (row == nullptr) return -1;
  // The shared slot-bound MAP binder determines member wiring. Its row's
  // placeholder arity is not the arity of the composed invocation. The
  // dispatcher row is FUSED_LLM with no body of its own, so this precedes the
  // per-element category gate (hasKernelExprMapProgram's order, ADR-0141).
  if (isFusedElementwiseChainRow(row)) return tensorInputs;
  if (!isPerElementCategory(row->category) && !(row->hasBody && row->indexSpaceInput >= 0)) return -1;
  return row->numInputs - kernelExprTArgInputCount(row, tensorInputs, numTArgs);
}

int metaForwardedInput(const KernelSpec* row) {
  if (row == nullptr || (row->category != KernelCategory::IDENTITY && row->category != KernelCategory::CAST))
    return -1;
  if (!row->hasBody) return 0;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  return root.op == ExprOp::INPUT ? root.index : -1;
}

bool metaIsAdditiveBody(const KernelSpec* row) {
  if (row == nullptr || !row->hasBody || !isPerElementCategory(row->category)) return false;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  return root.op == ExprOp::ADD;
}

bool metaIsSubtractiveBody(const KernelSpec* row) {
  if (row == nullptr || !row->hasBody || !isPerElementCategory(row->category)) return false;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  return root.op == ExprOp::SUB;
}

bool metaIsDivisiveBody(const KernelSpec* row) {
  if (row == nullptr || !row->hasBody || !isPerElementCategory(row->category)) return false;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  return root.op == ExprOp::DIV;
}

bool metaIsUnaryBody(const KernelSpec* row, ExprOp op) {
  if (row == nullptr || !row->hasBody || !isPerElementCategory(row->category)) return false;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  return root.op == op;
}

MatmulExpansion metaMatmulExpansion(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::MATMUL) return MatmulExpansion::NONE;
  return row->matmulExpansion;
}

LayoutExpansion metaLayoutExpansion(const KernelSpec* row) {
  if (row == nullptr) return LayoutExpansion::NONE;
  // An IDENTITY row states only BROADCAST, its forward's layout program
  // (KernelSpec::validate); every other IDENTITY row states NONE.
  if (row->category != KernelCategory::SHAPE_MANIPULATION && row->category != KernelCategory::DATA_MOVEMENT &&
      row->category != KernelCategory::IDENTITY)
    return LayoutExpansion::NONE;
  return row->layoutExpansion;
}

ConstantGenExpansion metaConstantGenExpansion(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION) return ConstantGenExpansion::NONE;
  return row->constantGenExpansion;
}

ConstantGenIotaKind metaConstantGenIotaKind(const KernelSpec* row) {
  // UNRESOLVED, never ARITHMETIC_SEQUENCE: a missing row or a non-IOTA row
  // must never alias range's family. Every caller that switches on this
  // result MUST decline-to-native (run the slot's own native kernel) when it
  // sees UNRESOLVED, exactly as it would for any other unrecognized kind.
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::IOTA)
    return ConstantGenIotaKind::UNRESOLVED;
  return row->constantGenIotaKind;
}

bool isConstantGenIotaShapeMetadata(ConstantGenIotaKind kind) {
  switch (kind) {
    case ConstantGenIotaKind::RANK_OF:
    case ConstantGenIotaKind::SIZE_OF:
    case ConstantGenIotaKind::SIZE_AT_OF:
    case ConstantGenIotaKind::SHAPE_OF:
      return true;
    default:
      return false;
  }
}

ConstantGenRngKind metaConstantGenRngKind(const KernelSpec* row) {
  // UNRESOLVED, never UNIFORM: a missing row or a non-RNG row must never
  // alias UniformDistribution. Every caller that switches on this result
  // MUST decline-to-native (run the slot's own native kernel) when it sees
  // UNRESOLVED, exactly as it would for any other unrecognized kind.
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::RNG)
    return ConstantGenRngKind::UNRESOLVED;
  return row->constantGenRngKind;
}

bool metaConstantGenFillValue(const KernelSpec* row, double* value) {
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::FILL || !row->hasBody)
    return false;
  const ExprNode& root = row->body.nodes()[row->body.rootIndex()];
  if (root.op != ExprOp::CONST_F) return false;
  if (value != nullptr) *value = root.f;
  return true;
}

bool metaConstantGenReadsInitBArg0(const KernelSpec* row) {
  if (row == nullptr || row->category != KernelCategory::CONSTANT_GENERATION ||
      row->constantGenExpansion != ConstantGenExpansion::FILL)
    return false;
  return row->constantGenReadsInitBArg0;
}

bool metaIsScalarBoundInput(const KernelSpec* row, int inputOrdinal) {
  if (row == nullptr) return false;
  for (int ord : row->scalarBoundInputs) if (ord == inputOrdinal) return true;
  return false;
}

bool metaFusedOperandTArgValue(const KernelSpec* row, size_t position, int tensorInputs, const double* tArgs,
                               int numTArgs, double* value) {
  if (row == nullptr || value == nullptr) return false;
  const int carried = tArgs == nullptr || numTArgs < 0 ? 0 : numTArgs;
  int tArg = -1;
  bool hasDefault = false;
  double defaultValue = 0.0;
  if (position < static_cast<size_t>(row->numInputs)) {
    // A wired tensor is not a value the call binds. The inputs it binds from tArgs are kernelExprTArgInputCount's,
    // the rule bindKernelExprTArgInputs binds by: a scalarBoundInputs row's bounds, or a legacy SCALAR row's
    // operand 1 from tArg 0.
    const int wired = tensorInputs < 0 ? 0 : tensorInputs;
    if (position < static_cast<size_t>(wired) || kernelExprTArgInputCount(row, wired, carried) == 0) return false;
    if (row->scalarBoundInputs.empty() && position == static_cast<size_t>(wired)) tArg = 0;  // LegacyScalarOp's y
    // Scalar bound k binds from tArg k (bindKernelExprTArgInputs, scalarBoundValue); NaN marks a required bound.
    for (size_t k = 0; k < row->scalarBoundInputs.size(); ++k) {
      if (row->scalarBoundInputs[k] != static_cast<int>(position)) continue;
      tArg = static_cast<int>(k);
      if (k < row->scalarBoundInputDefaults.size() && !std::isnan(row->scalarBoundInputDefaults[k])) {
        hasDefault = true;
        defaultValue = row->scalarBoundInputDefaults[k];
      }
    }
  } else {
    const size_t scalar = position - static_cast<size_t>(row->numInputs);
    if (scalar < row->scalars.size() && scalarReadsTArg(row->scalars[scalar])) {
      tArg = row->scalars[scalar].tArgIndex;
      if (!row->scalars[scalar].required) {
        hasDefault = true;
        defaultValue = row->scalars[scalar].defaultValue;
      }
    }
  }
  if (tArg < 0) return false;
  if (tArg < carried) {
    *value = tArgs[tArg];
    return true;
  }
  if (!hasDefault) return false;
  *value = defaultValue;
  return true;
}

bool isKexprCoveredRow(const KernelSpec* row) {
  // An explicit-domain MAP with gradient reductions is a composite, not a
  // position-only walker. Its MAP consumer uses hasKernelExprMapProgram and
  // admits the complete domain/reduction contract; catalog composite lanes
  // retain their own pre-execution admission rather than losing broadcast
  // support to a scalar MAP handler.
  return row != nullptr && row->hasBody && row->indexSpaceInput < 0 && isPerElementCategory(row->category);
}

bool isElementwiseCompatible(KernelCategory c) {
  switch (c) {
    case KernelCategory::REDUCTION:
    case KernelCategory::NORMALIZATION:
    case KernelCategory::SHAPE_MANIPULATION:
    case KernelCategory::CONSTANT_GENERATION:
      return true;
    default:
      return isPerElementCategory(c);
  }
}

}  // namespace kernelspec
}  // namespace sd
