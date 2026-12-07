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
// Created by raver119 on 16.10.2017.
//
#include <array/DataTypeUtils.h>
#include <cstdint>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/LegacyReduceSameOp.h>

#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
// Zero-alloc, zero-ThreadPool packed-C last-axis fast path for small CPU reduce_sum
// (e.g. Q/K L2 normalization in Qwen3.5 decode/MTP, where SameDiff.sum() dispatches to
// LegacyReduceSameOp(reduce::Sum)). Processes 8 independent rows at a time in strictly
// ascending left-to-right IEEE-754 summation order (0-ULP bit-exact with Loops.h reduceExec*)
// while avoiding ConstantShapeHelper mutex lookups, heap dims vectors, and ThreadPool futex wakes.
static bool tryFastCpuTrailingReduceSum_(NDArray* x, NDArray* z, const std::vector<LongType>& dims) {
  if (dims.size() != 1 || x == nullptr || z == nullptr || x->isEmpty() || z->isEmpty()) return false;
  const auto dt = x->dataType();
  if (dt != z->dataType() || (dt != DataType::FLOAT32 && dt != DataType::DOUBLE)) return false;
  if (x->ordering() != 'c' || z->ordering() != 'c') return false;
  const int rank = x->rankOf();
  const int zRank = z->rankOf();
  if (rank < 2 || (zRank != rank && zRank != rank - 1) || x->lengthOf() > 65536) return false;
  LongType axis = dims[0];
  if (axis < 0) axis += rank;
  if (axis != rank - 1) return false;
  const LongType rowLen = x->sizeAt(rank - 1);
  const LongType numRows = z->lengthOf();
  if (rowLen <= 0 || numRows <= 0 || numRows * rowLen != x->lengthOf()) return false;
  if (x->strideAt(rank - 1) != 1) return false;
  LongType expStride = rowLen;
  for (int d = rank - 2; d >= 0; --d) {
    if (x->sizeAt(d) > 1 && x->strideAt(d) != expStride) return false;
    expStride *= x->sizeAt(d);
  }
  LongType zExpStride = 1;
  for (int d = zRank - 1; d >= 0; --d) {
    if (z->sizeAt(d) > 1 && z->strideAt(d) != zExpStride) return false;
    zExpStride *= z->sizeAt(d);
  }
  const auto* xBytes = reinterpret_cast<const char*>(x->buffer());
  const auto* zBytes = reinterpret_cast<const char*>(z->buffer());
  if (xBytes == nullptr || zBytes == nullptr) return false;
  const size_t elemSize = (dt == DataType::FLOAT32) ? sizeof(float) : sizeof(double);
  const uintptr_t xBegin = reinterpret_cast<uintptr_t>(xBytes);
  const uintptr_t xEnd = xBegin + static_cast<uintptr_t>(x->lengthOf()) * elemSize;
  const uintptr_t zBegin = reinterpret_cast<uintptr_t>(zBytes);
  const uintptr_t zEnd = zBegin + static_cast<uintptr_t>(numRows) * elemSize;
  if (!(xEnd <= zBegin || zEnd <= xBegin)) return false;

  if (dt == DataType::FLOAT32) {
    const float* xPtr = x->bufferAsT<float>();
    float* zPtr = z->bufferAsT<float>();
    LongType r = 0;
    for (; r + 8 <= numRows; r += 8) {
      const float* r0 = xPtr + (r + 0) * rowLen;
      const float* r1 = xPtr + (r + 1) * rowLen;
      const float* r2 = xPtr + (r + 2) * rowLen;
      const float* r3 = xPtr + (r + 3) * rowLen;
      const float* r4 = xPtr + (r + 4) * rowLen;
      const float* r5 = xPtr + (r + 5) * rowLen;
      const float* r6 = xPtr + (r + 6) * rowLen;
      const float* r7 = xPtr + (r + 7) * rowLen;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
      for (LongType i = 0; i < rowLen; ++i) {
        s0 += r0[i];
        s1 += r1[i];
        s2 += r2[i];
        s3 += r3[i];
        s4 += r4[i];
        s5 += r5[i];
        s6 += r6[i];
        s7 += r7[i];
      }
      zPtr[r + 0] = s0;
      zPtr[r + 1] = s1;
      zPtr[r + 2] = s2;
      zPtr[r + 3] = s3;
      zPtr[r + 4] = s4;
      zPtr[r + 5] = s5;
      zPtr[r + 6] = s6;
      zPtr[r + 7] = s7;
    }
    for (; r < numRows; ++r) {
      const float* row = xPtr + r * rowLen;
      float s = 0.0f;
      for (LongType i = 0; i < rowLen; ++i) s += row[i];
      zPtr[r] = s;
    }
  } else {
    const double* xPtr = x->bufferAsT<double>();
    double* zPtr = z->bufferAsT<double>();
    LongType r = 0;
    for (; r + 4 <= numRows; r += 4) {
      const double* r0 = xPtr + (r + 0) * rowLen;
      const double* r1 = xPtr + (r + 1) * rowLen;
      const double* r2 = xPtr + (r + 2) * rowLen;
      const double* r3 = xPtr + (r + 3) * rowLen;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (LongType i = 0; i < rowLen; ++i) {
        s0 += r0[i];
        s1 += r1[i];
        s2 += r2[i];
        s3 += r3[i];
      }
      zPtr[r + 0] = s0;
      zPtr[r + 1] = s1;
      zPtr[r + 2] = s2;
      zPtr[r + 3] = s3;
    }
    for (; r < numRows; ++r) {
      const double* row = xPtr + r * rowLen;
      double s = 0.0;
      for (LongType i = 0; i < rowLen; ++i) s += row[i];
      zPtr[r] = s;
    }
  }
  return true;
}
#endif
LegacyReduceSameOp::LegacyReduceSameOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyReduceSameOp::LegacyReduceSameOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyOp* LegacyReduceSameOp::clone() { return new LegacyReduceSameOp(this->_opNum); }

// DeclarableOp's default EMPTY_SKIP would skip validateAndExecute whenever ANY
// input is empty -- including a full (no-axis) reduction whose SCALAR output is
// never empty (e.g. sum(empty_array) -> scalar 0). Skipping leaves that scalar
// output buffer with whatever stale/garbage value it previously held instead of
// the reduction identity. The underlying kernels this op dispatches to
// (loops/{cpu,cuda}/reduce/reduce_same.{hpp,cu}, both the scalar and TAD/dims
// entry points) already guard every empty-input case explicitly: they write the
// per-op identity (OpType::startingValue) to z when x is empty and z is not, and
// no-op (zero iterations / explicit early return) when z is also empty. So it is
// safe -- and required for correctness -- to always execute.
samediff::EmptyHandling LegacyReduceSameOp::emptyHandling() {
  return samediff::EmptyHandling::EMPTY_EXECUTE;
}

Status LegacyReduceSameOp::validateAndExecute(Context& block) {
  auto x = INPUT_VARIABLE(0);

  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();
  sd_debug("Executing LegacyReduceSameOp: [%i]\n", opNum);

  auto axis = *block.getAxis();
  bool allAxes = false;

#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
  if (block.width() == 1 && opNum == static_cast<int>(reduce::Sum) &&
      tryFastCpuTrailingReduceSum_(x, z, axis)) {
    STORE_RESULT(*z);
    NDArray::registerSpecialUse({z}, {x});
    if (OpRegistrator::getInstance().traceOps()) {
      std::vector<const LongType*>* inputShapeBuffers = new std::vector<const LongType*>();
      for (size_t i = 0; i < block.width(); i++) {
        inputShapeBuffers->push_back(block.variable(i)->getNDArray()->shapeInfo());
      }
      std::vector<const LongType*>* outputShapeBuffers = new std::vector<const LongType*>();
      outputShapeBuffers->push_back(z->shapeInfo());
      auto trace = new OpExecTrace(inputShapeBuffers, outputShapeBuffers, new std::string("LegacyReduceSameOp"));
      OpRegistrator::getInstance().registerOpExec(trace);
    }
    return Status::OK;
  }
#endif

  ExtraArguments extras(*block.getTArguments());
  PointersManager manager(block.launchContext(), "LegacyReduceSameOp");

  if (block.width() == 1) {
    if (axis.size() == static_cast<size_t>(x->rankOf())) allAxes = true;

    if (axis.empty() || allAxes) {
      // scalar
      NativeOpExecutioner::execReduceSameScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(z));
    } else {
      // TAD
      std::vector<LongType> dims(axis);

      for (size_t e = 0; e < dims.size(); e++)
        if (dims[e] < 0) dims[e] += x->rankOf();

      REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions required for reduction!");

      const LongType* zShapeInfoH = z->shapeInfo();
      const LongType* zShapeInfoD = z->specialShapeInfo();

      if (x->rankOf() - dims.size() != static_cast<size_t>(z->rankOf())) {
        auto zPack = ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(
            z->shapeInfo(), &dims, z->getContext()->getWorkspace());
        zShapeInfoH = reinterpret_cast<LongType const*>(zPack->primary());
        zShapeInfoD = reinterpret_cast<LongType const*>(zPack->special());
      }

      // Vulkan consumes semantic axes; CPU/CUDA consume the legacy full-rank permutation.
#if defined(SD_VULKAN)
      auto* dims2 = new std::vector<LongType>(dims);
#else
      auto* dims2 = ShapeUtils::evalDimsForReduceOp(x->rankOf(), &dims);
#endif
      NativeOpExecutioner::execReduceSame(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), nullptr,
                                          sd::LegacyTensorArg::withShape(z, zShapeInfoH, zShapeInfoD), dims2->data(), dims2->size());

      delete dims2;
    }

    STORE_RESULT(*z);
  } else {
    auto indices = INPUT_VARIABLE(1);

    // TF/ONNX noop_with_empty_axes identity: a wired axes input that is
    // genuinely empty means "no axes to reduce over" -> return the input
    // unchanged. z was already allocated with x's exact shape/dtype by the
    // calculateOutputShape identity branch above. Do NOT fall through to the
    // allAxes/TAD logic below: that treats an empty indices vector as
    // "reduce all" (D7), which is the deliberately different contract for
    // the width == 1 case (no axis input wired at all).
    if (indices->lengthOf() == 0) {
      z->assign(x);
    } else {
    if (indices->lengthOf() == x->rankOf()) allAxes = true;


    std::vector<LongType> dims(indices->lengthOf());
    for (int e = 0; e < indices->lengthOf(); e++) {
      // segfault on macOS if not like this
      int f = indices->e<LongType>(e);
      dims[e] = f >= 0 ? f : f += x->rankOf();
    }

    if ((block.getIArguments()->size() == 1 && INT_ARG(0) == DataTypeUtils::max<int>()) || allAxes) {
      // scalar
      NativeOpExecutioner::execReduceSameScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(z->dataType()), sd::LegacyTensorArg::fromArray(z));
    } else {
      // TAD
      REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions required for reduction!");
#if !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU)
      if (opNum == static_cast<int>(reduce::Sum) && tryFastCpuTrailingReduceSum_(x, z, dims)) {
        // Handled by zero-alloc packed-C trailing-axis fast path.
      } else
#endif
      {
      const LongType* zShapeInfoH = z->shapeInfo();
      const LongType* zShapeInfoD = z->specialShapeInfo();

      if (x->rankOf() - dims.size() != static_cast<size_t>(z->rankOf())) {
        auto zPack = ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(
            z->shapeInfo(), &dims, z->getContext()->getWorkspace());
        zShapeInfoH = reinterpret_cast<LongType const*>(zPack->primary());
        zShapeInfoD = reinterpret_cast<LongType const*>(zPack->special());
      }

      // Vulkan consumes semantic axes; CPU/CUDA consume the legacy full-rank permutation.
#if defined(SD_VULKAN)
      auto* dims2 = new std::vector<LongType>(dims);
#else
      auto* dims2 = ShapeUtils::evalDimsForReduceOp(x->rankOf(), &dims);
#endif
      NativeOpExecutioner::execReduceSame(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), nullptr,
                                          sd::LegacyTensorArg::withShape(z, zShapeInfoH, zShapeInfoD), dims2->data(), dims2->size());

      delete dims2;
      }
    }
    }
  }

  NDArray::registerSpecialUse({z}, {x});

  if(OpRegistrator::getInstance().traceOps()) {
    std::vector<const LongType*> *inputShapeBuffers = new std::vector<const LongType*>();
    for(size_t i = 0; i < block.width(); i++) {
      inputShapeBuffers->push_back(block.variable(i)->getNDArray()->shapeInfo());
    }
    std::vector<const LongType*> *outputShapeBuffers = new std::vector<const LongType*>();
    for(size_t i = 0; i < block.outputWidth(); i++) {
      outputShapeBuffers->push_back(getZ(block,i)->shapeInfo());
    }

    OpExecTrace *opExecTrace = new OpExecTrace(inputShapeBuffers,outputShapeBuffers,this->getOpName());
    OpRegistrator::getInstance().registerOpExec(opExecTrace);
  }
  return Status::OK;
}

/**
 *   For all reductions rules are simple: either you return scalar, or you return reduced NDArray.
 *   It solely depends on input shape, and requested dimensions
 */
ShapeList* LegacyReduceSameOp::calculateOutputShape(ShapeList* inputShape, Context& block) {
  auto inShape = inputShape->at(0);

  // A wired (width > 1) axes input that is genuinely empty means TF/ONNX
  // noop_with_empty_axes identity: return the input's shape and dtype
  // unchanged, not a reduction. This must stay in lockstep with
  // InferenceSession.handleReduceOpAxis/executeStandardOp (the eager Java
  // path), which bypasses this shape function entirely for the identical
  // case and instead allocates the output with input.dataType()/input.shape()
  // and does outputArray.assign(input) -- i.e. the identity output dtype is
  // always the INPUT's dtype, even for ops (Bool/Long families) whose normal
  // non-identity output dtype differs. A compile-time-only empty axis
  // (width == 1, no axis input wired at all) is a different case -- "no axis
  // argument was given" -- and must still reduce all dimensions per D7 /
  // evalReduceShapeInfo's own "empty dimsToExclude == reduce all" contract.
  if (block.width() > 1 && INPUT_VARIABLE(1)->lengthOf() == 0) {
    return SHAPELIST(CONSTANT(inShape));
  }

  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  auto newFormat = block.numB() > 1 ? B_ARG(1) : true;

  auto axis = block.width() > 1 ? INPUT_VARIABLE(1)->asVectorT<LongType>() : *block.getAxis();


  // in this case we're building proper shape for reduction
  auto newShape =
      ShapeUtils::evalReduceShapeInfo(shape::order(inShape), &axis, inShape, keepDims, !newFormat, block.workspace());

  return SHAPELIST(newShape);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
