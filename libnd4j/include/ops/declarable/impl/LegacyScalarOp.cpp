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
#include <array/NDArrayFactory.h>
#include <array/ScalarOperandTypes.h>
#include <execution/AffinityManager.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/ShapeUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <system/env_functions.h>

#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>
#include <system/op_enums.h>

#include <cstring>
#include <vector>

namespace sd {
#ifdef SD_CUDA
SD_LIB_EXPORT bool isCudaGraphCaptureActiveForScalarOps(void *stream);
#endif
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace {
// The cached scalar outlives the device it was built on: a DSP capture rehome
// warms a plan up on one device and captures it on another, and a kernel that
// reads a non-peer device's buffer faults (err700). Outside capture migrate()
// moves the cached buffer in place. During capture migrate() declines so the
// buffer never moves under recorded work; the call then gets a replica built
// on the current device, whose capture allocation and H2D staging are
// graph-owned and stay valid for every replay.
NDArray *scalarOperandOnCurrentDevice(NDArray *cached, LaunchContext *context) {
  if (cached == nullptr || cached->dataBuffer() == nullptr)
    THROW_EXCEPTION("LegacyScalarOp: cached scalar has no valid DataBuffer");

  const int device = AffinityManager::currentDeviceId();
  auto *cachedBuffer = cached->dataBuffer();
  const int cachedDevice = cachedBuffer->deviceId();
#ifdef SD_CUDA
  auto *stream = context != nullptr ? context->getCudaStream() : nullptr;
  const bool capturing = isCudaGraphCaptureActiveForScalarOps(static_cast<void *>(stream));
#else
  const bool capturing = false;
#endif
  if (cachedDevice == device) {
    DSP_DIAG(MULTI_DEVICE,
             "SCALAR_OPERAND: cachedDb=%p device=%d targetDevice=%d capture=%d special=%p replica=0",
             static_cast<void *>(cachedBuffer), cachedDevice, device, capturing ? 1 : 0,
             cachedBuffer->special());
    return cached;
  }

  // Never ask DataBuffer::migrate to move an address while a graph is being
  // recorded. The migration guard preserves the old allocation for live plans,
  // but NDArray::syncToDevice still updates its local affinity. During capture,
  // make a capture-workspace replica from the scalar's authoritative host copy.
  if (!capturing) {
    cached->syncToDevice();
    if (cachedBuffer->deviceId() == device) {
      DSP_DIAG(MULTI_DEVICE,
               "SCALAR_OPERAND: cachedDb=%p device=%d targetDevice=%d capture=0 special=%p replica=0",
               static_cast<void *>(cachedBuffer), cachedBuffer->deviceId(), device,
               cachedBuffer->special());
      return cached;
    }
    THROW_EXCEPTION("LegacyScalarOp: cached scalar could not be migrated to the execution device");
  }

  if (!cached->isActualOnHostSide())
    THROW_EXCEPTION("LegacyScalarOp: cannot rehome a stale host scalar during graph capture");
  auto replica = new NDArray(cached->dataType(), context);
  try {
    std::memcpy(replica->buffer(), cached->buffer(), cached->sizeOfT());
    replica->tickWriteHost();
    replica->syncToDevice();
    auto *replicaBuffer = replica->dataBuffer();
    if (replicaBuffer == nullptr || replicaBuffer->deviceId() != device)
      THROW_EXCEPTION("LegacyScalarOp: capture scalar replica was not allocated on the execution device");
    DSP_DIAG(MULTI_DEVICE,
             "SCALAR_OPERAND: cachedDb=%p cachedDevice=%d targetDevice=%d capture=1 replicaDb=%p replicaDevice=%d special=%p replica=1",
             static_cast<void *>(cachedBuffer), cachedDevice, device,
             static_cast<void *>(replicaBuffer), replicaBuffer->deviceId(), replicaBuffer->special());
  } catch (...) {
    delete replica;
    throw;
  }
  return replica;
}

struct ScalarReplica {
  NDArray *array;
  ~ScalarReplica() { delete array; }
};

// Returns operand converted to type (owned by the caller), or nullptr when it
// already has that type.
NDArray *operandInType(NDArray *operand, DataType type) {
  return operand->dataType() == type ? nullptr : operand->cast(type);
}

// A scalar operand is held in the operand type before the kernel widens it: under
// an FP8 operand type (whose kernel type is FLOAT32, scalarKernelType) a scalar of
// another type rounds into that FP8 type, as any scalar of x's category rounds
// into x's type. Returns the rounded copy (owned by the caller), or nullptr when
// the operand type is its own kernel type or the scalar already has it.
NDArray *scalarHeldInOperandType(NDArray *scalar, DataType operandType) {
  return operandType == scalar_operands::scalarKernelType(operandType) ? nullptr
                                                                        : operandInType(scalar, operandType);
}

// The value a tArg holds in operandType, as a double: an FP8 operand type rounds it
// to its code (the FP8 type's own conversion, the one its NDArray store and the lane
// binder's roundToStorage apply), which is exact in the FLOAT32 kernel type; every
// other type keeps the raw value, which its own scalar store rounds.
double heldValue(DataType operandType, double value) {
#if defined(HAS_FLOAT8)
  if (operandType == FLOAT8) return static_cast<double>(static_cast<float>(static_cast<float8>(value)));
  if (operandType == FLOAT8_E5M2) return static_cast<double>(static_cast<float>(static_cast<float8_e5m2>(value)));
#endif
  return value;
}

// Whether two held values are the same scalar: equal bit patterns, so -0.0 and +0.0
// stay distinct and a repeated NaN matches.
bool sameHeldValue(double a, double b) {
  uint64_t aBits = 0;
  uint64_t bBits = 0;
  std::memcpy(&aBits, &a, sizeof(double));
  std::memcpy(&bBits, &b, sizeof(double));
  return aBits == bBits;
}

// The scalar NDArray of a tArg: its held value (heldValue), stored in the type the
// kernel reads, so the cached scalar needs no conversion per call.
NDArray *scalarOfValue(DataType operandType, double held, LaunchContext *context) {
  return NDArrayFactory::create(scalar_operands::scalarKernelType(operandType), held, context);
}

// Runs the scalar kernel in computeType (ScalarOperandTypes.h scalarKernelType): x and the
// scalar are converted when their types differ, and a z of another type
// receives the result by assignment, so the kernel neither reinterprets nor
// narrows an operand.
void execScalarInType(LaunchContext *context, int opNum, DataType computeType, NDArray *x, NDArray *scalar,
                      NDArray *z, void *extraParams) {
  ScalarReplica convertedX{operandInType(x, computeType)};
  ScalarReplica convertedScalar{operandInType(scalar, computeType)};
  auto input = convertedX.array != nullptr ? convertedX.array : x;
  auto operand = convertedScalar.array != nullptr ? convertedScalar.array : scalar;
  // A converted x is a private copy, so the kernel may write it in place.
  ScalarReplica temporary{nullptr};
  auto output = z;
  if (z->dataType() != computeType) {
    if (convertedX.array == nullptr) temporary.array = x->ulike();
    output = convertedX.array != nullptr ? convertedX.array : temporary.array;
  }

  NDArray::prepareSpecialUse({output}, {input, operand});
  NativeOpExecutioner::execScalar(context, opNum, sd::LegacyTensorArg::fromArray(input),
                                  sd::LegacyTensorArg::fromArray(output), sd::LegacyTensorArg::fromArray(operand),
                                  extraParams);
  NDArray::registerSpecialUse({output}, {input, operand});
  if (output != z) z->assign(output);
}

// The TAD dimensions of an along-dimensions scalar operand. y is in the legacy-slot layout of
// execScalarTad's scalars (the one the TPU and Vulkan lanes take): x's rank with a unit extent on every
// TAD dimension and x's extent elsewhere, so scalars[r] applies to TAD r. Empty when y is not in that layout.
std::vector<LongType> alongDimensionsOf(NDArray *x, NDArray *y) {
  std::vector<LongType> dims;
  if (y->rankOf() != x->rankOf()) return dims;
  for (int d = 0; d < x->rankOf(); d++) {
    const LongType extent = y->sizeAt(d);
    if (extent == 1) {
      dims.push_back(d);
    } else if (extent != x->sizeAt(d)) {
      dims.clear();
      return dims;
    }
  }
  return dims;
}

// execScalarInType along dimensions: scalars holds one value per TAD of x over dims, and z's TADs follow
// z's own strides (execScalarTad's call). TAD metadata is the host copy on CPU and the device copy
// elsewhere, as LegacyBroadcastOp passes it.
void execScalarAlongDimensionsInType(LaunchContext *context, int opNum, DataType computeType, NDArray *x,
                                     NDArray *scalars, NDArray *z, void *extraParams, std::vector<LongType> &dims) {
  ScalarReplica convertedX{operandInType(x, computeType)};
  ScalarReplica convertedScalars{operandInType(scalars, computeType)};
  auto input = convertedX.array != nullptr ? convertedX.array : x;
  auto operand = convertedScalars.array != nullptr ? convertedScalars.array : scalars;
  // A converted x is a private copy, so the kernel may write it in place.
  ScalarReplica temporary{nullptr};
  auto output = z;
  if (z->dataType() != computeType) {
    if (convertedX.array == nullptr) temporary.array = x->ulike();
    output = convertedX.array != nullptr ? convertedX.array : temporary.array;
  }

  auto xPack = ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), &dims);
  auto zPack = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), &dims);
  const bool host = sd::env_isCPU();
  NDArray::prepareSpecialUse({output}, {input, operand});
  NativeOpExecutioner::execScalar(context, opNum, sd::LegacyTensorArg::fromArray(input), extraParams,
                                  sd::LegacyTensorArg::fromArray(output), sd::LegacyTensorArg::fromArray(operand),
                                  dims.data(), static_cast<LongType>(dims.size()),
                                  host ? xPack->primaryShapeInfo() : xPack->specialShapeInfo(),
                                  host ? xPack->primaryOffsets() : xPack->specialOffsets(),
                                  host ? zPack->primaryShapeInfo() : zPack->specialShapeInfo(),
                                  host ? zPack->primaryOffsets() : zPack->specialOffsets());
  NDArray::registerSpecialUse({output}, {input, operand});
  if (output != z) z->assign(output);
}

// Every legacy wrapper shares the "LegacyOp" descriptor, so a plan slot that
// resolves to one (DSP legacy-first resolution) only sees the activation trait
// the matching declarable op carries if the opNum supplies it.
bool isActivationScalarOp(int opNum) {
  switch (opNum) {
    case scalar::ELU:
    case scalar::LeakyRELU:
    case scalar::RELU:
    case scalar::RELU6:
      return true;
    default:
      return false;
  }
}

// ADR-0140: x, the scalar and z may each have any type. validateAndExecute computes in
// scalarOpComputeType(x, scalar, z), converts x and the scalar to it, and assigns a z of another
// type once (execScalarInType, execScalarAlongDimensionsInType), so the op is not same mode. Without
// this the DeclarableOp default registerTypes made it same mode, and validateDataTypes refused every
// eager call whose z is not x's type (a FLOAT x into a DOUBLE z, an INT x with a fractional scalar into
// a DOUBLE z) before the body ran.
void declareScalarTypes(OpDescriptor *descriptor) {
  descriptor->setSameMode(false);
  descriptor->setAllowedInputTypes(ANY);
  descriptor->setAllowedOutputTypes(ANY);
  descriptor->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
}
}  // namespace

// The types are complete at construction: _registered keeps initializeDescriptor() from running the
// DeclarableOp default registerTypes(), which would restore same mode.
LegacyScalarOp::LegacyScalarOp() : LegacyOp(1) {
  this->getOpDescriptor()->allowInplace(true);
  declareScalarTypes(this->getOpDescriptor());
  _registered = true;
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_FIRST_ELEMENT_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; the scalar operand's value never shapes the output.
  this->getOpDescriptor()->setShapeValueInputs({});
}

LegacyScalarOp::LegacyScalarOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  declareScalarTypes(this->getOpDescriptor());
  _registered = true;
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_FIRST_ELEMENT_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; the scalar operand's value never shapes the output.
  this->getOpDescriptor()->setShapeValueInputs({});
  if (isActivationScalarOp(opNum)) this->getOpDescriptor()->addTraits(OP_TRAIT_ACTIVATION);
}

LegacyOp *LegacyScalarOp::clone() {
  return _scalar == nullptr ? new LegacyScalarOp(this->_opNum) : new LegacyScalarOp(this->_opNum, *this->_scalar);
}

LegacyScalarOp::LegacyScalarOp(int opNum, NDArray &scalar) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->allowInplace(true);
  declareScalarTypes(this->getOpDescriptor());
  _registered = true;
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_FIRST_ELEMENT_OPERANDS);
  // Shape fn copies input(0)'s shapeInfo; the scalar operand's value never shapes the output.
  this->getOpDescriptor()->setShapeValueInputs({});
  if (isActivationScalarOp(opNum)) this->getOpDescriptor()->addTraits(OP_TRAIT_ACTIVATION);
  _scalar = scalar.dup(scalar.ordering(), false);
}

ShapeList *LegacyScalarOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  auto inShape = inputShape->at(0);

  LongType *newShape;
  COPY_SHAPE(inShape, newShape);

  auto result = CONSTANT(newShape);
  delete[] newShape;
  return SHAPELIST(result);
}

Status LegacyScalarOp::validateAndExecute(Context &block) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  ExtraArguments extras(*block.getTArguments());

  // The functor's extraParams are every tArg when the scalar is an input or was
  // set at construction, and tArgs[1..] when tArg 0 carries the scalar.
  const bool scalarFromTArg = block.width() <= 1 && !block.getTArguments()->empty();
  const int paramCount = static_cast<int>(extras.length()) - (scalarFromTArg ? 1 : 0);
  REQUIRE_TRUE(paramCount >= graph::legacyRequiredParamCount(graph::LEGACY_SCALAR, opNum), 0,
               "LegacyScalarOp: opNum %d reads %d extraParams, got %d", opNum,
               graph::legacyRequiredParamCount(graph::LEGACY_SCALAR, opNum), paramCount);

  if (block.width() > 1) {
    auto y = INPUT_VARIABLE(1);
    const auto operandType = scalar_operands::scalarOpComputeType(x->dataType(), y->dataType(), z->dataType());
    const auto computeType = scalar_operands::scalarKernelType(operandType);
    ScalarReplica heldY{scalarHeldInOperandType(y, operandType)};
    auto operand = heldY.array != nullptr ? heldY.array : y;
    auto extraParams = extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_SCALAR, opNum, computeType));
    if (y->lengthOf() == 1) {
      execScalarInType(block.launchContext(), opNum, computeType, x, operand, z, extraParams);
    } else {
      // Scalars along dimensions: one scalar per TAD of x (execScalarTad's call).
      std::vector<LongType> dims = alongDimensionsOf(x, y);
      REQUIRE_TRUE(!dims.empty(), 0,
                   "LegacyScalarOp: opNum %d received a scalar operand of shape %s against x of shape %s; an operand "
                   "of more than one element must have x's rank with a unit extent on each dimension it applies along",
                   opNum, ShapeUtils::shapeAsString(y->shapeInfo()).c_str(),
                   ShapeUtils::shapeAsString(x->shapeInfo()).c_str());
      execScalarAlongDimensionsInType(block.launchContext(), opNum, computeType, x, operand, z, extraParams, dims);
    }
  } else if (block.getTArguments()->size() > 0) {
    // Cache the scalar NDArray in _scalar to avoid creating and destroying a
    // temporary on every call.  During CUDA graph capture the kernel records
    // the device address of the scalar buffer; if that buffer is freed before
    // replay the graph reads stale/garbage memory for the scalar value.
    // Caching keeps the buffer alive for the entire op lifetime, which covers
    // both capture and all subsequent replays.
    double scalarVal = T_ARG(0);
    auto xDt = x->dataType();
    // A value x's type holds is an operand of x's type; a fractional value
    // against an integer x keeps its fraction.
    const auto valueType =
        DataTypeUtils::isR(xDt) || scalar_operands::holdsExactly(xDt, scalarVal) ? xDt : DOUBLE;
    const auto operandType = scalar_operands::scalarOpComputeType(xDt, valueType, z->dataType());
    const auto computeType = scalar_operands::scalarKernelType(operandType);
    // Keyed by (operand type, held-value bits), never the raw double: tArgs that round to one
    // FP8 code share an entry, E4M3 and E5M2 never alias, and an FP8 and a FLOAT32 operand type
    // (one kernel type) never do either.
    const double held = heldValue(operandType, scalarVal);
    if (_scalar == nullptr || !_cachedScalarValid ||
        _cachedScalarType != operandType || !sameHeldValue(_cachedScalarValue, held)) {
      delete _scalar;
      _scalar = scalarOfValue(operandType, held, block.launchContext());
      _cachedScalarValid = true;
      _cachedScalarValue = held;
      _cachedScalarType = operandType;
    }

    auto scalar = scalarOperandOnCurrentDevice(_scalar, block.launchContext());
    ScalarReplica replica{scalar == _scalar ? nullptr : scalar};

    DSP_DIAG(STREAM_SYNC,
             "STREAM_ROUTE site=execScalar.tArgs opNum=%d x=%p z=%p scalar=%p "
             "xDev=%d zDev=%d scalarDev=%d",
             opNum, DSP_BUF(x), DSP_BUF(z),
             DSP_BUF(scalar), x->dataBuffer() ? x->dataBuffer()->deviceId() : -1,
             z->dataBuffer() ? z->dataBuffer()->deviceId() : -1,
             scalar->dataBuffer() ? scalar->dataBuffer()->deviceId() : -1);

    execScalarInType(block.launchContext(), opNum, computeType, x, scalar, z,
                     extras.length() > 1 ? extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_SCALAR, opNum, computeType), 1) : nullptr);
  } else {
    REQUIRE_TRUE(_scalar != nullptr, 0,
                 "LegacyScalarOp: no scalar value provided (neither via tArgs, input[1], nor pre-set _scalar). "
                 "OpNum=%d. This typically means the DSP plan compiler did not extract the scalar value.", opNum);
    auto scalar = scalarOperandOnCurrentDevice(_scalar, block.launchContext());
    ScalarReplica replica{scalar == _scalar ? nullptr : scalar};
    // A scalar supplied at construction keeps its own type; x's may differ.
    const auto operandType =
        scalar_operands::scalarOpComputeType(x->dataType(), scalar->dataType(), z->dataType());
    const auto computeType = scalar_operands::scalarKernelType(operandType);
    ScalarReplica heldScalar{scalarHeldInOperandType(scalar, operandType)};
    execScalarInType(block.launchContext(), opNum, computeType, x,
                     heldScalar.array != nullptr ? heldScalar.array : scalar, z,
                     extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_SCALAR, opNum, computeType)));
  }


  traceExecIfNeeded(block);

  return Status::OK;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
