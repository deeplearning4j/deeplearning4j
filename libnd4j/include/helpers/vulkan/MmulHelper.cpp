/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN)

#include <array/DataTypeUtils.h>
#include <execution/LaunchContext.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/matmul.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/blas.h>
#include <ops/declarable/headers/activations.h>
#include <ops/declarable/headers/parity_ops.h>

#if defined(HAVE_VULKAN) && HAVE_VULKAN
#include <execution/vulkan/VulkanExecutionStream.h>
#include <execution/vulkan/VulkanLaunchContext.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EpilogueContracts.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/vulkan/VulkanEagerExecutor.h>
#endif

#include <string>
#include <vector>

namespace sd {
namespace {

#if defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_matmul) && NOT_EXCLUDED(OP_xw_plus_b)
// What the eager Vulkan epilogue executes for an admitted EpilogueActivation,
// after the bias-fused product: the ONE existing declarable op (already
// lowered through the standard Vulkan RowDispatch/KernelExpr path, same as
// every other op in this backend -- no new emitter) that computes it
// exactly, with the op's own parameters set from the descriptor's own
// documented recipe (EpilogueDescriptor.h's per-activation comments). Returns
// false for an activation this file does not map; vulkanMatmulEpilogueProfile
// below derives `p.activations` from exactly the set this returns true for,
// so admission and execution can never drift apart -- claiming an activation
// Vulkan cannot run here is structurally impossible, not just avoided by
// convention.
struct VulkanEpilogueActivationOp {
  LongType opHash = 0;
  std::vector<double> tArgs;
};

bool vulkanEpilogueActivationOp(const kernelspec::EpilogueDescriptor& applied, VulkanEpilogueActivationOp& out) {
  switch (applied.activation) {
    case kernelspec::EpilogueActivation::RELU: {
      // EpilogueDescriptor.h: "RELU (scalar::RELU with threshold +0)".
      ops::relu descriptor;
      out.opHash = descriptor.getOpHash();
      out.tArgs = {0.0};
      return true;
    }
    case kernelspec::EpilogueActivation::SIGMOID: {
      // EpilogueDescriptor.h: "sd_sigmoid: 1 / (1 + exp(clamp(-x, -88, 88)))".
      ops::sigmoid descriptor;
      out.opHash = descriptor.getOpHash();
      return true;
    }
    case kernelspec::EpilogueActivation::TANH: {
      // EpilogueDescriptor.h: "sd_tanh: tanh(x) in the compute type, rounded to storage".
      ops::tanh descriptor;
      out.opHash = descriptor.getOpHash();
      return true;
    }
    default:
      return false;
  }
}

// Vulkan's matmul as a consumer of a DSP matmul epilogue offer
// (graph/kernelspec/MatmulEpilogueBinding.h). The bias member is derived from
// the registered xw_plus_b row itself -- its MatmulProgram epilogue,
// storageRound(acc) + bias, classified by the central EpilogueDescriptor --
// and applied by dispatching that one row. xw_plus_b's recipe reads no
// alpha/beta (only IArgs), so the profile admits an identity linear part only
// (appliesAfterLinear = false): an offer on a scaled GEMM is never claimed and
// its bias add executes as its own op, instead of alpha/beta being dropped.
// The activation member, when admitted, is executed as a second eager op on
// the bias-fused product (claimVulkanMatmulEpilogue / executeMatmulDescriptor
// below) -- never just claimed and dropped.
const kernelspec::EpilogueConsumerProfile& vulkanMatmulEpilogueProfile() {
  static const kernelspec::EpilogueConsumerProfile profile = [] {
    kernelspec::EpilogueConsumerProfile p;
    p.consumer = "Vulkan xw_plus_b";
    ops::xw_plus_b descriptor;
    const kernelspec::KernelSpec* row =
        kernelspec::metaOpRow(descriptor.getOpHash(), graph::LEGACY_NOT_SET, -1);
    if (row == nullptr) {
      THROW_EXCEPTION("Vulkan MmulHelper: the xw_plus_b op has no KernelSpec row to derive its epilogue from");
    }
    const kernelspec::EpilogueDescriptor rowEpilogue =
        kernelspec::classifyMatmulProgramEpilogue(kernelspec::matmulProgramOf(*row), {});
    if (!rowEpilogue.recognised() || !rowEpilogue.bias ||
        rowEpilogue.activation != kernelspec::EpilogueActivation::NONE || !rowEpilogue.linearIdentity()) {
      THROW_EXCEPTION(("Vulkan MmulHelper: the xw_plus_b row's epilogue is not BIAS: " +
                       kernelspec::epilogueDescriptorText(rowEpilogue))
                          .c_str());
    }
    p.bias = true;
    // Exactly the activations vulkanEpilogueActivationOp can execute --
    // derived from that mapping by probing every ordinal, never a hand-kept
    // second list (mirrors MmulHelper.cu's cublasLtEpilogueProfile bitmask,
    // but built from this file's own mapping instead of a vendor enum).
    p.activations = 0;
    for (uint32_t ordinal = 0; ordinal < static_cast<uint32_t>(kernelspec::kEpilogueActivationCount); ++ordinal) {
      kernelspec::EpilogueDescriptor probe;
      probe.activation = static_cast<kernelspec::EpilogueActivation>(ordinal);
      VulkanEpilogueActivationOp mapped;
      if (vulkanEpilogueActivationOp(probe, mapped)) p.activations |= kernelspec::epilogueActivationBit(probe.activation);
    }
    p.appliesAfterLinear = false;
    // BFLOAT16 is admitted here unconditionally; claimVulkanMatmulEpilogue
    // declines a BFLOAT16 output on a device whose DeviceProfile does not
    // report bf16 storage (VulkanDeviceContext.cpp's vulkanDeviceProfile),
    // since this profile is device-independent but bf16 storage is not.
    p.storage = {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16};
    // cuBLASLt declares the same UNSPECIFIED pick for its own RELU_BIAS
    // epilogue (MmulHelper.cu); Vulkan's relu row is likewise not proven
    // against a specific NaN/tie rule here.
    p.activationPick.nan = kernelspec::VendorPickRule::UNSPECIFIED;
    p.activationPick.tie = kernelspec::VendorPickRule::UNSPECIFIED;
    // The row stores the product before the bias add exactly as the DSP chain does.
    p.exactNumerics = rowEpilogue.numerics;
    return p;
  }();
  return profile;
}

// The members of an offered epilogue this call applies (0, 1 bias-only, or 2
// bias+activation), with the bias to bind and the admitted descriptor
// (`admission.applied`, read back by the caller to pick
// vulkanEpilogueActivationOp's op for the second execute). `deviceId` gates
// BFLOAT16 on the device's own real capability (DeviceProfile::bf16), not the
// device-independent profile above.
int claimVulkanMatmulEpilogue(NDArray* a, NDArray* b, NDArray* c, double alpha, double beta, int deviceId,
                              kernelspec::EpilogueClaim& claim, kernelspec::EpilogueAdmission& admission) {
  if (!kernelspec::anyEpilogueOffered()) return 0;
  if (a->rankOf() != 2 || b->rankOf() != 2 || c->rankOf() != 2) return 0;
  if (!kernelspec::claimEpilogue(kernelspec::EpilogueProducer::MATMUL, c, claim)) return 0;
  NDArray* bias = claim.bias;
  // kernelspec::matmulBiasBindable (ADR-0159) also checks
  // strideAt(0) == 1, which this call site was previously missing: a strided bias VIEW would
  // have bound as-is to a shader that assumes a packed buffer.
  if (!kernelspec::matmulBiasBindable(bias, c->dataType(), c->sizeAt(-1))) return 0;
  admission =
      kernelspec::admitEpilogue(claim.descriptor.withLinear(alpha, beta), vulkanMatmulEpilogueProfile(),
                                c->dataType());
  if (admission.members < 1) return 0;
  if (c->dataType() == DataType::BFLOAT16) {
    kernelspec::DeviceProfile device;
    const std::string why = kernelspec::findDeviceProfile(kernelspec::kEngineVulkan, deviceId, device);
    if (!why.empty() || !device.bf16) return 0;
  }
  if (admission.members >= 2) {
    VulkanEpilogueActivationOp mapped;
    // profile.activations only ever advertises an ordinal this maps, so this
    // can only fail on a profile/mapping mismatch bug -- fail closed to
    // bias-only rather than silently claim an activation this file cannot run.
    if (!vulkanEpilogueActivationOp(admission.applied, mapped)) admission.members = 1;
  }
  return admission.members;
}
#endif

void executeMatmulDescriptor(NDArray* a, NDArray* b, NDArray* c,
                             double alpha, double beta) {
  if (a == nullptr || b == nullptr || c == nullptr) {
    THROW_EXCEPTION("Vulkan MmulHelper received a null array");
  }

#if defined(HAVE_VULKAN) && HAVE_VULKAN && NOT_EXCLUDED(OP_matmul)
  std::vector<NDArray*> inputs{a, b};
  std::vector<NDArray*> outputs{c};

  if (a->getDataBuffer() == nullptr || b->getDataBuffer() == nullptr ||
      c->getDataBuffer() == nullptr) {
    THROW_EXCEPTION("Vulkan MmulHelper received an array without a data buffer");
  }

  const int deviceId = a->getDataBuffer()->deviceId();
  LaunchContext* launchContext = a->getContext();
  if (deviceId < 0 || launchContext == nullptr ||
      launchContext->getDeviceID() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper received an invalid input device context");
  }

  for (auto* input : inputs) {
    if (input->getDataBuffer()->deviceId() != deviceId) {
      THROW_EXCEPTION(
          "Vulkan MmulHelper inputs must reside on one physical device");
    }
  }
  if (c->getDataBuffer()->deviceId() != deviceId) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper output must reside on the input device");
  }

  const auto contextStream = graph::vulkanExecutionStream(launchContext);
  auto* stream =
      contextStream == nullptr
          ? graph::VulkanExecutionStream::defaultExecution(deviceId)
          : graph::VulkanExecutionStream::fromOpaque(contextStream, false);
  if (stream == nullptr || !stream->isActive() ||
      stream->deviceId() != deviceId) {
    THROW_EXCEPTION(
        contextStream == nullptr
            ? "Vulkan MmulHelper could not resolve the exact-device default "
              "execution stream"
            : "Vulkan MmulHelper received an invalid context-owned execution "
              "stream");
  }

  // DSP matmul epilogue offer: claimed only when the xw_plus_b row computes
  // exactly the offered bias add for this call (vulkanMatmulEpilogueProfile).
  // Then this product IS that row -- {a, b, bias} with no TArgs, since the
  // admitted linear part is the identity. A second admitted member
  // (epilogueAdmission.applied.activation) is executed as its own eager op
  // on `c` below, after the bias-fused product, before the record is made.
#if NOT_EXCLUDED(OP_xw_plus_b)
  kernelspec::EpilogueClaim epilogueClaim;
  kernelspec::EpilogueAdmission epilogueAdmission;
  const int epilogueMembers = claimVulkanMatmulEpilogue(a, b, c, alpha, beta, deviceId, epilogueClaim, epilogueAdmission);
#else
  const int epilogueMembers = 0;
#endif
  if (epilogueMembers > 0) {
    NDArray* bias = epilogueClaim.bias;
    if (bias->getDataBuffer() == nullptr || bias->getDataBuffer()->deviceId() != deviceId) {
      THROW_EXCEPTION("Vulkan MmulHelper: the claimed epilogue bias must reside on the input device");
    }
    inputs.push_back(bias);
  }

  NDArray::prepareSpecialUse(outputs, inputs, beta != 0.0);

  graph::Context opContext(0);
  opContext.setInputArrays(static_cast<int>(inputs.size()), inputs.data(),
                           false);
  opContext.setOutputArrays(static_cast<int>(outputs.size()), outputs.data(),
                            false);

  std::string error;
  Status status = Status::KERNEL_FAILURE;
  if (epilogueMembers > 0) {
#if NOT_EXCLUDED(OP_xw_plus_b)
    ops::xw_plus_b descriptor;
    status = graph::VulkanEagerExecutor::execute(
        descriptor.getOpHash(), opContext, *stream,
        graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
    if (status == Status::OK && epilogueMembers >= 2) {
      // The admitted activation member: executed as its own existing
      // declarable op (vulkanEpilogueActivationOp), in place on `c`, never
      // just claimed. Fail the whole call (not a silent bias-only result) if
      // this second op does not succeed, so the caller never observes a
      // product that is missing its admitted activation.
      VulkanEpilogueActivationOp activationOp;
      if (!vulkanEpilogueActivationOp(epilogueAdmission.applied, activationOp)) {
        THROW_EXCEPTION("Vulkan MmulHelper: admitted an epilogue activation it has no mapped op for");
      }
      std::vector<NDArray*> activationArrays{c};
      NDArray::prepareSpecialUse(activationArrays, activationArrays, false);
      graph::Context activationContext(0);
      activationContext.setInputArrays(1, activationArrays.data(), false);
      activationContext.setOutputArrays(1, activationArrays.data(), false);
      if (!activationOp.tArgs.empty()) activationContext.setTArguments(activationOp.tArgs);
      std::string activationError;
      status = graph::VulkanEagerExecutor::execute(
          activationOp.opHash, activationContext, *stream,
          graph::GraphCompilationPolicy::standaloneEagerOp(), &activationError);
      if (status != Status::OK) {
        error = activationError.empty() ? "Vulkan MmulHelper epilogue activation execution failed" : activationError;
      }
    }
#endif
  } else {
    if (alpha != 1.0 || beta != 0.0) {
      opContext.setTArguments(std::vector<double>{alpha, beta});
    }
    ops::matmul descriptor;
    status = graph::VulkanEagerExecutor::execute(
        descriptor.getOpHash(), opContext, *stream,
        graph::GraphCompilationPolicy::standaloneEagerOp(), &error);
  }
  if (status != Status::OK) {
    if (error.empty()) {
      error = "Vulkan MmulHelper descriptor execution failed";
    }
    THROW_EXCEPTION(error.c_str());
  }
#if NOT_EXCLUDED(OP_xw_plus_b)
  if (epilogueMembers > 0) kernelspec::consumeEpilogue(c, epilogueMembers);
#endif
#else
  (void)alpha;
  (void)beta;
  THROW_EXCEPTION(
      "Vulkan MmulHelper requires the registered Vulkan matrix-product "
      "descriptor and MLIR execution support");
#endif
}

void executeReshapedMatrixVector(NDArray* a, NDArray* x, NDArray* y,
                                 double alpha, double beta) {
  std::vector<LongType> xShape{x->lengthOf(), 1};
  std::vector<LongType> yShape{y->lengthOf(), 1};
  NDArray* xMatrix = x->reshape(x->ordering(), xShape);
  NDArray* yMatrix = y->reshape(y->ordering(), yShape, false);

  try {
    executeMatmulDescriptor(a, xMatrix, yMatrix, alpha, beta);
  } catch (...) {
    delete xMatrix;
    delete yMatrix;
    throw;
  }

  delete xMatrix;
  delete yMatrix;
}

void executeReshapedDot(NDArray* x, NDArray* y, NDArray* z, double alpha,
                        double beta) {
  std::vector<LongType> xShape{1, x->lengthOf()};
  std::vector<LongType> yShape{y->lengthOf(), 1};
  std::vector<LongType> zShape{1, 1};
  NDArray* xMatrix = x->reshape(x->ordering(), xShape);
  NDArray* yMatrix = y->reshape(y->ordering(), yShape);
  NDArray* zMatrix = z->reshape(z->ordering(), zShape, false);

  try {
    executeMatmulDescriptor(xMatrix, yMatrix, zMatrix, alpha, beta);
  } catch (...) {
    delete xMatrix;
    delete yMatrix;
    delete zMatrix;
    throw;
  }

  delete xMatrix;
  delete yMatrix;
  delete zMatrix;
}

void executeSameRankBatched(NDArray* a, NDArray* b, NDArray* c,
                            double alpha, double beta) {
  const int rank = a->rankOf();
  if (rank <= 3) {
    executeMatmulDescriptor(a, b, c, alpha, beta);
    return;
  }

  LongType batchSize = 1;
  for (int axis = 0; axis < rank - 2; ++axis) {
    batchSize *= a->sizeAt(axis);
  }

  std::vector<LongType> aShape{batchSize, a->sizeAt(-2), a->sizeAt(-1)};
  std::vector<LongType> bShape{batchSize, b->sizeAt(-2), b->sizeAt(-1)};
  std::vector<LongType> cShape{batchSize, c->sizeAt(-2), c->sizeAt(-1)};
  NDArray* aBatched = a->reshape(a->ordering(), aShape);
  NDArray* bBatched = b->reshape(b->ordering(), bShape);
  NDArray* cBatched = c->reshape(c->ordering(), cShape, false);

  try {
    executeMatmulDescriptor(aBatched, bBatched, cBatched, alpha, beta);
  } catch (...) {
    delete aBatched;
    delete bBatched;
    delete cBatched;
    throw;
  }

  delete aBatched;
  delete bBatched;
  delete cBatched;
}

void executeHigherRankLeft(NDArray* a, NDArray* b, NDArray* c,
                           double alpha, double beta) {
  std::vector<LongType> aShape{a->lengthOf() / a->sizeAt(-1),
                               a->sizeAt(-1)};
  std::vector<LongType> cShape{c->lengthOf() / c->sizeAt(-1),
                               c->sizeAt(-1)};
  NDArray* aMatrix = a->reshape(a->ordering(), aShape);
  NDArray* cMatrix = c->reshape(c->ordering(), cShape, false);

  try {
    executeMatmulDescriptor(aMatrix, b, cMatrix, alpha, beta);
  } catch (...) {
    delete aMatrix;
    delete cMatrix;
    throw;
  }

  delete aMatrix;
  delete cMatrix;
}

void executeHigherRankRight(NDArray* a, NDArray* b, NDArray* c,
                            double alpha, double beta) {
  const LongType batchSize =
      b->lengthOf() / (b->sizeAt(-2) * b->sizeAt(-1));
  std::vector<LongType> bShape{batchSize, b->sizeAt(-2), b->sizeAt(-1)};
  std::vector<LongType> cShape{batchSize, c->sizeAt(-2), c->sizeAt(-1)};
  NDArray* bBatched = b->reshape(b->ordering(), bShape);
  NDArray* cBatched = c->reshape(c->ordering(), cShape, false);

  try {
    for (LongType batch = 0; batch < batchSize; ++batch) {
      NDArray* bMatrix = (*bBatched)(batch, {0});
      NDArray* cMatrix = (*cBatched)(batch, {0});
      try {
        executeMatmulDescriptor(a, bMatrix, cMatrix, alpha, beta);
      } catch (...) {
        delete bMatrix;
        delete cMatrix;
        throw;
      }
      delete bMatrix;
      delete cMatrix;
    }
  } catch (...) {
    delete bBatched;
    delete cBatched;
    throw;
  }

  delete bBatched;
  delete cBatched;
}

}  // namespace

NDArray* MmulHelper::mmulMxM(NDArray* a, NDArray* b, NDArray* c,
                             double alpha, double beta,
                             const char outOrder) {
  if (a == nullptr || b == nullptr || a->rankOf() != 2 ||
      b->rankOf() != 2) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix product requires two rank-2 inputs");
  }

  const LongType rows = a->sizeAt(0);
  const LongType inner = a->sizeAt(1);
  const LongType columns = b->sizeAt(1);
  if (b->sizeAt(0) != inner) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-product inner dimensions do not match");
  }
  if (c != nullptr &&
      (c->rankOf() != 2 || c->sizeAt(0) != rows ||
       c->sizeAt(1) != columns)) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-product output shape is invalid");
  }

  if (c == nullptr) {
    std::vector<LongType> outputShape{rows, columns};
    c = new NDArray(
        outOrder, outputShape,
        ops::helpers::matmulOutputType(a->dataType(), b->dataType()),
        a->getContext());
  }
  if (!c->isEmpty()) {
    executeMatmulDescriptor(a, b, c, alpha, beta);
  }
  return c;
}

NDArray* MmulHelper::mmulMxV(NDArray* a, NDArray* x, NDArray* y,
                             const double alpha, const double beta,
                             const char outOrder) {
  LongType xLengthAxis = 0;
  LongType yLengthAxis = 0;
  if (a == nullptr || x == nullptr || a->rankOf() != 2 ||
      !shape::isCommonVector(x->shapeInfo(), xLengthAxis)) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-vector product requires a rank-2 matrix "
        "and a vector");
  }

  const LongType rows = a->sizeAt(0);
  const LongType columns = a->sizeAt(1);
  if (x->lengthOf() != columns) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-vector dimensions do not match");
  }
  if (y != nullptr &&
      (!shape::isCommonVector(y->shapeInfo(), yLengthAxis) ||
       y->lengthOf() != rows)) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-vector output shape is invalid");
  }

  if (y == nullptr) {
    std::vector<LongType> outputShape{rows};
    y = new NDArray(
        outOrder, outputShape,
        ops::helpers::matmulOutputType(a->dataType(), x->dataType()),
        a->getContext());
  }
  if (!y->isEmpty()) {
    executeReshapedMatrixVector(a, x, y, alpha, beta);
  }
  return y;
}

NDArray* MmulHelper::dot(NDArray* x, NDArray* y, NDArray* z,
                         const double alpha, const double beta) {
  LongType xLengthAxis = 0;
  LongType yLengthAxis = 0;
  if (x == nullptr || y == nullptr ||
      !shape::isCommonVector(x->shapeInfo(), xLengthAxis) ||
      !shape::isCommonVector(y->shapeInfo(), yLengthAxis)) {
    THROW_EXCEPTION("Vulkan MmulHelper dot product requires two vectors");
  }
  if (x->lengthOf() != y->lengthOf()) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper dot-product vector lengths do not match");
  }
  if (z != nullptr && z->lengthOf() != 1) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper dot-product output must contain one element");
  }

  if (z == nullptr) {
    z = new NDArray(
        ops::helpers::matmulOutputType(x->dataType(), y->dataType()),
        x->getContext());
  }
  if (!z->isEmpty()) {
    executeReshapedDot(x, y, z, alpha, beta);
  }
  return z;
}

NDArray* MmulHelper::mmulNxN(NDArray* a, NDArray* b, NDArray* c,
                             const double alpha, const double beta,
                             const char outOrder) {
  if (a == nullptr || b == nullptr || a->rankOf() < 2 ||
      b->rankOf() < 2) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper batched product requires rank-2 or higher inputs");
  }

  const int aRank = a->rankOf();
  const int bRank = b->rankOf();
  if (aRank > bRank && bRank != 2) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper can broadcast only a rank-2 right input");
  }
  if (bRank > aRank && aRank != 2) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper can broadcast only a rank-2 left input");
  }
  if (aRank == bRank) {
    for (int axis = 0; axis < aRank - 2; ++axis) {
      if (a->sizeAt(axis) != b->sizeAt(axis)) {
        THROW_EXCEPTION(
            "Vulkan MmulHelper batched dimensions do not match");
      }
    }
  }
  if (a->sizeAt(-1) != b->sizeAt(-2)) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper matrix-product inner dimensions do not match");
  }

  NDArray* shapeSource = aRank > bRank ? a : b;
  std::vector<LongType>* expectedShapePointer =
      shapeSource->getShapeAsVector();
  std::vector<LongType> expectedShape = *expectedShapePointer;
  delete expectedShapePointer;
  expectedShape[expectedShape.size() - 2] = a->sizeAt(-2);
  expectedShape[expectedShape.size() - 1] = b->sizeAt(-1);

  if (c != nullptr && !c->isSameShape(expectedShape)) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper batched-product output shape is invalid");
  }
  if (c == nullptr) {
    c = new NDArray(
        outOrder, expectedShape,
        ops::helpers::matmulOutputType(a->dataType(), b->dataType()),
        a->getContext());
  }
  if (c->isEmpty()) {
    return c;
  }

  if (aRank == bRank) {
    executeSameRankBatched(a, b, c, alpha, beta);
  } else if (aRank > bRank) {
    executeHigherRankLeft(a, b, c, alpha, beta);
  } else {
    executeHigherRankRight(a, b, c, alpha, beta);
  }
  return c;
}

bool MmulHelper::mmulBatched(NDArray* a, NDArray* b, NDArray* c,
                             double alpha, double beta) {
  if (a == nullptr || b == nullptr || c == nullptr) {
    THROW_EXCEPTION(
        "Vulkan MmulHelper batched product requires non-null arrays");
  }

  if (tryBlasStridedBatched(a, b, c, alpha, beta)) {
    return true;
  }

  mmulNxN(a, b, c, alpha, beta, c->ordering());
  return true;
}

bool MmulHelper::tryBlasStridedBatched(NDArray* a, NDArray* b, NDArray* c,
                                       double alpha, double beta,
                                       bool transA, bool transB) {
  if (a == nullptr || b == nullptr || c == nullptr || transA || transB) {
    return false;
  }

  const int rank = a->rankOf();
  // Every same-rank product of rank >= 2 (e.g. [batch, heads, M, K]
  // attention scores) goes straight to the matmul descriptor. Its slot is
  // described by the central MATMUL RowDispatch, whose batched presentation
  // addresses every leading batch dimension, and admission on Vulkan's
  // registered lane decides whether it runs.
  if (rank != b->rankOf() || rank != c->rankOf() || rank < 2) {
    return false;
  }
  if (c->isEmpty()) {
    return true;
  }

  executeMatmulDescriptor(a, b, c, alpha, beta);
  return true;
}

// CUDA's MmulHelper owns a cache of temporary cast NDArrays because cuBLAS
// graph capture must replay the same device addresses. Vulkan dtype conversion
// belongs to the emitted pipeline, so this backend has no host-side cast arrays
// or cache indices. The shared DSP lifecycle remains complete and reports the
// actual empty state.
void MmulHelper::resetCastCacheIndices() {}

void MmulHelper::resetCastCacheIndicesTo(size_t, size_t) {}

std::pair<size_t, size_t> MmulHelper::getCastCacheHighWaterMark() {
  return {0, 0};
}

void MmulHelper::clearCastCache() {}

void* MmulHelper::enterCastCacheScope(const void*, LongType) { return nullptr; }

void MmulHelper::restoreCastCacheScope(void*) {}

void MmulHelper::releaseCastCacheScopes(const void*) {}

void MmulHelper::bumpCastCacheEpoch() {}

// CPU-only MmulHelper.cpp owns the x86 AVX2 decode/wide spin pool used by host
// CPU helpers (e.g. ggml_dequantize.cpp). Vulkan replaces helpers/impl/MmulHelper.cpp
// with this translation unit, so provide the matching fallback symbols that return
// false / 0 and let callers fall back to samediff::Threads::parallel_for.
namespace detail {
int cpuDecodeSpinPoolMaxThreads() { return 0; }
int cpuWideSpinPoolMaxThreads() { return 0; }
bool tryRunCpuDecodeSpinTasks(int, void (*)(int, void*), void*) { return false; }
bool tryRunCpuWideSpinTasks(int, void (*)(int, void*), void*) { return false; }
void parkCpuSpinPoolForExternalPool() {}
size_t cpuLastLevelCacheBytes() { return 16ULL * 1024ULL * 1024ULL; }  // CPU-only LLC query stub
size_t cpuConv1dTileColBytes() { return 8ULL * 1024ULL * 1024ULL; }    // CPU-only 1D tile budget stub
}  // namespace detail

}  // namespace sd

#endif  // SD_VULKAN
