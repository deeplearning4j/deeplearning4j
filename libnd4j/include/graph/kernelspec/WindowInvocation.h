/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_WINDOWINVOCATION_H
#define LIBND4J_KERNELSPEC_WINDOWINVOCATION_H
#include <graph/kernelspec/PoolingTemplates.h>
#include <graph/kernelspec/ResizeTemplates.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/SlotDescriptor.h>

namespace sd { namespace kernelspec {
// The host-side program descriptor is also the carrier ABI. Backends bind the
// supplied operands and scratch; they never reconstruct the program's stages.
struct WindowInvocation {
  PoolingProgram pool;
  ResizeProgram resize;
  bool pooling = false;
  std::string rejection;
  KernelStages stages() const {
    if (!rejection.empty()) { KernelStages p; p.rejection = rejection; return p; }
    return pooling ? poolingStagesOf(pool) : resizeStagesOf(resize);
  }
  int destination(const KernelStage& s, int inputs) const { return pooling && s.part == 1 ? inputs + 1 : inputs; }
};
inline bool hasWindowProgram(const KernelSpec* row) {
  return poolingRow(row) || resizeProgramKind(row) != ResizeProgramKind::NONE ||
         (row != nullptr && row->resizeMethodIArgIndex >= 0);
}
// image_resize.cpp's own argument decode and resizeFunctor's method routing
// (ResizeArgConvention::IMAGE_RESIZE): bArgs[1] antialias, bArgs[2]
// exclude_outside (default true), tArgs[0] the bicubic coefficient (default
// KEYS_CUBIC_COEF), iArgs[methodIndex] the method, iArgs[1] the coordinate mode
// (default HALF_PIXEL, HALF_PIXEL_NN for nearest), and -- nearest with exactly
// three iArgs only -- iArgs[2] the nearest mode. Rejects exactly the calls the
// op's own REQUIRE_TRUEs reject. Sets r.kind; alignCorners/halfPixelCenters stay
// false (bArgs[0] is preserveAspectRatio, which only the shape function reads).
inline std::string describeImageResize(const SlotDescriptor& slot, int methodIndex, ResizeProgram& r) {
  namespace h = ops::helpers;
  const std::vector<LongType>& iArgs = slot.iArgs;
  const std::vector<uint8_t>& bArgs = slot.bArgs;
  const int numIArgs = static_cast<int>(iArgs.size());
  const int numBArgs = static_cast<int>(bArgs.size());
  const int method = numIArgs > methodIndex ? static_cast<int>(iArgs[static_cast<size_t>(methodIndex)])
                                            : h::kResizeBilinear;
  if (method < h::kResizeFirst || method > h::kResizeLast) return "image_resize: method out of range";
  r.imageResizeContract = true;
  r.alignCorners = false;
  r.halfPixelCenters = false;
  r.antialias = numBArgs >= 2 && bArgs[1] != 0;
  r.excludeOutsideArg = numBArgs >= 3 ? bArgs[2] != 0 : true;
  r.coefficientArg = !slot.tArgs.empty() ? slot.tArgs[0] : h::kKeysCubicCoefficient;
  r.explicitHeightScale = slot.tArgs.size() >= 3 ? slot.tArgs[1] : 0.0;
  r.explicitWidthScale = slot.tArgs.size() >= 3 ? slot.tArgs[2] : 0.0;
  if (numIArgs >= 2) {
    const int mode = static_cast<int>(iArgs[1]);
    if (mode < h::ASYMMETRIC || mode > h::PYTORCH_HALF_PIXEL)
      return "image_resize: unknown coordinate transformation mode";
    r.coordMode = static_cast<h::CoordinateTransformationMode>(mode);
  } else {
    r.coordMode = method == h::kResizeNearest ? h::HALF_PIXEL_NN : h::HALF_PIXEL;
  }
  r.nearestMode = h::FLOOR;
  if (method == h::kResizeNearest && numIArgs == 3) {
    const int mode = static_cast<int>(iArgs[2]);
    if (mode < h::FLOOR || mode > h::CEIL) return "image_resize: nearest mode out of range";
    r.nearestMode = static_cast<h::NearestMode>(mode);
  }
  const bool halfPixelLike = r.coordMode == h::HALF_PIXEL || r.coordMode == h::PYTORCH_HALF_PIXEL;
  const bool halfPixelExcluding = halfPixelLike && r.excludeOutsideArg;
  if (r.antialias && method != h::kResizeNearest && !halfPixelExcluding)
    return "image_resize: antialiasing needs HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside";
  if (method == h::kResizeBilinear && !r.antialias) {
    if (!((halfPixelLike || r.coordMode == h::ASYMMETRIC) && r.excludeOutsideArg))
      return "image_resize: bilinear resize supports HALF_PIXEL, PYTORCH_HALF_PIXEL, or ASYMMETRIC with exclude_outside";
  } else if (method != h::kResizeBicubic && method != h::kResizeNearest && !halfPixelExcluding) {
    return "image_resize: this method supports only HALF_PIXEL/PYTORCH_HALF_PIXEL with exclude_outside";
  }
  switch (method) {
    case h::kResizeBilinear: r.kind = ResizeProgramKind::SPAN; r.spanKernel = ResizeSpanKernel::TRIANGLE; break;
    case h::kResizeNearest: r.kind = ResizeProgramKind::NEAREST; break;
    case h::kResizeBicubic:
      if (r.antialias) {
        r.kind = ResizeProgramKind::SPAN;
        r.spanKernel = ResizeSpanKernel::KEYS_CUBIC;
      } else {
        r.kind = ResizeProgramKind::BICUBIC;
      }
      break;
    case h::kResizeArea: r.kind = ResizeProgramKind::AREA; break;
    case h::kResizeGaussian: r.kind = ResizeProgramKind::SPAN; r.spanKernel = ResizeSpanKernel::GAUSSIAN; break;
    case h::kResizeLanczos3: r.kind = ResizeProgramKind::SPAN; r.spanKernel = ResizeSpanKernel::LANCZOS3; break;
    case h::kResizeLanczos5: r.kind = ResizeProgramKind::SPAN; r.spanKernel = ResizeSpanKernel::LANCZOS5; break;
    case h::kResizeMitchellcubic: r.kind = ResizeProgramKind::SPAN; r.spanKernel = ResizeSpanKernel::MITCHELL; break;
    default: return "image_resize: method out of range";
  }
  return {};
}
// The window program of `slot` over its operands' recorded shapes and dtypes.
inline WindowInvocation describeWindowInvocation(const SlotDescriptor& slot) {
  WindowInvocation p;
  // A descriptor with an operand it could not describe (an unbound array, an
  // unrecorded shape) is answered by that reason; nothing is read from it.
  if (!slot.rejection.empty()) { p.rejection = slot.rejection; return p; }
  const auto* row = slotRow(slot);
  p.pooling = poolingRow(row);
  const int numIn = static_cast<int>(slot.inputs.size());
  const size_t numOut = slot.outputs.size();
  // max_pool_with_argmax is the one window-program row with a second,
  // user-visible output (its own argmax indices, same pooled shape as
  // output 0, independent dtype) -- every other pooling/resize row keeps the
  // one-output contract.
  const bool maxPoolArgmax =
      p.pooling && row != nullptr && row->convolutionExpansion == ConvolutionExpansion::MAX_POOL && numOut == 2;
  if (!hasWindowProgram(row) || numIn < 1 || !(numOut == 1 || maxPoolArgmax)) {
    p.rejection = "window program requires an image and one output"; return p;
  }
  const auto type = [](const SlotOperand& op) { return operandLiveType(op); };
  const SlotOperand& image = slot.inputs[0];
  const SlotOperand& out0 = slot.outputs[0];
  const std::vector<LongType>& iArgs = slot.iArgs;
  const int numIArgs = static_cast<int>(iArgs.size());
  const auto bArg = [&](size_t k) { return slot.bArgs.size() > k && slot.bArgs[k] != 0; };
  if (p.pooling) {
    const bool bp = row->convolutionExpansion == ConvolutionExpansion::MAX_POOL_BP ||
                    row->convolutionExpansion == ConvolutionExpansion::AVG_POOL_BP ||
                    row->convolutionExpansion == ConvolutionExpansion::PNORM_POOL_BP;
    // adaptive_maxpool2d_bp_bp is the one window-program row with a forward
    // (pooled-output) cardinality that still takes two input-shaped
    // operands: x (stream 0) and u, the second-order upstream gradient
    // (stream 1, same shape as x, per adaptive_pooling.cpp's own
    // REQUIRE_TRUE(u->isSameShape(x))). Its own iArgs are only (outputH,
    // outputW, isNCHW?), never a static kernel/stride/pad/dilation/
    // isSameMode layout -- the block below derives that layout itself,
    // exactly as helpers/cpu/adaptive_pooling2d_bp_bp.cpp's own helper
    // derives it from x's actual runtime H/W, before ever calling
    // describeConvolutionContract.
    const bool adaptive = row->convolutionAdaptivePooling;
    if (numIn != (bp ? 2 : (adaptive ? 2 : 1))) {
      p.rejection = "pooling operand arity differs from its row"; return p;
    }
    const SlotOperand& pooled = bp ? slot.inputs[1] : out0;
    LongType adaptiveIArgs[11];
    const LongType* contractIArgs = iArgs.empty() ? nullptr : iArgs.data();
    int contractNumIArgs = numIArgs;
    if (adaptive) {
      if (image.shape.size() != 4) {
        p.rejection = "adaptive pooling requires a rank-4 image"; return p;
      }
      const bool isNCHW = numIArgs > 2 ? iArgs[2] != 0 : true;
      const LongType inputH = image.shape[isNCHW ? 2 : 1];
      const LongType inputW = image.shape[isNCHW ? 3 : 2];
      const LongType outputH = numIArgs > 0 ? iArgs[0] : 0;
      const LongType outputW = numIArgs > 1 ? iArgs[1] : 0;
      if (outputH <= 0 || outputW <= 0) {
        p.rejection = "adaptive pooling requires positive output extents"; return p;
      }
      const LongType strideH = inputH / outputH, strideW = inputW / outputW;
      const LongType kernelH = inputH - (outputH - 1) * strideH, kernelW = inputW - (outputW - 1) * strideW;
      // kH,kW,sH,sW,pH=0,pW=0,dH=1,dW=1,isSameMode=0(VALID),extraParam0
      // (unused for max), isNCHW -- describeConvolutionContract's own
      // generic rank-2 pooling layout (ConvolutionContract.cpp's
      // convolutionLayoutIArg/convolutionChannelsFirst), with isNCHW
      // re-encoded in that layout's own `iArgs[10] == 0` convention.
      adaptiveIArgs[0] = kernelH; adaptiveIArgs[1] = kernelW;
      adaptiveIArgs[2] = strideH; adaptiveIArgs[3] = strideW;
      adaptiveIArgs[4] = 0; adaptiveIArgs[5] = 0;
      adaptiveIArgs[6] = 1; adaptiveIArgs[7] = 1;
      adaptiveIArgs[8] = 0; adaptiveIArgs[9] = 0;
      adaptiveIArgs[10] = isNCHW ? 0 : 1;
      contractIArgs = adaptiveIArgs;
      contractNumIArgs = 11;
    }
    p.pool.contract = describeConvolutionContract(row, contractIArgs, contractNumIArgs, image.shape, pooled.shape,
                                                  nullptr, type(image), DataType::UNKNOWN, type(pooled), false);
    // describeConvolutionContract only derives geometry; it never touches
    // ConvolutionContract::bindings. The pooling roles (gradient /
    // dataGradientOutput for MAX_POOL_BP/AVG_POOL_BP) are
    // describeConvolutionBindings', which every vendor's shared POOL
    // capability() check (oneDNN/cuDNN/MIOpen/ACL/Accelerate) derives
    // backward-vs-forward from through WindowRegion::forwardOnly().
    std::vector<int> inputRanks;
    inputRanks.reserve(slot.inputs.size());
    for (const SlotOperand& input : slot.inputs) inputRanks.push_back(static_cast<int>(input.shape.size()));
    p.pool.contract.bindings = describeConvolutionBindings(row, inputRanks);
    p.pool.inputShape = image.shape;
    p.pool.pooledShape = pooled.shape;
    p.pool.gradientType = (bp || adaptive) ? type(slot.inputs[1]) : type(image);
    p.pool.secondOperandAtWinningTap = adaptive;
    if (p.pool.pnorm() && bp) {
      if (slot.tArgs.empty()) {
        p.rejection = "p-norm pooling backward requires its epsilon TArg"; return p;
      }
      p.pool.epsilon = slot.tArgs[0];
    }
    if (bp && (out0.shape != p.pool.inputShape || type(out0) != p.pool.gradientType))
      p.rejection = "pooling gradient output must match input shape and gradient dtype";
    if (!bp && type(out0) != type(image))
      p.rejection = "pooling forward preserves storage dtype";
    if (adaptive && p.rejection.empty() &&
        (type(slot.inputs[1]) != type(image) || slot.inputs[1].shape != p.pool.inputShape))
      p.rejection = "adaptive pooling's second operand must match its first operand's shape and storage dtype";
    if (maxPoolArgmax && p.rejection.empty()) {
      const SlotOperand& indices = slot.outputs[1];
      if (indices.shape != p.pool.pooledShape) {
        p.rejection = "max_pool_with_argmax indices output must match the pooled shape";
      } else {
        p.pool.argmaxOutSlot = 1;
        p.pool.argmaxOutType = type(indices);
        p.pool.includeBatchInIndex = bArg(0);
      }
    }
  } else {
    if (numIn > 2) { p.rejection = "resize expects image and optional size"; return p; }
    if (row->resizeMethodIArgIndex >= 0) {
      const int idx = row->resizeMethodIArgIndex;
      // resize_images / image_resize default to kResizeBilinear (0) when
      // their own iArgs stack does not reach the method ordinal -- the same
      // default resize_images.cpp/image_resize.cpp each apply before this
      // describer ever sees the slot.
      const int method = numIArgs > idx ? static_cast<int>(iArgs[static_cast<size_t>(idx)]) : 0;
      p.resize.kind = resizeMethodToProgramKind(method);
    } else {
      p.resize.kind = resizeProgramKind(row);
    }
    p.resize.inputShape = image.shape; p.resize.outputShape = out0.shape;
    if (p.resize.inputShape.size() == 3) p.resize.inputShape.insert(p.resize.inputShape.begin(), 1);
    if (p.resize.outputShape.size() == 3) p.resize.outputShape.insert(p.resize.outputShape.begin(), 1);
    p.resize.inputType = type(image); p.resize.outputType = type(out0);
    if (row->resizeMethodIArgIndex >= 0 && row->resizeArgConvention == ResizeArgConvention::IMAGE_RESIZE) {
      // image_resize routes kResizeArea through cpu/image_resize.cpp's static
      // resizeArea(), which always passes alignCorners=false; describeImageResize
      // states that op's own argument contract.
      const std::string invalid = describeImageResize(slot, row->resizeMethodIArgIndex, p.resize);
      if (!invalid.empty()) { p.rejection = invalid; return p; }
    } else {
      // bArg0 is alignCorners for every method of resize_images
      // (resizeImagesFunctor passes it to kResizeArea too, image_resize.cpp) and
      // for every static resize row, resize_area included (resize_area.cpp).
      p.resize.alignCorners = bArg(0);
      // bArg1 is halfPixelCenters only for the static bilinear / nearest /
      // bicubic rows (resize_linear.cpp, resize_neighbor.cpp,
      // resize_bicubic.cpp). resize_images' bArg1 is preserveAspectRatio, read
      // by its shape function alone (resizeImagesFunctor passes
      // halfPixelCenters=false), and resize_area's state is
      // ImageResizerStateT(alignCorners, false): neither reads a half-pixel bArg.
      const bool readsHalfPixelBArg = row->resizeMethodIArgIndex < 0 && p.resize.kind != ResizeProgramKind::AREA;
      p.resize.halfPixelCenters = readsHalfPixelBArg && bArg(1);
    }
  }
  if (p.rejection.empty()) p.rejection = p.pooling ? p.pool.rejection() : p.resize.rejection();
  return p;
}
}}  // namespace sd::kernelspec
#endif
