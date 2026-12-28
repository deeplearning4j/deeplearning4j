/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_SPIRVROWDISPATCHLOWERING_H
#define LIBND4J_KERNELSPEC_SPIRVROWDISPATCHLOWERING_H

#include <config.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// Stable carrier attributes shared by Vulkan SHADER and Level Zero KERNEL.
// The descriptor payload is interpreted by a resolver; the lowering itself
// never owns a backend-specific op list or a second KernelSpec registry.
constexpr const char* kSpirvRowDispatchAttr = "nd4j.row_dispatch";
constexpr const char* kSpirvRowDispatchStageAttr = "nd4j.row_dispatch_stage";

// Textual carrier shared by producers. `encodedDispatch` is the existing
// Vulkan-serialized SlotDescriptor for SHADER; KERNEL producers may supply an
// opaque marker resolved against their call-local central RowDispatch.
inline std::string spirvRowDispatchCarrier(
    const std::vector<std::string>& argumentTypes,
    const std::string& encodedDispatch, size_t stage) {
  auto formatUint = [](size_t v, char* end) noexcept -> char* {
    char* p = end;
    do {
      *--p = static_cast<char>('0' + (v % 10u));
      v /= 10u;
    } while (v != 0u);
    return p;
  };
  static constexpr char kPrefix[] = "module {\n  func.func @main(";
  static constexpr char kMid[] =
      ") {\n    \"scf.execute_region\"() ({\n      \"scf.yield\"() : () -> ()\n    }) {";
  static constexpr char kAttrEq[] = " = \"";
  static constexpr char kAttrSep[] = "\", ";
  static constexpr char kStageEq[] = " = ";
  static constexpr char kSuffix[] = " : i64} : () -> ()\n    return\n  }\n}\n";
  // Exact byte lengths of the constant attribute names (matches kSpirvRowDispatchAttr / kSpirvRowDispatchStageAttr).
  static constexpr size_t kAttrLen = sizeof("nd4j.row_dispatch") - 1u;
  static constexpr size_t kStageAttrLen = sizeof("nd4j.row_dispatch_stage") - 1u;

  size_t totalBytes = (sizeof(kPrefix) - 1u) + (sizeof(kMid) - 1u) +
                      kAttrLen + (sizeof(kAttrEq) - 1u) + encodedDispatch.size() +
                      (sizeof(kAttrSep) - 1u) + kStageAttrLen +
                      (sizeof(kStageEq) - 1u) + 20u + (sizeof(kSuffix) - 1u);
  for (size_t i = 0; i < argumentTypes.size(); ++i) {
    if (argumentTypes[i].empty()) return {};
    totalBytes += 18u + argumentTypes[i].size();
  }

  std::string module;
  module.reserve(totalBytes);
  module.append(kPrefix, sizeof(kPrefix) - 1u);
  char numBuf[24];
  for (size_t i = 0; i < argumentTypes.size(); ++i) {
    if (i > 0) {
      module.append(", %arg", 6u);
    } else {
      module.append("%arg", 4u);
    }
    char* p = formatUint(i, numBuf + sizeof(numBuf));
    module.append(p, static_cast<size_t>((numBuf + sizeof(numBuf)) - p));
    module.append(": memref<", 9u);
    module.append(argumentTypes[i]);
    module.push_back('>');
  }
  module.append(kMid, sizeof(kMid) - 1u);
  module.append(kSpirvRowDispatchAttr, kAttrLen);
  module.append(kAttrEq, sizeof(kAttrEq) - 1u);
  module.append(encodedDispatch);
  module.append(kAttrSep, sizeof(kAttrSep) - 1u);
  module.append(kSpirvRowDispatchStageAttr, kStageAttrLen);
  module.append(kStageEq, sizeof(kStageEq) - 1u);
  char* sp = formatUint(stage, numBuf + sizeof(numBuf));
  module.append(sp, static_cast<size_t>((numBuf + sizeof(numBuf)) - sp));
  module.append(kSuffix, sizeof(kSuffix) - 1u);
  return module;
}

}  // namespace kernelspec
}  // namespace sd

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/SpirvSimtLane.h>

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/PatternMatch.h>

#include <exception>
#include <functional>
#include <utility>

namespace sd {
namespace kernelspec {

using SpirvRowDispatchResolver =
    std::function<bool(const std::string&, int64_t, RowDispatch&, std::string&)>;

template <typename Lane>
class SpirvRowDispatchPattern final
    : public mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp> {
 public:
  SpirvRowDispatchPattern(
      mlir::MLIRContext* context, const KernelLane<Lane>& laneTables,
      SpirvRowDispatchResolver resolver, std::string backendName)
      : mlir::OpRewritePattern<mlir::scf::ExecuteRegionOp>(context),
        laneTables_(laneTables),
        resolver_(std::move(resolver)),
        backendName_(std::move(backendName)) {}

  mlir::LogicalResult matchAndRewrite(
      mlir::scf::ExecuteRegionOp op,
      mlir::PatternRewriter& rewriter) const override {
    auto encoded = op->getAttrOfType<mlir::StringAttr>(kSpirvRowDispatchAttr);
    auto stage = op->getAttrOfType<mlir::IntegerAttr>(kSpirvRowDispatchStageAttr);
    if (!encoded || !stage) return mlir::failure();
    if (stage.getInt() < 0)
      return op.emitOpError(backendName_ + " row-dispatch stage is negative");
    auto function = op->getParentOfType<mlir::func::FuncOp>();
    if (!function)
      return op.emitOpError(backendName_ + " row-dispatch carrier is not inside a function");

    RowDispatch dispatch;
    std::string why;
    if (!resolver_(encoded.getValue().str(), stage.getInt(), dispatch, why))
      return op.emitOpError(backendName_ + " row-dispatch carrier: " + why);
    if (!dispatch.hasProgram())
      return op.emitOpError("op '") << dispatch.slot.opName
          << "' has no primitive program on " << backendName_ << ": "
          << dispatch.nativeReason;

    const std::vector<mlir::Value> arguments(
        function.getArguments().begin(), function.getArguments().end());
    rewriter.setInsertionPoint(op);
    try {
      Lane lane(rewriter, op.getLoc(), arguments, dispatch.slot.device);
      emitDispatchStage(lane, laneTables_, dispatch,
                        static_cast<size_t>(stage.getInt()));
    } catch (const std::exception& error) {
      return op.emitOpError(backendName_ + " emission of op '")
          << dispatch.slot.opName << "' stage " << stage.getInt() << ": "
          << error.what();
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }

 private:
  const KernelLane<Lane>& laneTables_;
  SpirvRowDispatchResolver resolver_;
  std::string backendName_;
};

template <typename Lane>
void populateSpirvRowDispatchPattern(
    mlir::RewritePatternSet& patterns, const KernelLane<Lane>& laneTables,
    SpirvRowDispatchResolver resolver, const std::string& backendName) {
  patterns.add<SpirvRowDispatchPattern<Lane>>(
      patterns.getContext(), laneTables, std::move(resolver), backendName);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_KERNELSPEC_SPIRVROWDISPATCHLOWERING_H
