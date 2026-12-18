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
  std::string module = "module {\n  func.func @main(";
  for (size_t i = 0; i < argumentTypes.size(); ++i) {
    if (argumentTypes[i].empty()) return {};
    module += (i > 0 ? ", %arg" : "%arg") + std::to_string(i) +
              ": memref<" + argumentTypes[i] + ">";
  }
  module += ") {\n    \"scf.execute_region\"() ({\n      \"scf.yield\"() : () -> ()\n    }) {";
  module += std::string(kSpirvRowDispatchAttr) + " = \"" +
            encodedDispatch + "\", ";
  module += std::string(kSpirvRowDispatchStageAttr) + " = " +
            std::to_string(stage) + " : i64} : () -> ()\n";
  module += "    return\n  }\n}\n";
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
