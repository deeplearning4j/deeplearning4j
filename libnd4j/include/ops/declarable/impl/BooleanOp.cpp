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
// Created by raver119 on 13.10.2017.
//
#include "ops/declarable/BooleanOp.h"

#include <array/NDArrayFactory.h>
#include <execution/LaunchContext.h>
#include <ops/declarable/OpRegistrator.h>
#include <initializer_list>
#include <string>
#include <vector>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

namespace {
bool isFp8InputType(DataType dt) {
#ifdef HAS_FLOAT8
  return dt == DataType::FLOAT8 || dt == DataType::FLOAT8_E5M2;
#else
  (void)dt;
  return false;
#endif
}

// Widens FP8 inputs to FLOAT32 for BooleanOp::verify / BooleanOp::execute (ADR-0203 section 7:
// BooleanOp bypasses DeclarableOp::execute's Fp8LegalizationGuard, while native boolean helpers
// like compare_elem select over SD_COMMON_TYPES without FP8). Restores original pointers and
// frees temporary casts on scope exit.
class BooleanFp8InputGuard {
 public:
  BooleanFp8InputGuard(OpDescriptor *descriptor, Context &block) : _block(block) {
    if (descriptor == nullptr || !descriptor->declaresFp8Legalization()) return;
    if (block.isFastPath()) {
      auto &fpIn = block.fastpath_in();
      for (size_t i = 0; i < fpIn.size(); ++i) {
        NDArray *orig = fpIn[i];
        if (orig == nullptr || !isFp8InputType(orig->dataType())) continue;
        NDArray *casted = orig->cast(DataType::FLOAT32);
        block.setInputArray(static_cast<int>(i), casted, false);
        _fastSwaps.push_back({static_cast<int>(i), orig, casted});
      }
    } else if (block.inputs() != nullptr) {
      for (auto &p : *(block.inputs())) {
        auto *var = block.variable(p);
        if (var == nullptr || !var->hasNDArray()) continue;
        NDArray *orig = var->getNDArray();
        if (orig == nullptr || !isFp8InputType(orig->dataType())) continue;
        NDArray *casted = orig->cast(DataType::FLOAT32);
        var->setNDArray(casted);
        _varSwaps.push_back({var, orig, casted});
      }
    }
  }

  ~BooleanFp8InputGuard() {
    for (auto it = _fastSwaps.rbegin(); it != _fastSwaps.rend(); ++it) {
      _block.setInputArray(it->index, it->original, false);
      delete it->casted;
    }
    for (auto it = _varSwaps.rbegin(); it != _varSwaps.rend(); ++it) {
      it->var->setNDArray(it->original);
      delete it->casted;
    }
  }

  BooleanFp8InputGuard(const BooleanFp8InputGuard &) = delete;
  BooleanFp8InputGuard &operator=(const BooleanFp8InputGuard &) = delete;

 private:
  struct FastSwap {
    int index;
    NDArray *original;
    NDArray *casted;
  };
  struct VarSwap {
    Variable *var;
    NDArray *original;
    NDArray *casted;
  };
  Context &_block;
  std::vector<FastSwap> _fastSwaps;
  std::vector<VarSwap> _varSwaps;
};
}  // namespace

BooleanOp::BooleanOp(const char *name, int numInputs, bool scalar)
    : DeclarableOp(name, numInputs, scalar) {
  // BooleanOp::execute evaluates BOOLEAN_OP_IMPL on the host (reading scalar
  // inputs via e<T>(0) and writing the scalar BOOL output via p(0, ...)), so
  // native CUDA graph capture must keep it live rather than freezing its H2D
  // memcpy result. Compiled lanes (Vulkan/Triton/CPU) ignore OP_TRAIT_HOST_READBACK
  // when lowering their own kernels.
  getOpDescriptor()->addTraits(OP_TRAIT_HOST_READBACK);
}

/**
 * Output shape of any BooleanOp is ALWAYS scalar
 */
ShapeList *BooleanOp::calculateOutputShape(ShapeList *inputShape, Context &block) {
  return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::BOOL));
}

bool BooleanOp::verify(Context &block) {
  // check if scalar or not

  // validation?

  Status status = this->validateNonEmptyInput(block);
  if (status != Status::OK) {
    THROW_EXCEPTION("Bad inputs");
  }

  // Safe to call unconditionally on every backend, including Vulkan:
  // DECLARE_BOOLEAN_OP/BOOLEAN_OP_IMPL (op_boilerplate.h) never apply the
  // ordinary op's Vulkan stub/hostValidateAndExecute<> template split, so
  // validateAndExecute() here is always this op's real, directly-defined
  // body -- never a throwing placeholder that would need a catalog/executor
  // detour first.
  {
    BooleanFp8InputGuard fp8Guard(this->getOpDescriptor(), block);
    status = this->validateAndExecute(block);
  }
  if (status == Status::EQ_TRUE)
    return true;
  else if (status == Status::EQ_FALSE)
    return false;
  else {
    const std::string message =
        "Boolean op '" + *this->getOpDescriptor()->getOpName() +
        "' returned " + sd::statusName(status) + " (" +
        std::to_string(static_cast<int>(status)) +
        ") instead of EQ_TRUE or EQ_FALSE";
    THROW_EXCEPTION(message.c_str());
  }

  return false;
}

bool BooleanOp::prepareOutputs(Context &ctx) {
  auto variableSpace = ctx.getVariableSpace();
  if (ctx.isFastPath()) return true;

  for (int e = 0; e < this->getOpDescriptor()->getNumberOfOutputs(); e++) {
    std::pair<int, int> pair(ctx.nodeId(), e);

    if (!variableSpace->hasVariable(pair)) variableSpace->putVariable(pair, new Variable());

    auto var = ctx.variable(pair);

    if (!var->hasNDArray()) {
      var->setNDArray(NDArrayFactory::create_<bool>(false, ctx.launchContext()));
      var->markRemovable(true);
    }
  }

  return true;
}

Status BooleanOp::execute(Context *block) {
  // basic validation: ensure inputs are set
  REQUIRE_OK(this->validateNonEmptyInput(*block));

  // ensure number of IArgs, TArgs match our expectations
  REQUIRE_OK(this->validateArguments(*block));

  // this method will allocate output NDArrays for this op
  this->prepareOutputs(*block);

  auto timeStart = std::chrono::system_clock::now();

  // See the comment in BooleanOp::verify() above: BOOLEAN_OP_IMPL always
  // compiles the real validateAndExecute() body on every backend, so this
  // unconditional call needs no Vulkan-specific catalog/executor detour.
  Status status;
  {
    BooleanFp8InputGuard fp8Guard(this->getOpDescriptor(), *block);
    status = this->validateAndExecute(*block);
  }

  auto timeEnd = std::chrono::system_clock::now();
  auto outerTime = std::chrono::duration_cast<std::chrono::nanoseconds>(timeEnd - timeStart).count();
  block->setInnerTime(outerTime);

  // basically we're should be putting 0.0 as FALSE, and any non-0.0 value will be treated as TRUE
  std::pair<int, int> p(block->nodeId(), 0);
  auto var = block->isFastPath() ? block->fastpath_out()[0] : block->variable(p)->getNDArray();
  if(!var->isEmpty())
    var->p(LongType(0), status == Status::EQ_TRUE ? 1.0f : 0.0f);

  // for CPU backend that's nop, but for CUDA-like archs this will update special buffer
  var->syncToDevice();

  if (status == Status::EQ_FALSE || status == Status::EQ_TRUE) return Status::OK;

  const std::string message =
      *this->getOpName() + ": node_" + std::to_string(block->nodeId()) +
      " returned " + sd::statusName(status) + " (" +
      std::to_string(static_cast<int>(status)) +
      ") instead of EQ_TRUE or EQ_FALSE";
  sd_printf("%s\n", message.c_str());
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);


  traceExecIfNeeded(*block);


  return Status::KERNEL_FAILURE;
}

bool BooleanOp::verify(const std::vector<NDArray *> &args) {
  VariableSpace variableSpace;

  int cnt = -1;
  std::vector<int> in;
  for (auto v : args) {
    auto var = new Variable(v);
    var->markRemovable(false);
    in.push_back(cnt);
    variableSpace.putVariable(cnt--, var);
  }

  Context block(1, &variableSpace, false);
  block.fillInputs(in);

  return this->verify(block);
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
