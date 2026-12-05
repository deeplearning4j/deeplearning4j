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
// @author raver119@gmail.com
//
#include <graph/Context.h>
#include <graph/Variable.h>
#include <graph/VariableSpace.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/DeclarableListOp.h>
#include <ops/declarable/OpDescriptor.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

// A list op never reaches validateDataTypes, so its inputs take the kind admission here, before the body reads them
// (DataTypeAdmission.h admitInputDataType): a string index, count or sizes input is refused. A list handle, a
// variable that holds no array, keeps its position as UNKNOWN; every type set stays the op's own (empty: any array).
static void admitListOpInputKinds(DeclarableOp& op, Context& block) {
  op.initializeDescriptor();
  OpDescriptor* descriptor = op.getOpDescriptor();
  if (descriptor == nullptr) return;
  std::vector<DataType> inputTypes;
  for (auto& p : *block.inputs()) {
    auto var = block.variable(p);
    inputTypes.push_back(var != nullptr && var->hasNDArray() && var->getNDArray() != nullptr
                             ? var->getNDArray()->dataType()
                             : DataType::UNKNOWN);
  }
  const int numIArgs = static_cast<int>(block.getIArguments()->size());
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if (admitInputDataType(*descriptor, static_cast<int>(i), inputTypes[i], inputTypes, numIArgs,
                           *block.getBArguments()) == InputDataTypeAdmission::ADMITTED)
      continue;
    THROW_EXCEPTION(inputDataTypeRefusal(*descriptor, static_cast<int>(i), inputTypes[i]).c_str());
  }
}

DeclarableListOp::DeclarableListOp(int numInputs, int numOutputs, const char* opName, int tArgs, int iArgs)
    : DeclarableOp(numInputs, numOutputs, opName, false, tArgs, iArgs) {
  // This kind of operations work with sets: NDArrayList
  this->getOpDescriptor()->setInputType(InputType_NUMERIC_SET);

  // Family-wide traits for every LIST_OP_IMPL/DECLARE_LIST_OP op (create_list,
  // read_list, write_list, scatter_list, gather_list, stack_list, split_list,
  // size_list, delete_list, unstack_list, clone_list, pick_list) — declared once
  // here, not per-op, since none of them override this constructor or call
  // addTraits() themselves (LIST_OP_IMPL's generated constructor body is empty).
  //
  // OP_TRAIT_NATIVE_HOST_LOOP: every list op mutates/queries an NDArrayList on
  // the host inside DeclarableListOp::execute() -> validateAndExecute() — never a
  // bounded tensor-math kernel. requiresLiveHostExecution() keeps the slot live
  // and out of device captures on every backend; VulkanEagerExecutor already
  // special-cases this trait to call validateAndExecute() directly, so this
  // family needs no Vulkan catalog/SPIR-V emitter entry (same mechanism
  // get_seed/set_seed/random_crop already use).
  //
  // OP_TRAIT_DYNAMIC_OUTPUT_SIZE: read_list/gather_list/stack_list/pick_list's
  // dense output size depends on the list's current contents, not any input's
  // static shape; the other 8 ops' dummy/counter outputs are always scalar, so
  // this bit is a no-op for them downstream of NativeSlot::isListOp() (see the
  // header-window plan) short-circuiting before ADR-0144's resizer path would
  // otherwise call DeclarableListOp::calculateOutputShape() — which always
  // throws here by design, since a list has no static shape function.
  //
  // OP_TRAIT_STATEFUL: every list op observes or mutates the NDArrayList the
  // plan threads between slots — never constant-foldable. Declared via
  // addTraits() (not addInputWrites()), so OpDescriptor::_statefulFromInputWritesOnly
  // stays false and this is treated as genuinely stateful, matching how
  // get_seed/set_seed/random_crop already combine OP_TRAIT_STATEFUL with
  // OP_TRAIT_NATIVE_HOST_LOOP on the same op. This bit is load-bearing, not
  // just descriptive: NativeDynamicShapePlan_slotexec.cpp's dependsOnExternal
  // propagation pass checks OP_TRAIT_STATEFUL directly (never the broader
  // requiresLiveHostExecution(), which it deliberately excludes so that
  // OP_TRAIT_HOST_READBACK constant-weight ops like ggml_dequantize can still
  // freeze into capture glue) to mark every one of a stateful op's outputs
  // dependsOnExternal — this is the mechanism that keeps every list op's
  // outputs live and ineligible for shape/value freezing across replays.
  this->getOpDescriptor()->addTraits(OP_TRAIT_NATIVE_HOST_LOOP | OP_TRAIT_DYNAMIC_OUTPUT_SIZE | OP_TRAIT_STATEFUL);
}

/**
 * This method just outputs scalar buffer
 *
 * @tparam T
 * @param inputShape
 * @param block
 * @return
 */
ShapeList* DeclarableListOp::calculateOutputShape(ShapeList* inputShape, Context& block) {
  // This method should never be called for list ops; return a dummy shape
  THROW_EXCEPTION("DeclarableListOp::calculateOutputShape should never be called");
  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(block.dataType(), 'c', {1, 1});
  return SHAPELIST(newShape);
}

NDArray* DeclarableListOp::getZ(sd::graph::Context& block, int inputId) {
  return nullptr;
}

void DeclarableListOp::setupResult(NDArray* array, Context& block) {
  block.pushNDArrayToVariableSpace(block.getNodeId(), 0, array);
}

void DeclarableListOp::setupResultList(NDArrayList* arrayList, Context& block) {
  block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, arrayList);
}

ResultSet DeclarableListOp::execute(NDArrayList* list, std::initializer_list<NDArray*> inputs,
                                    std::initializer_list<double> tArgs, std::initializer_list<int> iArgs) {
  std::vector<NDArray*> ins(inputs);
  std::vector<double> tas(tArgs);
  std::vector<int> ias(iArgs);
  return this->execute(list, ins, tas, ias);
}

Status DeclarableListOp::execute(Context* block) {
  if (block == nullptr) THROW_EXCEPTION("Block is NULL");

  sd_debug("Executing list op: [%s]\n", this->getOpName()->c_str());

  // ensure number of IArgs, TArgs match our expectations
  REQUIRE_OK(this->validateArguments(*block));
  admitListOpInputKinds(*this, *block);

  // we shouldn't call for this in ListOp
  // this->prepareOutputs(*block);

  auto timeStart = std::chrono::system_clock::now();

  // Safe to call unconditionally on every backend, including Vulkan:
  // DECLARE_LIST_OP/LIST_OP_IMPL (op_boilerplate.h) never apply the ordinary
  // op's Vulkan stub/hostValidateAndExecute<> template split -- every list
  // op is host orchestration over NDArrayList/NDArray::dup()/assign(), so
  // validateAndExecute() here is always this op's real, directly-defined
  // body, never a throwing placeholder.
  Status status = this->validateAndExecute(*block);

  auto timeEnd = std::chrono::system_clock::now();
  auto outerTime = std::chrono::duration_cast<std::chrono::nanoseconds>(timeEnd - timeStart).count();
  block->setInnerTime(outerTime);
  traceExecIfNeeded(*block);

  return status;
}

ResultSet DeclarableListOp::execute(NDArrayList* list, std::vector<NDArray*>& inputs, std::vector<double>& tArgs,
                                    std::vector<int>& iArgs) {
  VariableSpace varSpace;
  int nodeId = 119;

  // should be never used in practice, since in-graph NDArrayList should have id set
  int cnt = -1;
  std::vector<int> in;
  if (list != nullptr) {
    if (list->id().first == 0) list->id().first = -1;

    auto listVar = new Variable(nullptr, nullptr, -119, 0);
    listVar->setNDArrayList(list);
    varSpace.putVariable(-1, listVar);
    in.push_back(-1);
    cnt--;
  }

  for (auto v : inputs) {
    auto var = new Variable(v);
    var->markRemovable(false);
    in.push_back(cnt);
    varSpace.putVariable(cnt--, var);
  }

  Context block(1, &varSpace, false);
  block.fillInputs(in);

  for (size_t e = 0; e < tArgs.size(); e++) block.getTArguments()->emplace_back(tArgs.at(e));

  for (size_t e = 0; e < iArgs.size(); e++) block.getIArguments()->emplace_back(iArgs.at(e));

  admitListOpInputKinds(*this, block);
  // See the comment in execute(Context*) above: LIST_OP_IMPL always compiles
  // the real validateAndExecute() body on every backend.
  Status result = this->validateAndExecute(block);
  ResultSet res;
  res.setStatus(result);

  for (int e = 0; e < DataTypeUtils::max<int>(); e++) {
    std::pair<int, int> pair(1, e);
    if (varSpace.hasVariable(pair)) {
      auto var = varSpace.getVariable(pair);
      if (var->hasNDArray()) {
        auto arr = var->getNDArray();
        if (arr->isAttached()) {
          auto d = arr->detach();
          res.push_back(d);
        } else {
          var->markRemovable(false);
          res.push_back(arr);
        }
      }
    } else
      break;
  }

  return res;
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
