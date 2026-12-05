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
#include <legacy/impl/LegacyOpExecution.h>

#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/RandomGenerationContract.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace {

// One thread's wrappers, keyed by (legacyOpType, opNum); deleted with the thread.
struct LegacyExecutionOps {
  std::unordered_map<uint64_t, DeclarableOp*> ops;
  uint64_t lastKey = 0;
  DeclarableOp* lastOp = nullptr;

  LegacyExecutionOps() = default;
  LegacyExecutionOps(const LegacyExecutionOps&) = delete;
  LegacyExecutionOps& operator=(const LegacyExecutionOps&) = delete;
  ~LegacyExecutionOps() {
    for (auto& entry : ops) delete entry.second;
  }
};

uint64_t legacyExecutionKey(int legacyOpType, int opNum) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(legacyOpType)) << 32) | static_cast<uint32_t>(opNum);
}

// Whether a and b are views of one storage: the random wiring's "y is z" (a sampler that reads y alone
// takes a y sharing z's storage to mean no y was supplied).
bool sameStorage(NDArray* a, NDArray* b) {
  if (a->buffer() != nullptr && a->buffer() == b->buffer()) return true;
  return a->specialBuffer() != nullptr && a->specialBuffer() == b->specialBuffer();
}

// A random op's inputs and tArgs as the random-generation wiring names them. The caller's inputs are
// execRandom's (none), execRandom2's (x) or execRandom3's (x, y); the wiring keeps the ones the op reads,
// and the op reads exactly the first wiring.extraArguments tArgs.
void wireRandomExecution(int opNum, graph::Context& context) {
  auto& inputs = context.fastpath_in();
  auto& outputs = context.fastpath_out();
  if (outputs.empty() || outputs[0] == nullptr)
    THROW_EXCEPTION(("execLegacyOp: legacy random op " + std::to_string(opNum) + " has no output").c_str());
  if (inputs.size() > 2)
    THROW_EXCEPTION(("execLegacyOp: legacy random op " + std::to_string(opNum) + " takes at most two inputs, got " +
                     std::to_string(inputs.size()))
                        .c_str());
  NDArray* x = inputs.size() > 0 ? inputs[0] : nullptr;
  NDArray* y = inputs.size() > 1 ? inputs[1] : nullptr;
  NDArray* z = outputs[0];
  const bool yIsZ = y != nullptr && sameStorage(y, z);
  const auto wiring = kernelspec::requireRandomGenerationWiring(opNum, x != nullptr, y != nullptr, yIsZ);

  std::vector<NDArray*> wired;
  if (wiring.passX) wired.push_back(x);
  if (wiring.passY) wired.push_back(y);
  inputs.swap(wired);

  auto* tArgs = context.getTArguments();
  const size_t count = static_cast<size_t>(wiring.extraArguments);
  if (tArgs->size() < count)
    THROW_EXCEPTION(("execLegacyOp: legacy random op " + std::to_string(opNum) + " reads " + std::to_string(count) +
                     " extra arguments, got " + std::to_string(tArgs->size()))
                        .c_str());
  tArgs->resize(count);
}

}  // namespace

DeclarableOp* legacyOpForExecution(int legacyOpType, int opNum) {
  if (opNum < 0)
    THROW_EXCEPTION(("execLegacyOp: legacy type " + std::to_string(legacyOpType) + " received op number " +
                     std::to_string(opNum))
                        .c_str());
  thread_local LegacyExecutionOps cache;
  const uint64_t key = legacyExecutionKey(legacyOpType, opNum);
  if (cache.lastOp != nullptr && cache.lastKey == key) return cache.lastOp;
  auto found = cache.ops.find(key);
  if (found != cache.ops.end()) {
    cache.lastKey = key;
    cache.lastOp = found->second;
    return found->second;
  }
  DeclarableOp* op = graph::newLegacySlotOp(legacyOpType, opNum);
  if (op == nullptr)
    THROW_EXCEPTION(("execLegacyOp: legacy type " + std::to_string(legacyOpType) + " has no legacy wrapper (opNum " +
                     std::to_string(opNum) + ")")
                        .c_str());
  cache.ops.emplace(key, op);
  cache.lastKey = key;
  cache.lastOp = op;
  return op;
}

void prepareLegacyExecution(int legacyOpType, int opNum, DeclarableOp& op, graph::Context& context,
                            graph::RandomGenerator* rng) {
  // graph::setSlotArguments' axis mirror: these families read their dimensions from the axis list.
  if (graph::legacyOpReadsAxisFromIArgs(legacyOpType)) {
    auto* axis = context.getAxis();
    const auto* iArgs = context.getIArguments();
    axis->clear();
    axis->insert(axis->end(), iArgs->begin(), iArgs->end());
  }
  if (legacyOpType == graph::LEGACY_RANDOM) {
    if (rng == nullptr)
      THROW_EXCEPTION(("execLegacyOp: legacy random op " + std::to_string(opNum) +
                       " requires the caller's RandomGenerator")
                          .c_str());
    wireRandomExecution(opNum, context);
  }
  bindConsumedRandomGenerator(&op, context, rng);
}

bool bindConsumedRandomGenerator(DeclarableOp* op, graph::Context& context, graph::RandomGenerator* rng) {
  bool consumes = false;
  const auto* descriptor = op != nullptr && rng != nullptr ? op->getOpDescriptor() : nullptr;
  if (descriptor != nullptr) {
    const std::vector<double>* tArgs = context.getTArguments();
    const std::vector<bool>* bArgs = context.getBArguments();
    // std::vector<bool> has no contiguous bool storage: copy into a plain array.
    const int numBArgs = bArgs != nullptr ? static_cast<int>(bArgs->size()) : 0;
    bool* flags = numBArgs > 0 ? new bool[static_cast<size_t>(numBArgs)] : nullptr;
    for (int i = 0; i < numBArgs; i++) flags[i] = (*bArgs)[static_cast<size_t>(i)];
    try {
      consumes = descriptor->consumesRandomState(tArgs != nullptr && !tArgs->empty() ? tArgs->data() : nullptr,
                                                 tArgs != nullptr ? static_cast<int>(tArgs->size()) : 0, flags,
                                                 numBArgs);
    } catch (...) {
      delete[] flags;
      throw;
    }
    delete[] flags;
  }
  context.bindRandomGenerator(consumes ? rng : nullptr);
  return consumes;
}

}  // namespace ops
}  // namespace sd
