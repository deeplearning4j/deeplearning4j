/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/RandomGeneratorDeviceState.h>
#include <graph/dispatch/RuntimeStateStaging.h>

namespace sd {
namespace kernelspec {

graph::RandomGenerator* RuntimeStateStaging::stagedGeneratorFor(graph::RandomGenerator* live) {
  if (live == nullptr) THROW_EXCEPTION("RuntimeStateStaging::stagedGeneratorFor: no live generator");
  auto found = staged_.find(live);
  if (found == staged_.end()) {
    graph::randomStateSyncToHost(live);
    found = staged_.emplace(live, *live).first;
  }
  return &found->second;
}

bool RuntimeStateStaging::hasStaged(const graph::RandomGenerator* live) const {
  return staged_.find(const_cast<graph::RandomGenerator*>(live)) != staged_.end();
}

std::vector<std::vector<uint8_t>> RuntimeStateStaging::bind(const RowDispatch& member, graph::RandomGenerator* live,
                                                             const std::vector<LongType>& liveIArgs) {
  return bindOf(member, live, liveIArgs, nullptr);
}

std::vector<std::vector<uint8_t>> RuntimeStateStaging::bind(const RowDispatch& member, graph::RandomGenerator* live,
                                                             const std::vector<LongType>& liveIArgs,
                                                             const std::vector<double>& liveTArgs) {
  return bindOf(member, live, liveIArgs, &liveTArgs);
}

std::vector<std::vector<uint8_t>> RuntimeStateStaging::bindOf(const RowDispatch& member, graph::RandomGenerator* live,
                                                               const std::vector<LongType>& liveIArgs,
                                                               const std::vector<double>* liveTArgs) {
  std::vector<std::vector<uint8_t>> bytes;
  bytes.reserve(member.runtimeState.size());
  graph::RandomGenerator* staged = nullptr;
  for (size_t state = 0; state < member.runtimeState.size(); ++state) {
    const bool generatorState = runtimeStateContent(member, state) == RuntimeStateContent::GENERATOR;
    if (generatorState && staged == nullptr) {
      if (live == nullptr)
        THROW_EXCEPTION("RuntimeStateStaging::bind: central GENERATOR operand has no live generator");
      staged = stagedGeneratorFor(live);
    }
    graph::RandomGenerator* generator = generatorState ? staged : nullptr;
    bytes.push_back(liveTArgs != nullptr ? runtimeStateBytes(member, state, generator, liveIArgs, *liveTArgs)
                                         : runtimeStateBytes(member, state, generator, liveIArgs));
  }
  // rewindH(0) is not an identity (RowDispatch.h section 2b), so a member
  // with no GENERATOR operand (staged == nullptr) must not advance anything,
  // and a member whose draw count resolves to zero still only advances
  // through advanceRuntimeState's own zero-step skip -- never called twice.
  if (staged != nullptr) advanceRuntimeState(member, *staged);
  return bytes;
}

void RuntimeStateStaging::commit() {
  for (auto& entry : staged_) graph::randomStateAssign(entry.first, &entry.second);
}

}  // namespace kernelspec
}  // namespace sd
