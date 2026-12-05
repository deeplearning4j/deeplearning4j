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

#ifndef LIBND4J_KERNELSPEC_DELEGATIONCALLSTATE_H
#define LIBND4J_KERNELSPEC_DELEGATIONCALLSTATE_H

#include <graph/kernelspec/KernelLaneTables.h>

#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// What a vendor primitive decoded from one resolved call, kept from admission
// (VendorPrimitive::capability) to execution (run) of that
// same call, so the region is decoded once per call instead of once in each.
//
// A region decoder reads only the resolved call (its attributes and
// constraints), so a decoded region is a pure function of the call and the
// decoder. A primitive must only pass a decoder here whose result depends on
// `call` alone, never on the operands.
//
// A slot is keyed on the region type AND the decoder's type, because two
// decoders can return one region type with different meanings
// (decodeElementwiseBinaryRegion and decodeBinaryIdiomRegion both return an
// ElementwiseBinaryRegion). A primitive therefore names its decoder once (one
// lambda in one file-local helper) and calls that helper from both
// capability() and run(); two separate lambdas are two keys and decode twice.
//
// One state belongs to one resolution. Whoever assigns a new call to the
// resolution it is paired with resets it first (resolveDelegationCall for an
// admitted eager call). A reset keeps the slots, so a pooled call that
// resolves the same region type again allocates no slot.
class DelegationCallState {
 public:
  DelegationCallState() = default;
  DelegationCallState(const DelegationCallState&) = delete;
  DelegationCallState& operator=(const DelegationCallState&) = delete;
  ~DelegationCallState() {
    for (Slot* slot : _slots) delete slot;
  }

  // The `Region` decode(call) returns, decoded on the first request for this
  // call and returned from the state after that. The reference stays valid
  // until reset() or the state's destruction.
  template <typename Region, typename Decode>
  const Region& region(const ResolvedProgramCall& call, Decode&& decode) {
    using Key = std::decay_t<Decode>;
    using Typed = TypedSlot<Region, Key>;
    Typed* typed = nullptr;
    for (Slot* slot : _slots) {
      if (slot->type == &typeTag<Region, Key>) {
        typed = static_cast<Typed*>(slot);
        break;
      }
    }
    if (typed == nullptr) {
      // Reserve first: once the slot exists, push_back cannot throw and leak it.
      _slots.reserve(_slots.size() + 1);
      typed = new Typed();
      _slots.push_back(typed);
    }
    if (!typed->value.has_value()) typed->value.emplace(std::forward<Decode>(decode)(call));
    return *typed->value;
  }

  // Forgets every decoded region. The next region() call decodes again.
  void reset() {
    for (Slot* slot : _slots) slot->clear();
  }

 private:
  struct Slot {
    explicit Slot(const void* typeKey) : type(typeKey) {}
    virtual ~Slot() = default;
    virtual void clear() = 0;
    const void* type;
  };
  template <typename Region, typename Key>
  struct TypedSlot final : Slot {
    TypedSlot() : Slot(&typeTag<Region, Key>) {}
    void clear() override { value.reset(); }
    std::optional<Region> value;
  };
  // One address per (region type, decoder type): the slot's key.
  template <typename Region, typename Key>
  static inline const char typeTag = 0;

  std::vector<Slot*> _slots;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DELEGATIONCALLSTATE_H
