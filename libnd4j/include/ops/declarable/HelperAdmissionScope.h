/* ******************************************************************************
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

#ifndef SD_HELPER_ADMISSION_SCOPE_H
#define SD_HELPER_ADMISSION_SCOPE_H

// A helper dispatcher asks a helper isUsable(block) and, when it answers yes,
// calls invokeHelper(block) on the same thread with nothing in between that
// can change the block. A helper whose admission already computed everything
// its invocation needs (a derived delegation helper resolves the whole vendor
// call to answer isUsable) would otherwise compute it a second time in
// invokeHelper.
//
// The dispatcher states that span by holding a HelperAdmissionScope, built
// for the block it dispatches, across the isUsable -> invokeHelper pair.
// Inside the span a helper may hand its admission result to the scope (carry)
// and take it back in invokeHelper (take). Three rules make a carried result
// safe by construction:
//
//   - A scope holds results for its own block only. That block is alive for
//     the whole span, so no other block can share its address: an isUsable
//     asked about any other block inside the span (a registration sample, an
//     op the helper runs) is never held, and take() can never hand a result
//     to a different block that happens to reuse an address.
//   - The dispatcher seals the scope when admission is over, just before it
//     invokes. A sealed scope accepts nothing further.
//   - A result still held when the scope ends is destroyed, so nothing a
//     block owns is referenced after its dispatch.
//
// Outside a scope carry() refuses, so a lone isUsable (a "would a helper
// run?" query whose block may change before any invocation) never leaves a
// result behind. Scopes nest per thread: an op a helper runs inside
// invokeHelper opens its own scope for its own block.
//
// Leaf header: no helper, context or kernelspec type appears here, so both
// the eager dispatchers and the kernelspec helpers include it freely.

#include <system/BackendNamespace.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

class SD_LIB_EXPORT HelperAdmissionScope {
 public:
  // `block`: the block this dispatch admits and then invokes helpers on.
  explicit HelperAdmissionScope(const void* block);
  ~HelperAdmissionScope();
  HelperAdmissionScope(const HelperAdmissionScope&) = delete;
  HelperAdmissionScope& operator=(const HelperAdmissionScope&) = delete;

  // Admission is over; the dispatcher invokes next. The scope keeps what it
  // holds for take() and accepts nothing further.
  void seal() { _sealed = true; }

  // True when a result for `block` handed to carry() now would be accepted:
  // the calling thread's innermost scope is for `block` and not sealed.
  static bool admitting(const void* block);

  // Hands `payload` (what `helper`'s admission computed for `block`) to the
  // innermost scope, which destroys it through `destroy` unless take() claims
  // it first. One result is held per scope: a later carry replaces (and
  // destroys) an earlier one. Returns false, leaving `payload` with the
  // caller, unless admitting(block).
  static bool carry(const void* helper, const void* block, void* payload, void (*destroy)(void*));

  // The payload the innermost scope holds for exactly (`helper`, `block`),
  // now owned by the caller; nullptr when it holds none for that pair.
  static void* take(const void* helper, const void* block);

  // True when the innermost scope holds a payload for exactly (`helper`,
  // `block`): `helper` is the one whose admission answered yes for this
  // dispatch. A helper that offers several alternatives asks this to invoke
  // the alternative that admitted.
  static bool holds(const void* helper, const void* block);

 private:
  HelperAdmissionScope* _outer;
  const void* _block;
  const void* _helper = nullptr;
  void* _payload = nullptr;
  void (*_destroy)(void*) = nullptr;
  bool _sealed = false;

  void drop();
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_HELPER_ADMISSION_SCOPE_H
