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

#ifndef LIBND4J_KERNELSPEC_KERNELSPEC_H
#define LIBND4J_KERNELSPEC_KERNELSPEC_H

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/KernelExpr.h>
#include <system/common.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Single-source kernel specification (ADR-0116). One KernelSpec carries the
// metadata that today is hand-synced across five parallel catalogs
// (addTraits/OpTraitTable, OpCategoryTable, Triton buildOpTable,
// VulkanKernelEmitterCatalog, the Java trait mirror) plus the op's math as a
// KernelExpr body or reduction triple.
//
// Runtime wiring begins with the StableHLO/PJRT target: it resolves specs by
// canonical descriptor hash and interprets KernelExpr directly. Other emitters
// can migrate incrementally without changing the authored equations.

namespace sd {
namespace kernelspec {

// Authorable computation shapes, v1. Maps 1:1 onto the shared
// TritonOpCategory values of the same name (see KernelSpecConsistency.h);
// structural categories (matmul, attention, normalization, data movement)
// stay hand-written recipes and are deliberately absent.
enum class KernelCategory : uint8_t {
  UNARY_ELEMENTWISE = 0,
  BINARY_ELEMENTWISE,
  TERNARY_ELEMENTWISE,
  COMPARISON,
  LOGICAL,
  REDUCTION,
  IDENTITY
};

const char* kernelCategoryName(KernelCategory c);

// Backend-neutral dtype capability mask; mapped to sd::DataType and to
// per-backend capability gates (e.g. Vulkan fp16/storage16 caps) at wiring.
enum KernelDTypeMask : uint32_t {
  KDT_F32 = 1u << 0,
  KDT_F16 = 1u << 1,
  KDT_BF16 = 1u << 2,
  KDT_F64 = 1u << 3,
  KDT_I32 = 1u << 4,
  KDT_I64 = 1u << 5,
  KDT_I8 = 1u << 6,
  KDT_BOOL = 1u << 7
};

// A tArgs-backed scalar parameter (e.g. elu alpha = tArgs[0]).
struct ScalarParamSpec {
  std::string name;
  int tArgIndex = 0;
  double defaultValue = 0.0;
  bool required = false;  // false retains the existing missing-tArg default policy
};

// IMPLICIT records the existing typed backend policy; it does not select a
// concrete computation/storage type or change any interpreter's arithmetic.
enum class KernelAccType : uint8_t { IMPLICIT = 0 };

// Reduction as an (init, combine, finalize) triple.
// Conventions the validator enforces and interpreters rely on:
//   init:     no INPUT leaves (constants / scalar params only)
//   combine:  INPUT(0) = accumulator, INPUT(1) = element
//   finalize: INPUT(0) = accumulator, INPUT(1) = element count (optional use)
struct ReductionTripleSpec {
  ExprGraph init;
  ExprGraph combine;
  ExprGraph finalize;
  bool present = false;
  KernelAccType accType = KernelAccType::IMPLICIT;
};

struct KernelSpec {
  std::string name;
  std::vector<std::string> aliases;  // declared DECLARE_SYN spellings of `name` only (e.g. ClipByValue)
  LongType descriptorHash = 0;       // canonical registered op only; zero for explicit legacy specs
  int legacyFamily = graph::LEGACY_NOT_SET;  // LegacyOpTypeCodes.h, NOT generated OpType
  int legacyOpNum = -1;
  KernelCategory category = KernelCategory::UNARY_ELEMENTWISE;
  uint64_t traits = 0;  // expected OP_TRAIT_* subset; op-local descriptor is authoritative
  uint32_t dtypes = KDT_F32;
  int numInputs = 1;
  std::vector<ScalarParamSpec> scalars;
  ExprGraph body;  // elementwise/comparison/ternary/identity body
  bool hasBody = false;
  ReductionTripleSpec reduction;
  // Engines where an existing hand-written kernel must keep shadowing the
  // DSL emission (standard override-beats-emitter precedence).
  std::vector<std::string> handWrittenOverride;
  std::string notes;

  // Empty string when valid, otherwise the first problem found.
  std::string validate() const;
};

class KernelSpecRegistry {
 public:
  static KernelSpecRegistry& getInstance();

  // Validates and inserts. Returns false (and fills *error when given) on
  // validation failure or duplicate name/alias/hash/legacy key. Explicit legacy
  // specs are checked against their wrapper descriptor, not a diagnostic name.
  bool add(const KernelSpec& spec, std::string* error = nullptr);

  // Maps a non-canonical descriptor hash (a plan-owned legacy wrapper's
  // legacyOpIdentityHash) to a registered spec whose op runs the same legacy
  // kernel. Returns false on an unknown spec or an already-mapped hash.
  bool addDescriptorAlias(LongType descriptorHash, const std::string& specName,
                          std::string* error = nullptr);

  // Lookup by primary name or alias; nullptr when absent.
  const KernelSpec* find(const std::string& nameOrAlias) const;
  // Canonical lookup used by runtime emitters. Names are diagnostic/authoring only.
  const KernelSpec* find(LongType descriptorHash) const;
  // Explicit legacy identities never create canonical descriptor/hash rows.
  const KernelSpec* findLegacy(int legacyFamily, int legacyOpNum) const;
  const KernelSpec* findFused(int code) const;
  // Nonnegative codes are opaque keys, not a presumed contiguous enumeration.
  // Resolves a primary name or exact alias before insertion; never replaces a binding.
  bool bindFusedCode(int code, const std::string& nameOrAlias, std::string* error = nullptr);

  std::vector<const KernelSpec*> all() const;
  size_t size() const;
  // Canonical spec descriptors only, excluding addDescriptorAlias entries.
  size_t hashIndexedSize() const;
  // Internal catalog-report suffix: a mutex-consistent index/lookup snapshot.
  // When supplied, specCount receives the size from that same snapshot.
  std::string indexReport(size_t* specCount = nullptr) const;

 private:
  KernelSpecRegistry() = default;
  struct Impl;
  Impl& impl() const;
};

// Fluent authoring surface.
//
//   KernelSpecBuilder("elu")
//       .alias("Elu")
//       .category(KernelCategory::UNARY_ELEMENTWISE)
//       .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
//       .dtypes(KDT_F32 | KDT_F16)
//       .scalar("alpha", 0, 1.0)
//       .body([](ExprGraph& g) {
//         auto x = g.input(0);
//         auto alpha = storageRound(g.scalarParam(0));
//         return select(x >= 0.0, x, alpha * storageRound(sdExpm1(x)));
//       })
//       .registerSpec();
class KernelSpecBuilder {
 public:
  explicit KernelSpecBuilder(std::string name);

  KernelSpecBuilder& alias(std::string a);
  KernelSpecBuilder& category(KernelCategory c);
  KernelSpecBuilder& traits(uint64_t traitMask);
  KernelSpecBuilder& dtypes(uint32_t dtypeMask);
  KernelSpecBuilder& inputs(int n);
  KernelSpecBuilder& scalar(std::string name, int tArgIndex, double defaultValue);
  KernelSpecBuilder& scalar(std::string name, int tArgIndex, double defaultValue, bool required);
  KernelSpecBuilder& body(const std::function<Expr(ExprGraph&)>& build);
  KernelSpecBuilder& reduction(const std::function<Expr(ExprGraph&)>& init,
                               const std::function<Expr(ExprGraph&)>& combine,
                               const std::function<Expr(ExprGraph&)>& finalize);
  KernelSpecBuilder& handWritten(std::string engine);
  KernelSpecBuilder& notes(std::string text);

  // Validate + insert into the global registry.
  bool registerSpec(std::string* error = nullptr);
  // Validate + return the spec without registering (for tests / generators).
  KernelSpec build() const;

 private:
  KernelSpec spec_;
};

}  // namespace kernelspec
}  // namespace sd

// Registers the production expression specs. Explicit, idempotent, and called
// by emitter backends after the normal op registry has initialized.
namespace sd { namespace kernelspec { void registerBuiltinKernelSpecs(); } }

#endif  // LIBND4J_KERNELSPEC_KERNELSPEC_H
