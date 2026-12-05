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

#ifndef SD_PLATFORMHELPERLEGACY_H
#define SD_PLATFORMHELPERLEGACY_H

#include <system/BackendNamespace.h>
#include <ops/declarable/PlatformHelper.h>
#include <execution/Engine.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <helpers/ShapeUtils.h>
#include <system/RequirementsHelper.h>
#include <system/op_enums.h>

#include <string>
#include <functional>
#include <cstdint>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// Op numbers overlap between these families: never key a legacy helper by name
// or by the address of a prefix string. Every family listed here has a dispatch
// hook (OpRegistrator::tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3 called
// from NativeOpExecutioner); a family without a hook would register helpers that
// never run, so none is declared ahead of its hook.
//   TRANSFORM_*: CPU + CUDA execTransform{Same,Float,Strict}.
//   REDUCE3:     CPU execReduce3Scalar only (full reduction to a scalar; no CUDA
//                reduce3 helper exists, so the CUDA artifact has no hook).
enum class LegacyOpFamily { TRANSFORM_SAME, TRANSFORM_FLOAT, TRANSFORM_STRICT, REDUCE3 };

// The ONE table naming which LegacyOpFamily values have a working dispatch
// hook, and the graph::LEGACY_* code / diagnostic prefix each corresponds to.
// The hook is backend-agnostic (keyed by family/opNum/engine, OpRegistrator.cpp),
// so every derived-eager-helper backend (platform/mlir/mlirUtils.cpp,
// platform/armcompute/armDerivedEagerHelpers.cpp, and any future one) reads
// THIS table instead of re-declaring its own copy of the same four families --
// previously two independent, hand-synchronized copies that said so in their
// own comments ("mirrored from platform/mlir/mlirUtils.cpp's
// kHookedLegacyFamilies") without the compiler ever checking it. A family
// without a hook must not be added here ahead of its hook landing.
struct HookedLegacyFamily {
  int code;
  LegacyOpFamily family;
  const char* prefix;
};
inline const HookedLegacyFamily* hookedLegacyFamilies(size_t& count) {
  static constexpr HookedLegacyFamily kTable[] = {
      {graph::LEGACY_TRANSFORM_SAME, LegacyOpFamily::TRANSFORM_SAME, "TRANSFORM_SAME"},
      {graph::LEGACY_TRANSFORM_FLOAT, LegacyOpFamily::TRANSFORM_FLOAT, "TRANSFORM_FLOAT"},
      {graph::LEGACY_TRANSFORM_STRICT, LegacyOpFamily::TRANSFORM_STRICT, "TRANSFORM_STRICT"},
      {graph::LEGACY_REDUCE3, LegacyOpFamily::REDUCE3, "REDUCE3"},
  };
  count = sizeof(kTable) / sizeof(kTable[0]);
  return kTable;
}
// The graph::LEGACY_* codes of every hooked family, for
// kernelspec::eagerRowsAdmittedOnLane's `families` filter.
inline std::vector<int> hookedLegacyFamilyCodes() {
  size_t count = 0;
  const HookedLegacyFamily* table = hookedLegacyFamilies(count);
  std::vector<int> codes;
  codes.reserve(count);
  for (size_t i = 0; i < count; ++i) codes.push_back(table[i].code);
  return codes;
}

// reduce3 extraParams are the functor's accumulator seeds (Reduce3::execScalar copies
// extraParams[0..2] into every thread's extraParamsLocal). A helper may ignore them
// only when the functor ignores them: Dot's op/update/postProcess never read
// extraParamsRef (DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT, op_macros_special.h). Every
// other reduce3 op is admitted only with extraParams == nullptr.
inline bool legacyReduce3IgnoresExtraParams(int opNum) { return opNum == sd::reduce3::Ops::Dot; }

// Preserve Context helper policy through the shared raw entry, and prevent a
// vendor implementation's nested native ops from re-entering platform dispatch.
class LegacyHelperScope {
  bool _previous;
  graph::Context* _previousContext;
 public:
  static bool& allowed() { static thread_local bool value = true; return value; }
  static graph::Context*& context() { static thread_local graph::Context* value = nullptr; return value; }
  explicit LegacyHelperScope(bool allow) : _previous(allowed()), _previousContext(context()) {
    allowed() = _previous && allow;
  }
  explicit LegacyHelperScope(graph::Context& caller) : LegacyHelperScope(caller.helpersAllowed()) {
    context() = &caller;
  }
  ~LegacyHelperScope() { allowed() = _previous; context() = _previousContext; }
  LegacyHelperScope(const LegacyHelperScope&) = delete;
  LegacyHelperScope& operator=(const LegacyHelperScope&) = delete;
};

// Packed layout proof from dimensions/strides, never an ews() shortcut.
inline bool isPackedLegacyShape(const LongType* info) {
  const auto rank = shape::rank(info);
  const auto dims = shape::shapeOf(info);
  const auto strides = shape::stride(info);
  LongType expected = 1;
  const bool cOrder = shape::order(info) == 'c';
  for (int i = 0; i < rank; ++i) {
    const auto axis = cOrder ? rank - i - 1 : i;
    if (dims[axis] > 1 && strides[axis] != expected) return false;
    expected *= dims[axis];
  }
  return true;
}

inline bool legacyBuffersOverlap(const void* x, const void* z, LongType bytes) {
  if (x == nullptr || z == nullptr || bytes <= 0) return false;
  const auto a = reinterpret_cast<uintptr_t>(x), b = reinterpret_cast<uintptr_t>(z);
  return a <= b ? b - a < static_cast<uintptr_t>(bytes) : a - b < static_cast<uintptr_t>(bytes);
}

struct PlatformHelperLegacyEntry {
  LegacyOpFamily family;

  int opNum;
  // target engine for this impl
  samediff::Engine engine;

  bool operator==(const PlatformHelperLegacyEntry &other) const {
    return (family == other.family && opNum == other.opNum && engine == other.engine);
  }
};

struct PlatformHelperLegacyEntryHasher {
  std::size_t operator()(PlatformHelperLegacyEntry const &p) const noexcept {
    auto res = std::hash<int>()(static_cast<int>(p.family));
    res ^= std::hash<int>()(p.opNum) + 0x9e3779b9 + (res << 6) + (res >> 2);
    res ^= std::hash<int>()(p.engine) + 0x9e3779b9 + (res << 6) + (res >> 2);
    return res;
  }
};
/**
 * This abstract class defines methods used by platform-specific helpers implementations for legacy ops
 */
class SD_LIB_EXPORT PlatformHelperLegacy : public PlatformHelper {
 protected:
  PlatformHelperLegacyEntry entry;

 public:
  PlatformHelperLegacy(const char *name, LegacyOpFamily family, int opNum, samediff::Engine engine)
      : PlatformHelper(name, engine), entry{family, opNum, engine} {
    switch (engine) {
      case samediff::ENGINE_ONEDNN: setHelperLibraryName(HelperNames::ONEDNN); break;
      case samediff::ENGINE_ARM: setHelperLibraryName(HelperNames::ARM_COMPUTE); break;
      case samediff::ENGINE_ACCELERATE: setHelperLibraryName(HelperNames::ACCELERATE); break;
      case samediff::ENGINE_MPS:
        setHelperLibraryName(HelperNames::MPS);
        setRequiredCapabilities(HelperCapability::GRAPH_EXECUTION);
        break;
      case samediff::ENGINE_CUDA: setHelperLibraryName(HelperNames::CUDNN); break;
      default: break;
    }
  }

  ~PlatformHelperLegacy() override = default;

  PlatformHelperLegacyEntry getEntry() const { return entry; }

  bool validateRuntimeVersion() const override {
    if (_helperLibraryName.empty()) return true;
    const auto info = HelperVersionRegistry::getInstance().getHelperInfo(_helperLibraryName);
    return info.versionCompatible && PlatformHelper::validateRuntimeVersion();
  }

  /**
   * This method checks, if given helper can be used with given input/output shapes
   *
   * @param context
   * @return
   */
  virtual bool isUsable(graph::Context &context) override = 0;

  /**
   * This method invokes helper
   *
   * @param context
   * @return
   */
  virtual Status invokeHelper(graph::Context &context) override = 0;
};
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_PLATFORMHELPERLEGACY_H
