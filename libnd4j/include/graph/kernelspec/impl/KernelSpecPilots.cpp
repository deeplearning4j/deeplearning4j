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

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/KernelSpec.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>
#include <system/op_enums.h>

#include <limits>
#include <mutex>
#include <stdexcept>

// Shared production expression specs (ADR-0116). Runtime emitters resolve them
// by canonical OpDescriptor hash; names and aliases are authoring/diagnostic
// metadata only. Registration is explicit and idempotent.
//
// Each spec carries the same NOT_EXCLUDED(OP_name) guard as its op's generic
// implementation, so a selective build compiles out exactly the specs whose ops
// it omits. Every spec that is compiled in must register: a missing canonical op
// or a trait/validation mismatch is a catalog defect, never a skip.

namespace sd {
namespace kernelspec {

namespace {

void registerAll() {
  using ops::OP_TRAIT_ACTIVATION;
  using ops::OP_TRAIT_BINARY_ELEMENTWISE;
  using ops::OP_TRAIT_FULLY_WRITING;
  using ops::OP_TRAIT_REDUCTION;
  using ops::OP_TRAIT_UNARY_ELEMENTWISE;

  std::string err;
  auto require = [&err](bool ok) {
    if (!ok) throw std::logic_error("kernelspec builtin registration failed: " + err);
  };
  // DSP resolves a Java legacy op to a plan-owned Legacy*Op wrapper whose slot
  // opHash is legacyOpIdentityHash(family, opNum). Alias it only to the spec
  // whose declarable op runs that same legacy kernel with the same traits.
  auto legacyAlias = [&err](int family, int opNum, const char* specName) {
    return KernelSpecRegistry::getInstance().addDescriptorAlias(
        graph::legacyOpIdentityHash(family, opNum), specName, &err);
  };

  constexpr uint32_t kFloatTypes = KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64;

#if NOT_EXCLUDED(OP_add)
  require(KernelSpecBuilder("add")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return g.input(0) + g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_subtract)
  require(KernelSpecBuilder("subtract")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return g.input(0) - g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_multiply)
  require(KernelSpecBuilder("multiply")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return g.input(0) * g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_divide)
  require(KernelSpecBuilder("divide")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return g.input(0) / g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_maximum)
  require(KernelSpecBuilder("maximum")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              // pairwise::MaxPairwise: sd_max(d1, d2), not the NaN-propagating MAX node.
              .body([](ExprGraph& g) { return sdMax(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_minimum)
  require(KernelSpecBuilder("minimum")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return sdMin(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_Pow)
  require(KernelSpecBuilder("Pow")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(kFloatTypes)
              .body([](ExprGraph& g) { return pow(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_tanh)
  require(KernelSpecBuilder("tanh")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(kFloatTypes)
              // ops.h Tanh: sd_tanh<X, X>(d1). sdTanh reproduces the per-dtype
              // specialization (FLOAT32 copysign form, generic form otherwise);
              // the TANH node would be the interpreter's own tanh, not native's.
              .body([](ExprGraph& g) { return sdTanh(g.input(0)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::Tanh, "tanh"));
#endif
#if NOT_EXCLUDED(OP_sigmoid)
  require(KernelSpecBuilder("sigmoid")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16)
              .body([](ExprGraph& g) { return sigmoid(g.input(0)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::Sigmoid, "sigmoid"));
#endif
#if NOT_EXCLUDED(OP_relu)
  require(KernelSpecBuilder("relu")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                      OP_TRAIT_ACTIVATION)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16)
              .scalar("threshold", 0, 0.0)
              .body([](ExprGraph& g) {
                // relu applies scalar::RELU with the tArg as a T scalar:
                // xt < xf ? xf : xt.
                auto x = g.input(0);
                auto threshold = storageRound(g.scalarParam(0));
                return select(x < threshold, threshold, x);
              })
              .registerSpec(&err));
#endif

  // SwiGLU gate: must match TritonIRBuilder_emitters.cpp "custom.swish_mul".
  // Traits mirror the op-local addTraits (llm_ops.cpp DECLARE_TYPES(swish_mul)),
  // which does not declare OP_TRAIT_ACTIVATION.
#if NOT_EXCLUDED(OP_swish_mul)
  require(KernelSpecBuilder("swish_mul")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                return storageRound(silu(x)) * y;
              })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_elu)
  require(KernelSpecBuilder("elu")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16)
              .scalar("alpha", 0, 1.0)
              .body([](ExprGraph& g) {
                // sd_elu<T, T>: val >= 0 ? val : (T)alpha * sd_expm1<T, T>(val).
                // >= keeps -0 on the identity arm; alpha and sd_expm1 are each
                // a T before the product (identity rounds for F32).
                auto x = g.input(0);
                auto alpha = storageRound(g.scalarParam(0));
                return select(x >= 0.0, x, alpha * storageRound(sdExpm1(x)));
              })
              .registerSpec(&err));
#endif

  // "ClipByValue" is the DECLARE_SYN of clipbyvalue (generic/transforms/clip_by_value.cpp).
#if NOT_EXCLUDED(OP_clipbyvalue)
  require(KernelSpecBuilder("clipbyvalue")
              .alias("ClipByValue")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64)
              .scalar("clipValueMin", 0, -1.0)
              .scalar("clipValueMax", 1, 1.0)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return clamp(x, g.scalarParam(0), g.scalarParam(1));
              })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_hardsigmoid)
  require(KernelSpecBuilder("hardsigmoid")
              .category(KernelCategory::UNARY_ELEMENTWISE)
              .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16)
              .body([](ExprGraph& g) { return hardSigmoid(g.input(0)); })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::HardSigmoid, "hardsigmoid"));
#endif

  // Legacy scalar RELU/ELU slots are not aliased to relu/elu: LegacyScalarOp is
  // op-locally BINARY_ELEMENTWISE, so the unary specs' trait check rejects them.
  // Mish has no spec: it exists only as legacy TRANSFORM_STRICT 57, with no
  // declarable op to register a spec against. Both are open ADR-0116 items.

  // Reductions as (init, combine, finalize) triples — the same decomposition
  // Vulkan's reductionCallbacksFor and Triton's combiner regions already use.
#if NOT_EXCLUDED(OP_reduce_sum)
  require(KernelSpecBuilder("reduce_sum")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64)
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1); },
                         [](ExprGraph& g) { return g.input(0); })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_mean)
  require(KernelSpecBuilder("reduce_mean")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64)
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + g.input(1); },
                         [](ExprGraph& g) { return g.input(0) / g.input(1); })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_reduce_max)
  require(KernelSpecBuilder("reduce_max")
              .category(KernelCategory::REDUCTION)
              .traits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64)
              .reduction([](ExprGraph& g) { return g.c(-std::numeric_limits<double>::infinity()); },
                         // reduce Max (ops.h): sd_max<X>(old, opOutput).
                         [](ExprGraph& g) { return sdMax(g.input(0), g.input(1)); },
                         [](ExprGraph& g) { return g.input(0); })
              .registerSpec(&err));
#endif
}

}  // namespace

void registerBuiltinKernelSpecs() {
  // call_once re-runs a callable that threw, and a re-run of registerAll would
  // trip "name already registered" on the specs the failed pass did add, masking
  // the real defect. Run it exactly once and make its failure sticky.
  static std::once_flag once;
  static std::string failure;
  std::call_once(once, [] {
    try {
      registerAll();
    } catch (const std::exception& e) {
      failure = e.what();
    }
  });
  if (!failure.empty()) throw std::logic_error(failure);
}

void registerPilotKernelSpecs() { registerBuiltinKernelSpecs(); }

}  // namespace kernelspec
}  // namespace sd
