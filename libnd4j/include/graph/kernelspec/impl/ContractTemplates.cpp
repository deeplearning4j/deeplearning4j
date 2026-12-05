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

#include <graph/kernelspec/ContractTemplates.h>

#include <graph/kernelspec/ArtifactKind.h>
#include <array/DataTypeUtils.h>
#include <execution/EngineNames.h>
#include <graph/kernelspec/ContractionUlpBounds.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/FoldUlpBounds.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RuntimeOracles.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

// rms_norm_linear (helpers::rmsNormLinear):
//   acc_sq[m]  += x[m, k] * x[m, k]                        (from x, not normX)
//   inv[m]      = rsqrt(acc_sq[m] / K + eps)                 (the pass's finalize)
//   normX[m, k] = (x[m, k] * inv[m]) * gamma[k]              (leftPrologue, native order)
//   output[m, n] += normX[m, k] * W[k, n]                    (the K-contraction)
// The SUM pass and its finalize are exactly rms_norm's own pass
// (NormContract.cpp::rmsNormProgram) because both compute 1/sqrt(mean(x^2) + eps).
// native's own reference (helpers/cpu/rms_norm.cpp's rmsNormLinear_: rmsNorm_ materializes
// normalized = (x * inv) * gamma BEFORE MmulHelper::mmul(&normalized, weight, ...); helpers/cuda/
// rms_norm.cu's fused decode kernel and its prefill path do the same) forms normX -- the SAME
// per-row-scaled value every lane's K-contraction must consume -- BEFORE the K-contraction, never
// as a post-contraction rescale of the raw acc_matmul = sum_k (x*gamma)*W: a post-rescale changes
// the order's own overflow point (a large |W| term that normX's own inv would have already scaled
// down can overflow the accumulator pre-rescale where it never would post-scale) as well as its
// rounding, so leftPrologueReadsPasses lets leftPrologue read the pass's finalize result directly
// (ContractTemplates.h's own doc on the flag) and the epilogue becomes the contraction's identity.
MatmulProgram rmsNormLinearProgram() {
  MatmulProgram program;
  program.numParams = 1;
  program.leftPrologueReadsPasses = true;
  // INPUT(0) = x, INPUT(1) = gamma (param 0), INPUT(2) = pass 0's finalize (inv) -- (x * inv) * gamma,
  // the exact left-to-right grouping native's `x[...] * inv * scale` evaluates (C++ `*` is
  // left-associative: `(x * inv) * scale`), not `x * (inv * gamma)`.
  program.leftPrologue = exprGraphOf([](ExprGraph& g) { return (g.input(0) * g.input(2)) * g.input(1); });
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return 1.0 / sqrt(g.input(0) / g.input(1) + g.scalarParam(0));
                                      })));
  program.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  return program;
}

// fused_gemm_swiglu (llm_ops.cpp):
//   gate[m, n] = x[m, k] * W_gate[k, n], up[m, n] = x[m, k] * W_up[k, n]
//   output[m, n] = (gate[m, n] * sigmoid(gate[m, n])) * up[m, n]
// gate is the primary accumulator, up the one extra accumulator; neither pass
// touches the K axis's reduction (there is no norm here), so passes stays empty.
// Native materializes gate and up in the output's storage type (the GEMMs'
// own outputs), then simdOps::Swish<X>::op (ops.h) widens gate to
// AggregateType<X> (FLOAT32 for HALF/BFLOAT16 storage) and keeps BOTH the
// sigmoid call AND the gate * sigmoid(gate) product in that one wide
// accumulator -- "SiLU has one storage boundary, not a stored sigmoid
// intermediate" (ops.h's own Swish comment) -- narrowing only the finished
// swish value back to storage once. siluAndMulImpl (helpers/cpu/
// activation_mul.cpp) then widens that stored swish value again to multiply
// by up, narrowing the final product once more. A storageRound around just
// sigmoid(gate) (as this equation previously had) adds a THIRD, extra
// storage boundary inside the swish computation itself: for a gate extreme
// enough that native's sigmoid underflows past the narrow storage dtype's
// smallest representable value (observed: HALF, gate an edge-catalog
// -Infinity), rounding that tiny intermediate to HALF flushes it to exactly
// 0, and gate (Infinity) * 0 is NaN -- where native's own un-rounded FLOAT32
// sigmoid stays a representable nonzero, so Infinity * nonzero stays the
// correctly signed infinity. Round the gate*sigmoid(gate) swish value once,
// after the whole product, never the sigmoid call alone.
Expr swigluProjectionEquation(Expr gate, Expr up) {
  gate = storageRound(gate);
  up = storageRound(up);
  return storageRound(storageRound(gate * sigmoid(gate)) * up);
}

MatmulProgram fusedGemmSwigluProgram() {
  MatmulProgram program;
  program.extraAccumulators = 1;
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    return swigluProjectionEquation(g.input(0), g.input(1));
  });
  return program;
}

}  // namespace

const char* matmulProgramKindName(MatmulProgramKind k) {
  switch (k) {
    case MatmulProgramKind::SERIAL_FMA: return "SERIAL_FMA";
    case MatmulProgramKind::TILED_DOT: return "TILED_DOT";
  }
  return "?";
}

const char* associationTreeName(int tree) {
  switch (tree) {
    case 1: return "WARP_BUTTERFLY";
    case 2: return "BLOCK_TREE";
    default: return "NONE";
  }
}

// A CUDA build is the one artifact whose native kernel folds a stated association tree: the
// ggml_qmatmul family's CUDA kernel reduces per-lane partial sums through the warp/block trees
// the rows state (helpers/cuda/ggml_qmatmul.cu; ADR-0184 decision 5). On a host build native's
// helper folds the plain serial ascending chain, the stated tree is not that artifact's fold,
// and an expanding lane's ascending K-loop is native's own association there -- nothing to
// decline (attentionDotLanes and softmaxUsesFastExp state the same artifact distinction).
bool statedAssociationTreeFoldsHere() { return kCudaArtifact; }

ContractionOrder laneContractionOrder(const RegisteredLaneTables& lane) {
  if (lane.tensorPrimitive == nullptr || lane.matmulContractEmitted == nullptr)
    THROW_EXCEPTION(("laneContractionOrder: lane '" + lane.engine + "' registers no tensor table").c_str());
  switch (lane.tensorPrimitive(lane.accessor, TensorOp::CONTRACT)) {
    // EMIT: the lane's target orders a matmul that reaches the statement. A statement that does not take the
    // geometry the lane's matmul presents (a tile statement on a lane presenting per-position K-vectors) is
    // never reached by it: the dispatcher EXPANDs the K-loop in the framework's ascending order.
    case PrimitiveTranslation::TRANSLATED:
      return lane.matmulContractEmitted(lane.accessor) ? ContractionOrder::TARGET : ContractionOrder::FRAMEWORK;
    case PrimitiveTranslation::SUPPLIED: return ContractionOrder::VENDOR;     // a vendor primitive supplies it
    case PrimitiveTranslation::COMPOSED:                                      // EXPAND / presentation-bound
    case PrimitiveTranslation::NOT_TRANSLATED: return ContractionOrder::FRAMEWORK;  // never emitted: always expanded
  }
  THROW_EXCEPTION(("laneContractionOrder: lane '" + lane.engine + "' reports an unknown CONTRACT translation").c_str());
}

ContractionOrder nativeContractionOrder(DataType type) {
  (void)type;  // read only by the host branch below
  // The CUDA artifact's plain GEMM is cuBLAS (helpers/cuda/MmulHelper.cu: CUTLASS, cublasLt, then cublasGemmEx).
  // SD_BLAS_FALLBACK, or a BlasHelper::ThreadDelegationOff on the thread, turns every vendor GEMM off there exactly as
  // it turns host BLAS off (mmulMxM, mmulMxV, tryBlasStridedBatched, batched_gemm's bgemmOwnKernel, marlinGemm), and
  // libnd4j's own zero-seeded serial K fold runs: the framework's chain, asked live like the host branch below.
  // int8_gemm keeps cuBLASLt under delegation off: its INT32 accumulation is associative, so no order is visible.
  if (kCudaArtifact && blasDelegationOff()) return ContractionOrder::FRAMEWORK;
  //
  // ZLUDA (zluda_amd) runs that cuBLAS over rocBLAS, and the knobs that would pin rocBLAS's summation order are
  // unreachable through ZLUDA v7-preview.8. Its cublasSetAtomicsMode is the NOT_SUPPORTED stub (u-cublas-knobs F-B;
  // the shipped libcublas.so never calls rocblas_set_atomics_mode -- its rocBLAS vtable binds 15 functions, atomics
  // not among them), its math-mode translation has only DEFAULT and TF32 arms (zluda_blas/src/impl.rs's FromCuda), so
  // PEDANTIC and the reduced-precision-reduction flag both return NOT_SUPPORTED, and its cuBLASLt forwards only the
  // search-mode and workspace-size preferences (the reduction-scheme mask is rejected). rocBLAS itself runs with
  // atomics ALLOWED by default (rocBLAS issue #1459, AMD's own statement), and rocblas_set_atomics_mode exists but the
  // internal handle is behind a repr(Rust) Library field with no stable offset. The one documented route libnd4j
  // pulls is ROCBLAS_DEFAULT_ATOMICS_MODE=0, which rocBLAS reads at rocblas_create_handle: every ZLUDA cublasCreate
  // (cublasHelper.cu handle_ and handle) sets it first (ZludaRuntime.h configureRocblasAtomicsDefault), so the
  // artifact's GEMM handles are atomics-not-allowed where the rocBLAS is 6.2-equivalent or newer. Even with it,
  // nothing is claimed: the GEMM stays VENDOR-ordered, held to the envelope, never assumed deterministic.
  if (kCudaArtifact) return ContractionOrder::VENDOR;
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
  // A descriptor artifact runs every eager op, native's GEMM included, on its own lane (DeclarableOp.cpp
  // executeOnDescriptorArtifact): native's order is that lane's.
#if defined(SD_TPU)
  const std::string engine = kEngineStableHlo;
#else
  const std::string engine = kEngineVulkan;
#endif
  for (const RegisteredLaneTables& lane : registeredLaneTables())
    if (lane.engine == engine) return laneContractionOrder(lane);
  THROW_EXCEPTION(("nativeContractionOrder: this descriptor artifact registers no '" + engine + "' lane").c_str());
#else
  // A host build: helpers/cpu/MmulHelper.cpp's mmul hands FLOAT32 and DOUBLE to the linked BLAS (sgemm / dgemm, the
  // vendor's blocked K order) while BLAS is enabled and the library provides that GEMM -- the same condition its fast
  // path (:470, :483-492) and general path (:497-501) test. Every other call runs usualGemm, libnd4j's own ascending K
  // loop: the framework's chain. Asked through the hostBlasGemm emission oracle (RuntimeOracles.h), live, so a
  // BlasHelper::ThreadDelegationOff scope reads what native then runs and a lowering records the answer it used.
  if ((type == DataType::FLOAT32 || type == DataType::DOUBLE) && hostBlasGemm(type))
    return ContractionOrder::VENDOR;
  return ContractionOrder::FRAMEWORK;
#endif
}

const char* contractionArtifactName() {
#if defined(SD_TPU)
  return "tpu";
#else
  if (kCudaArtifact) return "cuda";
  if (!kHostArtifact) return "vulkan";
  return "host";
#endif
}

namespace {

// The declared residuals (ContractionUlpBounds.h ContractionResidualUlp; ADR-0184 decision 5, user ruling
// 2026-11-19). A MEASURED row is copied from the CONTRACTION_ULP_MEASURED_REGISTRANT line ContractionUlpMeasurementTest
// prints on the artifact it names, and from nothing else; an UNMEASURED row says why no such line exists. Every
// registrant an artifact can register -- each kEngine* lane (KernelExprEmitter.h) and each contractionHelperAliases()
// vendor -- has a row for every contractionOutputTypes() dtype on every artifact, so a registrant with no row is a
// new registration nobody has declared: contractionResidualUlp throws for it and
// crossCheckKernelSpecCatalogRegistration reports it (CONTRACTION_RESIDUAL_UNREGISTERED).
//
// Host figures: ContractionUlpMeasurementTest on nd4j-native, 2026-11-28 (adr0202-fast batch, 01-correctness.log
// lines 4264-4284), native in the framework's fold (BLAS delegation off), after the knob audit of 2026-11-28 (ACL
// convolution enable_fast_math, NNAPI relaxComputationFloat32toFloat16). Every earlier figure was taken against a
// BLAS-ordered native and is not used. Nothing is measured yet on the cuda, vulkan or tpu artifact.
std::vector<ContractionResidualUlp> validatedContractionResiduals() {
  static constexpr const char* kHostRun =
      "ContractionUlpMeasurementTest nd4j-native 2026-11-28 (adr0202-fast 01-correctness.log:4264-4284)";
  static constexpr const char* kNotRegisteredHere =
      "not measured on the host artifact: the measured build registered no runtime for it";
  static constexpr const char* kNotMeasuredYet =
      "not yet measured on this artifact (ContractionUlpMeasurementTest on this artifact's CI lane)";
  const std::initializer_list<DataType> every = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32,
                                                 DataType::DOUBLE};
  const std::initializer_list<const char*> lanes = {kEngineStableHlo, kEngineVulkan,  kEngineTriton,      kEngineMlx,
                                                    kEngineOpenVino,  kEngineOneDnnGraph, kEngineNvrtc, kEnginePtx,
                                                    kEngineCpuMlir,   kEngineNnapi,   kEngineAcl,         kEngineHexagon,
                                                    kEngineLevelZero};
  std::vector<ContractionResidualUlp> rows;
  const auto measured = [&rows](const char* artifact, const char* registrant, DataType type, double ulp) {
    rows.push_back({artifact, registrant, type, ContractionResidualState::MEASURED, ulp, kHostRun});
  };
  const auto unmeasured = [&rows](const char* artifact, const char* registrant, std::initializer_list<DataType> types,
                                  const char* why) {
    for (DataType type : types) rows.push_back({artifact, registrant, type, ContractionResidualState::UNMEASURED, 0.0, why});
  };

  // host, measured. triton and cpu_mlir fold in the framework's order here and leave no residual.
  for (DataType type : every) {
    measured("host", kEngineTriton, type, 0.0);
    measured("host", kEngineCpuMlir, type, 0.0);
  }
  measured("host", kEngineMlx, DataType::HALF, 0.12349506142454092);
  measured("host", kEngineMlx, DataType::BFLOAT16, 0.031124379881253012);
  measured("host", kEngineMlx, DataType::FLOAT32, 2.693979979804497);
  measured("host", kEngineMlx, DataType::DOUBLE, 1.0382997157311538);
  measured("host", kEngineOneDnnGraph, DataType::HALF, 0.015871491371491363);
  measured("host", kEngineOneDnnGraph, DataType::BFLOAT16, 0.031124379881253012);
  measured("host", kEngineOneDnnGraph, DataType::FLOAT32, 2.756630677009253);
  unmeasured("host", kEngineOneDnnGraph, {DataType::DOUBLE},
             "oneDNN Graph computes no DOUBLE matmul (LANE_COMPUTE_TYPE decline, 01-correctness.log:1531)");
  measured("host", kEngineOpenVino, DataType::HALF, 0.015762159464405602);
  measured("host", kEngineOpenVino, DataType::BFLOAT16, 7.353747436814799E-7);
  measured("host", kEngineOpenVino, DataType::FLOAT32, 2.9445827686235204);
  unmeasured("host", kEngineOpenVino, {DataType::DOUBLE},
             "OpenVINO's CPU plugin computes no DOUBLE matmul (LIBRARY_LIMIT:OPENVINO_ELTWISE_PRECISION, "
             "01-correctness.log:2048)");
  measured("host", "oneDNN", DataType::HALF, 0.015871491371491363);
  measured("host", "oneDNN", DataType::BFLOAT16, 0.031124379881253012);
  measured("host", "oneDNN", DataType::FLOAT32, 2.756630677009253);
  unmeasured("host", "oneDNN", {DataType::DOUBLE},
             "the oneDNN matmul helper realizes no DOUBLE call (routing refusal, 01-correctness.log:3438)");
  // host, not measured.
  unmeasured("host", kEngineHexagon, every, "the lane registers, but the measured host runs no Hexagon runtime");
  for (const char* registrant : {kEngineStableHlo, kEngineVulkan, kEngineNvrtc, kEnginePtx, kEngineNnapi, kEngineAcl,
                                 kEngineLevelZero})
    unmeasured("host", registrant, every, kNotRegisteredHere);
  for (const ContractionHelperAlias& alias : contractionHelperAliases()) {
    const std::string vendor(alias.deviceProfileEngine);
    if (vendor == "oneDNN" || vendor == kEngineAcl) continue;  // measured above / the acl lane's row above
    unmeasured("host", alias.deviceProfileEngine, every, kNotRegisteredHere);
  }
  // cuda, vulkan, tpu: nothing measured yet.
  for (const char* artifact : {"cuda", "vulkan", "tpu"}) {
    for (const char* lane : lanes) unmeasured(artifact, lane, every, kNotMeasuredYet);
    for (const ContractionHelperAlias& alias : contractionHelperAliases()) {
      const std::string vendor(alias.deviceProfileEngine);
      if (std::find_if(lanes.begin(), lanes.end(), [&vendor](const char* lane) { return vendor == lane; }) !=
          lanes.end())
        continue;  // the vendor spells itself as a lane (acl): one registrant, one row
      unmeasured(artifact, alias.deviceProfileEngine, every, kNotMeasuredYet);
    }
  }
  const std::vector<DataType>& types = contractionOutputTypes();
  for (size_t i = 0; i < rows.size(); ++i) {
    const ContractionResidualUlp& row = rows[i];
    const std::string where = std::string("declaredContractionResiduals: '") + (row.artifact ? row.artifact : "?") +
                              "/" + (row.registrant ? row.registrant : "?") + "'";
    if (row.artifact == nullptr || row.registrant == nullptr || row.source == nullptr || *row.registrant == '\0' ||
        *row.source == '\0')
      THROW_EXCEPTION((where + " names no artifact, registrant or measurement source").c_str());
    const std::string artifact(row.artifact);
    if (artifact != "host" && artifact != "cuda" && artifact != "vulkan" && artifact != "tpu")
      THROW_EXCEPTION((where + " names an artifact that is none of host, cuda, vulkan, tpu").c_str());
    if (std::find(types.begin(), types.end(), row.type) == types.end())
      THROW_EXCEPTION((where + " declares a dtype no contraction figure is stated for").c_str());
    if (row.state == ContractionResidualState::UNMEASURED) {
      if (row.ulp != 0.0) THROW_EXCEPTION((where + " is UNMEASURED but carries a figure").c_str());
    } else {
      const double ceiling = contractionCeilingUlp(row.type, static_cast<double>(kContractionMeasurementK));
      if (!std::isfinite(row.ulp) || row.ulp < 0.0 || row.ulp > ceiling)
        THROW_EXCEPTION((where + " declares a residual outside [0, the worst-case ceiling at the corpus K]").c_str());
    }
    for (size_t j = 0; j < i; ++j) {
      if (artifact == rows[j].artifact && std::string(row.registrant) == rows[j].registrant && row.type == rows[j].type)
        THROW_EXCEPTION((where + " is declared twice for one dtype").c_str());
    }
  }
  return rows;
}

}  // namespace

const std::vector<ContractionResidualUlp>& declaredContractionResiduals() {
  static const std::vector<ContractionResidualUlp> rows = validatedContractionResiduals();
  return rows;
}

std::vector<std::string> contractionRegistrants() {
  std::vector<std::string> names;
  const auto add = [&names](const std::string& name) {
    if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
  };
  for (const RegisteredLaneTables& lane : registeredLaneTables())
    if (lane.tensorPrimitive != nullptr) add(lane.engine);
  for (const ContractionHelperAlias& alias : contractionHelperAliases()) add(alias.deviceProfileEngine);
  return names;
}

const ContractionResidualUlp& contractionResidualUlp(const std::string& registrant, DataType type) {
  const std::string artifact(contractionArtifactName());
  for (const ContractionResidualUlp& row : declaredContractionResiduals()) {
    if (artifact == row.artifact && registrant == row.registrant && row.type == type) return row;
  }
  THROW_EXCEPTION(("contractionResidualUlp: '" + registrant + "' at " + DataTypeUtils::asString(type) +
                   " has no ContractionResidualUlp row on the " + artifact +
                   " artifact (impl/ContractTemplates.cpp): declare it MEASURED or UNMEASURED")
                      .c_str());
}

double contractionBoundUlp(const std::string& registrant, DataType type, double k) {
  const double ceiling = contractionCeilingUlp(type, k);
  const ContractionResidualUlp& row = contractionResidualUlp(registrant, type);
  return row.state == ContractionResidualState::MEASURED ? std::min(row.ulp, ceiling) : ceiling;
}

double contractionHelperBoundUlp(const std::string& helperEngine, DataType type, double k) {
  samediff::Engine engine = samediff::ENGINE_ANY;
  if (samediff::tryParseEngineName(helperEngine, engine)) {
    const std::string lane = eagerLaneOfHelperEngine(engine);
    if (!lane.empty()) return contractionBoundUlp(lane, type, k);
  }
  bool aliased = false;
  double bound = 0.0;
  for (const ContractionHelperAlias& alias : contractionHelperAliases()) {
    if (helperEngine != alias.engine) continue;
    bound = std::max(bound, contractionBoundUlp(alias.deviceProfileEngine, type, k));
    aliased = true;
  }
  if (!aliased)
    THROW_EXCEPTION(("contractionHelperBoundUlp: helper engine '" + helperEngine +
                     "' is neither a lane-backed helper engine (EagerLaneHelperEngines.h) nor the engine of a "
                     "contractionHelperAliases() vendor, so no contraction residual is declared for it")
                        .c_str());
  return bound;
}

FoldOrder laneFoldOrder(const RegisteredLaneTables& lane) {
  if (lane.tensorPrimitive == nullptr || lane.reduceFoldsInLibraryOrder == nullptr)
    THROW_EXCEPTION(("laneFoldOrder: lane '" + lane.engine + "' registers no tensor table").c_str());
  // An emitted REDUCE is the lane's library primitive: VENDOR when that library folds in an order of its own
  // (declared LibraryReduceSemantics with nativeFoldOrder false), else the lane's statements are native-exact folds.
  // An EXPANDed, composed or untranslated REDUCE folds through the central combine graphs in ReduceOrder.
  if (lane.tensorPrimitive(lane.accessor, TensorOp::REDUCE) == PrimitiveTranslation::TRANSLATED &&
      lane.reduceFoldsInLibraryOrder(lane.accessor))
    return FoldOrder::VENDOR;
  return FoldOrder::FRAMEWORK;
}

FoldOrder nativeFoldOrder() {
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
  // A descriptor artifact runs every eager op, native's folds included, on its own lane (DeclarableOp.cpp
  // executeOnDescriptorArtifact): native's order is that lane's.
#if defined(SD_TPU)
  const std::string engine = kEngineStableHlo;
#else
  const std::string engine = kEngineVulkan;
#endif
  for (const RegisteredLaneTables& lane : registeredLaneTables())
    if (lane.engine == engine) return laneFoldOrder(lane);
  THROW_EXCEPTION(("nativeFoldOrder: this descriptor artifact registers no '" + engine + "' lane").c_str());
#else
  // libnd4j's own reduce, norm, pooling and recurrence kernels: the association ReduceOrder states (the CPU chunks,
  // the CUDA block trees). A recurrence's steps contract in nativeContractionOrder's order, which the RECURRENCE
  // verdict asks separately.
  return FoldOrder::FRAMEWORK;
#endif
}

// A plain GEMM (MatmulExpansion::GEMM): no prologue, no pass, no extra
// accumulator -- the output is the primary accumulator unchanged. This
// covers both MatmulProgramKind domains (ADR-0141): a
// bare matmul is not "no program to decode," it is the program's identity
// case, so it goes through the same admitContract/emitContract/
// emitStreamedContract path as rms_norm_linear and fused_gemm_swiglu.
MatmulProgram bareMatmulProgram() {
  MatmulProgram program;
  program.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  return program;
}

int MatmulProgram::scalarArity() const {
  int arity = std::max(leftPrologue.scalarArity(), epilogue.scalarArity());
  for (const ReducePass& pass : passes) {
    arity = std::max({arity, static_cast<int>(pass.map.scalarArity()), static_cast<int>(pass.finalize.scalarArity())});
    for (const ReduceExtra& extra : pass.extras) arity = std::max(arity, static_cast<int>(extra.map.scalarArity()));
  }
  return arity;
}

void MatmulProgram::enforceEpiloguePolicy(DataType computeType) {
  for (size_t i = 0; i < epilogue.nodes().size(); ++i) {
    const auto& node = epilogue.nodes()[i];
    epilogue.setNodePolicy(Expr(&epilogue, static_cast<int32_t>(i)),
                           computeType != DataType::UNKNOWN ? computeType : node.computeType,
                           node.noContraction || noContraction || roundEachNode);
  }
}

MatmulProgram matmulProgramOf(const KernelSpec& row) {
  MatmulProgram program;
  switch (row.matmulExpansion) {
    case MatmulExpansion::GEMM:
      program = bareMatmulProgram();
      if (!row.matmulArgs.operandLists && !row.matmulEpilogue.empty()) {
        program.epilogue = row.matmulEpilogue;
        program.numParams = row.matmulArgs.biasInput >= 0 ? 1 : 0;
      }
      break;
    case MatmulExpansion::RMS_NORM_LINEAR: program = rmsNormLinearProgram(); break;
    case MatmulExpansion::FUSED_GEMM_SWIGLU: program = fusedGemmSwigluProgram(); break;
    case MatmulExpansion::NONE:
      program.error = row.name + " has no matmul program: its operands are not one GEMM's";
      break;
  }
  if (row.matmulArgs.rmsNormContractions) {
    // fused_rms_norm_swiglu (fused_llm_ops.cpp): the SAME native-order normX = (x * inv) * gamma
    // rmsNormLinearProgram's leftPrologue now forms feeds BOTH the gate and up GEMMs here --
    // leftPrologueReadsPasses carries over unchanged, so both GEMM accumulators (INPUT(0) gate,
    // INPUT(1) up -- the extra accumulator, P = passes.size() = 1 ahead of it per
    // ContractTemplates.h's epilogue INPUT convention, collapsing to INPUT(1) once
    // epiloguePassInputs() is 0) already carry the pre-contraction rsqrt scale; the epilogue is
    // exactly fused_gemm_swiglu's own projection on them, with no post-contraction rescale left to
    // apply (unlike the superseded design this replaces, which deferred BOTH gate's and up's scale
    // to here as `g.input(0) * g.input(1)` / `g.input(2) * g.input(1)` against a pass input that
    // no longer reaches the epilogue at all).
    const auto norm = rmsNormLinearProgram();
    program.numParams = norm.numParams;
    program.leftPrologue = norm.leftPrologue;
    program.passes = norm.passes;
    program.leftPrologueReadsPasses = norm.leftPrologueReadsPasses;
    program.epilogue = exprGraphOf([](ExprGraph& g) {
      return swigluProjectionEquation(g.input(0), g.input(1));
    });
  }
  program.enforceEpiloguePolicy();
  return program;
}

}  // namespace kernelspec
}  // namespace sd
