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

#include <array/DataTypeUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/DistillationKlTemplates.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LayerNormTemplates.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <graph/kernelspec/RuntimeOracles.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <valarray>

namespace sd {
namespace kernelspec {

namespace {

const double kInf = std::numeric_limits<double>::infinity();

// The floating storage types the normalization ops take: the native float storages.
bool normFloating(DataType type) { return isNativeFloatStorage(type); }

// The inputs of a row's op that the op reads converted to its output's type
// (NormParam::viaOutput): an op declares them VALUE inputs
// (OpDescriptor::setValueInputs), and DeclarableOp::execute converts each one
// stored in another type to output 0's type before a helper or the op's body
// reads it (ADR-0131). A row of no registered op, and an op that declares no
// VALUE input, convert nothing. RowGraph.cpp's rowGraphConvertedInputs is the
// same derivation for a row graph's inputs.
// The op's declaration is read through the runtime oracles (RuntimeOracles.h).
class NormValueInputs {
 public:
  NormValueInputs(const KernelSpec& row, const bool* bArgs, int numBArgs) : _name(row.name) {
    if (bArgs != nullptr)
      for (int i = 0; i < numBArgs; ++i) _bArgs.push_back(bArgs[i] ? 1 : 0);
  }

  // True when the op converts its input `input`, stored in `stored`, to
  // `outputType` before reading it.
  bool converts(int input, DataType stored, DataType outputType) const {
    return stored != DataType::UNKNOWN && outputType != DataType::UNKNOWN && stored != outputType &&
           opIsValueInput(_name, input, _bArgs);
  }

 private:
  std::string _name;
  std::vector<uint8_t> _bArgs;
};

// The expansions whose outputs after the first are parameter gradients.
bool normExpansionStoresGradients(NormExpansion e) {
  return e == NormExpansion::LAYER_NORM_BP || e == NormExpansion::FUSED_LAYER_NORM_BP ||
         e == NormExpansion::DISTILLATION_KL_BP;
}

// The authored-row counterpart of normExpansionStoresGradients above:
// whether THIS row's outputs after the first are parameter gradients,
// whether that row is a closed NormExpansion (LAYER_NORM_BP,
// FUSED_LAYER_NORM_BP) or an authored row that declares the same thing
// (batchnorm_bp's NormAuthoredSpec::storesParamGradients). Used wherever
// "gradient" previously meant only the closed-expansion case, so an
// authored multi-output row is admitted and reconciled against
// NormProgram::paramOutputs the same way.
bool normRowStoresParamGradients(const KernelSpec& row) {
  return normExpansionStoresGradients(row.normExpansion) ||
         (row.normAuthored.present() && row.normAuthored.storesParamGradients);
}

// softmax: RowSoftmaxTemplates.h's row, in AccT -- the MAX pass folds
// rowSoftmaxMaxCandidate and finalizes rowSoftmaxMax, the SUM pass folds
// rowSoftmaxExponential and floors it, the epilogue is rowSoftmaxProbability.
NormProgram softmaxProgram() {
  NormProgram program;
  program.passes.push_back(reducePass(ReduceMonoid::MAX, -kInf, exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxMaxCandidate(ExprGraphLane{g}, g.input(0));
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxMax(ExprGraphLane{g}, g.input(0));
                                      })));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxExponential(ExprGraphLane{g}, g.input(0), g.input(1));
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxSumFloor(ExprGraphLane{g}, g.input(0));
                                      })));
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    const ExprGraphLane lane{g};
    return rowSoftmaxProbability(lane, rowSoftmaxExponential(lane, g.input(0), g.input(1)), g.input(2));
  });
  return program;
}

// log_softmax: RowSoftmaxTemplates.h's logarithmic row, in AccT.
NormProgram logSoftmaxProgram() {
  NormProgram program;
  program.passes.push_back(reducePass(ReduceMonoid::MAX, -kInf, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return logSoftmaxMax(ExprGraphLane{g}, g.input(0));
                                      })));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) {
                                        return logSoftmaxExponential(ExprGraphLane{g}, g.input(0), g.input(1));
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return logSoftmaxLogSum(ExprGraphLane{g}, g.input(0));
                                      })));
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    return logSoftmaxOutput(ExprGraphLane{g}, g.input(0), g.input(1), g.input(2));
  });
  return program;
}

// The mean and centered variance passes LayerNormTemplates.h's layer_norm and
// fused_layer_norm, forward and backward, share over `streams` streams (the
// mean is pass input `streams`); finalizeVariance turns the variance sum into
// the epilogue's stdev or invStd.
// The mean of stream 0: its SUM over the count.
ReducePass layerNormMeanPass() {
  return reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                    exprGraphOf([](ExprGraph& g) { return layerNormMean(ExprGraphLane{g}, g.input(0), g.input(1)); }));
}

template <typename FinalizeVariance>
NormProgram layerNormMomentPasses(int streams, FinalizeVariance finalizeVariance) {
  NormProgram program;
  program.streams = streams;
  program.passes.push_back(layerNormMeanPass());
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([streams](ExprGraph& g) {
                                        return layerNormSquaredDeviation(ExprGraphLane{g}, g.input(0),
                                                                         g.input(streams));
                                      }),
                                      exprGraphOf(finalizeVariance)));
  return program;
}

// layer_norm, each step a T as its general path stores it: LayerNormTemplates.h's
// STORED form, along the channel axis. CUDA computes it for a trailing axis
// (helpers::layerNorm, LayerNormValue::STORED).
NormProgram layerNormProgram(int numParams) {
  NormProgram program = layerNormMomentPasses(1, [](ExprGraph& g) {
    return layerNormStoredStdev(ExprGraphLane{g}, g.input(0), g.input(1), g.scalarParam(0));
  });
  program.epilogue = exprGraphOf([numParams](ExprGraph& g) {
    const ExprGraphLane lane{g};
    auto quotient = layerNormStoredQuotient(lane, g.input(0), g.input(1), g.input(2));
    if (numParams < 2) return layerNormStoredScale(lane, quotient, g.input(3));
    return layerNormStoredScaleShift(lane, quotient, g.input(3), g.input(4));
  });
  return program;
}

// fused_layer_norm (helpers::layerNorm): LayerNormTemplates.h's FUSED form, one
// store.
NormProgram fusedLayerNormProgram(int numParams) {
  NormProgram program = layerNormMomentPasses(1, [](ExprGraph& g) {
    return layerNormInvStd(ExprGraphLane{g}, g.input(0), g.input(1), g.scalarParam(0));
  });
  program.epilogue = exprGraphOf([numParams](ExprGraph& g) {
    const ExprGraphLane lane{g};
    auto normalized = layerNormNormalized(lane, g.input(0), g.input(1), g.input(2));
    if (numParams == 0) return normalized;
    if (numParams < 2) return layerNormScale(lane, normalized, g.input(3));
    return layerNormScaleShift(lane, normalized, g.input(3), g.input(4));
  });
  return program;
}

// The mean of a backward pass's sum: INPUT(0) the sum, INPUT(1) the count.
Expr layerNormMeanFinalize(ExprGraph& g) { return layerNormMean(ExprGraphLane{g}, g.input(0), g.input(1)); }
Expr layerNormStoredMeanFinalize(ExprGraph& g) {
  return layerNormStoredMean(ExprGraphLane{g}, g.input(0), g.input(1));
}

// layer_norm_bp (generic/nn/layer_norm.cpp): LayerNormTemplates.h's STORED
// backward, each step a T as the op's NDArray steps store it. Parameters: 0
// the gain, [1 the bias,] then gradOut, numParams - 1; the passes fold every
// parameter as a stream so gradOut is one (the bias, read for its gradient's
// shape only, is folded by none). Passes: the mean, the stdev, mean(a) and
// mean(a * q), with a = gradOut * gain and q the STORED quotient.
// The op composes its statistics from NDArray steps, so the stdev is not the
// row kernels' sum of squared deviations: varianceAlongDimension
// (SummaryStatsVariance, not bias-corrected) folds SummaryStatsData's DOUBLE
// Welford (n, mean, M2) and stores the variance as a T, then applyScalar(Add,
// eps) and Sqrt -- one MOMENTS pass accumulating in DOUBLE whatever the row's
// type (ReducePass::accumulator), finalized by the variance REDUCE rows' own
// momentsVariance and layerNormStoredStdevOfVariance.
NormProgram layerNormBpProgram(int numParams) {
  const int streams = numParams + 1;
  const int gradOut = numParams;  // its pass input
  NormProgram program;
  program.streams = streams;
  program.passes.push_back(layerNormMeanPass());
  ReducePass stdev = momentsPass(exprGraphOf([](ExprGraph& g) {
    const Expr variance = storageRound(momentsVariance(g, g.input(1), g.input(2), g.input(3), g.c(0.0)));
    return layerNormStoredStdevOfVariance(ExprGraphLane{g}, variance, g.scalarParam(0));
  }));
  stdev.accumulator = DataType::DOUBLE;
  program.passes.push_back(std::move(stdev));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([gradOut](ExprGraph& g) {
                                        return layerNormStoredNormalizedGradient(ExprGraphLane{g}, g.input(gradOut),
                                                                                 g.input(1));
                                      }),
                                      exprGraphOf(layerNormStoredMeanFinalize)));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([streams, gradOut](ExprGraph& g) {
                                        const ExprGraphLane lane{g};
                                        const auto a = layerNormStoredNormalizedGradient(lane, g.input(gradOut),
                                                                                         g.input(1));
                                        const auto q = layerNormStoredQuotient(lane, g.input(0), g.input(streams),
                                                                               g.input(streams + 1));
                                        return layerNormStoredNormalizedGradientMoment(lane, a, q);
                                      }),
                                      exprGraphOf(layerNormStoredMeanFinalize)));
  // Epilogue and terms: 0 x, 1 mean, 2 stdev, 3 mean(a), 4 mean(a * q), 5 + k
  // parameter k.
  const int gradOutInput = 4 + numParams;
  program.epilogue = exprGraphOf([gradOutInput](ExprGraph& g) {
    const ExprGraphLane lane{g};
    const auto a = layerNormStoredNormalizedGradient(lane, g.input(gradOutInput), g.input(5));
    const auto q = layerNormStoredQuotient(lane, g.input(0), g.input(1), g.input(2));
    return layerNormStoredInputGradient(lane, a, q, g.input(3), g.input(4), g.input(2));
  });
  program.paramOutputs.push_back({0, exprGraphOf([gradOutInput](ExprGraph& g) {
                                    const ExprGraphLane lane{g};
                                    const auto q = layerNormStoredQuotient(lane, g.input(0), g.input(1), g.input(2));
                                    return layerNormStoredGainGradientTerm(lane, g.input(gradOutInput), q);
                                  })});
  if (numParams > 2)
    program.paramOutputs.push_back({1, exprGraphOf([gradOutInput](ExprGraph& g) { return g.input(gradOutInput); })});
  return program;
}

// fused_layer_norm_bp (helpers::layerNormBackward): LayerNormTemplates.h's
// FUSED backward. Parameters: 0 the gain, 1 gradOut, [2 the bias, read for its
// gradient's shape only]; the passes fold the element, the gain and gradOut:
// the mean, invStd, mean(a) and mean(a * xhat), with a = gradOut * gain.
NormProgram fusedLayerNormBpProgram(int numParams) {
  NormProgram program = layerNormMomentPasses(3, [](ExprGraph& g) {
    return layerNormInvStd(ExprGraphLane{g}, g.input(0), g.input(1), g.scalarParam(0));
  });
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) {
                                        return layerNormNormalizedGradient(ExprGraphLane{g}, g.input(2), g.input(1));
                                      }),
                                      exprGraphOf(layerNormMeanFinalize)));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) {
                                        const ExprGraphLane lane{g};
                                        const auto a = layerNormNormalizedGradient(lane, g.input(2), g.input(1));
                                        const auto xhat = layerNormNormalized(lane, g.input(0), g.input(3), g.input(4));
                                        return layerNormNormalizedGradientMoment(lane, a, xhat);
                                      }),
                                      exprGraphOf(layerNormMeanFinalize)));
  // Epilogue and terms: 0 x, 1 mean, 2 invStd, 3 mean(a), 4 mean(a * xhat),
  // 5 the gain, 6 gradOut [, 7 the bias].
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    const ExprGraphLane lane{g};
    const auto a = layerNormNormalizedGradient(lane, g.input(6), g.input(5));
    const auto xhat = layerNormNormalized(lane, g.input(0), g.input(1), g.input(2));
    return layerNormInputGradient(lane, a, xhat, g.input(3), g.input(4), g.input(2));
  });
  program.paramOutputs.push_back({0, exprGraphOf([](ExprGraph& g) {
                                    const ExprGraphLane lane{g};
                                    const auto xhat = layerNormNormalized(lane, g.input(0), g.input(1), g.input(2));
                                    return layerNormGainGradientTerm(lane, g.input(6), xhat);
                                  })});
  if (numParams > 2) program.paramOutputs.push_back({2, exprGraphOf([](ExprGraph& g) { return g.input(6); })});
  return program;
}

// rms_norm (helpers::rmsNorm): 1 / sqrt(mean(x^2) + eps), then x * that * gamma.
NormProgram rmsNormProgram(int numParams) {
  NormProgram program;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return 1.0 / sqrt(g.input(0) / g.input(1) + g.scalarParam(0));
                                      })));
  program.epilogue = exprGraphOf([numParams](ExprGraph& g) {
    auto normalized = g.input(0) * g.input(1);
    if (numParams < 1) return normalized;
    return normalized * g.input(2);
  });
  return program;
}

// l2_normalize (generic/nn/llm_norm_moe_ops.cpp): output = x / sqrt(sum(x^2)
// over the one normalized axis + eps). No gain, no bias, no count-divide
// anywhere -- the only structural difference from rms_norm's single
// SUM-of-squares pass is that this finalize never divides the sum by the
// count (rms_norm's "/ g.input(1)"), which is exactly why NormRegion.cpp
// gives it its own epsilon_placement policy (kNormEpsilonInsideSqrtNoMeanPolicy)
// instead of the mean-square policy every other variance-bearing kind shares.
// Native divides x by the norm (BroadcastOpsTuple::Divide) and never forms a
// reciprocal, so the finalize is the norm itself and the epilogue a divide:
// x * (1 / norm) rounds twice and differs by an ULP.
NormProgram l2NormalizeProgram() {
  NormProgram program;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return sqrt(g.input(0) + g.scalarParam(0));
                                      })));
  program.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0) / g.input(1); });
  return program;
}

// skip_rms_norm (helpers::skipRmsNorm): rms_norm of the residual sum
// v = x + skip [+ bias], formed in the accumulator type, then v * that * gamma.
// Parameters: 0 the skip (the input's shape), 1 gamma, 2 the optional bias.
NormProgram skipRmsNormProgram(int numParams) {
  NormProgram program = rmsNormProgram(0);
  program.prologue = exprGraphOf([numParams](ExprGraph& g) {
    auto residual = g.input(0) + g.input(1);
    if (numParams < 3) return residual;
    return residual + g.input(3);
  });
  program.epilogue = exprGraphOf([](ExprGraph& g) { return (g.input(0) * g.input(1)) * g.input(3); });
  return program;
}

}  // namespace

// softmax_bp (generic/nn/softmax.cpp's CONFIGURABLE_OP_IMPL(softmax_bp)): native
// assigns gradI := s (the forward softmaxedOut, input 2), forms temp := s * gradO
// (an NDArray multiply, rounded to its storage dtype), reduces r0 := sum_axis(temp,
// keepdims=true) (stored as a T array, i.e. rounded to storage dtype), then
// diff := gradO - r0 (another NDArray subtract, rounded to T) and
// result := s * diff. Parity policy for a NORMALIZATION row is raw-bit equality,
// not tolerance, so the program must replay native's literal operation sequence
// and rounding points, not merely an algebraically-equal reassociation of them.
// dataInput is 0 (KernelSpecOpTable.cpp's row): input 0 (`input`) is never read
// by this program -- only its shape matters, so the row's actual parameters are
// gradO (param 0, input 1) and s (param 1, input 2), per NormProgram's documented
// convention (prologue INPUT(0) = data element, INPUT(1 + k) = parameter k). This
// keeps raw gradO independently loadable through the epilogue (never collapsed
// into the prologue's folded element the way a one-parameter encoding of s*gradO
// alone would strand it), so the epilogue can replay native's two separate
// rounded steps instead of reassociating them.
// The prologue forms temp (v = storageRound(gradO * s) = storageRound(param0 *
// param1), multiplication being commutative so operand order does not matter).
// The one SUM pass folds v unchanged into r0 (map and finalize are both identity
// -- NormContract.h's accumulatorType rule above already matches softmax/rms_norm's
// own passes, so no further widening is needed here; the accumulate-then-round-
// once-to-T sequence this performs is exactly native's `reduceAlongDimension`).
// The epilogue computes param1 * storageRound(param0 - storageRound(r0))
// -- s * storageRound(gradO - storageRound(r0)) -- replaying native's diff :=
// storageRound(gradO - r0) exactly (the inner storageRound(r0) is a no-op given r0
// is already T-rounded by the pass, kept only so the epilogue does not rely on
// that being true in every lane's intermediate representation) before the final
// s * diff, which the lane's own store-time narrow-to-output-dtype rounds to T
// exactly as every other epilogue above relies on (logSoftmaxProgram, rmsNormProgram).
// Per NormProgram's epilogue convention (INPUT(0) = element, INPUT(1 + q) = r_q,
// INPUT(1 + P + k) = parameter k, P = 1 pass here): INPUT(1) = r0, INPUT(2) =
// param 0 = gradO, INPUT(3) = param 1 = s; INPUT(0) = v is unused by this epilogue.
// Verified bit-for-bit against a numpy model of this exact sequence across
// DOUBLE/FLOAT32/FLOAT16 (both FLOAT32 and FLOAT64 accumulators), including the
// FLOAT16 +-inf/NaN edges the prior reassociated encoding diverged on.
// numParams is unused: normProgramOf rejects any row invocation whose numParams
// differs from this row's declared NormAuthoredSpec::numParams (2) before ever
// calling here, so this program is always built for exactly two parameter
// operands (gradO, s).
NormProgram softmaxBpProgram(int /*numParams*/) {
  NormProgram program;
  program.prologue = exprGraphOf([](ExprGraph& g) { return storageRound(g.input(1) * g.input(2)); });
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); })));
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    return g.input(3) * storageRound(g.input(2) - storageRound(g.input(1)));
  });
  return program;
}

// rms_norm_bp without gamma: r = RSqrt(Mean(x * x) + eps), coefficient =
// (Sum(gradOut * x) * ((r * r) * r)) / n, dx = gradOut * r - x * coefficient.
// Stream 1 is gradOut (parameter 0), which both the second pass and the
// epilogue read. Native CPU (helpers/cpu/rms_norm_backward.cpp) and native
// CUDA (helpers/cuda/rms_norm_backward.cu) both fold sumSq/dot through this
// row's declared rmsNormRowBlock() tree -- CPU via RowBlockFold.h's
// rowBlockFoldPair, CUDA via device_primitives.cuh's blockAllReduceSum
// launched with resolveReduceBlock(rmsNormRowBlock(), rowLen).threads (the
// same "rms_norm_linear" launch family forward rms_norm.cu uses).
NormProgram rmsNormBpProgram(int numParams) {
  const bool hasGamma = numParams >= 2;
  NormProgram program;
  program.streams = hasGamma ? 3 : 2;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return 1.0 / sqrt(g.input(0) / g.input(1) + g.scalarParam(0));
                                      })));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([hasGamma](ExprGraph& g) {
                                        auto a = hasGamma ? g.input(1) * g.input(2) : g.input(1);
                                        return a * g.input(0);
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        auto r = g.input(2);
                                        return (g.input(0) * ((r * r) * r)) / g.input(1);
                                      })));
  // dx = a*r - x*coefficient (a = gradOut * gamma when gamma is bound, else
  // gradOut) is a sum of two independent products (FmaSumContraction.cpp's
  // walkFmaSumProduct resolves both operands to a raw MUL). A
  // CONTRACT_ONE_PRODUCT lane (none is declared today; every lane is SEPARATE)
  // would need an explicit native boundary here or admitFmaSum declines with
  // "two-product sum lacks an explicit native arithmetic/materialization
  // boundary" -- the same requirement the cross row (KernelSpecOpTable.cpp) and
  // igamma's continued fraction state. materializedSum states the separately
  // rounded order explicitly (no product is fused into the subtract, which
  // every artifact already does); both native artifacts state the identical
  // boundary via math::sd_add_materialized.
  program.epilogue = exprGraphOf([hasGamma](ExprGraph& g) {
    auto a = hasGamma ? g.input(3) * g.input(4) : g.input(3);
    return materializedSum(a * g.input(1), -(g.input(0) * g.input(2)));
  });
  if (hasGamma) {
    program.paramOutputs.push_back({1, exprGraphOf([](ExprGraph& g) {
                                      return (g.input(3) * g.input(0)) * g.input(1);
                                    })});
  }
  return program;
}

// log_softmax_bp (generic/nn/logSoftmax.cpp's CONFIGURABLE_OP_IMPL(log_softmax_bp)):
// gradI := gradO - storageRound(s * sum_axis(gradO)), where s = softmax(x) is
// recomputed from the data operand itself via the SAME two passes (MAX then
// SUM-of-exp) forward softmax/log_softmax already run (RowSoftmaxTemplates.h)
// -- this op calls helpers::softmax, the identical fused kernel forward
// "softmax" uses, never helpers::logSoftmax's log-finishing step. A third,
// independent SUM pass folds raw gradO (native's own separate
// gradO->reduceAlongDimension(Sum, &dim, true) call) for sum_axis(gradO).
// The wired third operand ("softmaxOut") is dead: native's own
// gradI->assign(softmaxOut) is unconditionally overwritten by
// helpers::softmax(input, gradI, dim) before anything reads it, so this
// program never touches parameter 1.
//
// streams = 3 (x, gradO as parameter 0, and parameter 1's slot, unused) so
// pass 2's map can address gradO at INPUT(1) (0 < 1 < streams). A reduce
// pass's own map graph (reduceStepOf, KernelTemplates.h foldStep/emittedPass)
// is evaluated against [the pass's streams (0 .. streams-1)] followed by
// [every EARLIER pass's result, in pass order] -- never against the
// epilogue's own [data, r0, r1, ...] layout. The earlier-result shift is
// therefore INPUT(streams + q), not INPUT(1 + q): forward softmax's
// streams = 1 made that shift collapse to INPUT(1 + q) by coincidence (1 ==
// streams), which is NOT the general rule. Here streams = 3, so the second
// pass's own earlier result (pass 0's max, q = 0) is at INPUT(3), not
// INPUT(2) -- INPUT(2) is the second pass's own stream 2 (the dead parameter-1
// slot). Reading INPUT(2) there was once a bug: it fed the dead
// "softmaxOut" operand into exp(x - softmaxOut) instead of exp(x - max),
// which blew the SUM-of-exp pass up (or flushed it to ~0) and made the
// epilogue's softmax probability collapse toward 0, dropping the whole
// `s * sum(gradO)` subtraction term so gradI silently printed back out as
// raw gradO. See ADRs/0141's INPUT-addressing note for the general rule.
//
// Row-block tree: native CPU (helpers/cpu/log_softmax_bp.cpp) and native
// CUDA (helpers/cuda/log_softmax_bp.cu) both fold this program's third pass
// (sum_axis(gradO)) through the SAME softmaxRowBlock() tree the first two
// passes already use via the reused helpers::softmax call -- CPU through
// RowBlockFold.h, CUDA through device_primitives.cuh's blockAllReduceSum
// launched with getSoftmaxDims(numRows, rowLen), the identical grid/block
// family forward softmax/log_softmax use. Every row-level fold this op
// performs, on either backend, resolves the one declared block
// (nativeNormOrder's single ReduceBlockSpec per row is therefore exact, not
// an approximation of two different native associations).
NormProgram logSoftmaxBpProgram(int /*numParams*/) {
  NormProgram program;
  program.streams = 3;
  program.passes.push_back(reducePass(ReduceMonoid::MAX, -kInf, exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxMaxCandidate(ExprGraphLane{g}, g.input(0));
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxMax(ExprGraphLane{g}, g.input(0));
                                      })));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxExponential(ExprGraphLane{g}, g.input(0), g.input(3));
                                      }),
                                      exprGraphOf([](ExprGraph& g) {
                                        return rowSoftmaxSumFloor(ExprGraphLane{g}, g.input(0));
                                      })));
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(1); }),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); })));
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    const ExprGraphLane lane{g};
    // Native materializes TWO intermediate storage-typed arrays before the
    // final subtract (generic/nn/logSoftmax.cpp:62-93): `s` is literally
    // `gradI` after the separate helpers::softmax(input, gradI, dim) call
    // (gradI's own buffer is storage dtype T, e.g. HALF/BFLOAT16 -- a real
    // store, not an accumulator-precision expression), and `sumGradOj` is
    // gradO->reduceAlongDimension(Sum, &dim, true)'s own T-typed output
    // array. Only THEN does `product = gradI * sumGradOj` (storage-rounded
    // again by that NDArray multiply) feed the final `gradO - product`.
    // Rounding only the product (as this epilogue did before) skips the two
    // earlier narrows; for FLOAT32/DOUBLE rows accumulatorType == storageType
    // so the missing rounds were no-ops, which is why only HALF/BFLOAT16
    // diverged from native.
    Expr s = storageRound(
        rowSoftmaxProbability(lane, rowSoftmaxExponential(lane, g.input(0), g.input(1)), g.input(2)));
    Expr sumGradOj = storageRound(g.input(3));
    return g.input(4) - storageRound(s * sumGradOj);
  });
  return program;
}

// batchnorm_bp (generic/nn/batchnorm.cpp's CUSTOM_OP_IMPL(batchnorm_bp), read
// in full before authoring this -- the whole backward body is plain
// NDArray broadcast/reduce calls with no helpers::* kernel, so CPU and CUDA
// run the identical op body; there is no backend disagreement to report).
//
// n = numParams - 1 (the extra, always-last parameter is gradOut) is
// forward batchnorm's own {2,3,4} gain/offset-dependent parameter count;
// gradOut's own parameter index is n, so streams = numParams + 1 lets a
// pass's map address it positionally at INPUT(numParams).
//
// Three REDUCE passes (forward batchnorm needs none -- mean/variance are
// supplied, not recomputed) fold, over the SAME normalized axes forward
// batchnorm's epilogue broadcasts parameters along:
//   r0 = -sum_excludedAxes(x - mean) / N                      ("dvdm")
//   r1 =  sum_excludedAxes(gradOut)                           (raw, == dLdB)
//   r2 =  sum_excludedAxes((x - mean) * gradOut)               (raw)
// matching native's own three separate reduceAlongDimension(Sum, ...) calls,
// each on its own separately-materialized array (mapMaterialized = true for
// passes 0 and 2, whose maps are themselves separate elementwise ops in
// native, not fused into the reduce).
//
// The epilogue (dLdI) and the two conditional parameter-gradient terms
// (dLdGamma, dLdBeta) replay native's remaining lines in order:
//   stdInv = sqrt(1 / (variance + eps))      -- reciprocal BEFORE sqrt,
//     the OPPOSITE evaluation order from forward batchnorm's own sqrt-then-
//     reciprocal two lines above (KernelSpecOpTable.cpp's "batchnorm" row).
//     Each row replays only its OWN native op's order; this asymmetry is
//     forward/backward-native, not a CPU/CUDA one, and is intentionally
//     preserved rather than "fixed" into agreement.
//   dLdB    = r1                                     (applyOffset only)
//   termA   = (gradOut - storageRound(r1 * Ninv)) * stdInv
//   dLdG    = storageRound(r2 * stdInv)               (applyScale only)
//   dfdv    = storageRound(dLdG_raw * stdInv * stdInv) * (-Ninv)
//   dLdI    = termA + (x - mean + r0) * dfdv, then * gamma if applyScale
// Ninv = 1 / N is injected as scalarParam(3) (NormContract.cpp's
// SUPPLIED_MOMENTS decode, suppliedMomentsExtraParams > 0 only) in DOUBLE,
// the precision native computes it in before each NDArray multiply rounds it
// into T.
//
// dLdMean and dLdVariance (paramOutputs 0 and 1, always present) are the
// constant 0: native's own body computes real values into their buffers as
// scratch space (dvdm, g_sum) during the calculation, then explicitly zeros
// both (`*dLdM = 0; *dLdV = 0;`) immediately before returning -- they are
// never real gradients.
NormProgram batchnormBpProgram(int numParams) {
  NormProgram program;
  const int n = numParams - 1;
  program.streams = numParams + 1;
  const int gradOutInput = numParams;  // INPUT(numParams) in every pass map

  // Pass 0: dvdm = -sum(x - mean) / N.
  program.passes.push_back(reducePass(
      ReduceMonoid::SUM, 0.0,
      exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0) - g.input(1)); }),
      exprGraphOf([](ExprGraph& g) { return storageRound(storageRound(g.input(0)) * (g.c(-1.0) / g.input(1))); }),
      /*mapMaterialized=*/true));
  // Pass 1: raw gSum = sum(gradOut) (== dLdB unscaled).
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([gradOutInput](ExprGraph& g) { return g.input(gradOutInput); }),
                                      exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0)); })));
  // Pass 2: raw vSum = sum((x - mean) * gradOut).
  program.passes.push_back(reducePass(
      ReduceMonoid::SUM, 0.0,
      exprGraphOf([gradOutInput](ExprGraph& g) {
        return storageRound(storageRound(g.input(0) - g.input(1)) * g.input(gradOutInput));
      }),
      exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0)); }), /*mapMaterialized=*/true));

  program.epilogue = exprGraphOf([n](ExprGraph& g) {
    Expr x = g.input(0);
    Expr dvdm = g.input(1);
    Expr gSumRaw = g.input(2);
    Expr vSumRaw = g.input(3);
    Expr mean = g.input(4);
    Expr variance = g.input(5);
    Expr gradOut = g.input(4 + n);
    Expr eps = g.scalarParam(0);
    Expr gainFlag = g.scalarParam(1);
    Expr Ninv = g.scalarParam(3);
    Expr stdInv = storageRound(sqrt(storageRound(g.c(1.0) / storageRound(variance + eps))));
    Expr termA = storageRound(storageRound(gradOut - storageRound(gSumRaw * Ninv)) * stdInv);
    Expr vSumTimesStdInv = storageRound(vSumRaw * stdInv);
    Expr stdInvSq = storageRound(stdInv * stdInv);
    Expr dfdv = storageRound(storageRound(vSumTimesStdInv * stdInvSq) * (g.c(0.0) - Ninv));
    Expr xMinusMean = storageRound(x - mean);
    Expr xmmPlusDvdm = storageRound(xMinusMean + dvdm);
    Expr xmmTimesDfdv = storageRound(xmmPlusDvdm * dfdv);
    Expr preScale = storageRound(termA + xmmTimesDfdv);
    if (n > 2) {
      Expr gamma = g.input(6);
      return select(truthy(gainFlag), storageRound(preScale * gamma), preScale);
    }
    return preScale;
  });

  auto zero = exprGraphOf([](ExprGraph& g) { return g.c(0.0); });
  program.paramOutputs.push_back({0, zero});  // dLdMean, always 0.
  program.paramOutputs.push_back({1, zero});  // dLdVariance, always 0.
  if (n == 3) {
    // Exactly one of applyScale/applyOffset is set when n == 3 (n = 2 +
    // gain + offset); select on gainFlag picks the matching formula, the
    // same runtime-flag trick forward batchnorm's own epilogue uses for its
    // shared gamma/beta slot (KernelSpecOpTable.cpp's "batchnorm" row).
    auto combined = exprGraphOf([](ExprGraph& g) {
      Expr vSumRaw = g.input(3);
      Expr variance = g.input(5);
      Expr eps = g.scalarParam(0);
      Expr gainFlag = g.scalarParam(1);
      Expr gSumRaw = g.input(2);
      Expr stdInv = storageRound(sqrt(storageRound(g.c(1.0) / storageRound(variance + eps))));
      return select(truthy(gainFlag), storageRound(vSumRaw * stdInv), gSumRaw);
    });
    // Per-slice: the term reads the channel's passes, never the element (NormParamOutput::perSlice).
    NormParamOutput combinedOutput{2, combined};
    combinedOutput.perSlice = true;
    program.paramOutputs.push_back(combinedOutput);
  } else if (n == 4) {
    auto dLdG = exprGraphOf([](ExprGraph& g) {
      Expr vSumRaw = g.input(3);
      Expr variance = g.input(5);
      Expr eps = g.scalarParam(0);
      Expr stdInv = storageRound(sqrt(storageRound(g.c(1.0) / storageRound(variance + eps))));
      return storageRound(vSumRaw * stdInv);
    });
    auto dLdB = exprGraphOf([](ExprGraph& g) { return g.input(2); });
    // Per-slice: both terms read the channel's passes, never the element (NormParamOutput::perSlice).
    NormParamOutput dLdGOutput{2, dLdG};
    dLdGOutput.perSlice = true;
    NormParamOutput dLdBOutput{3, dLdB};
    dLdBOutput.perSlice = true;
    program.paramOutputs.push_back(dLdGOutput);
    program.paramOutputs.push_back(dLdBOutput);
  }
  return program;
}

// adjust_contrast / adjust_contrast_v2 (adjust_contrast.cpp): one SUM-then-
// mean pass over the normalized axes (c.axes, set per-expansion in
// describeNormContractCore -- every axis but the channel axis for v1,
// {rank - 3, rank - 2} for v2), then the epilogue's (x - mean) * factor +
// mean, native's own exact association (adjust_contrast.cpp:65-72,132-138):
// three separately rounded steps, never a fused multiply-add. `factor` is
// parameter 0 when wired as an input (numParams == 1, param()'s
// kNormScalarParam kind in describeNormContractCore); otherwise it is the
// describeNormContractCore-resolved T argument, carried in c.scalars[0] and
// read here through the same per-pass scalarParam slot epsilon uses
// elsewhere in this file. v2's accumulatorType is unconditionally overridden
// to DOUBLE after this program resolves (describeNormContractCore, below
// the gamma-DOUBLE check) -- the two expansions share this one program
// because that override, like c.axes, is a contract-level detail the
// epilogue's own shape never encodes.
NormProgram adjustContrastProgram(int numParams) {
  NormProgram program;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                                      exprGraphOf(layerNormMeanFinalize)));
  program.epilogue = exprGraphOf([numParams](ExprGraph& g) {
    Expr x = g.input(0);
    Expr mean = storageRound(g.input(1));
    Expr factor = storageRound(numParams > 0 ? g.input(2) : g.scalarParam(0));
    Expr centered = x - mean;
    Expr scaled = storageRound(centered) * factor;
    Expr result = storageRound(scaled) + mean;
    // Native executes these in separate NDArray kernels, even when storage
    // and compute are both FLOAT32: no lane may contract across a boundary.
    g.setNodePolicy(centered, DataType::UNKNOWN, true);
    g.setNodePolicy(scaled, DataType::UNKNOWN, true);
    g.setNodePolicy(result, DataType::UNKNOWN, true);
    return result;
  });
  return program;
}

// lrn (helpers/cpu/lrn.cpp's lrnFunctor_, helpers/cuda/lrn.cu's lrnKernel), along
// the last axis:  y_j = x_j / (bias + alpha * S_j) ^ beta,  S_j the sum of
// x_s * x_s over the window [j - depthBefore, j + depthAfter] clipped to the axis.
// Native stores every square (squaresOf[s] = v * v, ONE rounding in the accumulator
// type AccT = simdOps::AggregateType) and adds them to a window that starts at 0, in
// ascending s -- sequentially, by one thread, never merged across threads. That is
// a WINDOWED program (NormProgram::windowed): the one pass folds each position's
// own window, so the pass states exactly the per-position fold and nothing about a
// block tree. mapMaterialized keeps `acc + x * x` two roundings on a lane that
// would contract it (native is built with contraction off). The scalars are
// bias, alpha, beta (scalarParam 0..2), rounded to AccT as native's
// static_cast<AccT>. f = tbias + talpha * window is two separately rounded steps
// (materializedSum states the boundary, as rmsNormBpProgram does), and the power is
// native's sd_pow<AccT, AccT, AccT>, a transcendental the central TranscendentalUlp
// bounds.
NormProgram lrnProgram() {
  NormProgram program;
  program.windowed = true;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); }), true));
  // INPUT(0) = x_j, INPUT(1) = S_j.
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    const Expr f = materializedSum(g.scalarParam(0), g.scalarParam(1) * g.input(1));
    return g.input(0) / pow(f, g.scalarParam(2));
  });
  return program;
}

// lrn_bp (helpers/cpu/lrn.cpp's lrnBP_, helpers/cuda/lrn.cu's lrnBPKernel): the
// vector-Jacobian product of lrn for the upstream gradient g,
//   dx_j = g_j * f_j^-beta - 2 * alpha * beta * x_j * sum_{i in M(j)} t_i,
//   f_i = bias + alpha * S_i,  t_i = g_i * (x_i * f_i^(-beta-1)),
//   M(j) = [j - depthAfter, j + depthBefore] clipped, the window mirrored.
// Native pass 1 sums the squares over each own window (S_j, as lrn) and keeps, per
// position, scaledG_j = g_j * f_j^-beta and t_j; pass 2 sums t over the MIRRORED
// window in ascending order (a running add-enter/subtract-leave window would keep a
// non-finite term after it leaves) and writes dx_j. scaledG_j is its own pow, never
// g_j * f_j^(-beta-1) * f_j, and t_j multiplies x_j * f_j^(-beta-1) first: both the
// native orders, kept so an overflowing x^2 gives 0 and not inf * 0.
//   pass 0           SUM of x * x over the own window            -> S_j
//   stagedTerm       INPUT(0) = x_j, INPUT(1) = S_j, INPUT(2) = g_j -> t_j (kept)
//   pass 1 (staged)  SUM of t over the mirrored window            -> sum t
//   epilogue         INPUT(0) = x_j, INPUT(1) = S_j, INPUT(2) = sum t, INPUT(3) = g_j
// scaledG_j is recomputed in the epilogue from S_j: the same pow of the same f,
// the same value native stored. twoAlphaBeta = 2 * alpha * beta is native's
// static_cast<AccT>(2) * talpha * tbeta, a left-to-right product. dx_j is a sum of
// scaledG_j and one product, so materializedSum states its boundary.
NormProgram lrnBpProgram() {
  NormProgram program;
  program.windowed = true;
  program.stagedPass = 1;
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0,
                                      exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); }), true));
  program.stagedTerm = exprGraphOf([](ExprGraph& g) {
    const Expr f = materializedSum(g.scalarParam(0), g.scalarParam(1) * g.input(1));
    const Expr fPow = pow(f, -g.scalarParam(2) - 1.0);
    return g.input(2) * (g.input(0) * fPow);
  });
  program.passes.push_back(reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([](ExprGraph& g) { return g.input(0); }),
                                      exprGraphOf([](ExprGraph& g) { return g.input(0); })));
  program.epilogue = exprGraphOf([](ExprGraph& g) {
    const Expr f = materializedSum(g.scalarParam(0), g.scalarParam(1) * g.input(1));
    const Expr scaledG = g.input(3) * pow(f, -g.scalarParam(2));
    const Expr twoAlphaBeta = (2.0 * g.scalarParam(1)) * g.scalarParam(2);
    return materializedSum(scaledG, -((twoAlphaBeta * g.input(0)) * g.input(2)));
  });
  return program;
}

namespace {

// DistillationKlTemplates.h's lane over program graphs: ExprGraphLane's primitives, and sdLog the
// natural-log node log_softmax's logarithm is (sd::math::sd_log in the scalar lanes).
struct DistillationGraphLane : ExprGraphLane {
  Expr sdLog(Expr x) const { return logarithm(x); }
};

// The hard label as native reads it (`labels->e<LongType>(row)`): truncated toward zero.
Expr distillationTruncatedLabel(const DistillationGraphLane& l, Expr label) {
  return l.select(l.greaterOrEqual(label, l.constant(0.0)), floor(label), ceil(label));
}

// The label is valid when its truncation lies in [0, classes) -- the contract's scalar 4 -- and a NaN label is not.
Expr distillationValidLabel(const DistillationGraphLane& l, ExprGraph& g, Expr label) {
  const Expr t = distillationTruncatedLabel(l, label);
  return l.logicalAnd(l.greaterOrEqual(t, l.constant(0.0)), l.lessThan(t, g.scalarParam(4)));
}

}  // namespace

// distillation_kl_loss (helpers/cpu/distillation_kl_loss.cpp, helpers/cuda/distillation_kl_loss.cu's
// kdRowStatsKernel + kdLossKernel), each row's statistics in AccT. Scalars (the contract's):
// 0 the temperature T, 1 alpha * T * T, 2 1 - alpha, 3 the row count, 4 the class count. Streams:
// 0 the student's element, 1 the teacher's. Pass q reads the earlier passes as INPUT(2 + r):
//   0 student max      MAX over the tempered logit z = x / T                     (finalize: itself)
//   1 student lse      SUM of the partition term, finalized to its log
//   2 teacher max, 3 teacher lse   the same over the teacher
//   4 row KL           SUM of KL(teacher || student)'s term, pt * (lpt - lps), 0 where pt is 0
//   5 hard max         MAX over the raw student logit (T = 1: z = x / 1 = x exactly)
//   6 hard lse         SUM of the partition term at T = 1, finalized to its log
//   7 row CE           the GATHERED row term (NormProgram::gatherParam): the cross-entropy term
//                      -log_softmax(x)[label] at the row's label, 0 for an invalid label
// The per-row statistics' order is DistillationRowStat's (the layout CUDA's KD_STATS and Vulkan's
// kGeneralKdStats keep); the hard-label statistics (5-7) exist only when the labels are wired
// (numParams == 2: alpha < 1). The label is valid when it truncates toward zero into
// [0, classes), the read native's `e<LongType>()` makes, and a NaN label is invalid. The program
// stores no element: the rows fold sums statistic 4 (and 7) across rows and distillationLossOf
// combines the sums.
//
// distillationRowPasses is the one statement of statistics 0-6: the loss (distillationProgram) folds them across the
// rows and its gradient (distillationBackwardProgram) reads them back at every element, so neither restates a pass.
// It sets the two streams (the student's element, the teacher's) and appends the passes in DistillationRowStat order.
static void distillationRowPasses(NormProgram& program, bool ce) {
  const int streams = 2;
  program.streams = streams;
  const auto lane = [](ExprGraph& g) { return DistillationGraphLane{ExprGraphLane{g}}; };
  // The tempered logit of stream `s`.
  const auto tempered = [lane](ExprGraph& g, int s) {
    return distillationTemperedLogit(lane(g), g.input(s), g.scalarParam(0));
  };
  const auto stat = [streams](ExprGraph& g, int q) { return g.input(streams + q); };
  const auto maxPass = [](const std::function<Expr(ExprGraph&)>& logit) {
    return reducePass(ReduceMonoid::MAX, -kInf, exprGraphOf([logit](ExprGraph& g) {
                        return rowSoftmaxMaxCandidate(DistillationGraphLane{ExprGraphLane{g}}, logit(g));
                      }),
                      exprGraphOf([](ExprGraph& g) { return g.input(0); }));
  };
  const auto lsePass = [stat](const std::function<Expr(ExprGraph&)>& logit, int maxStat) {
    return reducePass(ReduceMonoid::SUM, 0.0, exprGraphOf([logit, maxStat, stat](ExprGraph& g) {
                        return distillationPartitionTerm(DistillationGraphLane{ExprGraphLane{g}}, logit(g),
                                                         stat(g, maxStat));
                      }),
                      exprGraphOf([](ExprGraph& g) {
                        return distillationLogPartition(DistillationGraphLane{ExprGraphLane{g}}, g.input(0));
                      }));
  };
  const std::function<Expr(ExprGraph&)> student = [tempered](ExprGraph& g) { return tempered(g, 0); };
  const std::function<Expr(ExprGraph&)> teacher = [tempered](ExprGraph& g) { return tempered(g, 1); };
  program.passes.push_back(maxPass(student));
  program.passes.push_back(lsePass(student, 0));
  program.passes.push_back(maxPass(teacher));
  program.passes.push_back(lsePass(teacher, 2));
  program.passes.push_back(reducePass(
      ReduceMonoid::SUM, 0.0, exprGraphOf([tempered, stat](ExprGraph& g) {
        const DistillationGraphLane l{ExprGraphLane{g}};
        const Expr tz = tempered(g, 1);
        const Expr pt = distillationProbability(l, tz, stat(g, 2), stat(g, 3));
        const Expr lpt = distillationLogProbability(l, tz, stat(g, 2), stat(g, 3));
        const Expr lps = distillationLogProbability(l, tempered(g, 0), stat(g, 0), stat(g, 1));
        return distillationKlTerm(l, pt, lpt, lps);
      }),
      exprGraphOf([](ExprGraph& g) { return g.input(0); }), true));
  if (!ce) return;
  const std::function<Expr(ExprGraph&)> raw = [](ExprGraph& g) { return g.input(0); };
  program.passes.push_back(maxPass(raw));
  program.passes.push_back(lsePass(raw, 5));
}

// The loss's program: the rows fold of statistic 4 (the row KL) and, with the labels, of statistic 7 (the gathered
// row term); numParams is 1 (the teacher) or 2 (the teacher and the labels).
NormProgram distillationProgram(int numParams) {
  NormProgram program;
  if (numParams < 1 || numParams > 2) {
    program.error = "distillation_kl_loss folds the teacher logits and, optionally, the labels";
    return program;
  }
  const bool ce = numParams == 2;
  distillationRowPasses(program, ce);
  program.rowFolds = {4};
  if (ce) {
    // The label as the native read makes it: truncated toward zero, valid inside [0, classes).
    const auto truncatedLabel = distillationTruncatedLabel;
    const auto validLabel = distillationValidLabel;
    program.gatherParam = 1;
    // The class to read: the truncated label, class 0 (any in-range read, its term discarded) for an
    // invalid one.
    program.gatherIndex = exprGraphOf([truncatedLabel, validLabel](ExprGraph& g) {
      const DistillationGraphLane l{ExprGraphLane{g}};
      const Expr label = g.input(0);
      return l.select(validLabel(l, g, label), truncatedLabel(l, label), l.constant(0.0));
    });
    // INPUT(0) = the label, INPUT(1) = the student's logit at the label's class, INPUT(2 + q) = pass q.
    program.gatherTerm = exprGraphOf([validLabel](ExprGraph& g) {
      const DistillationGraphLane l{ExprGraphLane{g}};
      return distillationCrossEntropyTerm(l, validLabel(l, g, g.input(0)),
                                          distillationLogProbability(l, g.input(1), g.input(2 + 5), g.input(2 + 6)));
    });
    program.rowFolds.push_back(static_cast<int>(program.passes.size()));
  }
  program.rowsEpilogue = exprGraphOf([ce](ExprGraph& g) {
    const DistillationGraphLane l{ExprGraphLane{g}};
    return distillationLossOf(l, g.input(0), ce ? g.input(1) : l.constant(0.0), g.scalarParam(3), g.scalarParam(1),
                              g.scalarParam(2));
  });
  return program;
}

// distillation_kl_loss_grad (helpers/cpu/distillation_kl_loss.cpp's distillationKLLossBpImpl,
// helpers/cuda/distillation_kl_loss.cu's kdRowStatsKernel + kdGradKernel): the loss's own per-row statistics
// (distillationRowPasses), read back at every element. Scalars (the contract's): 0 the temperature T, 1 alpha * T,
// 2 1 - alpha, 3 1 / rows (the host's double reciprocal, the native's `lane.constant(1.0 / rows)`), 4 the class
// count. With P passes (5, or 7 with the labels) the epilogue's and the teacher gradient's inputs are INPUT(0) the
// student's logit, INPUT(1 + q) pass q, INPUT(1 + P) the teacher's logit and, with the labels, INPUT(2 + P) the
// label and INPUT(3 + P) the element's class (NormProgram::positionInput):
//   epilogue      the student's gradient, (alpha * T * (ps - pt) + ceGrad) / rows -- ps and pt the tempered softmaxes,
//                 ceGrad the hard-label term (1 - alpha) * (softmax(x) - [class == label]) for a valid label and 0
//                 otherwise (distillationStudentGradientOf, distillationCrossEntropyGradientOf)
//   parameter 0   the teacher's gradient, alpha * T * pt * ((lpt - lps) - rowKl) / rows and 0 where pt is 0
//                 (distillationTeacherGradientOf), stored as it is (NormParamOutput::direct)
// The label decodes as the loss's does (distillationTruncatedLabel / distillationValidLabel), and with no labels the
// hard-label term is the constant 0 native adds (`select(false, ..., 0)`).
NormProgram distillationBackwardProgram(int numParams) {
  NormProgram program;
  if (numParams < 1 || numParams > 2) {
    program.error = "distillation_kl_loss_grad reads the teacher logits and, optionally, the labels";
    return program;
  }
  const bool ce = numParams == 2;
  distillationRowPasses(program, ce);
  program.positionInput = ce;
  const int passes = static_cast<int>(program.passes.size());
  const int teacherInput = 1 + passes;
  const int labelInput = 2 + passes;
  const int positionInput = 1 + passes + numParams;
  const auto stat = [](ExprGraph& g, int q) { return g.input(1 + q); };
  const auto studentLogit = [](ExprGraph& g) {
    return distillationTemperedLogit(DistillationGraphLane{ExprGraphLane{g}}, g.input(0), g.scalarParam(0));
  };
  const auto teacherLogit = [teacherInput](ExprGraph& g) {
    return distillationTemperedLogit(DistillationGraphLane{ExprGraphLane{g}}, g.input(teacherInput),
                                     g.scalarParam(0));
  };
  program.epilogue = exprGraphOf([ce, labelInput, positionInput, stat, studentLogit, teacherLogit](ExprGraph& g) {
    const DistillationGraphLane l{ExprGraphLane{g}};
    const Expr ps = distillationProbability(l, studentLogit(g), stat(g, 0), stat(g, 1));
    const Expr pt = distillationProbability(l, teacherLogit(g), stat(g, 2), stat(g, 3));
    Expr crossEntropy = l.constant(0.0);
    if (ce) {
      const Expr label = g.input(labelInput);
      // The hard distribution is the raw student logit's (T = 1: z = x / 1 = x exactly), statistics 5 and 6.
      crossEntropy = distillationCrossEntropyGradientOf(
          l, distillationValidLabel(l, g, label), distillationProbability(l, g.input(0), stat(g, 5), stat(g, 6)),
          l.equal(g.input(positionInput), distillationTruncatedLabel(l, label)), g.scalarParam(2));
    }
    return distillationStudentGradientOf(l, ps, pt, crossEntropy, g.scalarParam(1), g.scalarParam(3));
  });
  NormParamOutput teacherGradient;
  teacherGradient.like = 0;
  teacherGradient.direct = true;
  teacherGradient.term = exprGraphOf([stat, studentLogit, teacherLogit](ExprGraph& g) {
    const DistillationGraphLane l{ExprGraphLane{g}};
    const Expr tz = teacherLogit(g);
    const Expr pt = distillationProbability(l, tz, stat(g, 2), stat(g, 3));
    const Expr lpt = distillationLogProbability(l, tz, stat(g, 2), stat(g, 3));
    const Expr lps = distillationLogProbability(l, studentLogit(g), stat(g, 0), stat(g, 1));
    return distillationTeacherGradientOf(l, pt, lpt, lps, stat(g, 4), g.scalarParam(1), g.scalarParam(3));
  });
  program.paramOutputs.push_back(std::move(teacherGradient));
  return program;
}

int normExpansionMinParams(NormExpansion e) {
  switch (e) {
    case NormExpansion::NONE:
    case NormExpansion::SOFTMAX:
    case NormExpansion::LOG_SOFTMAX:
    case NormExpansion::L2_NORMALIZE:
    case NormExpansion::LRN:
    case NormExpansion::RMS_NORM:
    case NormExpansion::FUSED_LAYER_NORM:
    case NormExpansion::ADJUST_CONTRAST:
    case NormExpansion::ADJUST_CONTRAST_V2: return 0;
    case NormExpansion::LAYER_NORM:
    case NormExpansion::LRN_BP:
    case NormExpansion::DISTILLATION_KL:
    case NormExpansion::DISTILLATION_KL_BP: return 1;
    case NormExpansion::SKIP_RMS_NORM:
    case NormExpansion::LAYER_NORM_BP:
    case NormExpansion::FUSED_LAYER_NORM_BP: return 2;
  }
  return 0;
}

int normExpansionMaxParams(NormExpansion e) {
  switch (e) {
    case NormExpansion::NONE:
    case NormExpansion::SOFTMAX:
    case NormExpansion::LOG_SOFTMAX:
    case NormExpansion::L2_NORMALIZE:
    case NormExpansion::LRN: return 0;
    case NormExpansion::LAYER_NORM:
    case NormExpansion::FUSED_LAYER_NORM:
    case NormExpansion::DISTILLATION_KL:
    case NormExpansion::DISTILLATION_KL_BP: return 2;
    case NormExpansion::LRN_BP:
    case NormExpansion::RMS_NORM:
    case NormExpansion::ADJUST_CONTRAST:
    case NormExpansion::ADJUST_CONTRAST_V2: return 1;
    case NormExpansion::SKIP_RMS_NORM:
    case NormExpansion::LAYER_NORM_BP:
    case NormExpansion::FUSED_LAYER_NORM_BP: return 3;
  }
  return 0;
}

NormProgram normProgramOf(const KernelSpec& row, int numParams) {
  NormProgram program;
  if (row.normAuthored.present()) {
    if (row.normAuthored.suppliedMoments
            ? (numParams < 2 || numParams > 4 + row.normAuthored.suppliedMomentsExtraParams)
            : (numParams != row.normAuthored.numParams &&
               !(row.normAuthored.storesParamGradients && numParams == row.normAuthored.numParams + 1))) {
      program.error = row.name + " takes " + std::to_string(row.normAuthored.numParams) + " parameter operand(s)";
      return program;
    }
    if (row.normAuthored.build == &sideLoadedNormProgramSentinel) {
      return resolveSideLoadedNormProgram(row, numParams);
    }
    return row.normAuthored.build(numParams);
  }
  if (row.normExpansion == NormExpansion::NONE) {
    program.error = row.name + " has no norm expansion";
    return program;
  }
  if (numParams < normExpansionMinParams(row.normExpansion) || numParams > normExpansionMaxParams(row.normExpansion)) {
    program.error = row.name + " takes no " + std::to_string(numParams) + " parameter operands";
    return program;
  }
  switch (row.normExpansion) {
    case NormExpansion::NONE: break;
    case NormExpansion::SOFTMAX: return softmaxProgram();
    case NormExpansion::LOG_SOFTMAX: return logSoftmaxProgram();
    case NormExpansion::LAYER_NORM: return layerNormProgram(numParams);
    case NormExpansion::FUSED_LAYER_NORM: return fusedLayerNormProgram(numParams);
    case NormExpansion::RMS_NORM: return rmsNormProgram(numParams);
    case NormExpansion::L2_NORMALIZE: return l2NormalizeProgram();
    // lrn and lrn_bp are WINDOWED programs (NormProgram::windowed): each pass
    // folds a position's own window of the normalized axis, not the whole slice
    // a ReducePass folds on its own. The window's extent is the contract's
    // (NormContract::windowBefore/After, decoded from the op's iArgs), never
    // this function's. The vendor LOCAL_RESPONSE projection
    // (projectLocalResponseRegion) still reads the contract's args alone, so it
    // does not depend on these programs.
    case NormExpansion::LRN: return lrnProgram();
    // lrn_bp: gradO is the contract's one elementwise parameter.
    case NormExpansion::LRN_BP: return lrnBpProgram();
    // distillation_kl_loss: the row-statistics program (NormProgram::rowFolds); numParams is the
    // teacher, plus the labels when the hard-label term applies.
    case NormExpansion::DISTILLATION_KL: return distillationProgram(numParams);
    // distillation_kl_loss_grad: the same statistics read back at every element (the student's gradient is
    // the epilogue, the teacher's the one parameter gradient).
    case NormExpansion::DISTILLATION_KL_BP: return distillationBackwardProgram(numParams);
    case NormExpansion::SKIP_RMS_NORM: return skipRmsNormProgram(numParams);
    case NormExpansion::LAYER_NORM_BP: return layerNormBpProgram(numParams);
    case NormExpansion::FUSED_LAYER_NORM_BP: return fusedLayerNormBpProgram(numParams);
    case NormExpansion::ADJUST_CONTRAST:
    case NormExpansion::ADJUST_CONTRAST_V2: return adjustContrastProgram(numParams);
  }
  program.error = row.name + " has an unknown norm expansion";
  return program;
}

std::vector<LongType> normParamAligned(const NormContract& contract, int k) {
  const NormParam& param = contract.params.at(static_cast<size_t>(k));
  // An operand of the input's LENGTH in another shape (kNormFlatParam: distillation_kl_loss's teacher logits) pairs
  // with the input's elements one to one by C-order linear index, so it aligns as the input's own shape whatever
  // its stored one -- its gradient sums one term per element, never along a broadcast axis.
  if (param.axis == kNormFlatParam) return contract.inputShape;
  // A per-row operand (kNormRowParam: the labels) holds one value per row, the input's shape with each normalized
  // axis collapsed to 1; it is read at the row's linear index (normParameterCoordinates), never realigned.
  if (param.axis == kNormRowParam) {
    std::vector<LongType> rows = contract.inputShape;
    for (const int axis : contract.axes) rows.at(static_cast<size_t>(axis)) = 1;
    return rows;
  }
  if (param.axis == kNormScalarParam) return std::vector<LongType>(contract.inputShape.size(), 1);
  if (param.shape.size() == contract.inputShape.size()) return param.shape;
  if (param.elementwise()) return contract.inputShape;
  std::vector<LongType> aligned(contract.inputShape.size(), 1);
  aligned.at(static_cast<size_t>(param.axis)) = contract.inputShape[static_cast<size_t>(param.axis)];
  return aligned;
}

std::vector<LongType> normParamRealignment(const NormContract& contract, int k) {
  const NormParam& param = contract.params.at(static_cast<size_t>(k));
  const std::vector<LongType> stored =
      (param.axis == kNormScalarParam || param.axis == kNormRowParam || param.axis == kNormFlatParam) ? param.shape
      : !param.shape.empty() ? param.shape
      : param.elementwise() ? contract.inputShape
                            : std::vector<LongType>{contract.inputShape[static_cast<size_t>(param.axis)]};
  const size_t rank = contract.inputShape.size();
  std::vector<LongType> numpy(rank - std::min(stored.size(), rank), 1);
  numpy.insert(numpy.end(), stored.begin(), stored.end());
  const std::vector<LongType> aligned = normParamAligned(contract, k);
  return numpy == aligned ? std::vector<LongType>{} : aligned;
}

std::vector<int> normParamSumAxes(const NormContract& contract, int k) {
  return kernelExprBroadcastAxes(normParamAligned(contract, k), contract.inputShape);
}

LongType normParamSumCount(const NormContract& contract, int k) {
  LongType input = 1, param = 1;
  for (LongType d : contract.inputShape) input *= d;
  for (LongType d : normParamAligned(contract, k)) param *= d;
  return param == 0 ? 0 : input / param;
}

LongType normParamOutputSumCount(const NormContract& contract, const NormParamOutput& output) {
  const LongType count = normParamSumCount(contract, output.like);
  return output.perSlice && count > 0 ? 1 : count;
}

// Mirrors how each op reads its arguments (NormArgConvention's comments; the
// native ops: generic/transforms/softmax.cpp, generic/nn/layer_norm.cpp,
// generic/nn/batchnorm.cpp, generic/nn/lrn.cpp, llm_norm_moe_ops.cpp's
// l2_normalize, generic/transforms/standardize.cpp).
NormArguments describeNormArguments(NormArgConvention convention, const std::string& opName, int rank,
                                    const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                    const bool* bArgs, int numBArgs, const std::vector<LongType>* axisOperand) {
  NormArguments a;
  a.convention = convention;
  auto reject = [&a](std::string why) {
    a.reason = std::move(why);
    return a;
  };
  if (!iArgs) numIArgs = 0;
  if (!tArgs) numTArgs = 0;
  if (!bArgs) numBArgs = 0;
  if (convention == NormArgConvention::NONE)
    return reject((opName.empty() ? std::string("the op") : opName) + " has no normalization argument convention");
  if (rank < 1) return reject("a normalization of a scalar");
  // Negative axes wrap; every axis lands in [0, rank); ascending, repeats
  // collapsed.
  auto collectAxes = [&](const std::vector<LongType>& values) -> std::string {
    for (LongType value : values) {
      LongType axis = value < 0 ? value + rank : value;
      if (axis < 0 || axis >= rank) return "axis " + std::to_string(value) + " is out of range";
      a.axes.push_back(static_cast<int>(axis));
    }
    std::sort(a.axes.begin(), a.axes.end());
    a.axes.erase(std::unique(a.axes.begin(), a.axes.end()), a.axes.end());
    return "";
  };
  switch (convention) {
    case NormArgConvention::NONE: break;
    case NormArgConvention::SOFTMAX_AXIS: {
      LongType axis = numIArgs > 0 ? static_cast<int>(iArgs[0]) : rank - 1;
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("axis " + std::to_string(axis) + " is out of range");
      a.axes.push_back(static_cast<int>(axis));
      break;
    }
    case NormArgConvention::LAYER_NORM_AXES: {
      if (numIArgs < 1) return reject(opName + " normalizes no axis");
      const std::string why = collectAxes(std::vector<LongType>(iArgs, iArgs + numIArgs));
      if (!why.empty()) return reject(why);
      a.channelsFirst = numBArgs > 0 ? bArgs[0] : true;
      a.channelAxis = a.channelsFirst ? 1 : rank - 1;
      if (a.channelAxis >= rank)
        return reject("the channel axis 1 of an NCHW " + opName + " exceeds rank " + std::to_string(rank));
      a.hasEpsilon = true;
      a.epsilon = 1e-5;
      break;
    }
    case NormArgConvention::SUPPLIED_MOMENTS: {
      if (numIArgs < 2) return reject("supplied moments require gain/offset flags");
      if (numTArgs < 1) return reject("supplied moments require an epsilon argument");
      a.applyScale = iArgs[0] != 0;
      a.applyOffset = iArgs[1] != 0;
      if (numIArgs == 2) a.axes.push_back(rank - 1);
      for (int i = 2; i < numIArgs; ++i) {
        LongType axis = iArgs[i] < 0 ? iArgs[i] + rank : iArgs[i];
        if (axis < 0 || axis >= rank) return reject("feature axis is out of range");
        a.axes.push_back(static_cast<int>(axis));
      }
      std::sort(a.axes.begin(), a.axes.end());
      if (std::adjacent_find(a.axes.begin(), a.axes.end()) != a.axes.end())
        return reject("duplicate supplied-moments feature axes");
      const double eps = tArgs[0];
      if (!std::isfinite(eps) || eps < 0) return reject("epsilon " + std::to_string(eps) + " is not finite and nonnegative");
      a.hasEpsilon = true;
      a.epsilon = eps;
      break;
    }
    case NormArgConvention::LRN_WINDOW: {
      if (numIArgs != 1 && numIArgs != 2)
        return reject(opName + " takes 1 INT arg (depth) or 2 INT args (depthBefore, depthAfter), got " +
                      std::to_string(numIArgs));
      a.lrnDepthBefore = iArgs[0];
      a.lrnDepthAfter = numIArgs > 1 ? iArgs[1] : iArgs[0];
      if (a.lrnDepthBefore < 0 || a.lrnDepthAfter < 0)
        return reject(opName + " half windows must be >= 0, got " + std::to_string(a.lrnDepthBefore) + " and " +
                      std::to_string(a.lrnDepthAfter));
      if (a.lrnDepthBefore > std::numeric_limits<int>::max() || a.lrnDepthAfter > std::numeric_limits<int>::max())
        return reject(opName + " half windows must fit in int");
      if (numTArgs < 3) return reject(opName + " reads bias, alpha and beta from tArgs 0-2, got " +
                                      std::to_string(numTArgs) + " tArgs");
      a.lrnBias = tArgs[0];
      a.lrnAlpha = tArgs[1];
      a.lrnBeta = tArgs[2];
      break;
    }
    case NormArgConvention::L2_NORMALIZE: {
      a.axes.push_back(rank - 1);
      a.hasEpsilon = true;
      a.epsilon = numTArgs > 0 ? tArgs[0] : 1e-12;
      break;
    }
    case NormArgConvention::STANDARDIZE_AXES: {
      const std::vector<LongType> values =
          axisOperand != nullptr ? *axisOperand
          : numIArgs > 0         ? std::vector<LongType>(iArgs, iArgs + numIArgs)
                                 : std::vector<LongType>{};
      if (values.empty()) return reject(opName + " has no axis");
      const std::string why = collectAxes(values);
      if (!why.empty()) return reject(why);
      break;
    }
    case NormArgConvention::ADJUST_CONTRAST_AXES: {
      // adjust_contrast.cpp:60-62: every axis but the last (channel) axis.
      if (rank < 3) return reject(opName + " needs rank at least 3, got " + std::to_string(rank));
      for (int axis = 0; axis < rank - 1; ++axis) a.axes.push_back(axis);
      break;
    }
    case NormArgConvention::ADJUST_CONTRAST_V2_AXES: {
      // adjust_contrast.cpp:95-99,117: reshapes to [batch, H * W, channels]
      // and means over axis 1 -- the original tensor's {rank - 3, rank - 2}.
      if (rank < 3) return reject(opName + " needs rank at least 3, got " + std::to_string(rank));
      a.axes.push_back(rank - 3);
      a.axes.push_back(rank - 2);
      break;
    }
  }
  return a;
}

// Mirrors how each op reads its axes, parameters and epsilon:
//  - softmax / log_softmax: one input; the axis is iArg 0, the last without one;
//  - layer_norm: the iArg axes (negative ones wrap, repeats collapse); gain and
//    the optional bias are rank-1 vectors of the input's type along the channel
//    axis, 1 when bArg 0 (NCHW) is absent or true, else the last; epsilon 1e-5;
//  - fused_layer_norm: the last axis; gain and the optional bias are floating
//    vectors along it, each of its own type; epsilon is tArg 0, 1e-5 without;
//  - rms_norm: the last axis; the optional gamma is a floating vector along it;
//    epsilon is tArg 0, 1e-5f without;
//  - skip_rms_norm: rms_norm's axis and epsilon; the skip has the input's shape
//    and type, gamma is a floating vector along the last axis and the optional
//    bias one of the input's type; a second output, required when bArg 0 is
//    true, holds the residual sum;
//  - layer_norm_bp [x, gain, bias?, gradOut]: layer_norm's axes, channel and
//    epsilon, gradOut of the input's shape and type; outputs dLdx, dLdg
//    [, dLdb];
//  - fused_layer_norm_bp [x, gain, gradOut, bias?]: fused_layer_norm's axis,
//    parameters and epsilon, gradOut of the input's shape and type; outputs
//    gradInput, gradGain [, gradBias].
// Output 0 has the input's shape and type; a parameter gradient has its
// parameter's shape in any floating type.
NormContract describeNormContract(const SlotDescriptor& slot) {
  NormContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  // A descriptor that could not be described (an operand with no recorded shape) lists
  // incomplete operands; nothing is read from it.
  if (!slot.rejection.empty()) return reject(slot.rejection);
  const KernelSpec* row = slotRow(slot);
  if (!row || (row->category != KernelCategory::NORMALIZATION && !normExpansionIsRowStatistics(row->normExpansion)))
    return reject("the op has no NORMALIZATION row");
  const bool authored = row->normAuthored.present();
  if (row->normExpansion == NormExpansion::NONE && !authored) return reject(row->name + " has no norm expansion");
  c.row = row;
  if (slot.legacyFamily != graph::LEGACY_NOT_SET)
    return reject("a legacy family " + std::to_string(slot.legacyFamily) + " invocation is not a normalization");
  const int n = static_cast<int>(slot.inputs.size());
  const int outputs = static_cast<int>(slot.outputs.size());
  const bool skip = row->normExpansion == NormExpansion::SKIP_RMS_NORM;
  const bool gradient = normRowStoresParamGradients(*row);
  if (n < 1 || outputs < 1) return reject("a normalization has a data input and an output");
  if (!gradient && outputs > (skip ? 2 : 1))
    return reject(row->name + " stores no " + std::to_string(outputs) + " outputs");
  // An authored row's data operand is not always input 0 (softmax_bp's input 0
  // is a shape-only, deliberately unwired operand -- NormAuthoredSpec::dataInput
  // names which input actually feeds the prologue/passes/epilogue; every closed
  // NormExpansion row keeps dataInput's implicit default, 0).
  const int dataInputIdx = authored ? row->normAuthored.dataInput : 0;
  if (dataInputIdx < 0 || dataInputIdx >= n) return reject(row->name + " has no data operand at the expected input");
  // Dispatch-local sources: the data operand is input dataInputIdx, output k is source n + k.
  c.dataSrc = dataInputIdx;
  c.outSlot = n;
  std::vector<int> extraSlots;
  for (int k = 1; k < outputs; k++) extraSlots.push_back(n + k);
  if (!gradient && outputs == 2) c.hiddenSlot = extraSlots[0];

  const SlotOperand& data = slot.inputs[static_cast<size_t>(dataInputIdx)];
  const DataType inputType = operandLiveType(data);
  const SlotOperand& out = slot.outputs[0];
  const DataType outputType = operandLiveType(out);

  std::vector<NormExtraOutput> extras;
  for (int k = 1; k < outputs; k++) {
    const SlotOperand& extra = slot.outputs[static_cast<size_t>(k)];
    extras.push_back({operandLiveType(extra), extra.shape});
  }

  // Each parameter operand's resolved type and shape (UNKNOWN / empty when it
  // has none): describeNormContractCore's param() lambda only looks at the ones
  // its row's expansion actually reads, on demand, per case. Parameters follow
  // the data operand at dataInputIdx (0 for every closed-expansion row, so this
  // is numParams = n - 1 for them); any input before dataInputIdx (softmax_bp's
  // shape-only input 0) is not a parameter.
  const int numParams = n - dataInputIdx - 1;
  std::vector<DataType> paramTypes(static_cast<size_t>(numParams), DataType::UNKNOWN);
  std::vector<std::vector<LongType>> paramShapes(static_cast<size_t>(numParams));
  for (int k = 0; k < numParams; k++) {
    const SlotOperand& param = slot.inputs[static_cast<size_t>(dataInputIdx + k + 1)];
    paramTypes[static_cast<size_t>(k)] = operandLiveType(param);
    paramShapes[static_cast<size_t>(k)] = param.shape;
  }

  // The core reads its boolean arguments from a bool array; a descriptor holds them as 0 / 1 bytes.
  std::valarray<bool> boolArgs(slot.bArgs.size());
  for (size_t i = 0; i < slot.bArgs.size(); i++) boolArgs[i] = slot.bArgs[i] != 0;

  NormContract core = describeNormContractCore(
      row, inputType, data.shape, numParams, paramTypes.empty() ? nullptr : paramTypes.data(),
      paramShapes.empty() ? nullptr : paramShapes.data(), slot.iArgs.empty() ? nullptr : slot.iArgs.data(),
      static_cast<int>(slot.iArgs.size()), slot.tArgs.empty() ? nullptr : slot.tArgs.data(),
      static_cast<int>(slot.tArgs.size()), boolArgs.size() == 0 ? nullptr : &boolArgs[0],
      static_cast<int>(boolArgs.size()), outputType, out.shape, extras);
  core.dataSrc = c.dataSrc;
  core.outSlot = c.outSlot;
  core.hiddenSlot = c.hiddenSlot;
  if (gradient) core.paramOutSlots = extraSlots;
  // The core pushes params in increasing paramIdx order (every expansion
  // reads its parameter operands 0, 1, ... in input order), so param i's
  // source is always input dataInputIdx + i + 1.
  for (size_t i = 0; i < core.params.size(); i++)
    core.params[i].src = dataInputIdx + static_cast<int>(i) + 1;
  return core;
}

// Input `input` as a rank-1 parameter along `axis` (kNormElementwiseParam: of
// the input's shape), of the input's type when `sameType`, else any floating
// type. describeNormContract reads its parameter operands the same way.
NormContract describeNormContractCore(const KernelSpec* row, DataType inputType,
                                      const std::vector<LongType>& inputShape, int numParams,
                                      const DataType* paramTypes, const std::vector<LongType>* paramShapes,
                                      const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                      const bool* bArgs, int numBArgs, DataType outputType,
                                      const std::vector<LongType>& outputShape, bool hasHidden,
                                      DataType hiddenType, const std::vector<LongType>& hiddenShape) {
  std::vector<NormExtraOutput> extras;
  if (hasHidden) extras.push_back({hiddenType, hiddenShape});
  return describeNormContractCore(row, inputType, inputShape, numParams, paramTypes, paramShapes, iArgs, numIArgs,
                                  tArgs, numTArgs, bArgs, numBArgs, outputType, outputShape, extras);
}

namespace {

// The elements of a shape (1 for a scalar shape).
LongType normShapeElements(const std::vector<LongType>& shape) {
  LongType elements = 1;
  for (LongType d : shape) elements *= d;
  return elements;
}

// distillation_kl_loss (generic/loss/distillation_kl_loss.cpp): student [N, V] or [B, S, V] (the
// leading dims are the rows, V the classes), teacher of the same length, optional labels of at
// least one entry per row, tArgs temperature (4.0) and alpha (0.5); the output is the scalar loss
// in the student's type. distillation_kl_loss_grad takes the same operands and arguments and stores the
// student's gradient in the student's shape (output 0) and the teacher's in the teacher's (output 1), each in
// any floating type. The labels' hard-label term applies only when alpha < 1: with alpha >= 1
// the labels are never read, so the contract holds the teacher alone and the program the statistics
// without them (NormContract::distillationLabels). The program accumulates in DOUBLE when the
// student or the teacher is DOUBLE and in FLOAT32 otherwise (DoubleOrFloat32AccT).
NormContract describeDistillationContractCore(const KernelSpec* row, DataType studentType,
                                              const std::vector<LongType>& studentShape, int numParams,
                                              const DataType* paramTypes, const std::vector<LongType>* paramShapes,
                                              const double* tArgs, int numTArgs, DataType outputType,
                                              const std::vector<LongType>& outputShape,
                                              const std::vector<NormExtraOutput>& extraOutputs) {
  NormContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  // The loss (DISTILLATION_KL) stores one scalar; its gradient (DISTILLATION_KL_BP) stores the student's gradient
  // as output 0 and the teacher's as the one further output (the parameter gradient).
  const bool gradient = row->normExpansion == NormExpansion::DISTILLATION_KL_BP;
  c.row = row;
  c.inputType = studentType;
  c.inputShape = studentShape;
  if (!gradient) c.outputShape = outputShape;
  c.outputType = outputType;
  if (!normFloating(studentType)) return reject("the student logits are " + DataTypeUtils::asString(studentType));
  const int rank = static_cast<int>(studentShape.size());
  if (rank < 2 || rank > 3)
    return reject(row->name + ": student logits must be rank 2 [N, V] or rank 3 [B, S, V], got rank " +
                  std::to_string(rank));
  const LongType classes = studentShape.back();
  if (classes <= 0) return reject(row->name + ": class dimension must be > 0");
  const LongType elements = normShapeElements(studentShape);
  const LongType rows = elements / classes;
  if (rows <= 0) return reject(row->name + ": no rows to fold");
  if (gradient) {
    if (extraOutputs.size() != 1) return reject(row->name + " stores the student's and the teacher's gradients");
    if (!normFloating(outputType))
      return reject("the student gradient is " + DataTypeUtils::asString(outputType));
    if (outputShape != studentShape) return reject("the student gradient does not have the student logits' shape");
  } else {
    if (!extraOutputs.empty()) return reject(row->name + " stores one output");
    if (outputType != studentType) return reject("the output type differs from the student's");
    if (normShapeElements(outputShape) != 1) return reject("the output is not the scalar loss");
  }
  if (numParams < 1 || numParams > 2 || paramTypes == nullptr || paramShapes == nullptr)
    return reject(row->name + " reads the teacher logits and optionally the labels");
  if (paramTypes[0] == DataType::UNKNOWN) return reject("input 1 has no shape");
  if (!normFloating(paramTypes[0]))
    return reject("input 1 is " + DataTypeUtils::asString(paramTypes[0]) + ", the op reads floating teacher logits");
  const std::vector<LongType>& teacherShape = paramShapes[0];
  if (normShapeElements(teacherShape) != elements)
    return reject("teacher logits length " + std::to_string(normShapeElements(teacherShape)) +
                  " must equal student logits length " + std::to_string(elements));
  NormParam teacher;
  teacher.src = 0;
  teacher.type = paramTypes[0];
  teacher.axis = teacherShape == studentShape ? kNormElementwiseParam : kNormFlatParam;
  teacher.shape = teacherShape;
  c.params.push_back(teacher);
  const double temperature = numTArgs > 0 && tArgs != nullptr ? tArgs[0] : 4.0;
  const double alpha = numTArgs > 1 && tArgs != nullptr ? tArgs[1] : 0.5;
  c.accumulatorType = studentType == DataType::DOUBLE || paramTypes[0] == DataType::DOUBLE ? DataType::DOUBLE
                                                                                          : DataType::FLOAT32;
  // The hard-label term: alpha < 1 and labels wired (the native `ce`).
  if (alpha < 1.0 && numParams >= 2) {
    const DataType labels = paramTypes[1];
    if (labels == DataType::UNKNOWN) return reject("input 2 has no shape");
    if (!normFloating(labels) && !DataTypeUtils::isZ(labels))
      return reject("input 2 is " + DataTypeUtils::asString(labels) + ", the op reads integer or floating labels");
    // A floating label WIDER than the accumulator cannot be truncated exactly: native reads the label
    // in its own storage (`labels->e<LongType>(row)`, CUDA kdLabelKernel) and truncates that value
    // toward zero; the contract reads the label as a value in the accumulator type, so narrowing a
    // DOUBLE label into a FLOAT32 accumulator rounds before the truncate and can pick the wrong
    // class (2.9999999999 narrows to 3, native truncates to 2), steering the hard cross-entropy to
    // the wrong class. Decline; the lasting fix is a direct truncating NARROW storage -> INT64.
    if (normFloating(labels) && 8 * DataTypeUtils::sizeOfElement(labels) > 8 * DataTypeUtils::sizeOfElement(c.accumulatorType))
      return reject("input 2 is " + DataTypeUtils::asString(labels) +
                    ", a label wider than the " + DataTypeUtils::asString(c.accumulatorType) +
                    " accumulator its class is compared in, and native truncates the label in its own storage");
    if (normShapeElements(paramShapes[1]) < rows)
      return reject("hard labels hold " + std::to_string(normShapeElements(paramShapes[1])) +
                    " entries but the logits have " + std::to_string(rows) + " rows");
    NormParam label;
    label.src = 0;
    label.type = labels;
    label.axis = kNormRowParam;
    label.shape = paramShapes[1];
    c.params.push_back(label);
  }
  const bool ce = c.params.size() == 2;
  // The hard-label class is compared as a value in the accumulator type, which holds every class
  // position exactly up to its mantissa.
  if (ce && c.accumulatorType == DataType::FLOAT32 && classes > (static_cast<LongType>(1) << 24))
    return reject(row->name + ": " + std::to_string(classes) +
                  " classes are beyond the exact integer range of a FLOAT32 accumulator");
  c.axes = {rank - 1};
  c.count = classes;
  if (gradient) {
    // The teacher's gradient has the teacher operand's shape, in any floating type (the op writes it through
    // `p()`), and is the one term per element the row stage stores (NormParamOutput::direct).
    const NormProgram program = normProgramOf(*row, static_cast<int>(c.params.size()));
    if (!program.ok()) return reject(program.error);
    if (extraOutputs.size() != program.paramOutputs.size())
      return reject(row->name + " with " + std::to_string(c.params.size()) + " parameter operands stores " +
                    std::to_string(1 + program.paramOutputs.size()) + " outputs, the slot binds " +
                    std::to_string(1 + extraOutputs.size()));
    for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
      const int like = program.paramOutputs[k].like;
      const NormExtraOutput& out = extraOutputs[k];
      const std::string which = "output " + std::to_string(k + 1);
      if (!normFloating(out.type)) return reject(which + " is " + DataTypeUtils::asString(out.type));
      if (out.shape != c.params.at(static_cast<size_t>(like)).shape)
        return reject(which + " does not have input " + std::to_string(like + 1) + "'s shape");
      if (program.paramOutputs[k].direct && normParamSumCount(c, like) != 1)
        return reject(which + " stores one term per element, and its parameter sums " +
                      std::to_string(normParamSumCount(c, like)));
      c.paramOutputTypes.push_back(out.type);
      c.paramOutputShapes.push_back(out.shape);
    }
  }
  // The scalars the programs read: the temperature, then the loss's alpha * T * T, 1 - alpha and the row count
  // (each as DistillationKlTemplates.h's distillationLoss forms it on the host) or the gradient's alpha * T,
  // 1 - alpha and 1 / rows (as distillationStudentGradient / distillationTeacherGradient form them), then the class
  // count.
  if (gradient)
    c.scalars = {temperature, alpha * temperature, 1.0 - alpha, 1.0 / static_cast<double>(rows),
                 static_cast<double>(classes)};
  else
    c.scalars = {temperature, alpha * temperature * temperature, 1.0 - alpha, static_cast<double>(rows),
                 static_cast<double>(classes)};
  return c;
}

}  // namespace

NormContract describeNormContractCore(const KernelSpec* row, DataType inputType,
                                      const std::vector<LongType>& inputShape, int numParams,
                                      const DataType* paramTypes, const std::vector<LongType>* paramShapes,
                                      const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                      const bool* bArgs, int numBArgs, DataType outputType,
                                      const std::vector<LongType>& outputShape,
                                      const std::vector<NormExtraOutput>& extraOutputs) {
  NormContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  if (row != nullptr && normExpansionIsRowStatistics(row->normExpansion))
    return describeDistillationContractCore(row, inputType, inputShape, numParams, paramTypes, paramShapes, tArgs,
                                            numTArgs, outputType, outputShape, extraOutputs);
  if (!row || row->category != KernelCategory::NORMALIZATION) return reject("the op has no NORMALIZATION row");
  const bool authored = row->normAuthored.present();
  if (row->normExpansion == NormExpansion::NONE && !authored) return reject(row->name + " has no norm expansion");
  c.row = row;
  c.inputType = inputType;
  c.inputShape = inputShape;
  // An op's VALUE inputs widen to OpDescriptor::valueInputComputeType
  // (ValueInputDtypeGuard, DeclarableOp::execute): when that compute join is
  // strictly wider than a floating outputType (e.g. lrn/lrn_bp FLOAT->HALF or
  // HALF->BFLOAT16), ValueInputDtypeGuard never narrows inputs down to
  // outputType; it computes at the join (FLOAT32/DOUBLE, equal to
  // c.accumulatorType) and rounds the staged output once to outputType.
  // Otherwise, VALUE inputs stored apart from outputType convert to outputType
  // via NormParam::viaOutput. Parameter k is op input dataInput + 1 + k.
  const int dataInput = authored ? row->normAuthored.dataInput : 0;
  const NormValueInputs valueInputs(*row, bArgs, numBArgs);
  const bool gradient = normRowStoresParamGradients(*row);
  if (!gradient && extraOutputs.size() > 1)
    return reject(row->name + " stores no " + std::to_string(1 + extraOutputs.size()) + " outputs");
  const bool hasHidden = !gradient && extraOutputs.size() == 1;
  std::vector<DataType> allInputTypes(static_cast<size_t>(dataInput + 1 + std::max(0, numParams)), DataType::UNKNOWN);
  allInputTypes[static_cast<size_t>(dataInput)] = inputType;
  if (paramTypes != nullptr) {
    for (int k = 0; k < numParams; ++k) allInputTypes[static_cast<size_t>(dataInput + 1 + k)] = paramTypes[k];
  }
  std::vector<uint8_t> bArgsVec;
  if (bArgs != nullptr && numBArgs > 0) {
    bArgsVec.reserve(static_cast<size_t>(numBArgs));
    for (int i = 0; i < numBArgs; ++i) bArgsVec.push_back(bArgs[i] ? 1 : 0);
  }
  const DataType valueCompute = opValueInputComputeType(row->name, outputType, allInputTypes, bArgsVec);
  const bool stagedOutput = !gradient && !hasHidden && valueCompute != DataType::UNKNOWN &&
                            DataTypeUtils::isR(valueCompute) && DataTypeUtils::isR(outputType) &&
                            outputType != valueCompute &&
                            DataTypeUtils::resultType(outputType, valueCompute) == valueCompute;
  c.inputViaOutput = !stagedOutput && valueInputs.converts(dataInput, inputType, outputType);
  const DataType dataType = stagedOutput ? valueCompute : (c.inputViaOutput ? outputType : inputType);
  if (!normFloating(dataType))
    return reject((c.inputViaOutput ? "the output the data input converts to is " : "the data input is ") +
                  DataTypeUtils::asString(dataType));
  const int rank = static_cast<int>(inputShape.size());
  const int n = numParams + 1;
  const bool skip = row->normExpansion == NormExpansion::SKIP_RMS_NORM;

  if (!stagedOutput && outputType != dataType) return reject("the output type differs from the input's");
  if (outputShape != inputShape) return reject("the output shape differs from the input's");
  if (hasHidden) {
    if (extraOutputs[0].type != dataType) return reject("the hidden output type differs from the input's");
    if (extraOutputs[0].shape != inputShape) return reject("the hidden output shape differs from the input's");
    // The core records that output 1 is written; describeNormContract overlays
    // hiddenSlot with that output's source (numInputs + 1).
    c.hiddenSlot = 1;
  }
  c.outputType = stagedOutput ? outputType : dataType;
  if (rank < 1) return reject("a normalization of a scalar");

  auto param = [&](int paramIdx, int axis, bool sameType) -> std::string {
    const std::string which = "input " + std::to_string(paramIdx + 1);
    if (paramIdx < 0 || paramIdx >= numParams) return which + " has no shape";
    const DataType stored = paramTypes[paramIdx];
    const std::vector<LongType>& shape = paramShapes[paramIdx];
    if (stored == DataType::UNKNOWN) return which + " has no shape";
    const bool viaOutput = !stagedOutput && valueInputs.converts(dataInput + 1 + paramIdx, stored, outputType);
    const DataType type =
        stagedOutput ? (valueInputs.converts(dataInput + 1 + paramIdx, stored, valueCompute) ? valueCompute : stored)
                     : (viaOutput ? outputType : stored);
    if (sameType ? type != dataType : !normFloating(type))
      return which + " is " + DataTypeUtils::asString(type) + ", the op reads " +
             (sameType ? DataTypeUtils::asString(dataType) : std::string("a floating type"));
    if (axis == kNormElementwiseParam) {
      if (shape != c.inputShape) return which + " does not have the input's shape";
    } else if (axis == kNormScalarParam) {
      LongType elements = 1;
      for (LongType d : shape) elements *= d;
      if (elements != 1) return which + " is not a scalar";
    } else if (shape.size() != 1 || shape[0] != c.inputShape[static_cast<size_t>(axis)]) {
      return which + " is not a rank-1 vector of axis " + std::to_string(axis) + "'s length";
    }
    NormParam p;
    p.src = 0;
    p.axis = axis;
    p.type = stored;
    p.viaOutput = viaOutput;
    p.shape = shape;
    c.params.push_back(p);
    return "";
  };
  // tArg 0 when given, else the op's default; finite and nonnegative.
  auto epsilon = [&](double fallback) -> std::string {
    const double eps = numTArgs > 0 && tArgs ? tArgs[0] : fallback;
    if (!std::isfinite(eps) || eps < 0) return "epsilon " + std::to_string(eps) + " is not finite and nonnegative";
    c.scalars.push_back(eps);
    return "";
  };

  // The op's own arguments, decoded once by the shared convention decode.
  const NormArgConvention convention =
      authored ? (row->normAuthored.suppliedMoments ? NormArgConvention::SUPPLIED_MOMENTS : NormArgConvention::NONE)
      : row->normExpansion == NormExpansion::SOFTMAX || row->normExpansion == NormExpansion::LOG_SOFTMAX
          ? NormArgConvention::SOFTMAX_AXIS
      : row->normExpansion == NormExpansion::LAYER_NORM || row->normExpansion == NormExpansion::LAYER_NORM_BP
          ? NormArgConvention::LAYER_NORM_AXES
      : row->normExpansion == NormExpansion::L2_NORMALIZE
          ? NormArgConvention::L2_NORMALIZE
      : row->normExpansion == NormExpansion::LRN || row->normExpansion == NormExpansion::LRN_BP
          ? NormArgConvention::LRN_WINDOW
      : row->normExpansion == NormExpansion::ADJUST_CONTRAST
          ? NormArgConvention::ADJUST_CONTRAST_AXES
      : row->normExpansion == NormExpansion::ADJUST_CONTRAST_V2
          ? NormArgConvention::ADJUST_CONTRAST_V2_AXES
          : NormArgConvention::NONE;
  if (convention != NormArgConvention::NONE)
    c.args = describeNormArguments(convention, row->name, rank, iArgs, numIArgs, tArgs, numTArgs, bArgs, numBArgs);

  std::string why;
  if (authored && row->normAuthored.suppliedMoments) {
    if (!c.args.supported()) return reject(c.args.reason);
    const bool gain = c.args.applyScale, offset = c.args.applyOffset;
    const int extra = row->normAuthored.suppliedMomentsExtraParams;
    if (numParams != 2 + static_cast<int>(gain) + static_cast<int>(offset) + extra)
      return reject("supplied moments parameter count disagrees with gain/offset flags");
    const int momentParams = numParams - extra;
    const std::vector<int>& featureAxes = c.args.axes;
    for (int k = 0; k < momentParams; ++k) {
      if (!paramTypes || !paramShapes) return reject("supplied moments parameters must share the input dtype");
      const DataType stored = paramTypes[k];
      const bool viaOutput = !stagedOutput && valueInputs.converts(dataInput + 1 + k, stored, outputType);
      const DataType type =
          stagedOutput ? (valueInputs.converts(dataInput + 1 + k, stored, valueCompute) ? valueCompute : stored)
                       : (viaOutput ? outputType : stored);
      if (type != dataType)
        return reject("supplied moments parameters must share the input dtype");
      const auto& s = paramShapes[k];
      bool valid = featureAxes.size() == 1 && s.size() == 1 &&
                   s[0] == inputShape[static_cast<size_t>(featureAxes[0])];
      if (!valid && s.size() == inputShape.size()) {
        valid = true;
        for (int a = 0; a < rank; ++a) {
          const bool feature = std::binary_search(featureAxes.begin(), featureAxes.end(), a);
          valid = valid && s[static_cast<size_t>(a)] == (feature ? inputShape[static_cast<size_t>(a)] : 1);
        }
      }
      if (!valid) return reject("supplied moments parameter shape disagrees with feature axes");
      NormParam p;
      p.axis = featureAxes.size() == 1 && s.size() == 1 ? featureAxes[0] : kNormElementwiseParam;
      p.type = stored;
      p.viaOutput = viaOutput;
      p.shape = s;
      c.params.push_back(p);
    }
    // Trailing elementwise parameters beyond the moments/gain/offset group
    // (batchnorm_bp's gradOut): the input's own shape and type, the same
    // param() convention layer_norm_bp's own trailing gradOut parameter uses.
    for (int k = momentParams; k < numParams; ++k) {
      why = param(k, kNormElementwiseParam, true);
      if (!why.empty()) return reject(why);
    }
    // SUPPLIED_MOMENTS' own axes (c.args.axes) are the KEPT feature axes
    // native's iArgs name -- the opposite of every other convention's
    // c.axes, which already IS the reduced set. No row needed the reduced
    // (normalized) axes before batchnorm_bp (forward batchnorm has no
    // REDUCE passes to place), so this complement was never computed; it is
    // native's own excludedAxes (ShapeUtils::evalDimsToExclude).
    c.axes.clear();
    for (int a = 0; a < rank; ++a)
      if (!std::binary_search(featureAxes.begin(), featureAxes.end(), a)) c.axes.push_back(a);
    c.scalars.push_back(c.args.epsilon);
    c.scalars.push_back(gain ? 1.0 : 0.0);
    c.scalars.push_back(offset ? 1.0 : 0.0);
    if (extra > 0) {
      // batchnorm_bp's own Ninv (generic/nn/batchnorm.cpp): DOUBLE on both
      // sides until each use's own storageRound.
      LongType reduced = 1;
      for (int a : c.axes) reduced *= inputShape[static_cast<size_t>(a)];
      c.scalars.push_back(reduced == 0 ? 0.0 : 1.0 / static_cast<double>(reduced));
    }
    // No further reduction for mean/variance themselves: they are operands,
    // not recomputed statistics. (batchnorm_bp's own three REDUCE passes
    // over gradOut/(x - mean), set up above via c.axes, ARE real reductions
    // -- just not of mean/variance.)
  } else if (authored) {
    // An authored row's own axis/parameter decode, bypassing the closed
    // NormExpansion switch below entirely (normExpansion stays NONE for an
    // authored row -- the two are mutually exclusive, enforced by
    // KernelSpec::validate()). The row states its axis convention
    // (NormAuthoredSpec::axisIArg: softmax_bp reuses SOFTMAX's iArg 0, default
    // the last axis; rms_norm_bp always the last) and whether tArg 0 is an
    // epsilon, and takes exactly row->normAuthored.numParams elementwise
    // parameters of the input's type (softmax_bp: gradO then the forward
    // softmaxedOut s; rms_norm_bp: gradOut).
    const bool optionalAxisParam = row->normAuthored.storesParamGradients;
    if (n != row->normAuthored.numParams + 1 && !(optionalAxisParam && n == row->normAuthored.numParams + 2))
      return reject(row->name + " takes " + std::to_string(row->normAuthored.numParams) + " parameter operand(s)");
    const int axisIArg = row->normAuthored.axisIArg;
    LongType axis = axisIArg >= 0 && numIArgs > axisIArg && iArgs ? iArgs[axisIArg] : rank - 1;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return reject("axis " + std::to_string(axis) + " is out of range");
    c.axes.push_back(static_cast<int>(axis));
    const bool isSideLoadedNorm = (row->normAuthored.build == &sideLoadedNormProgramSentinel);
    for (int k = 0; k < row->normAuthored.numParams && why.empty(); k++) {
      // log_softmax_bp's second parameter (input 2, softmaxOut) is wired-but-dead: native and
      // NormRegion never read it (NormRegion.cpp:304-312), so it need not match dataType.
      const bool requireSameType = !(k == 1 && row->normAuthored.build == &logSoftmaxBpProgram);
      int paramAxis = kNormElementwiseParam;
      if (isSideLoadedNorm && k < numParams && paramShapes[k].size() == 1 && rank > 1 &&
          paramShapes[k][0] == inputShape[static_cast<size_t>(axis)]) {
        paramAxis = static_cast<int>(axis);
      }
      why = param(k, paramAxis, requireSameType);
    }
    if (why.empty() && optionalAxisParam && n == row->normAuthored.numParams + 2)
      why = param(row->normAuthored.numParams, static_cast<int>(axis), false);
    if (why.empty() && row->normAuthored.readsEpsilon) why = epsilon(row->normAuthored.epsilonDefault);
    if (!why.empty()) return reject(why);
  } else {
    switch (row->normExpansion) {
    case NormExpansion::NONE: return reject(row->name + " has no norm expansion");
    case NormExpansion::SOFTMAX:
    case NormExpansion::LOG_SOFTMAX: {
      if (n != 1) return reject(row->name + " takes one input");
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes = c.args.axes;
      break;
    }
    case NormExpansion::L2_NORMALIZE: {
      // l2_normalize: x only. NormArgConvention::L2_NORMALIZE (this file,
      // above) already decodes the one axis (hardcoded rank - 1, never an
      // iArg -- llm_norm_moe_ops.cpp reads no axis argument) and the epsilon
      // (tArg 0, default 1e-12, armcompute/l2_normalize.cpp's own comment,
      // the only existing vendor delegation), so this case only transcribes
      // c.args into the contract, the same way SUPPLIED_MOMENTS does below.
      if (n != 1) return reject(row->name + " takes one input");
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes = c.args.axes;
      c.scalars.push_back(c.args.epsilon);
      break;
    }
    case NormExpansion::LRN: {
      // lrn: x only. NormArgConvention::LRN_WINDOW (this file, above) already
      // decodes the window (lrnDepthBefore/lrnDepthAfter) and bias/alpha/beta
      // directly onto c.args, which NormProgram::windowed states as the
      // program's own predicate: the window is the program's, whose shape is a
      // function of the row alone. Window axis is always the last axis
      // (lrn.cpp / lrn_bp.cpp's own convention); LRN_WINDOW's own decode never
      // reads an axis iArg, unlike L2_NORMALIZE above, which is why this case
      // sets c.axes directly instead of transcribing c.args.axes. The scalars
      // are the program's scalarParam 0..2: bias, alpha, beta, native's tbias /
      // talpha / tbeta before their conversion to the accumulator type.
      //
      // classifyNormRegionKind still resolves this expansion to
      // NormRegionKind::LOCAL_RESPONSE for the vendor projection
      // (projectLocalResponseRegion), which reads c.args alone.
      // Native requires rank 4 (lrn.cpp's REQUIRE_TRUE), so the row accepts
      // nothing native rejects: the row must not compute a rank native raises on.
      if (n != 1) return reject(row->name + " takes one input");
      if (rank != 4) return reject(row->name + " takes a rank-4 input, native requires");
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes.push_back(rank - 1);
      c.scalars = {c.args.lrnBias, c.args.lrnAlpha, c.args.lrnBeta};
      break;
    }
    case NormExpansion::LRN_BP: {
      // lrn_bp [x, gradO]: LRN's window decode, axis and scalars, plus gradO as
      // the one elementwise parameter of the input's own shape, in ANY floating
      // type (generic/nn/lrn.cpp requires isSameShape(input, gradO) and
      // gradI's dtype == input's, and the helper dispatches over
      // SD_FLOAT_TYPES x SD_FLOAT_TYPES -- native accepts any float pair, so
      // the row accepts nothing native rejects and narrows nothing). Native's
      // per-element promotion of gradO to the pair's accumulator is stated
      // where the accumulator resolves (below the gamma-DOUBLE check).
      if (n != 2) return reject(row->name + " takes the input and the gradient");
      if (rank != 4) return reject(row->name + " takes a rank-4 input, native requires");
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes.push_back(rank - 1);
      why = param(0, kNormElementwiseParam, false);
      if (!why.empty()) return reject(why);
      c.scalars = {c.args.lrnBias, c.args.lrnAlpha, c.args.lrnBeta};
      break;
    }
    case NormExpansion::LAYER_NORM:
    case NormExpansion::LAYER_NORM_BP: {
      // layer_norm [x, gain, bias?]; layer_norm_bp [x, gain, bias?, gradOut].
      const bool backward = row->normExpansion == NormExpansion::LAYER_NORM_BP;
      if (backward ? n != 3 && n != 4 : n != 2 && n != 3)
        return reject(row->name + (backward ? " takes the input, a gain, an optional bias and the gradient"
                                            : " takes the input, a gain and an optional bias"));
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes = c.args.axes;
      const int channel = c.args.channelAxis;
      const int channelParams = backward ? numParams - 1 : numParams;
      for (int k = 0; k < channelParams && why.empty(); k++) why = param(k, channel, true);
      if (why.empty() && backward) why = param(numParams - 1, kNormElementwiseParam, true);
      if (!why.empty()) return reject(why);
      c.scalars.push_back(c.args.epsilon);
      break;
    }
    case NormExpansion::FUSED_LAYER_NORM_BP: {
      // [x, gain, gradOut, bias?]: gain and bias floating vectors along the
      // last axis, each its own type; gradOut the input's shape and type.
      if (n != 3 && n != 4) return reject(row->name + " takes the input, a gain, the gradient and an optional bias");
      c.axes.push_back(rank - 1);
      why = param(0, rank - 1, false);
      if (why.empty()) why = param(1, kNormElementwiseParam, true);
      if (why.empty() && n == 4) why = param(2, rank - 1, false);
      if (why.empty()) why = epsilon(1e-5);
      if (!why.empty()) return reject(why);
      break;
    }
    case NormExpansion::FUSED_LAYER_NORM:
    case NormExpansion::RMS_NORM: {
      const bool layer = row->normExpansion == NormExpansion::FUSED_LAYER_NORM;
      if (layer ? (n < 1 || n > 3) : n > 2)
        return reject(row->name + (layer ? " takes the input, an optional gain and an optional bias"
                                         : " takes the input and an optional gamma"));
      c.axes.push_back(rank - 1);
      for (int k = 1; k < n && why.empty(); k++) why = param(k - 1, rank - 1, false);
      if (why.empty()) why = epsilon(layer ? 1e-5 : static_cast<double>(1e-5f));
      if (!why.empty()) return reject(why);
      break;
    }
    case NormExpansion::SKIP_RMS_NORM: {
      if (n != 3 && n != 4) return reject("skip_rms_norm takes the input, the skip, gamma and an optional bias");
      if (!hasHidden && numBArgs > 0 && bArgs && bArgs[0])
        return reject("skip_rms_norm requests the hidden output but binds one output");
      c.axes.push_back(rank - 1);
      why = param(0, kNormElementwiseParam, true);
      if (why.empty()) why = param(1, rank - 1, false);
      if (why.empty() && n == 4) why = param(2, rank - 1, true);
      if (why.empty()) why = epsilon(static_cast<double>(1e-5f));
      if (!why.empty()) return reject(why);
      break;
    }
    case NormExpansion::ADJUST_CONTRAST:
    case NormExpansion::ADJUST_CONTRAST_V2: {
      // adjust_contrast(_v2) [x, factor?]: factor is either wired as input 1
      // (numParams == 1, a true scalar -- kNormScalarParam) or read from a T
      // argument when it is not (adjust_contrast.cpp's own
      // `block.width() > 1 ? INPUT_VARIABLE(1) : T_ARG(0)` branch; REQUIRE_TRUE
      // there demands one or the other).
      if (n != 1 && n != 2) return reject(row->name + " takes the input and an optional factor");
      if (!c.args.supported()) return reject(c.args.reason);
      c.axes = c.args.axes;
      if (numParams == 1) {
        why = param(0, kNormScalarParam, true);
        if (!why.empty()) return reject(why);
      } else if (numTArgs < 1 || !tArgs) {
        return reject(row->name + " needs a factor T argument or a second input");
      } else {
        c.scalars.push_back(tArgs[0]);
      }
      break;
    }
    }
  }
  if (gradient) {
    // Each gradient has its parameter's shape, in any floating type (native
    // sums into the caller's array: fused_layer_norm_bp's gradGain isR()).
    const NormProgram program = normProgramOf(*row, numParams);
    if (!program.ok()) return reject(program.error);
    if (extraOutputs.size() != program.paramOutputs.size())
      return reject(row->name + " with " + std::to_string(numParams) + " parameter operands stores " +
                    std::to_string(1 + program.paramOutputs.size()) + " outputs, the slot binds " +
                    std::to_string(1 + extraOutputs.size()));
    for (size_t k = 0; k < program.paramOutputs.size(); ++k) {
      const int like = program.paramOutputs[k].like;
      const NormExtraOutput& out = extraOutputs[k];
      const std::string which = "output " + std::to_string(k + 1);
      if (!normFloating(out.type)) return reject(which + " is " + DataTypeUtils::asString(out.type));
      if (out.shape != paramShapes[like])
        return reject(which + " does not have input " + std::to_string(like + 1) + "'s shape");
      c.paramOutputTypes.push_back(out.type);
      c.paramOutputShapes.push_back(out.shape);
    }
  }
  // promote_type3<T, G, T>: gamma is rms_norm's param 0 and skip_rms_norm / rms_norm_bp's 1.
  c.accumulatorType = floatAccumulatorOf(dataType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  const int gamma = row->normExpansion == NormExpansion::RMS_NORM ? 0
                  : (skip || (authored && row->normAuthored.build == &rmsNormBpProgram)) ? 1
                  : -1;
  if (gamma >= 0 && static_cast<int>(c.params.size()) > gamma &&
      c.paramType(static_cast<size_t>(gamma)) == DataType::DOUBLE)
    c.accumulatorType = DataType::DOUBLE;
  // adjust_contrast_v2 (adjust_contrast.cpp:118-131): the mean is computed in
  // DOUBLE regardless of storage dtype, to match TF's higher-precision mean
  // accumulation -- unconditional, unlike RMS_NORM/SKIP_RMS_NORM's gamma-DOUBLE
  // check above.
  if (row->normExpansion == NormExpansion::ADJUST_CONTRAST_V2) c.accumulatorType = DataType::DOUBLE;
  // lrn_bp's gradO is native's second operand type Y (helpers/cpu/lrn.cpp's
  // BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), ...)): the pair's
  // accumulator is simdOps::AggregateType<X, Y>, the promoted pair, so a DOUBLE
  // gradO of a narrower input widens the program's accumulator (the same rule
  // the distillation student/teacher pair states at its own accumulator). A
  // narrower or equal gradO changes nothing: AggregateType<X, Y> is then the
  // input's own accumulator, and the per-element widen of the stored gradO to
  // the accumulator is exactly native's static_cast<AccT> of its element.
  if (row->normExpansion == NormExpansion::LRN_BP && !c.params.empty() &&
      c.paramType(0) == DataType::DOUBLE && c.accumulatorType != DataType::DOUBLE)
    c.accumulatorType = DataType::DOUBLE;
  c.count = 1;
  for (int a : c.axes) c.count *= c.inputShape[static_cast<size_t>(a)];
  return c;
}

}  // namespace kernelspec
}  // namespace sd
