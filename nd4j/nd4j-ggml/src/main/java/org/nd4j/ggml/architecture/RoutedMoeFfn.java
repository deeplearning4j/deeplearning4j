/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.ggml.architecture;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.ExpertResidencyCache;
import org.nd4j.autodiff.samediff.execution.NativeExpertStreamStore;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeIndexedFfn;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeStreamFfn;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Routed mixture-of-experts feed-forward of the DeepSeek-V2/V3 and GLM-4.5 families, built from the
 * GGUF tensors {@code ffn_gate_inp}, {@code exp_probs_b}, the stacked {@code ffn_{gate,up,down}_exps}
 * (or the fused {@code ffn_gate_up_exps}) and the always-on {@code ffn_{gate,up,down}_shexp}.
 *
 * <p>Routing follows llama.cpp {@code llama-graph.cpp build_moe_ffn} (which mirrors HF
 * {@code DeepseekV3TopkRouter} / {@code Glm4MoeTopkRouter} and vLLM {@code grouped_topk}):</p>
 * <ol>
 *   <li>{@code probs = sigmoid(logits)} (V3, GLM-4.5) or {@code softmax(logits)} (V2); the router runs in FP32;</li>
 *   <li>selection scores are {@code probs + exp_probs_b} ("noaux_tc" correction bias, V3 / GLM-4.5);</li>
 *   <li>with {@code expert_group_count > 1} only the {@code expert_group_used_count} groups with the
 *       largest sum of their two best selection scores stay eligible;</li>
 *   <li>the {@code expert_used_count} best eligible experts are selected;</li>
 *   <li>their weights are the UNBIASED {@code probs}, optionally normalized to sum to one and scaled by
 *       {@code expert_weights_scale}.</li>
 * </ol>
 * <p>The routed output is {@code sum_e w_e * down_e(silu(gate_e x) * up_e x)}, computed per expert and
 * masked by the routing matrix, which equals the sparse top-k result exactly; unselected experts
 * contribute a weight of exactly zero. The cost is that every expert's matmuls run for every token
 * (the SameDiff graph has no data-dependent expert gather), so this builder is exact but not
 * bandwidth-optimal for very large expert counts. The shared experts' output is added to the routed
 * output, as in llama.cpp {@code deepseek2.cpp}/{@code glm4-moe.cpp}.</p>
 *
 * <p>Stacked expert tensors must be dense: a GGML block-packed expert stack cannot be sliced per expert
 * and is rejected with the tensor name rather than approximated.</p>
 */
public final class RoutedMoeFfn {

    /**
     * Optional weight-map sentinel holding a scalar {@code INT64} native {@code ExpertStreamStore}
     * handle ID when routed MoE experts are offloaded to NVMe SSD / tiered cache instead of being
     * loaded eagerly into RAM/VRAM.
     */
    public static final String EXPERT_STREAM_STORE_ID_KEY = "__dl4j_expert_stream_store_id__";

    /** HF/vLLM add this to the selected-weight sum before normalizing. */
    private static final float WEIGHT_SUM_EPS = 1e-20f;

    /** Finite stand-in for the -infinity llama.cpp/vLLM mask out-of-group scores with (avoids 0 * inf). */
    private static final double MASKED_SCORE_OFFSET = 1.0e30;

    /** Resident gate/up/down weight slabs for a single routed expert. */
    public static final class ExpertSlabs implements AutoCloseable {
        private final INDArray gate;
        private final INDArray up;
        private final INDArray down;

        ExpertSlabs(INDArray gate, INDArray up, INDArray down) {
            this.gate = Objects.requireNonNull(gate, "gate");
            this.up = Objects.requireNonNull(up, "up");
            this.down = Objects.requireNonNull(down, "down");
        }

        public INDArray getGate() {
            return gate;
        }

        public INDArray getUp() {
            return up;
        }

        public INDArray getDown() {
            return down;
        }

        public long byteSize() {
            return (gate.length() * gate.dataType().width())
                    + (up.length() * up.dataType().width())
                    + (down.length() * down.dataType().width());
        }

        @Override
        public void close() {
            if (!gate.wasClosed()) gate.close();
            if (!up.wasClosed()) up.close();
            if (!down.wasClosed()) down.close();
        }
    }

    private static final class LayerStacks {
        final INDArray fusedExperts;
        final INDArray gateExperts;
        final INDArray upExperts;
        final INDArray downExperts;
        final int numExperts;
        final int ffnWidth;

        LayerStacks(INDArray fusedExperts,
                    INDArray gateExperts,
                    INDArray upExperts,
                    INDArray downExperts,
                    int numExperts,
                    int ffnWidth) {
            this.fusedExperts = fusedExperts;
            this.gateExperts = gateExperts;
            this.upExperts = upExperts;
            this.downExperts = downExperts;
            this.numExperts = numExperts;
            this.ffnWidth = ffnWidth;
        }
    }

    /**
     * Fluid Subgraph Residency (FSR) expert bank for {@link RoutedMoeFfn}, backed by
     * {@link ExpertResidencyCache}.
     *
     * <p>Maintains a fixed budget of {@code capacitySlots} resident {@link ExpertSlabs}
     * across MoE layers, leasing the active window's exact routed expert union before
     * CLOCK eviction, supporting bounded next-layer speculative prefetch, and executing
     * sparse active-union SwiGLU numerically identical to {@link RoutedMoeFfn#build}.</p>
     */
    public static final class ResidentExpertBank implements AutoCloseable {
        private final ExpertResidencyCache cache;
        private final ExpertSlabs[] residentSlots;
        private final Map<Integer, LayerStacks> registeredLayers = new HashMap<>();

        private ResidentExpertBank(int capacitySlots, long bytesPerExpert) {
            this.cache = new ExpertResidencyCache(capacitySlots, bytesPerExpert);
            this.residentSlots = new ExpertSlabs[capacitySlots];
        }

        /** Create a resident expert bank bounded to {@code capacitySlots} expert slots. */
        public static ResidentExpertBank create(int capacitySlots, long bytesPerExpert) {
            return new ResidentExpertBank(capacitySlots, bytesPerExpert);
        }

        /** Register stacked expert weight tensors for {@code layerIdx} as the cold backing store. */
        public void registerLayer(int layerIdx, ArchitectureConfig config, Map<String, INDArray> weights) {
            LayerStacks stacks = validateAndResolveLayerStacks(layerIdx, config, weights);
            registeredLayers.put(layerIdx, stacks);
        }

        /** Lease the deduplicated union of {@code expertIndices} for {@code layerIdx}. */
        public ExpertResidencyCache.WindowLease leaseExperts(int layerIdx, int[] expertIndices) {
            Objects.requireNonNull(expertIndices, "expertIndices");
            long[] keys = new long[expertIndices.length];
            for (int i = 0; i < expertIndices.length; i++) {
                keys[i] = ExpertResidencyCache.expertKey(layerIdx, expertIndices[i]);
            }
            return cache.acquireWindow(keys, this::loadExpertIntoSlot);
        }

        /** Speculatively prefetch {@code forecastExperts} for {@code nextLayerIdx} into unleased slots. */
        public int prefetchNextLayer(int nextLayerIdx, int[] forecastExperts) {
            if (forecastExperts == null || forecastExperts.length == 0) {
                return 0;
            }
            return prefetchNextLayer(nextLayerIdx, forecastExperts, forecastExperts.length);
        }

        /** Speculatively prefetch up to {@code maxLoads} experts for {@code nextLayerIdx}. */
        public int prefetchNextLayer(int nextLayerIdx, int[] forecastExperts, int maxLoads) {
            if (forecastExperts == null || forecastExperts.length == 0 || maxLoads <= 0) {
                return 0;
            }
            long[] keys = new long[forecastExperts.length];
            for (int i = 0; i < forecastExperts.length; i++) {
                keys[i] = ExpertResidencyCache.expertKey(nextLayerIdx, forecastExperts[i]);
            }
            return cache.prefetchForecast(keys, maxLoads, this::loadExpertIntoSlot);
        }

        /** Return the resident {@link ExpertSlabs} currently stored in physical {@code slotIndex}. */
        public ExpertSlabs residentSlabsAtSlot(int slotIndex) {
            return residentSlots[slotIndex];
        }

        /** Return live working-set, hit/miss, prefetch, and cold-byte telemetry. */
        public ExpertResidencyCache.LocalityReport localityReport() {
            return cache.localityReport();
        }

        /**
         * Execute routed MoE layer {@code layerIdx} on {@code input} ({@code [batch, seq, hidden]}),
         * leasing only the active routed expert union through {@link ExpertResidencyCache}.
         */
        public INDArray executeRoutedLayer(INDArray input,
                                           int layerIdx,
                                           ArchitectureConfig config,
                                           Map<String, INDArray> weights,
                                           DataType dtype) {
            Objects.requireNonNull(input, "input");
            Objects.requireNonNull(config, "config");
            Objects.requireNonNull(weights, "weights");
            LayerStacks stacks = registeredLayers.get(layerIdx);
            if (stacks == null) {
                stacks = validateAndResolveLayerStacks(layerIdx, config, weights);
                registeredLayers.put(layerIdx, stacks);
            }

            String prefix = "blk." + layerIdx;
            String routerKey = prefix + ".ffn_gate_inp.weight";
            INDArray routerWeight = requireTensor(weights, routerKey);
            int numExperts = stacks.numExperts;
            int expertsPerToken = config.getNumExpertsPerToken();

            // 1. Run authoritative routing graph to determine exact top-k active expert union.
            INDArray routingValues;
            try (SameDiff routerSd = SameDiff.create()) {
                SDVariable inVar = routerSd.placeHolder("in", input.dataType(), input.shape());
                SDVariable routingVar = buildRouting(routerSd, inVar, layerIdx, config, weights, dtype,
                        routerKey, routerWeight, numExperts, expertsPerToken);
                Map<String, INDArray> out = routerSd.output(Collections.singletonMap("in", input), routingVar.name());
                routingValues = out.get(routingVar.name()).dup();
                out.get(routingVar.name()).close();
            }

            // 2. Collect deduplicated active experts across every [batch, seq] position in the window.
            int[] activeExperts = extractActiveExperts(routingValues, numExperts);

            // 3. Lease the whole-window expert union before any eviction and run only active experts.
            try (ExpertResidencyCache.WindowLease lease = leaseExperts(layerIdx, activeExperts);
                 SameDiff execSd = SameDiff.create()) {
                SDVariable inVar = execSd.placeHolder("in", input.dataType(), input.shape());
                SDVariable routingConst = execSd.placeHolder("routing", routingValues.dataType(), routingValues.shape());
                String mlpPrefix = "model.layers." + layerIdx + ".mlp.";

                SDVariable combined = null;
                for (int e : activeExperts) {
                    long key = ExpertResidencyCache.expertKey(layerIdx, e);
                    int slot = lease.slotForExpert(key);
                    ExpertSlabs slabs = residentSlots[slot];
                    String suffix = "_" + layerIdx + "_e" + e;

                    SDVariable wGate = execSd.var(mlpPrefix + "experts." + e + ".gate_proj.weight", slabs.getGate().dup());
                    SDVariable wUp = execSd.var(mlpPrefix + "experts." + e + ".up_proj.weight", slabs.getUp().dup());
                    SDVariable wDown = execSd.var(mlpPrefix + "experts." + e + ".down_proj.weight", slabs.getDown().dup());

                    SDVariable gate = QuantizedLinear.matMul(execSd, "moe_gate" + suffix, inVar, wGate, weights, null, dtype);
                    SDVariable up = QuantizedLinear.matMul(execSd, "moe_up" + suffix, inVar, wUp, weights, null, dtype);
                    SDVariable activated = execSd.nn().swish(gate).mul("moe_swiglu" + suffix, up);
                    SDVariable expertOut = QuantizedLinear.matMul(execSd, "moe_down" + suffix, activated, wDown, weights, null, dtype);

                    SDVariable expertWeight = routingConst.get(SDIndex.all(), SDIndex.all(), SDIndex.point(e, true));
                    expertWeight = GGMLDTypePolicy.castTo(expertWeight, "moe_weight_cast" + suffix, expertOut.dataType());
                    SDVariable weighted = expertOut.mul("moe_weighted" + suffix, expertWeight);
                    combined = combined == null ? weighted : combined.add("moe_combine" + suffix, weighted);
                }

                if (combined == null) {
                    combined = execSd.zerosLike("moe_zero_" + layerIdx, inVar);
                }

                combined = addOptionalSharedExperts(execSd, inVar, combined, layerIdx, config, weights, dtype);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("in", input);
                feeds.put("routing", routingValues);
                Map<String, INDArray> out = execSd.output(feeds, combined.name());
                INDArray result = out.get(combined.name()).dup();
                out.get(combined.name()).close();
                return result;
            } finally {
                if (!routingValues.wasClosed()) {
                    routingValues.close();
                }
            }
        }

        private boolean loadExpertIntoSlot(long expertKey, int slotIndex) {
            int layerIdx = (int) (expertKey >>> 32);
            int expertIdx = (int) (expertKey & 0xFFFFFFFFL);
            LayerStacks stacks = registeredLayers.get(layerIdx);
            if (stacks == null || expertIdx < 0 || expertIdx >= stacks.numExperts) {
                return false;
            }
            ExpertSlabs loaded = extractExpertSlabs(
                    stacks.fusedExperts, stacks.gateExperts, stacks.upExperts, stacks.downExperts,
                    stacks.ffnWidth, expertIdx);
            ExpertSlabs prior = residentSlots[slotIndex];
            residentSlots[slotIndex] = loaded;
            if (prior != null) {
                prior.close();
            }
            return true;
        }

        private static int[] extractActiveExperts(INDArray routingValues, int numExperts) {
            long batch = routingValues.size(0);
            long seq = routingValues.size(1);
            Set<Integer> active = new LinkedHashSet<>();
            for (long b = 0; b < batch; b++) {
                for (long s = 0; s < seq; s++) {
                    for (int e = 0; e < numExperts; e++) {
                        if (routingValues.getDouble(b, s, e) != 0.0) {
                            active.add(e);
                        }
                    }
                }
            }
            int[] result = new int[active.size()];
            int idx = 0;
            for (int e : active) {
                result[idx++] = e;
            }
            return result;
        }

        @Override
        public void close() {
            for (int i = 0; i < residentSlots.length; i++) {
                if (residentSlots[i] != null) {
                    residentSlots[i].close();
                    residentSlots[i] = null;
                }
            }
        }
    }

    private RoutedMoeFfn() {
    }

    /**
     * Build the routed FFN for decoder layer {@code layerIdx}.
     *
     * @param input post-FFN-norm activations {@code [batch, seq, hidden]}
     * @return FFN output {@code [batch, seq, hidden]} in {@code dtype}
     */
    public static SDVariable build(SameDiff sd, SDVariable input, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype) {
        return build(sd, input, layerIdx, config, weights, dtype, false);
    }

    public static SDVariable build(SameDiff sd, SDVariable input, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype, boolean releaseConsumedWeights) {

        String prefix = "blk." + layerIdx;
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";

        String routerKey = prefix + ".ffn_gate_inp.weight";
        INDArray routerWeight = requireTensor(weights, routerKey);

        // Fast SSD / tiered expert streaming path when routed experts were left on disk
        // and registered into a NativeExpertStreamStore during GGUF conversion.
        INDArray streamStoreIdArr = weights.get(EXPERT_STREAM_STORE_ID_KEY);
        if (streamStoreIdArr != null && streamStoreIdArr.length() >= 1) {
            long storeId = streamStoreIdArr.getLong(0);
            NativeExpertStreamStore streamStore = NativeExpertStreamStore.lookup(storeId);
            if (streamStore != null && streamStore.hasLayer(layerIdx)) {
                int numExperts = config.getNumExperts() > 0
                        ? config.getNumExperts()
                        : (int) routerWeight.size(0);
                int expertsPerToken = config.getNumExpertsPerToken();
                SDVariable[] topkRouting = buildRoutingTopK(sd, input, layerIdx, config, weights, dtype,
                        routerKey, routerWeight, numExperts, expertsPerToken);
                SDVariable topkWeights = topkRouting[0];
                SDVariable topkIdx = topkRouting[1];
                SDVariable routerProbs = streamStore.getConfig().isCarEnabled() ? topkRouting[2] : null;
                SDVariable combined = new MoeStreamFfn(
                        sd, input, topkIdx, topkWeights, routerProbs,
                        storeId, layerIdx, MoeStreamFfn.ACT_SWIGLU, 0.0f,
                        false, streamStore.getConfig().isCarEnabled()).outputVariable();
                combined = sd.updateVariableNameAndReference(combined, "moe_routed_" + layerIdx);
                return addOptionalSharedExperts(sd, input, combined, layerIdx, config, weights, dtype);
            }
        }

        LayerStacks stacks = validateAndResolveLayerStacks(layerIdx, config, weights);
        int numExperts = stacks.numExperts;
        int expertsPerToken = config.getNumExpertsPerToken();

        String fusedStackKey = prefix + ".ffn_gate_up_exps.weight";
        String gateStackKey = prefix + ".ffn_gate_exps.weight";
        String upStackKey = prefix + ".ffn_up_exps.weight";
        String downStackKey = prefix + ".ffn_down_exps.weight";
        boolean gateMlx = hasMlxAffineCompanions(weights, gateStackKey);
        boolean upMlx = hasMlxAffineCompanions(weights, upStackKey);
        boolean downMlx = hasMlxAffineCompanions(weights, downStackKey);

        SDVariable combined = null;
        if (!gateMlx && !upMlx && !downMlx) {
            // Fast sparse top-K path via native moe_indexed_ffn (SwiGLU, dense or GGML-packed 3D stacks).
            // Avoids unrolling 256+ per-expert matmuls and avoids >100 GiB dense BF16 .dup() OOMs.
            SDVariable[] topkRouting = buildRoutingTopK(sd, input, layerIdx, config, weights, dtype,
                    routerKey, routerWeight, numExperts, expertsPerToken);
            SDVariable topkWeights = topkRouting[0];
            SDVariable topkIdx = topkRouting[1];

            int downQ = ggmlQuantCode(weights, downStackKey);
            SDVariable wDown = sd.var(mlpPrefix + "down_exps.weight", stacks.downExperts);
            INDArray fusedNvScale = stacks.fusedExperts != null
                    ? weights.get(fusedStackKey + QuantizedLinear.MODELOPT_BLOCK_SCALE) : null;
            INDArray fusedNvGlobal = stacks.fusedExperts != null
                    ? weights.get(fusedStackKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE) : null;
            INDArray downNvScale = weights.get(downStackKey + QuantizedLinear.MODELOPT_BLOCK_SCALE);
            INDArray downNvGlobal = weights.get(downStackKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE);
            if (stacks.fusedExperts != null && fusedNvScale != null && fusedNvGlobal != null
                    && downNvScale != null && downNvGlobal != null) {
                SDVariable wGateUp = sd.var(mlpPrefix + "gate_up_exps.weight", stacks.fusedExperts);
                SDVariable wGateUpScale = sd.var(mlpPrefix + "gate_up_exps.weight_scale", fusedNvScale);
                SDVariable wDownScale = sd.var(mlpPrefix + "down_exps.weight_scale", downNvScale);
                SDVariable wGateUpGlobal = sd.var(mlpPrefix + "gate_up_exps.weight_scale_2", fusedNvGlobal);
                SDVariable wDownGlobal = sd.var(mlpPrefix + "down_exps.weight_scale_2", downNvGlobal);
                combined = MoeIndexedFfn.nvfp4(
                        sd, input, wGateUp, wDown, topkIdx, topkWeights,
                        wGateUpScale, wDownScale, wGateUpGlobal, wDownGlobal,
                        MoeIndexedFfn.ACT_SWIGLU, 0.0f, false).outputVariable();
            } else if (stacks.fusedExperts != null) {
                int fusedQ = ggmlQuantCode(weights, fusedStackKey);
                SDVariable wGateUp = sd.var(mlpPrefix + "gate_up_exps.weight", stacks.fusedExperts);
                combined = MoeIndexedFfn.ggmlPacked(
                        sd, input, wGateUp, wDown, topkIdx, topkWeights,
                        MoeIndexedFfn.ACT_SWIGLU, 0.0f, false, fusedQ, downQ).outputVariable();
            } else {
                int gateQ = ggmlQuantCode(weights, gateStackKey);
                int upQ = ggmlQuantCode(weights, upStackKey);
                SDVariable wGate = sd.var(mlpPrefix + "gate_exps.weight", stacks.gateExperts);
                SDVariable wUp = sd.var(mlpPrefix + "up_exps.weight", stacks.upExperts);
                combined = new MoeIndexedFfn(
                        sd, input, wGate, wUp, wDown, topkIdx, topkWeights,
                        false, gateQ, upQ, downQ).outputVariable();
            }
            combined = sd.updateVariableNameAndReference(combined, "moe_routed_" + layerIdx);
            if (releaseConsumedWeights) {
                // Graph variables now own the stacked INDArrays — remove from map without closing.
                weights.remove(fusedStackKey);
                weights.remove(fusedStackKey + QuantizedLinear.MODELOPT_BLOCK_SCALE);
                weights.remove(fusedStackKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE);
                weights.remove(gateStackKey);
                weights.remove(upStackKey);
                weights.remove(downStackKey);
                weights.remove(downStackKey + QuantizedLinear.MODELOPT_BLOCK_SCALE);
                weights.remove(downStackKey + QuantizedLinear.MODELOPT_GLOBAL_SCALE);
            }
            return addOptionalSharedExperts(sd, input, combined, layerIdx, config, weights, dtype);
        }

        SDVariable routing = buildRouting(sd, input, layerIdx, config, weights, dtype, routerKey, routerWeight,
                numExperts, expertsPerToken);

        for (int e = 0; e < numExperts; e++) {
            String suffix = "_" + layerIdx + "_e" + e;
            ExpertSlabs slabs = extractExpertSlabs(
                    stacks.fusedExperts, stacks.gateExperts, stacks.upExperts, stacks.downExperts,
                    stacks.ffnWidth, e);

            SDVariable wGate = sd.var(mlpPrefix + "experts." + e + ".gate_proj.weight", slabs.getGate());
            SDVariable wUp = sd.var(mlpPrefix + "experts." + e + ".up_proj.weight", slabs.getUp());
            SDVariable wDown = sd.var(mlpPrefix + "experts." + e + ".down_proj.weight", slabs.getDown());

            Map<String, INDArray> expertWeights = (gateMlx || upMlx || downMlx) ? new HashMap<>(12) : weights;
            String gateKey = null;
            String upKey = null;
            String downKey = null;
            if (gateMlx) {
                gateKey = prefix + ".ffn_gate." + e + ".weight";
                sliceMlxExpertCompanions(weights, gateStackKey, expertWeights, gateKey, e);
            }
            if (upMlx) {
                upKey = prefix + ".ffn_up." + e + ".weight";
                sliceMlxExpertCompanions(weights, upStackKey, expertWeights, upKey, e);
            }
            if (downMlx) {
                downKey = prefix + ".ffn_down." + e + ".weight";
                sliceMlxExpertCompanions(weights, downStackKey, expertWeights, downKey, e);
            }

            SDVariable gate = QuantizedLinear.matMul(sd, "moe_gate" + suffix, input, wGate, expertWeights, gateKey, dtype);
            SDVariable up = QuantizedLinear.matMul(sd, "moe_up" + suffix, input, wUp, expertWeights, upKey, dtype);
            SDVariable activated = sd.nn().swish(gate).mul("moe_swiglu" + suffix, up);
            SDVariable expertOut = QuantizedLinear.matMul(sd, "moe_down" + suffix, activated, wDown, expertWeights,
                    downKey, dtype);

            SDVariable expertWeight = routing.get(SDIndex.all(), SDIndex.all(), SDIndex.point(e, true));
            expertWeight = GGMLDTypePolicy.castTo(expertWeight, "moe_weight_cast" + suffix, expertOut.dataType());
            SDVariable weighted = expertOut.mul("moe_weighted" + suffix, expertWeight);
            combined = combined == null ? weighted : combined.add("moe_combine" + suffix, weighted);
        }

        if (releaseConsumedWeights) {
            releaseStackAndMlxCompanions(weights, prefix + ".ffn_gate_up_exps.weight");
            releaseStackAndMlxCompanions(weights, gateStackKey);
            releaseStackAndMlxCompanions(weights, upStackKey);
            releaseStackAndMlxCompanions(weights, downStackKey);
        }

        return addOptionalSharedExperts(sd, input, combined, layerIdx, config, weights, dtype);
    }

    private static void releaseStackAndMlxCompanions(Map<String, INDArray> weights, String key) {
        if (weights == null || key == null) {
            return;
        }
        closeIfPresent(weights.remove(key));
        closeIfPresent(weights.remove(key + QuantizedLinear.MLX_AFFINE_SCALES));
        closeIfPresent(weights.remove(key + QuantizedLinear.MLX_AFFINE_BIASES));
        // Note: MLX_AFFINE_META is a tiny 3-long array shared across experts; leave it intact.
    }

    private static void closeIfPresent(INDArray arr) {
        if (arr != null && !arr.wasClosed()) {
            arr.close();
        }
    }

    private static boolean hasMlxAffineCompanions(Map<String, INDArray> weights, String key) {
        return weights != null
                && weights.containsKey(key + QuantizedLinear.MLX_AFFINE_SCALES)
                && weights.containsKey(key + QuantizedLinear.MLX_AFFINE_BIASES)
                && weights.containsKey(key + QuantizedLinear.MLX_AFFINE_META);
    }

    private static void sliceMlxExpertCompanions(Map<String, INDArray> weights, String stackKey,
                                                 Map<String, INDArray> dst, String expertKey, int expertIdx) {
        INDArray scales = weights.get(stackKey + QuantizedLinear.MLX_AFFINE_SCALES);
        INDArray biases = weights.get(stackKey + QuantizedLinear.MLX_AFFINE_BIASES);
        INDArray meta = weights.get(stackKey + QuantizedLinear.MLX_AFFINE_META);
        dst.put(expertKey + QuantizedLinear.MLX_AFFINE_SCALES,
                scales.get(NDArrayIndex.point(expertIdx), NDArrayIndex.all(), NDArrayIndex.all()).dup());
        dst.put(expertKey + QuantizedLinear.MLX_AFFINE_BIASES,
                biases.get(NDArrayIndex.point(expertIdx), NDArrayIndex.all(), NDArrayIndex.all()).dup());
        dst.put(expertKey + QuantizedLinear.MLX_AFFINE_META, meta);
    }

    private static LayerStacks validateAndResolveLayerStacks(int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights) {
        String prefix = "blk." + layerIdx;
        String downKey = prefix + ".ffn_down_exps.weight";
        INDArray downExperts = requireDenseStack(weights, downKey);
        String fusedKey = prefix + ".ffn_gate_up_exps.weight";
        String gateKey = prefix + ".ffn_gate_exps.weight";
        String upKey = prefix + ".ffn_up_exps.weight";
        INDArray fusedExperts = weights.get(fusedKey);
        INDArray gateExperts = null;
        INDArray upExperts = null;
        if (fusedExperts != null) {
            requireDenseStack(weights, fusedKey);
        } else {
            gateExperts = requireDenseStack(weights, gateKey);
            upExperts = requireDenseStack(weights, upKey);
        }

        // ggml ne {ff, hidden, experts} is row-major [experts, hidden, ff] for the down stack.
        // For MLX affine-packed or GGML-packed expert stacks, axis 2 is packed storage and logical ff comes from metadata.
        int numExperts = (int) downExperts.size(0);
        INDArray downMlxMeta = weights.get(downKey + QuantizedLinear.MLX_AFFINE_META);
        INDArray downGgmlMeta = weights.get(downKey + ".__q__");
        INDArray downNvfp4Scale = weights.get(downKey + QuantizedLinear.MODELOPT_BLOCK_SCALE);
        int ffnWidth = (downMlxMeta != null && downMlxMeta.length() >= 3)
                ? (int) downMlxMeta.getLong(2)
                : (downGgmlMeta != null && downGgmlMeta.length() >= 3)
                        ? (int) downGgmlMeta.getLong(2)
                        : (downNvfp4Scale != null && downExperts.dataType() == DataType.UINT8)
                                ? (int) (downExperts.size(2) * 2L)
                                : (int) downExperts.size(2);
        int hidden = config.getHiddenSize();
        if (downExperts.size(1) != hidden) {
            throw new IllegalStateException(downKey + " must be [experts, hidden=" + hidden + ", ff], got shape "
                    + Arrays.toString(downExperts.shape()));
        }
        if (config.getNumExperts() > 0 && config.getNumExperts() != numExperts) {
            throw new IllegalStateException("expert_count " + config.getNumExperts() + " disagrees with " + downKey
                    + " expert dimension " + numExperts);
        }
        int expertsPerToken = config.getNumExpertsPerToken();
        if (expertsPerToken < 1 || expertsPerToken > numExperts) {
            throw new IllegalStateException("expert_used_count " + expertsPerToken + " must be in [1, "
                    + numExperts + "] for layer " + layerIdx);
        }
        if (fusedExperts != null) {
            if (fusedExperts.size(0) != numExperts || fusedExperts.size(1) != 2L * ffnWidth) {
                throw new IllegalStateException(fusedKey + " must be [experts=" + numExperts + ", 2*ff="
                        + (2L * ffnWidth) + ", hidden], got shape " + Arrays.toString(fusedExperts.shape()));
            }
        } else if (gateExperts.size(0) != numExperts || gateExperts.size(1) != ffnWidth
                || upExperts.size(0) != numExperts || upExperts.size(1) != ffnWidth) {
            throw new IllegalStateException(gateKey + " / " + upKey + " must be [experts=" + numExperts + ", ff="
                    + ffnWidth + ", hidden]");
        }
        return new LayerStacks(fusedExperts, gateExperts, upExperts, downExperts, numExperts, ffnWidth);
    }

    static ExpertSlabs extractExpertSlabs(INDArray fusedExperts,
                                          INDArray gateExperts,
                                          INDArray upExperts,
                                          INDArray downExperts,
                                          int ffnWidth,
                                          int expertIdx) {
        INDArray gateSlab;
        INDArray upSlab;
        if (fusedExperts != null) {
            // llama.cpp build_moe_ffn: the fused tensor stores gate then up along the ff axis.
            gateSlab = fusedExperts.get(NDArrayIndex.point(expertIdx), NDArrayIndex.interval(0, ffnWidth),
                    NDArrayIndex.all()).dup();
            upSlab = fusedExperts.get(NDArrayIndex.point(expertIdx), NDArrayIndex.interval(ffnWidth, 2L * ffnWidth),
                    NDArrayIndex.all()).dup();
        } else {
            gateSlab = gateExperts.get(NDArrayIndex.point(expertIdx), NDArrayIndex.all(), NDArrayIndex.all()).dup();
            upSlab = upExperts.get(NDArrayIndex.point(expertIdx), NDArrayIndex.all(), NDArrayIndex.all()).dup();
        }
        INDArray downSlab = downExperts.get(NDArrayIndex.point(expertIdx), NDArrayIndex.all(), NDArrayIndex.all()).dup();
        return new ExpertSlabs(gateSlab, upSlab, downSlab);
    }

    private static SDVariable addOptionalSharedExperts(SameDiff sd, SDVariable input, SDVariable combined,
            int layerIdx, ArchitectureConfig config, Map<String, INDArray> weights, DataType dtype) {
        String prefix = "blk." + layerIdx;
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";
        String sharedGateKey = prefix + ".ffn_gate_shexp.weight";
        String sharedUpKey = prefix + ".ffn_up_shexp.weight";
        String sharedDownKey = prefix + ".ffn_down_shexp.weight";
        boolean hasShared = weights.containsKey(sharedGateKey);
        if (config.getNumSharedExperts() > 0 || hasShared) {
            requireTensor(weights, sharedGateKey);
            requireTensor(weights, sharedUpKey);
            requireTensor(weights, sharedDownKey);
            SDVariable shared = buildSharedExperts(sd, input, layerIdx, weights, dtype, sharedGateKey, sharedUpKey,
                    sharedDownKey);
            // The shared-expert ROUTER gate (qwen3next/qwen35moe's ffn_gate_inp_shexp, one logit
            // per token: llama.cpp qwen35moe.cpp applies sigmoid(mul_mat(ffn_gate_inp_shexp, cur))
            // and adds sigmoid * shared to the routed output). Optional: the DeepSeek/GLM callers
            // carry no such tensor and keep the ungated sum.
            String sharedRouterKey = prefix + ".ffn_gate_inp_shexp.weight";
            INDArray sharedRouter = weights.get(sharedRouterKey);
            if (sharedRouter != null) {
                // Real GGUFs (Qwen4 / Qwen3.5-MoE / Qwen3-Next) store ffn_gate_inp_shexp.weight as 1D [hiddenSize];
                // reshape to 2D [1, hiddenSize] so QuantizedLinear matMul's [N, K] -> [K, N] permute succeeds.
                if (sharedRouter.rank() == 1) {
                    sharedRouter = sharedRouter.reshape('c', 1, sharedRouter.length());
                }
                SDVariable gateLogits = QuantizedLinear.matMulFloatOutput(sd, "shexp_gate_router_" + layerIdx,
                        input, sd.var(mlpPrefix + "gate_inp_shexp.weight", sharedRouter), weights,
                        sharedRouterKey, dtype);
                SDVariable gate = sd.nn().sigmoid("shexp_gate_probs_" + layerIdx, gateLogits);
                shared = shared.mul("shexp_gated_" + layerIdx,
                        GGMLDTypePolicy.castTo(gate, "shexp_gate_cast_" + layerIdx, shared.dataType()));
            }
            combined = combined.add("moe_shared_sum_" + layerIdx, shared);
        }
        return combined;
    }

    private static int ggmlQuantCode(Map<String, INDArray> weights, String key) {
        if (weights == null || key == null) {
            return -1;
        }
        INDArray meta = weights.get(key + ".__q__");
        return (meta != null && meta.length() >= 1) ? (int) meta.getLong(0) : -1;
    }

    /**
     * Sparse top-K routing returning {@code [topkWeights, topkIdx]} each of shape {@code [batch, seq, K]}.
     */
    private static SDVariable[] buildRoutingTopK(SameDiff sd, SDVariable input, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype, String routerKey, INDArray routerWeight,
            int numExperts, int expertsPerToken) {
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";
        SDVariable router = sd.var(mlpPrefix + "gate.weight", routerWeight);
        SDVariable logits = QuantizedLinear.matMulFloatOutput(sd, "router_logits_" + layerIdx, input, router,
                weights, routerKey, dtype);

        SDVariable probs;
        int gating = config.getExpertGatingFunc();
        if (gating == ArchitectureConfig.EXPERT_GATING_SOFTMAX) {
            probs = sd.nn().softmax("router_probs_" + layerIdx, logits, -1);
        } else if (gating == ArchitectureConfig.EXPERT_GATING_SIGMOID) {
            probs = sd.nn().sigmoid("router_probs_" + layerIdx, logits);
        } else {
            throw new IllegalStateException("Unsupported expert gating function " + gating
                    + " for layer " + layerIdx + " (expected softmax=1 or sigmoid=2)");
        }

        SDVariable selection = probs;
        String biasKey = "blk." + layerIdx + ".exp_probs_b.bias";
        INDArray correctionBias = weights.get(biasKey);
        if (correctionBias != null) {
            SDVariable bias = sd.var(mlpPrefix + "gate.e_score_correction_bias", correctionBias);
            bias = GGMLDTypePolicy.castTo(bias, "router_bias_cast_" + layerIdx, probs.dataType());
            selection = probs.add("router_selection_" + layerIdx, bias);
        }

        int groups = config.getExpertGroupCount();
        if (groups > 1) {
            selection = restrictToBestGroups(sd, input, layerIdx, selection, groups,
                    config.getExpertGroupUsedCount(), numExperts);
        }

        SDVariable[] topK = sd.nn().topK(selection, (double) expertsPerToken, true);
        SDVariable topkIdx = sd.updateVariableNameAndReference(topK[1], "router_topk_idx_" + layerIdx);
        SDVariable topkWeights;
        if (correctionBias == null && groups <= 1) {
            topkWeights = sd.updateVariableNameAndReference(topK[0], "router_topk_probs_" + layerIdx);
        } else {
            // Gather unbiased probabilities for the selected indices: [B, S, K, E] * [B, S, 1, E] -> sum(-1) -> [B, S, K]
            SDVariable oneHot = sd.oneHot(topkIdx, numExperts);
            SDVariable probsExp = sd.expandDims(probs, 2);
            topkWeights = sd.sum("router_topk_probs_" + layerIdx, oneHot.mul(probsExp), false, 3);
        }
        if (config.isExpertWeightsNorm()) {
            SDVariable total = sd.sum(topkWeights, true, 2).add(WEIGHT_SUM_EPS);
            topkWeights = topkWeights.div("router_weights_normed_" + layerIdx, total);
        }
        float scale = config.getExpertWeightsScale();
        if (scale != 0.0f && scale != 1.0f) {
            topkWeights = topkWeights.mul("router_weights_scaled_" + layerIdx, (double) scale);
        }
        return new SDVariable[]{topkWeights, topkIdx, probs};
    }

    /**
     * The routing matrix {@code [batch, seq, experts]}: the selected experts' weights, zero elsewhere.
     */
    private static SDVariable buildRouting(SameDiff sd, SDVariable input, int layerIdx, ArchitectureConfig config,
            Map<String, INDArray> weights, DataType dtype, String routerKey, INDArray routerWeight,
            int numExperts, int expertsPerToken) {

        String mlpPrefix = "model.layers." + layerIdx + ".mlp.";
        SDVariable router = sd.var(mlpPrefix + "gate.weight", routerWeight);
        SDVariable logits = QuantizedLinear.matMulFloatOutput(sd, "router_logits_" + layerIdx, input, router,
                weights, routerKey, dtype);

        SDVariable probs;
        int gating = config.getExpertGatingFunc();
        if (gating == ArchitectureConfig.EXPERT_GATING_SOFTMAX) {
            probs = sd.nn().softmax("router_probs_" + layerIdx, logits, -1);
        } else if (gating == ArchitectureConfig.EXPERT_GATING_SIGMOID) {
            probs = sd.nn().sigmoid("router_probs_" + layerIdx, logits);
        } else {
            throw new IllegalStateException("Unsupported expert gating function " + gating
                    + " for layer " + layerIdx + " (expected softmax=1 or sigmoid=2)");
        }

        // exp_probs_b shifts only the SELECTION; the weights stay the unbiased probabilities.
        SDVariable selection = probs;
        String biasKey = "blk." + layerIdx + ".exp_probs_b.bias";
        INDArray correctionBias = weights.get(biasKey);
        if (correctionBias != null) {
            SDVariable bias = sd.var(mlpPrefix + "gate.e_score_correction_bias", correctionBias);
            bias = GGMLDTypePolicy.castTo(bias, "router_bias_cast_" + layerIdx, probs.dataType());
            selection = probs.add("router_selection_" + layerIdx, bias);
        }

        int groups = config.getExpertGroupCount();
        if (groups > 1) {
            selection = restrictToBestGroups(sd, input, layerIdx, selection, groups,
                    config.getExpertGroupUsedCount(), numExperts);
        }

        SDVariable selectedIndices = sd.nn().topK(selection, (double) expertsPerToken, true)[1];
        SDVariable selectedMask = sd.sum("router_selected_mask_" + layerIdx,
                sd.oneHot(selectedIndices, numExperts), false, 2);
        SDVariable weightsOfSelected = probs.mul("router_selected_probs_" + layerIdx, selectedMask);
        if (config.isExpertWeightsNorm()) {
            SDVariable total = sd.sum(weightsOfSelected, true, 2).add(WEIGHT_SUM_EPS);
            weightsOfSelected = weightsOfSelected.div("router_weights_normed_" + layerIdx, total);
        }
        float scale = config.getExpertWeightsScale();
        if (scale != 0.0f && scale != 1.0f) {
            weightsOfSelected = weightsOfSelected.mul("router_weights_scaled_" + layerIdx, (double) scale);
        }
        return weightsOfSelected;
    }

    /**
     * Group-limited routing: keep only the {@code groupsUsed} expert groups whose two best selection
     * scores sum highest; scores of every other group are pushed far below any real score.
     */
    private static SDVariable restrictToBestGroups(SameDiff sd, SDVariable input, int layerIdx,
            SDVariable selection, int groups, int groupsUsed, int numExperts) {
        if (numExperts % groups != 0) {
            throw new IllegalStateException("expert_count " + numExperts + " is not divisible by expert_group_count "
                    + groups);
        }
        int perGroup = numExperts / groups;
        if (perGroup < 2) {
            throw new IllegalStateException("Group-limited routing scores each group by its two best experts but "
                    + "each of the " + groups + " groups holds only " + perGroup);
        }
        if (groupsUsed < 1 || groupsUsed > groups) {
            throw new IllegalStateException("expert_group_used_count " + groupsUsed + " must be in [1, " + groups + "]");
        }
        SDVariable grouped = sd.reshape("router_groups_" + layerIdx, selection, shape(sd, input, groups, perGroup));
        SDVariable topTwo = sd.nn().topK(grouped, 2.0, true)[0];
        SDVariable groupScores = sd.sum("router_group_scores_" + layerIdx, topTwo, false, 3);
        SDVariable keptGroups = sd.nn().topK(groupScores, (double) groupsUsed, true)[1];
        SDVariable groupMask = sd.sum("router_group_mask_" + layerIdx, sd.oneHot(keptGroups, groups), false, 2);
        SDVariable ones = sd.constant(Nd4j.ones(DataType.FLOAT, 1, 1, 1, perGroup));
        SDVariable expertMask = sd.reshape("router_expert_mask_" + layerIdx,
                sd.expandDims(groupMask, 3).mul(ones), shape(sd, input, numExperts));
        // selection where kept, selection - 1e30 elsewhere
        return selection.add("router_selection_masked_" + layerIdx,
                expertMask.sub(1.0).mul(MASKED_SCORE_OFFSET));
    }

    /** SwiGLU over {@code ffn_*_shexp}: the experts that every token passes through. */
    private static SDVariable buildSharedExperts(SameDiff sd, SDVariable input, int layerIdx,
            Map<String, INDArray> weights, DataType dtype, String gateKey, String upKey, String downKey) {
        String mlpPrefix = "model.layers." + layerIdx + ".mlp.shared_experts.";
        SDVariable wGate = sd.var(mlpPrefix + "gate_proj.weight", weights.get(gateKey));
        SDVariable wUp = sd.var(mlpPrefix + "up_proj.weight", weights.get(upKey));
        SDVariable wDown = sd.var(mlpPrefix + "down_proj.weight", weights.get(downKey));
        SDVariable gate = QuantizedLinear.matMul(sd, "shexp_gate_" + layerIdx, input, wGate, weights, gateKey, dtype);
        SDVariable up = QuantizedLinear.matMul(sd, "shexp_up_" + layerIdx, input, wUp, weights, upKey, dtype);
        SDVariable activated = gate.dataType() == up.dataType()
                ? sd.nn().swishMul("shexp_swiglu_" + layerIdx, gate, up)
                : sd.nn().swish(gate).mul("shexp_swiglu_" + layerIdx, up);
        return QuantizedLinear.matMul(sd, "shexp_down_" + layerIdx, activated, wDown, weights, downKey, dtype);
    }

    /** {@code [batch, seq, tail...]} as a shape tensor derived from {@code input}'s dynamic batch and sequence. */
    static SDVariable shape(SameDiff sd, SDVariable input, int... tail) {
        SDVariable[] dims = new SDVariable[2 + tail.length];
        dims[0] = sd.sizeAt(input, 0);
        dims[1] = sd.sizeAt(input, 1);
        for (int i = 0; i < tail.length; i++) {
            dims[i + 2] = sd.constant((long) tail[i]);
        }
        return sd.stack(0, dims);
    }

    private static INDArray requireTensor(Map<String, INDArray> weights, String key) {
        INDArray tensor = weights.get(key);
        if (tensor == null) {
            throw new IllegalStateException("Routed MoE is missing required tensor: " + key);
        }
        return tensor;
    }

    /** A rank-3 expert stack (dense float or GGML-packed UINT8/BYTE with {@code .__q__} companion). */
    private static INDArray requireDenseStack(Map<String, INDArray> weights, String key) {
        INDArray tensor = requireTensor(weights, key);
        if (tensor.rank() != 3) {
            throw new IllegalStateException("Routed MoE expert stack " + key + " must be rank 3 [experts, out, in], "
                    + "got shape " + Arrays.toString(tensor.shape()));
        }
        if (weights.containsKey(key + ".__q__")
                && tensor.dataType() != DataType.BYTE
                && tensor.dataType() != DataType.UBYTE) {
            throw new IllegalStateException("Routed MoE expert stack " + key
                    + " carries a GGML block-packed .__q__ header but tensor dtype is " + tensor.dataType()
                    + " (expected BYTE/UBYTE)");
        }
        return tensor;
    }
}
