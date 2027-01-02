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

package org.eclipse.deeplearning4j.llm.generation;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintConfig;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.sampling.Sampler;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.StopTokenSuppression;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.nd4j.autodiff.listeners.At;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.ExecutionResult;
import org.nd4j.autodiff.samediff.execution.NativeExpertStreamStore;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.common.config.ND4JSystemProperties;

import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AutoregressiveDecode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeStreamFfn;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchConfig;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchEngine;
import org.eclipse.deeplearning4j.llm.generation.kvcache.DsaIndexerCacheRebuilder;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvChunkDiskStore;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvPrefixBlockPool;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PrefixLookupResult;
import org.eclipse.deeplearning4j.llm.generation.speculative.NgramSpeculator;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.autodiff.samediff.execution.DspCompilationMode;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor.NativeExecutionBinding;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor.BindingCaptureException;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.LongPointer;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;

/**
 * Unified LLM inference pipeline that eliminates all manual wiring boilerplate.
 *
 * <p>Handles model loading (from paths or pre-loaded instances), I/O auto-discovery,
 * embedding table extraction, tokenization, and decode loop construction. Users
 * interact with a simple text-in/text-out API:</p>
 *
 * <pre>{@code
 * // With pre-loaded models
 * GenerationPipeline pipeline = GenerationPipeline.create(
 *     GenerationPipelineConfig.builder()
 *         .decoder(decoderSd)
 *         .embedTokens(embedTokensSd)
 *         .tokenizer(myTokenizer)
 *         .build());
 *
 * GenerationResult result = pipeline.generate("Explain transformers.");
 * System.out.println(result.getText());
 * pipeline.close();
 *
 * // With paths (SDZ natively, ONNX via custom modelLoader)
 * GenerationPipeline pipeline = GenerationPipeline.create(
 *     GenerationPipelineConfig.builder()
 *         .decoderPath("/models/decoder.sdz")
 *         .embedTokensPath("/models/embed_tokens.sdz")
 *         .tokenizer(myTokenizer)
 *         .modelLoader(path -> myOnnxImporter.importModel(path))
 *         .build());
 * }</pre>
 *
 * <p>Decoding is always performed by the native {@code autoregressive_decode} C++ op
 * ({@link AutoregressiveDecode}), which runs the full decode loop in C++ and eliminates
 * per-step Java&lt;&rarr;C++ round-trips.</p>
 *
 * <p>For VLM (vision-language model) use cases, call
 * {@link #generate(INDArray, int[])} with pre-built embeddings that include
 * merged vision and text tokens.</p>
 *
 * <h2>Continue generation (resume / incremental decode)</h2>
 * <p>For single-model in-graph-KV (GGUF) decoders, {@link #startSession(String, int)} returns a
 * {@link GenerationSession} that <em>resumes</em> autoregressive decoding across multiple calls,
 * reusing the already-populated in-graph KV cache — no session reset, no re-prefill — bounded by the
 * pre-sized KV buffer (the model's context ceiling). This lets a caller self-heal a truncated result
 * (finishReason {@code MAX_TOKENS}) by continuing into the unused context budget instead of
 * re-prefilling {@code prompt + textSoFar}:</p>
 * <pre>{@code
 * try (GenerationSession s = pipeline.startSession(prompt, contextLen - promptLen)) {
 *     GenerationResult r = s.generate(64);
 *     while (r.isTruncated() && s.getRemainingCapacity() > 0) r = s.continueGeneration(64);
 *     String full = s.getFullText();
 * }
 * }</pre>
 * <p>For greedy decoding with the default repetition penalty, one logical generation spread over K
 * session calls is token-for-token identical to a single {@code generate()} of the summed budget.
 * A session is thread-confined and only one may be open per pipeline at a time. See
 * {@link #startSession(String, int)} for the full contract.</p>
 *
 * @see GenerationPipelineConfig
 * @see AutoregressiveDecode
 * @see GenerationResult
 * @see ModelIOConfig
 * @see GenerationSession
 */
@Slf4j
public class GenerationPipeline implements AutoCloseable {

    /** Explicit decode-diagnostics switch ({@link ND4JSystemProperties#VLM_DECODE_DIAGNOSTICS}). */
    static final boolean DECODE_DIAGNOSTICS = Boolean.parseBoolean(
            System.getProperty(ND4JSystemProperties.VLM_DECODE_DIAGNOSTICS, "false"));

    // ---- Core components ----

    @Getter
    private final SameDiff decoder;

    /** Optional NVMe SSD / tiered MoE expert streaming store attached to or discovered from {@link #decoder}. */
    @Getter
    private volatile NativeExpertStreamStore expertStreamStore;

    /** Live SSD expert streaming telemetry snapshot, or {@code null} when SSD expert offload is not active. */
    public NativeExpertStreamStore.Stats getExpertStreamStats() {
        NativeExpertStreamStore store = this.expertStreamStore;
        return store != null ? store.getStats() : null;
    }

    private static NativeExpertStreamStore discoverExpertStreamStore(SameDiff decoder, GenerationPipelineConfig config) {
        if (config != null && config.getExpertStreamStore() != null) {
            return config.getExpertStreamStore();
        }
        if (decoder == null) {
            return null;
        }
        for (DifferentialFunction fn : decoder.ops()) {
            if (fn instanceof MoeStreamFfn || (fn != null && "moe_stream_ffn".equals(fn.opName()))) {
                long[] iArgs = fn instanceof org.nd4j.linalg.api.ops.DynamicCustomOp
                        ? ((org.nd4j.linalg.api.ops.DynamicCustomOp) fn).iArgs() : null;
                if (iArgs != null && iArgs.length >= 1) {
                    NativeExpertStreamStore found = NativeExpertStreamStore.lookup(iArgs[0]);
                    if (found != null) {
                        return found;
                    }
                }
            }
        }
        return null;
    }

    /** ADR 0107 V2: original KV placeholder dtypes/shapes recorded before the INT8 (row-inline)
     *  conversion in prefillWarmupAndFreeze — restored in close() because the decoder SameDiff
     *  may be shared with later pipelines using a non-quantised strategy. */
    private Map<String, DataType> kvPlaceholderOriginalDtypes;
    private Map<String, long[]> kvPlaceholderOriginalShapes;

    /** True once this pipeline stamped its native KV quantization format (INT8 / FP8 E4M3 / FP8 E5M2) on the
     *  decoder's KV-cache attention ops in prefillWarmupAndFreeze; close() puts them back to INT8 because the
     *  decoder SameDiff may be shared with later pipelines. */
    private boolean kvQuantFormatApplied;

    @Getter
    private final SameDiff embedTokens;

    private final Tokenizer tokenizer;

    /** Metadata retained by the model importer instead of being discarded with the source container. */
    private final ModelMetadata modelMetadata;

    /** Tokenizer/importer-owned control-token vocabulary used by constrained decoding. */
    private final Set<Integer> specialTokenIds;

    /** Decoded control-token lexemes, retained because added tokens may not support string-to-id lookup. */
    private final List<String> specialTokenPieces;

    /**
     * The per-step token decision of the Java-side decode loops (unconstrained native sampler
     * chain, or the device-masked constrained path with its opt-in candidate diagnostics).
     */
    private final DecodeTokenSampler tokenSampler;

    @Getter
    private final ModelIOConfig ioConfig;

    private final GenerationPipelineConfig config;

    /** Resolved hardware- and model-aware runtime sizing envelope for this pipeline. */
    private final GenerationRuntimeBudget.RuntimeEnvelope runtimeEnvelope;

    /** Return model-owned metadata preserved across import and enriched from graph inspection. */
    public ModelMetadata getModelMetadata() {
        return modelMetadata;
    }

    /** Return the resolved runtime sizing envelope for this pipeline. */
    public GenerationRuntimeBudget.RuntimeEnvelope getRuntimeEnvelope() {
        return runtimeEnvelope;
    }

    /** Return the pre-allocation {@link AutoFitAdmissionPlanner.AdmissionReceipt} for this pipeline. */
    public AutoFitAdmissionPlanner.AdmissionReceipt getAdmissionReceipt() {
        return runtimeEnvelope != null ? runtimeEnvelope.getAdmissionReceipt() : null;
    }

    /** Statistics from the most recent {@link PipelinedDecodeFeedbackController} execution. */
    private volatile PipelinedDecodeFeedbackController.Stats lastPipelinedDecodeStats;

    /** Most recently active decoder {@link DynamicShapePlanExecutor} for cross-thread status inspection. */
    private volatile DynamicShapePlanExecutor activeDecoderExecutor;

    /**
     * Per-mask dirty-column watermark (exclusive upper bound of columns ever written non-maskVal)
     * for stable prefill causal mask buffers. Keyed by reference identity to avoid INDArray.equals().
     */
    private final IdentityHashMap<INDArray, Integer> prefillCausalMaskDirtyCols = new IdentityHashMap<>();

    private int getPrefillCausalMaskDirtyCol(INDArray target) {
        synchronized (prefillCausalMaskDirtyCols) {
            Integer val = prefillCausalMaskDirtyCols.get(target);
            return val != null ? val : -1;
        }
    }

    private void setPrefillCausalMaskDirtyCol(INDArray target, int dirtyCol) {
        synchronized (prefillCausalMaskDirtyCols) {
            prefillCausalMaskDirtyCols.entrySet().removeIf(
                    e -> e.getKey() == null || e.getKey().wasClosed());
            prefillCausalMaskDirtyCols.put(target, dirtyCol);
        }
    }

    private INDArray getOrBuildLowerTriangularMaskTile(
            int size, DataType dtype, InGraphKvState reuseState, List<INDArray> localOwned) {
        String key = "triMask:" + size + ":" + dtype;
        if (reuseState != null) {
            INDArray cached = reuseState.reusedScratch.get(key);
            if (cached != null && !cached.wasClosed()) {
                return cached;
            }
        }
        INDArray tile = buildLowerTriangularMaskTile(size, dtype);
        if (reuseState != null) {
            reuseState.reusedScratch.put(key, tile);
        } else if (localOwned != null) {
            localOwned.add(tile);
        }
        return tile;
    }

    /**
     * Live DSP plan phase name ({@code SLOT_BY_SLOT}, {@code SHAPES_FROZEN}, {@code REPLAYING})
     * of the active decoder executor, or {@code null} if no native plan has been created yet.
     * Safe to call from any thread (e.g. HTTP status polling) without creating a thread-local session.
     */
    public String getDecoderPlanPhase() {
        DynamicShapePlanExecutor exec = this.activeDecoderExecutor;
        if (exec == null) return null;
        try {
            PlanPhase phase = exec.getPlanPhase();
            return phase != null ? phase.name() : null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    /**
     * Post-freeze execution count of the active decoder DSP plan, or {@code -1} if shapes are
     * not yet frozen or no native plan exists. Safe to call from any thread.
     */
    public int getDecoderFrozenExecutionCount() {
        DynamicShapePlanExecutor exec = this.activeDecoderExecutor;
        if (exec == null) return -1;
        try {
            return exec.getFrozenExecutionCount();
        } catch (Throwable ignored) {
            return -1;
        }
    }

    /** Return stats from the most recent pipelined decode run (or {@code null} if none yet). */
    public PipelinedDecodeFeedbackController.Stats getLastPipelinedDecodeStats() {
        return lastPipelinedDecodeStats;
    }

    /**
     * Create a {@link PipelinedDecodeFeedbackController} for the given decode lanes using this
     * pipeline's configured {@code decodePipelineDepth} (at least 1).
     */
    public PipelinedDecodeFeedbackController createPipelinedDecodeController(
            List<PipelinedDecodeFeedbackController.LaneSpec> lanes) {
        Objects.requireNonNull(lanes, "lanes");
        int depth = config != null ? Math.max(1, config.getDecodePipelineDepth()) : 1;
        return new PipelinedDecodeFeedbackController(
                lanes.toArray(new PipelinedDecodeFeedbackController.LaneSpec[0]), depth);
    }

    /**
     * Run multi-lane pipelined decode with lagged async token collection and deterministic
     * overrun rollback using this pipeline's configured {@code decodePipelineDepth}.
     */
    public List<PipelinedDecodeFeedbackController.CommittedToken> runPipelinedDecode(
            List<PipelinedDecodeFeedbackController.LaneSpec> lanes,
            PipelinedDecodeFeedbackController.StepBackend backend) {
        int depth = config != null ? Math.max(1, config.getDecodePipelineDepth()) : 1;
        return runPipelinedDecode(lanes, depth, backend);
    }

    /**
     * Run multi-lane pipelined decode with an explicit {@code pipelineDepth}, recording
     * controller stats onto {@link #getLastPipelinedDecodeStats()}.
     */
    public List<PipelinedDecodeFeedbackController.CommittedToken> runPipelinedDecode(
            List<PipelinedDecodeFeedbackController.LaneSpec> lanes,
            int pipelineDepth,
            PipelinedDecodeFeedbackController.StepBackend backend) {
        Objects.requireNonNull(lanes, "lanes");
        Objects.requireNonNull(backend, "backend");
        PipelinedDecodeFeedbackController controller = new PipelinedDecodeFeedbackController(
                lanes.toArray(new PipelinedDecodeFeedbackController.LaneSpec[0]),
                Math.max(1, pipelineDepth));
        List<PipelinedDecodeFeedbackController.CommittedToken> committed =
                controller.runToCompletion(backend);
        lastPipelinedDecodeStats = controller.getStats();
        return committed;
    }

    /**
     * Create a multi-stream {@link ContinuousBatchEngine} backed by this pipeline's
     * {@link Tokenizer}, {@link ModelMetadata}, and stop-token configuration with a custom
     * {@link ContinuousBatchEngine.BatchStepBackend}.
     */
    public ContinuousBatchEngine createContinuousBatchEngine(
            ContinuousBatchConfig batchConfig,
            ContinuousBatchEngine.BatchStepBackend stepBackend,
            int numLayers,
            int numKvHeads,
            int headDim,
            DataType kvDtype) {
        Objects.requireNonNull(batchConfig, "batchConfig");
        Objects.requireNonNull(stepBackend, "stepBackend");
        int eosTokenId = resolveEosTokenId(getSamplingConfig());
        Set<Integer> chatStops = Collections.emptySet();
        if (tokenizer != null && (config == null || config.isInheritChatTemplateStopTokenIds())) {
            String activeTemplateText = effectiveChatTemplateText();
            if (activeTemplateText != null && !activeTemplateText.isBlank()) {
                chatStops = tokenizer.getChatTemplateStopTokenIds(activeTemplateText);
            }
        }
        Set<Integer> stops = config != null && tokenizer != null
                ? buildStopTokenIds(eosTokenId, config, modelMetadata, tokenizer, chatStops)
                : new LinkedHashSet<>();
        if (stops.isEmpty()) {
            if (eosTokenId >= 0) {
                stops.add(eosTokenId);
            }
            if (config != null && config.getAdditionalStopTokenIds() != null) {
                stops.addAll(config.getAdditionalStopTokenIds());
            }
            if (modelMetadata != null && modelMetadata.getStopTokenIds() != null) {
                stops.addAll(modelMetadata.getStopTokenIds());
            }
            if (tokenizer != null) {
                stops.addAll(tokenizer.getGenerationStopTokenIds());
            }
            stops.addAll(chatStops);
        }
        return new ContinuousBatchEngine(
                batchConfig,
                stepBackend,
                tokenizer,
                modelMetadata,
                numLayers,
                numKvHeads,
                headDim,
                kvDtype,
                stops);
    }

    /**
     * Create a multi-stream {@link ContinuousBatchEngine} using this pipeline's {@code decoder}
     * graph for chunked prefill and {@code pagedDecodeGraph} (built via
     * {@code LLaMAArchitecture.buildPagedDecodeGraph}) for batched multi-stream paged decode.
     */
    public ContinuousBatchEngine createPagedContinuousBatchEngine(
            ContinuousBatchConfig batchConfig,
            SameDiff pagedDecodeGraph,
            int numLayers,
            int numKvHeads,
            int headDim,
            DataType kvDtype) {
        Objects.requireNonNull(batchConfig, "batchConfig");
        Objects.requireNonNull(pagedDecodeGraph, "pagedDecodeGraph");
        ContinuousBatchEngine.PagedSameDiffStepBackend stepBackend =
                new ContinuousBatchEngine.PagedSameDiffStepBackend(
                        decoder,
                        pagedDecodeGraph,
                        numLayers,
                        numKvHeads,
                        headDim,
                        kvDtype,
                        batchConfig.getRopeFreqBase(),
                        batchConfig.getRopeFreqScale(),
                        batchConfig.getRopeRotaryDims());
        return createContinuousBatchEngine(batchConfig, stepBackend, numLayers, numKvHeads, headDim, kvDtype);
    }

    /**
     * Returns {@code true} when this pipeline's decoder uses in-graph KV caches and/or recurrent/QSA
     * states supported by {@link org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend}.
     */
    public boolean supportsHybridContinuousBatching() {
        return decoder != null
                && org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend.supportsDecoder(
                        decoder, ioConfig);
    }

    /**
     * Create a multi-stream {@link ContinuousBatchEngine} backed by
     * {@link org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend} for hybrid
     * and in-graph KV-cache decoders (e.g. Qwen4 GDN+QSA+PLE, Qwen3.5/3.6/3.8 GDN, NemoChonk DSA,
     * Gemma-4 sliding+full). Manages zero-copy {@code [maxStreams, ...]} native GPU slabs directly
     * without allocating unused {@code PagedKVCache} pools.
     */
    public ContinuousBatchEngine createHybridContinuousBatchEngine(ContinuousBatchConfig batchConfig) {
        Objects.requireNonNull(batchConfig, "batchConfig");
        if (decoder == null) {
            throw new IllegalStateException("Decoder graph is required for hybrid continuous batching");
        }
        prepareQuantizedKvPlaceholdersIfNeeded();
        int numLayers = Math.max(1, modelMetadata != null && modelMetadata.getNumLayers() > 0
                ? modelMetadata.getNumLayers() : 1);
        int numKvHeads = Math.max(1, modelMetadata != null && modelMetadata.getNumKvHeads() > 0
                ? modelMetadata.getNumKvHeads() : 1);
        int headDim = Math.max(1, modelMetadata != null && modelMetadata.getHeadDim() > 0
                ? modelMetadata.getHeadDim() : 64);
        org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend stepBackend =
                new org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend(
                        decoder,
                        ioConfig,
                        config,
                        batchConfig.getMaxStreams(),
                        batchConfig.getMaxContextLength(),
                        kvPlaceholderOriginalShapes,
                        org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend
                                .resolvePerBatchPositionsEnabled());
        DataType resolvedKvDtype = resolveConfiguredKvDataType();
        return createContinuousBatchEngine(
                batchConfig, stepBackend, numLayers, numKvHeads, headDim, resolvedKvDtype);
    }

    /**
     * Create a universal {@link ContinuousBatchEngine} backed by this pipeline's standard
     * {@code decoder} graph (works for HuggingFace {@code AutoModel}, {@code .sdz}, and any
     * architecture without a dedicated paged decode graph, enabling priority scheduling,
     * backpressure, deadlines, cancellation, streaming stop holdback, speculation, and SLOs).
     * Automatically selects {@link org.eclipse.deeplearning4j.llm.generation.batch.HybridStatefulStepBackend}
     * for in-graph KV / hybrid recurrent decoders (such as Qwen4) so multi-stream {@code C2/C4/C8}
     * serving runs with full per-slot state isolation instead of stateless re-evaluation.
     */
    public ContinuousBatchEngine createUniversalContinuousBatchEngine(ContinuousBatchConfig batchConfig) {
        Objects.requireNonNull(batchConfig, "batchConfig");
        if (supportsHybridContinuousBatching()) {
            return createHybridContinuousBatchEngine(batchConfig);
        }
        int numLayers = Math.max(1, modelMetadata != null && modelMetadata.getNumLayers() > 0
                ? modelMetadata.getNumLayers() : 1);
        int numKvHeads = Math.max(1, modelMetadata != null && modelMetadata.getNumKvHeads() > 0
                ? modelMetadata.getNumKvHeads() : 1);
        int headDim = Math.max(1, modelMetadata != null && modelMetadata.getHeadDim() > 0
                ? modelMetadata.getHeadDim() : 64);
        ContinuousBatchEngine.BatchStepBackend stepBackend =
                new ContinuousBatchEngine.StandardDecoderStepBackend(
                        decoder,
                        ioConfig != null ? ioConfig.getInputIdsName() : "input_ids",
                        ioConfig != null ? ioConfig.getLogitsOutputName() : "lm_logits");
        DataType resolvedKvDtype = resolveConfiguredKvDataType();
        return createContinuousBatchEngine(
                batchConfig, stepBackend, numLayers, numKvHeads, headDim, resolvedKvDtype);
    }

    private DataType resolveConfiguredKvDataType() {
        DataType resolvedKvDtype = DataType.FLOAT;
        if (decoder != null && ioConfig != null && ioConfig.getKvCachePrefix() != null) {
            String prefix = ioConfig.getKvCachePrefix();
            for (SDVariable v : decoder.variables()) {
                if (v != null && v.name() != null && v.name().startsWith(prefix)
                        && v.dataType() != null && v.dataType().isFPType()) {
                    resolvedKvDtype = v.dataType();
                    break;
                }
            }
        }
        if (resolvedKvDtype == DataType.FLOAT && embeddingTable != null
                && embeddingTable.dataType() != null && embeddingTable.dataType().isFPType()) {
            resolvedKvDtype = embeddingTable.dataType();
        }
        return resolvedKvDtype;
    }

    private void prepareQuantizedKvPlaceholdersIfNeeded() {
        if (decoder == null || config == null
                || config.getKvCacheStrategy() != KvCacheStrategy.QUANTIZED
                || config.getKvQuantFormat() <= 0) {
            return;
        }
        ModelIOConfig.KVCacheNames kvInputNames = ModelIOConfig.findKVCacheInputNames(decoder);
        if (kvInputNames == null || kvInputNames.keyNames.isEmpty()) {
            return;
        }
        Map<String, DataType> kvInt8 = new LinkedHashMap<>();
        for (int i = 0; i < kvInputNames.keyNames.size(); i++) {
            String kName = kvInputNames.keyNames.get(i);
            String vName = kvInputNames.valueNames.get(i);
            if (decoder.hasVariable(kName) && decoder.getVariable(kName).dataType() != DataType.INT8) {
                kvInt8.put(kName, DataType.INT8);
            }
            if (decoder.hasVariable(vName) && decoder.getVariable(vName).dataType() != DataType.INT8) {
                kvInt8.put(vName, DataType.INT8);
            }
        }
        if (!kvInt8.isEmpty()) {
            if (kvPlaceholderOriginalDtypes == null) {
                kvPlaceholderOriginalDtypes = new LinkedHashMap<>();
                kvPlaceholderOriginalShapes = new LinkedHashMap<>();
                for (String kvn : kvInt8.keySet()) {
                    kvPlaceholderOriginalDtypes.put(kvn, decoder.getVariable(kvn).dataType());
                    long[] declared = decoder.getVariable(kvn).getShape();
                    kvPlaceholderOriginalShapes.put(kvn, declared != null ? declared.clone() : null);
                }
            }
            decoder.convertDataTypes(kvInt8);
            for (String kvn : kvInt8.keySet()) {
                long[] declared = decoder.getVariable(kvn).getShape();
                if (declared != null && declared.length == 4) {
                    decoder.getVariable(kvn).setShape(declared[0], declared[1], declared[2], -1);
                }
            }
        }
        if (!kvQuantFormatApplied) {
            int nativeKvFormat = mapConfiguredKvQuantFormat(config.getKvQuantFormat());
            int attentionOps = applyKvQuantFormat(decoder, nativeKvFormat);
            if (attentionOps == 0 && nativeKvFormat != KVCacheQuantize.FORMAT_INT8) {
                throw new IllegalStateException("KV quantization format " + nativeKvFormat
                        + " is decoded by the dot_product_attention_v2 KV-cache ops, but the decoder has none.");
            }
            kvQuantFormatApplied = true;
        }
    }

    /** Declared model context window length in tokens (0 if unknown). */
    public int getDeclaredContextLength() {
        return runtimeEnvelope != null ? runtimeEnvelope.getDeclaredContextLength() : modelMetadata.getContextLength();
    }

    /** Effective maxPrefillLength enforced by this pipeline (0 if unbounded/variable). */
    public int getEffectiveMaxPrefillLength() {
        return config.getMaxPrefillLength();
    }

    /** Effective maxKvCacheLength enforced by this pipeline (0 if unbounded/variable). */
    public int getEffectiveMaxKvCacheLength() {
        return config.getMaxKvCacheLength();
    }

    /** Effective fixed prefill chunk size (0 if monolithic prefill). */
    public int getEffectivePrefillChunkSize() {
        return config.getPrefillChunkSize();
    }

    /** Immutable snapshot of live chunked-prefill progress for UI/serving status telemetry. */
    public static final class PrefillProgress {
        private final int chunkIndex;
        private final int totalChunks;
        private final int processedTokens;
        private final int totalTokens;
        private final int reusedPrefixTokens;
        private final long startedAtMs;

        public PrefillProgress(int chunkIndex, int totalChunks, int processedTokens,
                               int totalTokens, int reusedPrefixTokens, long startedAtMs) {
            this.chunkIndex = chunkIndex;
            this.totalChunks = totalChunks;
            this.processedTokens = processedTokens;
            this.totalTokens = totalTokens;
            this.reusedPrefixTokens = reusedPrefixTokens;
            this.startedAtMs = startedAtMs;
        }

        public int getChunkIndex() { return chunkIndex; }
        public int getTotalChunks() { return totalChunks; }
        public int getProcessedTokens() { return processedTokens; }
        public int getTotalTokens() { return totalTokens; }
        public int getReusedPrefixTokens() { return reusedPrefixTokens; }
        public long getStartedAtMs() { return startedAtMs; }
    }

    private volatile PrefillProgress activePrefillProgress;
    private volatile java.util.function.Consumer<PrefillProgress> prefillProgressListener;

    /** Live chunked-prefill progress snapshot while chunked prefill is running, or {@code null} otherwise. */
    public PrefillProgress getActivePrefillProgress() {
        return activePrefillProgress;
    }

    /** Optional listener notified as chunked prefill advances across chunks (or {@code null} to clear). */
    public void setPrefillProgressListener(java.util.function.Consumer<PrefillProgress> listener) {
        this.prefillProgressListener = listener;
    }

    private void publishPrefillProgress(PrefillProgress progress) {
        this.activePrefillProgress = progress;
        java.util.function.Consumer<PrefillProgress> listener = this.prefillProgressListener;
        if (listener != null && progress != null) {
            try {
                listener.accept(progress);
            } catch (RuntimeException ignored) {
                // Telemetry listeners must never abort prefill.
            }
        }
    }

    /**
     * The active sampling configuration, applied to every subsequent {@code generate} / {@code startSession}
     * call. Initialized from {@link GenerationPipelineConfig#getSamplingConfig()} and mutable at runtime via
     * {@link #setSamplingConfig(SamplingConfig)}, so one loaded pipeline (a single multi-GB model load) can be
     * driven with many sampling strategies without rebuilding. Sampling is pure logits post-processing and
     * never touches graph shapes or the frozen DSP plan, so swapping it between generations is free.
     *
     * <p>{@code volatile} for safe publication; generation on a pipeline is single-threaded (it binds one
     * frozen DSP plan + KV buffer set — see {@link GenerationSession}). A change takes effect on the next
     * generation; an already-open session keeps the sampler it captured at {@code startSession}
     * (see {@link InGraphKvState#sampling}).</p>
     */
    private volatile SamplingConfig activeSamplingConfig;

    /** Template-owned assistant turn terminators active only during generateChat(). */
    private volatile Set<Integer> activeChatStopTokenIds = Collections.emptySet();

    /**
     * P02 adaptive speculative depth (K bucket), adjusted ONLY at generation
     * boundaries - never per token, never via environment polling.
     *
     * <p>Hysteresis contract (reviewer P02): the bucket moves at most one step
     * per generation, based on the PREVIOUS generation's sequential-prefix
     * acceptance. A generation that ends below {@link #SPEC_K_ACCEPTANCE_FLOOR}
     * drops the bucket (eventually to 0 = the validated no-spec activeWindow=1
     * case); one above {@link #SPEC_K_ACCEPTANCE_CEILING} raises it (capped by
     * the configured maximum and by the window substrate's W-1 capacity). K=0
     * collapses natively to activeWindow=1 on the same window plan
     * (proposedCount==0), so a dropped bucket never re-captures a plan and never reloads the
     * model. Reported through {@link #getAdaptiveSpecK()} for metrics.</p>
     */
    private volatile int adaptiveSpecK = -1;   // -1 = not yet initialized
    private volatile int lastGenProposed = 0;
    private volatile int lastGenAccepted = 0;
    /** Consecutive scalar-only generations at K=0 before a bounded K=1 probe. */
    private volatile int scalarOnlyStreak = 0;

    /** Previous-generation acceptance (accepted/proposed) below which K drops. */
    static final double SPEC_K_ACCEPTANCE_FLOOR = 0.02;
    /** Previous-generation acceptance above which K rises. */
    static final double SPEC_K_ACCEPTANCE_CEILING = 0.30;
    /**
     * Ceiling as a fraction of the per-K emitted maximum. The shipped default
     * is the multi-row commit (up to K accepted drafts per K-step). The opt-out
     * single-row commit ({@code SD_MTP_MULTI_ROW_COMMIT=0} /
     * {@code -Dnd4j.mtp.multiRowCommit=0}) emits at most one accepted draft per
     * step, so its emitted-acceptance ceiling is 1/K; the raise signal compares
     * against this fraction of that maximum so a good draft chain can still climb
     * from deeper buckets in both modes (review finding 6).
     */
    static final double SPEC_K_CEILING_CAP_FRACTION = 0.8;
    /** Scalar-only generations tolerated at K=0 before a bounded K=1 probe. */
    static final int SPEC_K_PROBE_INTERVAL = 8;
    /**
     * Frozen executions after which a capturing decode plan should be replaying. Plans capture
     * within a few steps of freezing (a 5-token decode already replays); a decode that ends
     * earlier never reaches capture, which is not a degradation worth an error.
     */
    static final int FROZEN_EXECUTIONS_TO_REACH_CAPTURE = 16;

    enum DecodePolicyKind {
        GREEDY,
        SAMPLE,
        SPECULATIVE,
        CONTRASTIVE,
        BEAM
    }

    static final class DecodePolicy {
        final DecodePolicyKind kind;
        final int batchMax;
        final int windowMax;
        final boolean needsHiddenState;
        /**
         * A SPECULATIVE policy whose windows are verified with the speculative-sampling rule of the pipeline's
         * sampler (temperature / top-k / top-p / penalties) instead of argmax equality. The native sampler
         * strategy of such a policy is SAMPLE, not SPECULATIVE (which the native loop reads as greedy).
         */
        final boolean sampledVerification;

        DecodePolicy(DecodePolicyKind kind, int batchMax, int windowMax, boolean needsHiddenState) {
            this(kind, batchMax, windowMax, needsHiddenState, false);
        }

        DecodePolicy(DecodePolicyKind kind, int batchMax, int windowMax, boolean needsHiddenState,
                     boolean sampledVerification) {
            this.kind = kind;
            this.batchMax = batchMax;
            this.windowMax = windowMax;
            this.needsHiddenState = needsHiddenState;
            this.sampledVerification = sampledVerification;
        }

        boolean isScalarNativePolicy() {
            return batchMax == 1 && windowMax == 1 && !needsHiddenState;
        }
    }

    // ---- Derived state ----

    /** Embedding weight table for direct token-to-embedding lookup (bypasses SameDiff.output()). */
    private final INDArray embeddingTable;

    /**
     * Whether {@link #embeddingTable} is the pipeline's own FLOAT copy of a reduced-precision
     * model table ({@link #decodeEmbeddingTable}) rather than the model's array. Closed in
     * {@link #close()}: a pipeline per request would otherwise leave one table-sized buffer
     * per pipeline for garbage collection to find.
     */
    private final boolean ownsEmbeddingTable;

    /** Resolved hidden size of the model. */
    private final long hiddenSize;

    /** Input variable name for the embed_tokens model. */
    private final String embedInputName;

    /** Output variable names for the embed_tokens model. */
    private final String[] embedOutputNames;

    /** Pre-loaded draft decoder for speculative decoding (null if disabled). */
    private final SameDiff draftDecoder;

    /** Whether the pipeline owns the loaded models (and should close them). */
    private final boolean ownsDecoder;
    private final boolean ownsEmbedTokens;
    private final boolean ownsDraftDecoder;

    /**
     * The single active continuation {@link GenerationSession} on this pipeline, or {@code null}.
     * Lock-free coordination: {@code startSession} CAS-sets {@code null → session};
     * {@link GenerationSession#close()} CAS-clears it. Only one session may be open at a time because
     * it binds the decoder's single frozen DSP plan + KV buffers. See the concurrency contract on
     * {@link GenerationSession}.
     */
    private final AtomicReference<GenerationSession> activeSession = new AtomicReference<>(null);
    private static final AtomicLong SESSION_ID_COUNTER = new AtomicLong(0);
    private static final String ACTUAL_SEQUENCE_LENGTH_NAME = "actual_sequence_length";
    private static final String TARGET_HIDDEN_STATES_NAME = "target_hidden_states";
    private static final String MTP_INPUT_IDS_NAME = "mtp_input_ids";
    private static final String MTP_TARGET_HIDDEN_NAME = "mtp_target_hidden_states";
    private static final String MTP_POSITION_OFFSET_NAME = "mtp_position_offset";
    private static final String MTP_CACHE_POSITION_NAME = "mtp_cache_position";
    private static final String MTP_CAUSAL_MASK_NAME = "mtp_causal_mask";
    private static final String MTP_KEY_CACHE_NAME = "mtp_past_key_values.0.key";
    private static final String MTP_VALUE_CACHE_NAME = "mtp_past_key_values.0.value";
    private static final String MTP_KEY_STATES_NAME = "mtp_key_states";
    private static final String MTP_VALUE_STATES_NAME = "mtp_value_states";
    private static final String MTP_HIDDEN_STATES_NAME = "mtp_hidden_states";
    private static final String MTP_LOGITS_NAME = "mtp_logits";

    /**
     * Fixed-buffer decode state retained between independent one-shot generations and continuation
     * sessions. Ownership transfers back to the pipeline when a session closes, then to the next
     * compatible caller. Keeping the same state preserves the frozen DSP plan, captured CUDA graph,
     * and every external-input device address; the next prefill overwrites the retained buffers in
     * place. Only {@code maxPrefillLength > 0} populates this cache. Freed in {@link #close()}.
     * Thread-confined to the pipeline's decode thread.
     */
    private InGraphKvState cachedFixedBufferState;
    /**
     * The decoder's in-place recurrent commit flag (INT32 scalar, see
     * {@link ModelIOConfig#RECURRENT_STATE_COMMIT_NAME}), or null when the graph has none.
     * One array per pipeline: every execution feeds it (always 0 on the host side), so
     * the target plan binds this buffer, and the native decode loop, which receives the
     * same array, sets it on the device only around steps that commit state in place.
     */
    private INDArray recurrentCommitFlag;
    /** Retain retryable failed binding cleanup; never abandon its borrowed input owners. */
    private InGraphKvState pendingFailedBindingCleanup;

    /**
     * Stable-address prefill inputs for the pre-built-embeddings entry point used by VLMs.
     * The frozen prefill plan captures these addresses just like the token-only path captures
     * {@link InGraphKvState#prefillInputMap}; subsequent pages overwrite their contents in place.
     * Thread-confined to the pipeline's decode thread and released in {@link #close()}.
     */
    private Map<String, INDArray> cachedEmbeddingPrefillInputMap;

    /** Fixed decode/KV arrays created by the VLM embedding entry point and borrowed by DSP replay. */
    private EmbeddingDecodeState cachedEmbeddingDecodeState;

    /**
     * Cross-request KV prefix block pool. Non-null when
     * {@link GenerationPipelineConfig#isPrefixCacheEnabled()} is {@code true}. Shared
     * across all generate() and startSession() calls on this pipeline instance. Freed in
     * {@link #close()}.
     */
    @Getter
    private final KvPrefixBlockPool prefixBlockPool;

    /** Static decoding/speculation capabilities resolved once from the loaded decoder graph. */
    private final boolean nativeSpeculationSupported;
    private final String nativeSpeculationDisabledReason;
    private final boolean bundledMtpDetected;
    private final boolean bundledMtpActive;
    private final String bundledMtpDisabledReason;
    private volatile String mtpHeadSource;
    private volatile String mtpHeadFormat;
    private volatile String mtpHeadPath;
    /** Cumulative speculative decoding telemetry across generations on this pipeline. */
    private final AtomicLong cumulativeSpeculativeProposed = new AtomicLong(0L);
    private final AtomicLong cumulativeSpeculativeAccepted = new AtomicLong(0L);
    private final AtomicLong cumulativeSpeculativeSteps = new AtomicLong(0L);
    private volatile double lastDecodeTokensPerSecond = 0.0;
    private volatile double lastSpeculativeAcceptanceRate = 0.0;

    private GenerationPipeline(
            SameDiff decoder, boolean ownsDecoder,
            SameDiff embedTokens, boolean ownsEmbedTokens,
            Tokenizer tokenizer,
            ModelMetadata modelMetadata,
            ModelIOConfig ioConfig,
            INDArray embeddingTable, boolean ownsEmbeddingTable,
            long hiddenSize,
            String embedInputName, String[] embedOutputNames,
            SameDiff draftDecoder, boolean ownsDraftDecoder,
            GenerationPipelineConfig config,
            KvPrefixBlockPool prefixBlockPool,
            GenerationRuntimeBudget.RuntimeEnvelope runtimeEnvelope) {
        this.decoder = decoder;
        this.ownsDecoder = ownsDecoder;
        this.embedTokens = embedTokens;
        this.ownsEmbedTokens = ownsEmbedTokens;
        this.tokenizer = tokenizer;
        this.modelMetadata = modelMetadata == null ? ModelMetadata.empty() : modelMetadata;
        Set<Integer> protocolTokens = new HashSet<>(tokenizer.getSpecialTokenIds());
        protocolTokens.addAll(this.modelMetadata.getSpecialTokenIds());
        Map<String, Integer> addedTokens = tokenizer.getAddedTokens();
        Integer nativeStartId = addedTokens.get(
                ChatTemplate.NATIVE_TOOL_CALL_START);
        Integer nativeEndId = addedTokens.get(
                ChatTemplate.NATIVE_TOOL_CALL_END);
        if (nativeStartId != null && nativeStartId >= 0
                && nativeEndId != null && nativeEndId >= 0) {
            protocolTokens.add(nativeStartId);
            protocolTokens.add(nativeEndId);
        }
        this.specialTokenIds = Collections.unmodifiableSet(protocolTokens);
        this.specialTokenPieces = decodeSpecialTokenPieces(tokenizer, protocolTokens);
        this.tokenSampler = DecodeTokenSampler.builder()
                .specialTokenIds(this.specialTokenIds)
                .specialTokenPieces(this.specialTokenPieces)
                .diagnostics(ConstraintCandidateDiagnostics.fromSystemProperties())
                .nonFiniteContext(this::dspNonFiniteContext)
                .build();
        this.ioConfig = ioConfig;
        this.embeddingTable = embeddingTable;
        this.ownsEmbeddingTable = ownsEmbeddingTable;
        this.hiddenSize = hiddenSize;
        this.embedInputName = embedInputName;
        this.embedOutputNames = embedOutputNames;
        this.draftDecoder = draftDecoder;
        this.ownsDraftDecoder = ownsDraftDecoder;
        this.config = config;
        this.prefixBlockPool = prefixBlockPool;
        this.runtimeEnvelope = runtimeEnvelope != null
                ? runtimeEnvelope
                : GenerationRuntimeBudget.plan(
                        this.modelMetadata,
                        config.getKvCacheStrategy(),
                        config.getKvQuantFormat(),
                        config.getTurboQuantBits(),
                        0L,
                        false,
                        config.getMaxPrefillLength(),
                        config.getMaxKvCacheLength(),
                        config.getPrefillChunkSize(),
                        false);
        // Sampling is pure logits post-processing (never touches graph shapes / the DSP plan), so the
        // active sampling config is runtime-mutable — one model load can serve many sampling strategies.
        this.activeSamplingConfig = config.getSamplingConfig();
        boolean mtpDetected = decoder != null
                && decoder.hasVariable(TARGET_HIDDEN_STATES_NAME)
                && (decoder.hasVariable(MTP_INPUT_IDS_NAME)
                        || decoder.hasVariable("mtp_past_qsa_k_cache")
                        || decoder.hasVariable("mtp_past_key_values.key"));
        String mtpDisabledReason = null;
        if (decoder != null && decoder.hasVariable("mtp_past_qsa_k_cache")
                && findMtpQsaKRawOutputName(decoder) == null) {
            mtpDisabledReason = "QSA sparse-attention MTP cache (mtp_past_qsa_k_cache) missing qsa_k_raw output";
        } else if (decoder != null && !decoder.hasVariable(MTP_KEY_CACHE_NAME)
                && decoder.hasVariable("mtp_past_key_values.key")) {
            mtpDisabledReason = "Legacy unindexed MTP KV cache layout (mtp_past_key_values.key)";
        }
        this.bundledMtpDetected = mtpDetected || hasDflash2Graph(decoder);
        this.bundledMtpDisabledReason = mtpDisabledReason;
        this.bundledMtpActive = decoder != null && (hasDflash2Graph(decoder) || hasBundledMtpGraph(decoder));
        this.mtpHeadSource = this.bundledMtpActive ? "BUNDLED" : "NONE";
        this.mtpHeadFormat = hasDflash2Graph(decoder) ? "DFLASH2" : (this.bundledMtpActive ? "BUNDLED" : null);
        this.mtpHeadPath = null;
        String specDisabledReason = null;
        if (decoder != null) {
            if (config != null && config.isRotatingKvEnabled()) {
                specDisabledReason = "Rotating KV cache requires scalar per-step decode";
            }
        }
        this.nativeSpeculationDisabledReason = specDisabledReason;
        this.nativeSpeculationSupported = (specDisabledReason == null);

        // Enable DSP auto-compile on models if requested. Declare every input the native
        // decode loop mutates before any shape-specific plan is compiled; marking one after
        // capture evicts that plan's owner-scoped Triton entry and forces a lifecycle rebuild.
        // A null decoder only occurs for the admission-only instance built by forTesting().
        if (decoder == null) {
            log.debug("GenerationPipeline built without a decoder (admission-only instance)");
        } else {
            if (ioConfig != null
                    && canElideMaterializedOnnxMhaCausalMask(decoder, ioConfig.getCausalMaskName(), config)) {
                int updated = enableNativeCausalMaskOnDecoder(decoder, ioConfig.getCausalMaskName());
                log.info("[ONNX-KV] Native OnnxMultiHeadAttention causal mask enabled ({} ops) before DSP compilation",
                        updated);
            }
            if (hasDflash2Graph(decoder)
                    && config.getMaxSpeculativeTokens() > 0
                    && config.getSpeculativeDrafter() != SpeculativeDrafter.NGRAM
                    && config.getSpeculativeDrafter() != SpeculativeDrafter.DRAFT) {
                DFlash2SessionState.maybeApplyVocabShortlist(decoder);
                if (hasBundledMtpGraph(decoder) && DFlash2SessionState.maybeAttachMohp(decoder)) {
                    MtpDraftLmHeadQuantizer.maybeOptimize(decoder, MTP_LOGITS_NAME);
                }
                MtpDraftLmHeadQuantizer.maybeOptimize(decoder, DFlash2SessionState.DFLASH_DRAFT_LOGITS_NAME);
            } else if (!hasDflash2Graph(decoder)
                    && hasBundledMtpGraph(decoder)
                    && config.getMaxSpeculativeTokens() > 0
                    && config.getSpeculativeDrafter() != SpeculativeDrafter.NGRAM
                    && config.getSpeculativeDrafter() != SpeculativeDrafter.DRAFT) {
                MtpDraftLmHeadQuantizer.maybeOptimize(decoder, MTP_LOGITS_NAME);
            }
            String targetLogitsVar = (ioConfig != null && ioConfig.getLogitsOutputName() != null)
                    ? ioConfig.getLogitsOutputName()
                    : "logits";
            if (!MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHead(decoder, targetLogitsVar)) {
                MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(decoder, targetLogitsVar);
            }
            CasperLmHeadOptimizer.maybeOptimize(decoder, targetLogitsVar);
            if (config.isDspEnabled()) {
                declareNativeDecodeInputsMutable(decoder, ioConfig);
                enableDspIfConfigured(decoder, "decoder");
                if (embedTokens != null) {
                    enableDspIfConfigured(embedTokens, "embedTokens");
                }
            } else {
                disableDsp(decoder, "decoder");
                if (embedTokens != null) {
                    disableDsp(embedTokens, "embedTokens");
                }
            }
        }

        // Plan-reuse posture: make the per-call rebuild cost explicit at load time.
        // maxPrefillLength=0 selects the variable-shape path — every generation whose prompt
        // length differs tears down and rebuilds/re-warms the DSP prefill+decode plans.
        // maxPrefillLength>0 selects the fixed-buffer path: one prefill plan and one decode
        // plan, frozen at the configured length and reused in place across calls (LRU-of-one
        // retained state in cachedFixedBufferState). Multi-call harnesses and serving loops
        // almost always want the latter.
        if (config.getMaxPrefillLength() > 0) {
            if (config.getPrefillChunkSize() > 0) {
                log.info("Plan reuse: CHUNKED FIXED-BUFFER path active (prefillChunkSize={}, maxPrefillLength={}, maxKvLen={}) — "
                                + "one [1, {}] prefill plan + decode plan are frozen once and reused in place across chunks and calls",
                        config.getPrefillChunkSize(), config.getMaxPrefillLength(), config.getMaxKvCacheLength(),
                        config.getPrefillChunkSize());
            } else {
                log.info("Plan reuse: FIXED-BUFFER path active (maxPrefillLength={}, maxKvLen={}) — "
                                + "prefill+decode DSP plans are frozen once and reused in place across "
                                + "calls (LRU-of-one retained state)",
                        config.getMaxPrefillLength(), config.getMaxKvCacheLength());
            }
        } else {
            log.warn("Plan reuse: DISABLED (maxPrefillLength=0) — every call with a different prompt "
                            + "length tears down and rebuilds/re-warms the DSP prefill+decode plans "
                            + "(seconds of overhead per call). If this pipeline serves more than one "
                            + "generation per load, set maxPrefillLength to the longest expected prompt "
                            + "length to freeze and reuse the plans.",
                    (Object) null);
        }
        if (!config.isPrefixCacheEnabled()) {
            log.info("Prefix cache: DISABLED — repeated/extended prompts (e.g. multi-round tool "
                    + "loops) will re-prefill from scratch each call");
        }
    }

    /**
     * Package-private construction hook for contract tests. Builds the pipeline through the same
     * constructor {@link #create(GenerationPipelineConfig)} uses, around an already-built decoder,
     * with no embed model, embedding table, draft decoder or prefix-block pool, and without
     * transferring decoder ownership.
     *
     * <p>A {@code null} decoder yields an admission-only instance: only the request-admission
     * checks that run before any decoder or device access are usable; any call that reaches the
     * decoder fails.</p>
     */
    static GenerationPipeline forTesting(SameDiff decoder, Tokenizer tokenizer,
                                         ModelIOConfig ioConfig, GenerationPipelineConfig config) {
        return new GenerationPipeline(decoder, false, null, false, tokenizer, null,
                ioConfig, null, false, 0L, null, null, null, false, config, null, null);
    }

    private static void disableDsp(SameDiff model, String label) {
        model.setDspAutoCompileEnabled(false);
        model.setDspNativeAutoCompileEnabled(false);
        log.info("DSP auto-compile disabled on {} by GenerationPipelineConfig", label);
    }

    private static void enableDspIfConfigured(SameDiff model, String label) {
        boolean noFreeze = Boolean.parseBoolean(
                System.getProperty(ND4JSystemProperties.DSP_NO_FREEZE, "false"));
        if (!noFreeze) {
            model.setDspAutoCompileEnabled(true);
            model.setDspNativeAutoCompileEnabled(true);
            log.info("DSP auto-compile enabled (native=true) on {} ({}={})",
                    label, ND4JSystemProperties.DSP_NO_FREEZE, noFreeze);
        } else {
            log.info("DSP auto-compile disabled on {} ({}=true)",
                    label, ND4JSystemProperties.DSP_NO_FREEZE);
        }
    }

    private static void declareNativeDecodeInputsMutable(SameDiff decoder, ModelIOConfig ioConfig) {
        LinkedHashSet<String> mutableInputs = new LinkedHashSet<>();
        String[] runtimeInputs = {
                ioConfig.getInputEmbeddingsName(), ioConfig.getInputIdsName(),
                ioConfig.getAttentionMaskName(), ioConfig.getCausalMaskName(),
                ioConfig.getPositionIdsName(), ioConfig.getPositionOffsetName(),
                ioConfig.getCachePositionName(), ACTUAL_SEQUENCE_LENGTH_NAME,
                MTP_INPUT_IDS_NAME, MTP_TARGET_HIDDEN_NAME,
                MTP_POSITION_OFFSET_NAME, MTP_CACHE_POSITION_NAME,
                MTP_CAUSAL_MASK_NAME, MTP_KEY_CACHE_NAME, MTP_VALUE_CACHE_NAME
        };
        for (String name : runtimeInputs) {
            if (name != null && decoder.hasVariable(name)) mutableInputs.add(name);
        }
        for (String dflashName : DFlash2SessionState.allMutablePlaceholderNames(decoder)) {
            if (decoder.hasVariable(dflashName)) mutableInputs.add(dflashName);
        }

        ModelIOConfig.KVCacheNames kvInputs = ModelIOConfig.findKVCacheInputNames(decoder);
        if (kvInputs != null) {
            mutableInputs.addAll(kvInputs.keyNames);
            mutableInputs.addAll(kvInputs.valueNames);
        }
        for (ModelIOConfig.RecurrentStatePair pair
                : ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig)) {
            mutableInputs.add(pair.inputName);
        }

        if (!mutableInputs.isEmpty()) {
            decoder.markDynamicShapePlanInputsMutable(mutableInputs);
            log.info("Declared {} native decode inputs mutable before DSP plan compilation",
                    mutableInputs.size());
        }
    }

    // ==================== Factory ====================

    /**
     * Create a GenerationPipeline from a configuration.
     *
     * <p>This method performs the following steps:</p>
     * <ol>
     *   <li>Load models from paths (if not pre-loaded) via ONNX import with SDZ caching</li>
     *   <li>Auto-discover I/O variable names via {@link ModelIOConfig#discover(SameDiff)}</li>
     *   <li>Auto-detect hidden size from the model if not specified</li>
     *   <li>Extract the embedding table from the embed_tokens model for direct lookup</li>
     *   <li>Load draft decoder for speculative decoding if configured</li>
     * </ol>
     *
     * @param config pipeline configuration
     * @return a fully initialized GenerationPipeline
     * @throws IOException if model loading fails
     * @throws IllegalArgumentException if required configuration is missing
     */
    public static GenerationPipeline create(GenerationPipelineConfig config) throws IOException {
        if (config.getTokenizer() == null) {
            throw new IllegalArgumentException("Tokenizer is required");
        }

        // 1. Load or use pre-loaded models (in parallel when both need loading from paths)
        ModelLoader modelLoader = config.getModelLoader();
        SameDiff decoder = config.getDecoder();
        boolean ownsDecoder = false;
        SameDiff embedTokens = config.getEmbedTokens();
        boolean ownsEmbedTokens = false;

        boolean needsDecoderLoad = decoder == null;
        boolean needsEmbedLoad = embedTokens == null && config.getEmbedTokensPath() != null;

        if (needsDecoderLoad) {
            if (config.getDecoderPath() == null) {
                throw new IllegalArgumentException("Either decoder or decoderPath must be provided");
            }
        }

        if (needsDecoderLoad && needsEmbedLoad) {
            // Load both models in parallel — they are independent I/O operations
            long loadStart = System.currentTimeMillis();
            CompletableFuture<SameDiff> decoderFuture =
                    CompletableFuture.supplyAsync(() -> {
                        try {
                            return loadModel(config.getDecoderPath(), modelLoader);
                        } catch (IOException e) {
                            throw new CompletionException(e);
                        }
                    });
            CompletableFuture<SameDiff> embedFuture =
                    CompletableFuture.supplyAsync(() -> {
                        try {
                            return loadModel(config.getEmbedTokensPath(), modelLoader);
                        } catch (IOException e) {
                            throw new CompletionException(e);
                        }
                    });
            try {
                decoder = decoderFuture.join();
                ownsDecoder = true;
                embedTokens = embedFuture.join();
                ownsEmbedTokens = true;
            } catch (CompletionException e) {
                Throwable cause = e.getCause();
                throw cause instanceof IOException ? (IOException) cause
                        : new IOException("Parallel model loading failed", cause);
            }
            log.info("Parallel model loading (decoder + embedTokens) completed in {}ms",
                    System.currentTimeMillis() - loadStart);
        } else {
            if (needsDecoderLoad) {
                decoder = loadModel(config.getDecoderPath(), modelLoader);
                ownsDecoder = true;
            }
            if (needsEmbedLoad) {
                embedTokens = loadModel(config.getEmbedTokensPath(), modelLoader);
                ownsEmbedTokens = true;
            }
        }
        // embedTokens may be null here — single-model mode uses decoder for embeddings

        ModelMetadata modelMetadata = ModelMetadata.empty();
        if (modelLoader != null && config.getDecoderPath() != null) {
            ModelMetadata imported = modelLoader.getModelMetadata(config.getDecoderPath());
            if (imported != null) {
                modelMetadata = imported;
            }
        }
        // Caller-supplied metadata wins: a caller that imported the decoder graph itself
        // (e.g. GGUF import with metadata) hands the protocol metadata over explicitly so it
        // is not lost at the import boundary. Loader-derived metadata fills only what the
        // caller left empty.
        if (config.getModelMetadata() != null && !isEmptyMetadata(config.getModelMetadata())) {
            modelMetadata = mergeMetadata(modelMetadata, config.getModelMetadata());
        }

        // 1a. Optional external sidecar MTP / EAGLE-1/2/3 head injection (before GraphOptimizer & ioConfig discovery)
        ExternalMtpHeadProvider.InjectionResult externalMtpResult = null;
        if (config.getMtpHeadPath() != null && !config.getMtpHeadPath().isBlank()) {
            externalMtpResult = injectExternalMtpHead(decoder, config.getMtpHeadPath().trim());
        }

        // 1a-bis. Zero-reimport compatibility repair for Qwen4 .sdz graphs imported prior to Round 154b
        // whose mtp_eh_proj_4d emitted a rank-4 ggml_qmatmul directly on mtp_eh_concat [B, S, hc, 2*D].
        repairLegacyRank4MtpEhProj(decoder);

        // 1a-ter. Round 155B: Zero-copy in-place past_qsa_k_cache updates on dsa_lightning_indexer
        // layers (eliminates 2x full-cache 33.55 MB/layer D2D copies per token on 131K NemoChonk).
        enableInPlaceDsaQsaKeyCache(decoder);

        // 1b. Run the complete default graph optimizer pipeline. This includes automatic
        // FP16 weight pre-casting; nd4j.optimizer.fp16=false is the explicit opt-out.
        if (config.isGraphOptimizerEnabled()) {
            int opsBefore = decoder.getOps().size();
            long optStart = System.currentTimeMillis();
            List<String> outputs = decoder.outputs() != null
                    ? new ArrayList<>(decoder.outputs()) : new ArrayList<>();
            SameDiff originalDecoder = decoder;
            boolean ownsOriginalDecoder = ownsDecoder;
            SameDiff optimizedDecoder = ownsOriginalDecoder
                    ? GraphOptimizer.optimizeInPlace(decoder, outputs)
                    : GraphOptimizer.optimize(decoder, outputs);
            if (optimizedDecoder != originalDecoder) {
                if (ownsOriginalDecoder) {
                    try {
                        SameDiffMemoryUtils.freeModelArrays(originalDecoder);
                        originalDecoder.close();
                    } catch (Exception e) {
                        log.warn("Error closing pre-optimization decoder: {}", e.getMessage());
                    }
                }
                ownsDecoder = true;
            }
            decoder = optimizedDecoder;
            long optMs = System.currentTimeMillis() - optStart;
            log.info("GraphOptimizer: {} -> {} ops ({} removed) in {}ms",
                    opsBefore, decoder.getOps().size(), opsBefore - decoder.getOps().size(), optMs);
        }

        // 2. Auto-discover I/O names
        ModelIOConfig ioConfig = config.getIoConfig();
        if (ioConfig == null) {
            ioConfig = ModelIOConfig.discover(decoder);
        }

        // 2b. Validate logits output name against actual decoder outputs and fix up if wrong.
        // This guards against the @Builder.Default "lm_logits" being used for models that
        // export "logits" (e.g. Gemma, OLMo, LFM2, OpenELM via GGUF), and against any
        // explicit ioConfig that was built before the model's output names were known.
        {
            String currentLogits = ioConfig.getLogitsOutputName();
            List<String> decoderOutputs = decoder.outputs();
            if (currentLogits == null || (!decoderOutputs.contains(currentLogits) && !decoderOutputs.isEmpty())) {
                String discovered = ModelIOConfig.findLogitsOutputName(decoder);
                if (discovered != null && !discovered.equals(currentLogits)) {
                    log.warn("GenerationPipeline: logits output name '{}' not found in decoder outputs {}; "
                            + "using auto-discovered name '{}'", currentLogits, decoderOutputs, discovered);
                    ioConfig = ModelIOConfig.builder()
                            .inputEmbeddingsName(ioConfig.getInputEmbeddingsName())
                            .inputIdsName(ioConfig.getInputIdsName())
                            .attentionMaskName(ioConfig.getAttentionMaskName())
                            .causalMaskName(ioConfig.getCausalMaskName())
                            .positionIdsName(ioConfig.getPositionIdsName())
                            .positionOffsetName(ioConfig.getPositionOffsetName())
                            .cachePositionName(ioConfig.getCachePositionName())
                            .kvCachePrefix(ioConfig.getKvCachePrefix())
                            .kvPresentToInputReplace(ioConfig.getKvPresentToInputReplace())
                            .logitsOutputName(discovered)
                            .kvCacheNames(ioConfig.getKvCacheNames())
                            .encoderHiddenStatesName(ioConfig.getEncoderHiddenStatesName())
                            .encoderAttentionMaskName(ioConfig.getEncoderAttentionMaskName())
                            .encoderDecoder(ioConfig.isEncoderDecoder())
                            .attnMaskReformatOutput(ioConfig.getAttnMaskReformatOutput())
                            .build();
                }
            }
        }

        // 3. Resolve embed_tokens input/output names
        SameDiff embedSource = embedTokens != null ? embedTokens : decoder;
        String embedInputName = embedSource.inputs().isEmpty()
                ? (ioConfig.getInputIdsName() != null ? ioConfig.getInputIdsName() : "input_ids")
                : embedSource.inputs().get(0);
        String[] embedOutputNames = embedSource.outputs().toArray(new String[0]);

        // 4. Extract embedding table for direct lookup (from embedTokens or decoder)
        //    Done before hidden size detection so we can reuse the result (avoids scanning all variables twice).
        //    Only copy a reduced-precision (HALF/BFLOAT16) table to FLOAT when the decoder actually consumes
        //    external inputs_embeds (split embedTokens + decoder models). Single-model input_ids decoders
        //    gather embeddings inside the graph itself and never read embeddingTable in autoregressive_decode;
        //    skipping the unused copy saves 5.1 GB GPU + 5.1 GB host RAM on 248K-vocab models.
        boolean decoderTakesEmbeddings = embedTokens != null
                || (ioConfig.getInputEmbeddingsName() != null
                        && decoder.hasVariable(ioConfig.getInputEmbeddingsName()));
        INDArray modelEmbeddingTable = extractEmbeddingTable(embedSource);
        INDArray embeddingTable = decoderTakesEmbeddings
                ? decodeEmbeddingTable(modelEmbeddingTable) : modelEmbeddingTable;
        boolean ownsEmbeddingTable = embeddingTable != modelEmbeddingTable;

        // 5. Auto-detect hidden size (use embedTokens if available, else decoder)
        long resolvedHiddenSize = config.getHiddenSize();
        if (resolvedHiddenSize <= 0) {
            resolvedHiddenSize = detectHiddenSize(embedSource, modelEmbeddingTable);
        }

        // 6. Draft decoder of the draft-model drafter (SpeculativeDrafter.DRAFT, ADR 0106 native substrate).
        //    The configuration is validated BEFORE a (possibly multi-GB) draft model is loaded, so a
        //    contradictory configuration fails at construction instead of mid-generation or after the load.
        SpeculativeDrafter configuredDrafter = config.getSpeculativeDrafter() == null
                ? SpeculativeDrafter.AUTO : config.getSpeculativeDrafter();
        boolean draftConfigured = config.getDraftDecoder() != null || config.getDraftModelPath() != null;
        if (configuredDrafter == SpeculativeDrafter.DRAFT && !draftConfigured) {
            throw new IllegalArgumentException(
                    "speculativeDrafter=DRAFT requires draftModelPath or draftDecoder");
        }
        if (draftConfigured) {
            if (configuredDrafter == SpeculativeDrafter.MTP
                    || configuredDrafter == SpeculativeDrafter.MTP_AUTO
                    || configuredDrafter == SpeculativeDrafter.NGRAM) {
                throw new IllegalArgumentException("A draft model is configured but speculativeDrafter="
                        + configuredDrafter + " never uses it; select DRAFT, or AUTO (which prefers a "
                        + "configured draft model)");
            }
            if (config.getMaxSpeculativeTokens() <= 0) {
                throw new IllegalArgumentException("A draft model is configured but maxSpeculativeTokens="
                        + config.getMaxSpeculativeTokens() + ": it would never propose a token. Set "
                        + "maxSpeculativeTokens > 0");
            }
            // The draft runs inside the native in-graph-KV decode loop, over a monotonic KV cache.
            if (embedTokens != null || !ModelIOConfig.isInGraphKvCache(decoder)) {
                throw new IllegalArgumentException("The draft-model drafter drives the native in-graph-KV decode "
                        + "loop: the target must be a single-model decoder with past_key_values.N.key/value "
                        + "inputs and no present_* outputs");
            }
            if (config.isRotatingKvEnabled()) {
                throw new IllegalArgumentException("The draft-model drafter requires the standard monotonic KV "
                        + "cache: rotating KV rewrites physical slots per token and cannot keep the draft KV "
                        + "rows equal to the committed positions");
            }
        }
        SameDiff draftDecoder = config.getDraftDecoder();
        boolean ownsDraftDecoder = false;
        if (draftDecoder == null && config.getDraftModelPath() != null) {
            draftDecoder = loadModel(config.getDraftModelPath(), modelLoader);
            ownsDraftDecoder = true;
        }
        if (draftDecoder != null) {
            try {
                // The draft's decode contract is a property of the model: reject it here, once.
                DraftModelState.requireSupported(draftDecoder);
            } catch (RuntimeException | Error unsupported) {
                if (ownsDraftDecoder) {
                    try {
                        draftDecoder.close();
                        SameDiffMemoryUtils.freeModelArrays(draftDecoder);
                    } catch (Exception closeFailure) {
                        unsupported.addSuppressed(closeFailure);
                    }
                }
                throw unsupported;
            }
        }
        // Speculation itself (n-gram, the bundled MTP predictor, the draft model) lives in the native
        // autoregressive_decode loop; the decode policy is resolved per call from the sampler and
        // maxSpeculativeTokens (see resolveDecodePolicy), so nothing is announced or rejected here.

        log.info("GenerationPipeline created: decoder ops={}, embedTokens={}, hiddenSize={}, "
                        + "embeddingTable={}, draftDecoder={}, kvStrategy={}, dsp={}",
                decoder.getOps().size(),
                embedTokens != null ? embedTokens.getOps().size() + " ops" : "single-model mode (using decoder)",
                resolvedHiddenSize,
                embeddingTable != null ? Arrays.toString(embeddingTable.shape()) : "null (fallback to SameDiff.output())",
                draftDecoder != null ? draftDecoder.getOps().size() + " ops" : "disabled",
                config.getKvCacheStrategy(),
                config.isDspEnabled());

        // Enrich modelMetadata with graph-inspected geometry (attention layers, KV head dims,
        // KV dtype width, hidden size, and decoder file size) whenever the importer left a field unset.
        modelMetadata = enrichModelMetadata(
                modelMetadata, decoder, ioConfig, resolvedHiddenSize, config.getDecoderPath());

        NativeExpertStreamStore resolvedExpertStore = discoverExpertStreamStore(decoder, config);
        boolean ssdWidePrefill = resolvedExpertStore != null && config.isSsdWidePrefillEnabled();
        if (resolvedExpertStore != null) {
            log.info("SSD MoE expert streaming active (storeId={}, widePrefill={}, maxChunk={}): {}",
                    resolvedExpertStore.getStoreId(), ssdWidePrefill,
                    config.getSsdWidePrefillMaxChunkSize(), resolvedExpertStore.getStats());
        }

        GenerationRuntimeBudget.RuntimeEnvelope runtimeEnvelope =
                GenerationRuntimeBudget.planForLoadedPipeline(
                        modelMetadata,
                        config.getKvCacheStrategy(),
                        config.getKvQuantFormat(),
                        config.getTurboQuantBits(),
                        config.getMaxPrefillLength(),
                        config.getMaxKvCacheLength(),
                        config.getPrefillChunkSize(),
                        config.isAutoSizeRuntimeEnvelope(),
                        ssdWidePrefill,
                        config.getSsdWidePrefillMaxChunkSize());
        if (config.isFailClosedMemoryAdmission()) {
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = runtimeEnvelope.getAdmissionReceipt();
            if (receipt == null || !receipt.isAdmitted()) {
                String reason = receipt != null ? receipt.getRefusalReason() : "admission receipt unavailable";
                throw new IllegalStateException("Fail-closed memory admission refused before allocation: " + reason);
            }
            log.info("Fail-closed memory admission passed: ctx={} streams={} required={}MB available={}MB headroom={}MB",
                    receipt.getContextTokens(),
                    receipt.getParallelStreams(),
                    receipt.getTotalRequiredBytes() / (1024L * 1024L),
                    receipt.getAvailableDeviceBytes() / (1024L * 1024L),
                    receipt.getHeadroomBytes() / (1024L * 1024L));
        }

        // Build cross-request KV prefix block pool AFTER runtime envelope resolution so auto-sizing
        // can scale the byte budget from real device headroom and model KV geometry.
        KvPrefixBlockPool prefixBlockPool = null;
        if (config.isPrefixCacheEnabled()) {
            // Validate mutually-exclusive options
            if (config.isRotatingKvEnabled()) {
                throw new IllegalArgumentException(
                        "prefixCacheEnabled=true is not compatible with rotatingKvEnabled=true "
                        + "(rotating KV changes physical write positions per-step; prefix blocks are "
                        + "position-indexed and cannot be shared across rotation boundaries in v1). "
                        + "Disable one or the other.");
            }
            if (config.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED
                    || config.getKvCacheStrategy() == KvCacheStrategy.TURBOQUANT) {
                throw new IllegalArgumentException(
                        "prefixCacheEnabled=true is not compatible with KvCacheStrategy."
                        + config.getKvCacheStrategy() + " in v1. Only STATIC strategy is supported. "
                        + "QUANTIZED/TURBOQUANT store data in a separate compressed format whose "
                        + "per-row scale indices are dependent on the full buffer layout, making "
                        + "block-level reuse incorrect without dequantize+requantize round-trips.");
            }
            int resolvedBlockSize = config.getPrefixCacheBlockSize() > 0
                    ? config.getPrefixCacheBlockSize()
                    : KvPrefixBlockPool.DEFAULT_BLOCK_SIZE;
            long resolvedMaxBytes = config.getPrefixCacheMaxBytes() > 0
                    ? config.getPrefixCacheMaxBytes()
                    : resolvePrefixCacheDefaultBytes(runtimeEnvelope);
            long bytesPerBlockEstimate = estimatePrefixBlockBytes(modelMetadata, resolvedBlockSize);
            prefixBlockPool = new KvPrefixBlockPool(
                    resolvedBlockSize, resolvedMaxBytes, bytesPerBlockEstimate,
                    KvPrefixBlockPool.DEFAULT_MAX_CACHE_ENTRIES);
            log.info("KvPrefixBlockPool created: blockSize={} maxBytes={}MB (est {}KB/block)",
                    resolvedBlockSize, resolvedMaxBytes / (1024L * 1024L),
                    Math.max(1L, bytesPerBlockEstimate / 1024L));
            attachPrefixCacheDiskStoreIfConfigured(
                    prefixBlockPool, config, decoder, ioConfig, runtimeEnvelope, resolvedBlockSize);
        }
        GenerationPipelineConfig effectiveConfig = config;
        if (config.isAutoSizeRuntimeEnvelope()) {
            effectiveConfig = config.toBuilder()
                    .maxPrefillLength(runtimeEnvelope.getMaxPrefillLength())
                    .maxKvCacheLength(runtimeEnvelope.getMaxKvCacheLength())
                    .prefillChunkSize(runtimeEnvelope.getPrefillChunkSize())
                    .build();
            log.info("Runtime envelope resolved: {}", runtimeEnvelope.getSummary());
        }

        GenerationPipeline pipeline = new GenerationPipeline(
                decoder, ownsDecoder,
                embedTokens, ownsEmbedTokens,
                effectiveConfig.getTokenizer(),
                modelMetadata,
                ioConfig,
                embeddingTable, ownsEmbeddingTable,
                resolvedHiddenSize,
                embedInputName, embedOutputNames,
                draftDecoder, ownsDraftDecoder,
                effectiveConfig,
                prefixBlockPool,
                runtimeEnvelope);
        if (externalMtpResult != null) {
            pipeline.mtpHeadSource = "EXTERNAL";
            pipeline.mtpHeadFormat = externalMtpResult.getFormat();
            pipeline.mtpHeadPath = config.getMtpHeadPath().trim();
        }

        BenchmarkConfig benchmarkConfig = config.getBenchmarkConfig();
        if (benchmarkConfig == null) {
            benchmarkConfig = resolveDefaultBenchmarkConfig();
        }
        log.info("Applying BenchmarkConfig.{} to optimized GenerationPipeline models", benchmarkConfig.getName());
        BenchmarkConfigApplier.apply(benchmarkConfig);
        // Set execution mode to TRITON on models WITHOUT creating a native plan.
        // Calling compileModels() here would create plans with no input data,
        // causing the Triton JIT to produce zero compiled kernels. The decode-shape
        // plan (created later by auto-compile during the first execution with real
        // shapes) would then find no Triton cache entries for its shape key, leaving
        // all 2419 slots as gaps. Gap range 2419 > maxCapturableGapSlots (32) blocks
        // native-only capture, and composite capture finds no Triton islands → zero
        // CUDA graph nodes → ZERO_KERNEL_SBS terminal → permanent slot-by-slot at
        // ~19 tok/s instead of ~65 tok/s.
        //
        // Fix: select TRITON mode via setDspCompilationPolicy() so auto-compile
        // creates the plan during the warmup decode with real decode shapes. The
        // segment lifecycle then proceeds: WARMUP → COMPILE (Triton JIT with actual
        // data) → CAPTURE (CUDA graph with Triton islands). Only the policy: the
        // MAX_AUTOTUNE knob preset would overwrite the Triton tuning apply() just set.
        if (BenchmarkConfigApplier.shouldUseTritonPolicy(benchmarkConfig)) {
            decoder.setDspCompilationPolicy(DspCompilationMode.MAX_AUTOTUNE);
            if (embedTokens != null) {
                embedTokens.setDspCompilationPolicy(DspCompilationMode.MAX_AUTOTUNE);
            }
            log.info("  Triton mode configured on decoder{} — compilation deferred to first execution with real shapes",
                    embedTokens != null ? " and embed_tokens" : "");
        } else {
            // Non-Triton configs (CUDA_GRAPHS, SLOT_BY_SLOT, etc.) can compile
            // eagerly since they don't depend on Triton JIT with shape-keyed caches.
            if (embedTokens != null) {
                BenchmarkConfigApplier.compileModels(
                        decoder, "decoder",
                        embedTokens, "embed_tokens",
                        benchmarkConfig);
            } else {
                List<String> decoderOutputs = decoder.outputs() != null
                        ? new ArrayList<>(decoder.outputs()) : new ArrayList<>();
                BenchmarkConfigApplier.compileModel(decoder, "decoder", decoderOutputs, benchmarkConfig);
            }
        }

        pipeline.expertStreamStore = resolvedExpertStore;
        warmupGpuBlasOnce(decoder);
        return pipeline;
    }

    private static final java.util.concurrent.atomic.AtomicBoolean GPU_BLAS_WARMED_UP =
            new java.util.concurrent.atomic.AtomicBoolean(false);
    private static final java.util.concurrent.atomic.AtomicBoolean GPU_CONV1D_WARMED_UP =
            new java.util.concurrent.atomic.AtomicBoolean(false);

    /**
     * Pre-warm GPU BLAS (cuBLAS / cuBLASLt nvjet fatbin loading) and hot LLM CUDA op modules
     * (GEMV, rms_norm, activation_mul, FlashAttention, and causal_conv1d when present) once per
     * process during model load rather than stalling the first turn's TTFT.
     */
    private static void warmupGpuBlasOnce(SameDiff decoder) {
        if (!Nd4j.getBackendDeviceType().isGpu()) {
            return;
        }
        boolean runCoreWarmup = GPU_BLAS_WARMED_UP.compareAndSet(false, true);
        boolean hasCausalConv1d = false;
        if (decoder != null && !GPU_CONV1D_WARMED_UP.get()) {
            for (DifferentialFunction fn : decoder.ops()) {
                if (fn != null && ("causal_conv1d".equals(fn.opName()) || "causal_conv1d_with_prefix".equals(fn.opName()))) {
                    hasCausalConv1d = true;
                    break;
                }
            }
        }
        boolean runConvWarmup = hasCausalConv1d && GPU_CONV1D_WARMED_UP.compareAndSet(false, true);
        if (!runCoreWarmup && !runConvWarmup) {
            return;
        }
        long t0 = System.nanoTime();
        try {
            if (runCoreWarmup) {
                for (DataType dt : new DataType[]{DataType.BFLOAT16, DataType.HALF}) {
                    try (INDArray a = Nd4j.zeros(dt, 256, 256);
                         INDArray b = Nd4j.zeros(dt, 256, 256);
                         INDArray cNn = a.mmul(b);
                         INDArray bt = b.transpose();
                         INDArray cTn = a.mmul(bt);
                         INDArray row = Nd4j.zeros(dt, 1, 256);
                         INDArray cGemv = row.mmul(bt)) {
                        // Triggers cublasCreate + cuLibraryLoadData (nvjet NN/TN + denseRowVecGemv128).
                    }
                }
                try (INDArray rx = Nd4j.zeros(DataType.BFLOAT16, 2, 256);
                     INDArray rg = Nd4j.ones(DataType.FLOAT, 256)) {
                    INDArray[] normOut = Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("rms_norm")
                            .addInputs(rx, rg)
                            .addFloatingPointArguments(1e-5)
                            .build());
                    for (INDArray o : normOut) {
                        if (o != null) o.close();
                    }
                    INDArray[] actOut = Nd4j.exec(org.nd4j.linalg.api.ops.DynamicCustomOp.builder("silu_and_mul")
                            .addInputs(rx, rx)
                            .build());
                    for (INDArray o : actOut) {
                        if (o != null) o.close();
                    }
                } catch (Throwable ignored) {
                }
                try (INDArray q = Nd4j.zeros(DataType.BFLOAT16, 1, 16, 1, 64);
                     INDArray k = Nd4j.zeros(DataType.BFLOAT16, 1, 16, 1, 64);
                     INDArray v = Nd4j.zeros(DataType.BFLOAT16, 1, 16, 1, 64)) {
                    INDArray[] attnOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(
                            q, v, k, null, null, null, 0.125, 0.0, true, false));
                    for (INDArray o : attnOut) {
                        if (o != null) o.close();
                    }
                } catch (Throwable ignored) {
                }
            }
            if (runConvWarmup) {
                try (INDArray cx = Nd4j.zeros(DataType.FLOAT, 1, 16, 64);
                     INDArray cw = Nd4j.zeros(DataType.BFLOAT16, 64, 4);
                     INDArray cs = Nd4j.zeros(DataType.BFLOAT16, 1, 64, 3)) {
                    INDArray[] convOut = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(
                            cx, cw, null, cs, 1));
                    for (INDArray o : convOut) {
                        if (o != null) o.close();
                    }
                } catch (Throwable ignored) {
                }
            }
            Nd4j.getExecutioner().commit();
            log.info("Warmed GPU BLAS + hot LLM ops (core={}, conv1d={}) in {} ms",
                    runCoreWarmup, runConvWarmup, (System.nanoTime() - t0) / 1_000_000L);
        } catch (Throwable t) {
            log.debug("GPU BLAS warmup skipped: {}", t.getMessage());
        }
    }

    private static BenchmarkConfig resolveDefaultBenchmarkConfig() {
        String requested = System.getProperty("nd4j.llm.benchmarkConfig");
        if (requested == null || requested.isBlank()) {
            requested = System.getenv("ND4J_LLM_BENCHMARK_CONFIG");
        }
        if (requested == null || requested.isBlank()) {
            // Select before compilation from the active backend's capabilities,
            // not from the presence of a CUDA backend elsewhere in the registry.
            // On CPU builds compiled with -Dlibnd4j.triton=ON, isTritonAvailable()
            // is true (Triton-CPU), which is orders of magnitude slower than
            // AUTO's OpenVINO / OneDNN Graph cascade; keep OPTIMAL (TRITON) for
            // GPU backends and use AUTO on CPU unless explicitly overridden.
            if (!Nd4j.getEnvironment().isCPU() && Nd4j.getNativeOps().isTritonAvailable()) {
                log.info("No BenchmarkConfig provided — using OPTIMAL on Triton-capable GPU backend");
                return BenchmarkConfig.optimal();
            }
            log.info("No BenchmarkConfig provided — using AUTO backend selection (CPU or Triton unavailable)");
            return BenchmarkConfig.create("AUTO").executionMode(GraphExecutionMode.AUTO);
        }
        if ("OPTIMAL".equalsIgnoreCase(requested.trim())) {
            return BenchmarkConfig.optimal();
        }

        String normalized = requested.trim().toUpperCase(Locale.ROOT);
        switch (normalized) {
            case "AUTO":
                // Explicit AUTO: identical to the no-BenchmarkConfig default on a
                // Triton-less backend. Needed when the native advertises Triton but
                // the workload wants the AUTO graph-mode path (e.g. native decode
                // loops, whose nested plans cannot satisfy TRITON's strict contract).
                log.info("Using explicit LLM BenchmarkConfig override: AUTO");
                return BenchmarkConfig.create("AUTO").executionMode(GraphExecutionMode.AUTO);
            case "SLOT_BY_SLOT":
                log.warn("Using diagnostic LLM BenchmarkConfig override: SLOT_BY_SLOT");
                return BenchmarkConfig.cpuSlotBySlot();
            case "TRITON_SKIP_KERNELS":
                log.warn("Using diagnostic LLM BenchmarkConfig override: TRITON_SKIP_KERNELS");
                return BenchmarkConfig.optimal().tritonSkipKernels(true);
            case "TRITON_NO_CAPTURE":
                log.warn("Using diagnostic LLM BenchmarkConfig override: TRITON_NO_CAPTURE");
                return BenchmarkConfig.optimal().tritonGraphCapture(false);
            default:
                throw new IllegalArgumentException(
                        "Unsupported nd4j.llm.benchmarkConfig/ND4J_LLM_BENCHMARK_CONFIG value: "
                                + requested);
        }
    }

    // ==================== Simple API ====================

    /**
     * Generate text from a text prompt using default max tokens.
     *
     * <p>Tokenizes the prompt, embeds tokens via the embedding table (or embed_tokens model),
     * and runs autoregressive decoding via the native {@code autoregressive_decode} C++ op.</p>
     *
     * @param prompt the input text prompt
     * @return generation result with text, token IDs, timing, and throughput metrics
     */
    public GenerationResult generate(String prompt) {
        return generate(prompt, config.getMaxNewTokens());
    }

    /**
     * Generate text from a text prompt with a specified max token count.
     *
     * <p>Tokenizes the prompt, embeds tokens, and runs the native
     * {@code autoregressive_decode} C++ op.</p>
     *
     * @param prompt the input text prompt
     * @param maxNewTokens maximum number of tokens to generate
     * @return generation result with text, token IDs, timing, and throughput metrics
     */
    public GenerationResult generate(String prompt, int maxNewTokens) {
        return generateTokenIds(encodePromptToIds(prompt), maxNewTokens);
    }

    private GenerationResult generateTokenIds(int[] promptTokenIds, int maxNewTokens) {
        requirePrefillCapacity(config, promptTokenIds.length);
        int restoreDevice = switchToDecoderDevice("text-generation");
        try {
            return generateInternal(promptTokenIds, maxNewTokens);
        } finally {
            restoreDevice(restoreDevice, "text-generation");
        }
    }

    /**
     * Generate with a one-off sampling configuration, restoring the pipeline's active config afterward.
     * Equivalent to bracketing a single {@link #generate(String, int)} call with
     * {@link #setSamplingConfig(SamplingConfig)}, but scoped: the previous active config is restored even on
     * failure. Reuses the one already-loaded model — no reload, no recompile. Because generation on a pipeline
     * is single-threaded, this override is observable via {@link #getSamplingConfig()} only for the call's
     * duration.
     *
     * @param prompt        the input text prompt
     * @param maxNewTokens  maximum number of tokens to generate
     * @param sampling      sampling configuration for this call only ({@code null} means the default config)
     * @return generation result
     */
    public GenerationResult generate(String prompt, int maxNewTokens, SamplingConfig sampling) {
        int[] promptTokenIds = encodePromptToIds(prompt);
        SamplingConfig prev = this.activeSamplingConfig;
        this.activeSamplingConfig = sampling;
        try {
            return generateTokenIds(promptTokenIds, maxNewTokens);
        } finally {
            this.activeSamplingConfig = prev;
        }
    }

    /**
     * Generate one structured chat turn using the pipeline-configured template,
     * falling back to the tokenizer-owned template when no override is configured.
     *
     * <p>The request is rendered once and the already-loaded pipeline is reused. Non-terminal
     * special tokens remain visible to the protocol parser, while the active template's atomic
     * assistant-turn terminator is handled as a stop token and excluded from generated text.</p>
     */
    public ChatGenerationResult generateChat(
            ChatTemplate.Request request,
            int maxNewTokens,
            SamplingConfig sampling) {
        if (request == null) {
            throw new IllegalArgumentException("Chat request must not be null");
        }
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException("maxNewTokens must be positive");
        }
        ChatTemplate.Request effective =
                resolveChatRequest(request);
        String activeTemplateText = effectiveChatTemplateText();
        String prompt = tokenizer.applyChatTemplate(effective, activeTemplateText);
        List<ChatTemplate.OutputBlockDefinition>
                outputBlocks = prefilledOutputBlocks(effective, activeTemplateText, prompt);
        SamplingConfig chatSampling = samplingForChat(effective, sampling, outputBlocks);
        Set<Integer> chatStops = tokenizer.getChatTemplateStopTokenIds(activeTemplateText);
        int[] promptTokenIds = encodeFormattedChatToIds(prompt);
        SamplingConfig previousSampling = this.activeSamplingConfig;
        Set<Integer> previousChatStops = this.activeChatStopTokenIds;
        this.activeSamplingConfig = chatSampling;
        this.activeChatStopTokenIds = chatStops;
        GenerationResult generated;
        try {
            generated = generateTokenIds(promptTokenIds, maxNewTokens);
        } finally {
            this.activeSamplingConfig = previousSampling;
            this.activeChatStopTokenIds = previousChatStops;
        }
        return parseEffectiveChatOutput(effective, generated.getText(), outputBlocks, generated);
    }

    /** Default tokens per retained-KV decode chunk during incremental streaming. */
    public static final int DEFAULT_STREAM_CHUNK_TOKENS = 16;
    /** Default tokens per streaming chunk when speculative decoding is active (~0.8-1.0s cadence). */
    public static final int DEFAULT_SPECULATIVE_STREAM_CHUNK_TOKENS = 32;
    /** System property overriding the streaming decode chunk size. */
    public static final String STREAM_CHUNK_TOKENS_PROP = "samediff.llm.streamChunkTokens";

    private final AtomicBoolean pipelineCancelRequested = new AtomicBoolean(false);

    /**
     * Cooperatively cancel any active streaming/session generation on this pipeline at the next
     * decode chunk boundary. Safe to call from any thread without blocking on the execution lane.
     */
    public void cancelActiveGeneration() {
        pipelineCancelRequested.set(true);
        GenerationSession session = activeSession.get();
        if (session != null) {
            try {
                session.cancel();
            } catch (IllegalStateException ignored) {
                // Session closed concurrently while cancelling.
            }
        }
    }

    /**
     * Structured chat generation with incremental token-chunk streaming.
     */
    public ChatGenerationResult generateChatStream(
            ChatTemplate.Request request,
            int maxNewTokens,
            SamplingConfig sampling,
            Consumer<String> tokenCallback) {
        return generateChatStream(request, maxNewTokens, sampling, tokenCallback, null);
    }

    /**
     * Structured chat generation with incremental token-chunk streaming and cooperative
     * cancellation. For single-model in-graph-KV decoders without a Java grammar constraint,
     * decodes in small retained-KV chunks (no re-prefill, reusing fixed-buffer DSP plans and the
     * prefix cache), flushing each decoded delta to {@code tokenCallback} immediately and stopping
     * at the next chunk boundary when cancelled.
     */
    public ChatGenerationResult generateChatStream(
            ChatTemplate.Request request,
            int maxNewTokens,
            SamplingConfig sampling,
            Consumer<String> tokenCallback,
            BooleanSupplier isCancelled) {
        if (request == null) {
            throw new IllegalArgumentException("Chat request must not be null");
        }
        if (maxNewTokens <= 0) {
            throw new IllegalArgumentException("maxNewTokens must be positive");
        }
        pipelineCancelRequested.set(false);
        ChatTemplate.Request effective = resolveChatRequest(request);
        String activeTemplateText = effectiveChatTemplateText();
        String prompt = tokenizer.applyChatTemplate(effective, activeTemplateText);
        List<ChatTemplate.OutputBlockDefinition> outputBlocks =
                prefilledOutputBlocks(effective, activeTemplateText, prompt);
        SamplingConfig chatSampling = samplingForChat(effective, sampling, outputBlocks);
        Set<Integer> chatStops = tokenizer.getChatTemplateStopTokenIds(activeTemplateText);
        int[] promptTokenIds = encodeFormattedChatToIds(prompt);
        SamplingConfig previousSampling = this.activeSamplingConfig;
        Set<Integer> previousChatStops = this.activeChatStopTokenIds;
        this.activeSamplingConfig = chatSampling;
        this.activeChatStopTokenIds = chatStops;
        GenerationResult generated;
        Consumer<String> effectiveCallback = wrapCallbackForPrefilledBlocks(tokenCallback, outputBlocks);
        try {
            boolean canUseIncrementalSession = embedTokens == null
                    && ModelIOConfig.isInGraphKvCache(decoder)
                    && config.getKvContinuationMode() != KvContinuationMode.GROWABLE
                    && (chatSampling == null || chatSampling.getConstraintConfig() == null)
                    && activeSession.get() == null;
            if (canUseIncrementalSession) {
                generated = generateIncrementalInSession(
                        promptTokenIds, maxNewTokens, effectiveCallback, isCancelled);
            } else {
                generated = generateTokenIds(promptTokenIds, maxNewTokens);
                if (effectiveCallback != null && generated.getText() != null && !generated.getText().isEmpty()) {
                    effectiveCallback.accept(generated.getText());
                }
            }
        } finally {
            this.activeSamplingConfig = previousSampling;
            this.activeChatStopTokenIds = previousChatStops;
            pipelineCancelRequested.set(false);
        }
        return parseEffectiveChatOutput(effective, generated.getText(), outputBlocks, generated);
    }

    /**
     * When the chat template's generation prefix already opened an output block (for example Qwen3.6's
     * prompt-prefilled {@code <think>\n}), the model's generated tokens start inside that block and emit
     * only the closing delimiter ({@code </think>}). Emit the opening delimiter right before the first
     * non-empty streamed delta so downstream incremental stream sinks route thinking live instead of
     * leaking pre-closing text and {@code </think>} into visible answer chunks.
     */
    static Consumer<String> wrapCallbackForPrefilledBlocks(
            Consumer<String> tokenCallback,
            List<ChatTemplate.OutputBlockDefinition> outputBlocks) {
        if (tokenCallback == null || outputBlocks == null || outputBlocks.isEmpty()) {
            return tokenCallback;
        }
        StringBuilder prefix = new StringBuilder();
        for (ChatTemplate.OutputBlockDefinition block : outputBlocks) {
            if (block != null && block.getOpeningDelimiter() != null && !block.getOpeningDelimiter().isEmpty()) {
                prefix.append(block.getOpeningDelimiter());
            }
        }
        if (prefix.length() == 0) {
            return tokenCallback;
        }
        String openingPrefix = prefix.toString();
        boolean[] emitted = {false};
        return delta -> {
            if (delta == null || delta.isEmpty()) {
                return;
            }
            if (!emitted[0]) {
                emitted[0] = true;
                if (!delta.startsWith(openingPrefix)) {
                    tokenCallback.accept(openingPrefix);
                }
            }
            tokenCallback.accept(delta);
        };
    }

    /** Compact short-tail prefill bucket for short prompts and multi-turn/tool-call suffixes. */
    static final int SHORT_TAIL_PREFILL_BUCKET = 256;
    private static final int[] COMPACT_PREFILL_BUCKETS = {256, 512, 1024};

    /**
     * Choose the active chunk sequence length for fixed-buffer chunked prefill.
     *
     * <p>When a large chunk size (&gt;= 1024) is configured but only a smaller suffix or final tail
     * chunk ({@code remainingPrefillLen < configuredChunkSize}) needs prefilling — typical for
     * multi-turn follow-ups, tool-call iterations, and the final remainder chunk of any cold
     * prompt — snapping to the smallest power-of-2 bucket ({@code 256}, {@code 512}, {@code 1024})
     * that covers {@code remainingPrefillLen} avoids wasting prefill GEMM FLOPs on right-padding
     * while keeping the fixed-buffer envelope ({@code maxKvLen}, {@code state.prefillSeqLen})
     * unchanged for plan reuse.</p>
     */
    static int resolveChunkedPrefillBucket(
            int configuredChunkSize, int remainingPrefillLen, int reusePrefixLen, long maxKvLen) {
        if (configuredChunkSize >= 1024 && remainingPrefillLen > 0) {
            for (int bucket : COMPACT_PREFILL_BUCKETS) {
                if (bucket >= configuredChunkSize) {
                    break;
                }
                if (remainingPrefillLen <= bucket && (long) reusePrefixLen + bucket <= maxKvLen) {
                    return bucket;
                }
            }
        }
        return configuredChunkSize;
    }

    private GenerationResult generateIncrementalInSession(
            int[] promptTokenIds,
            int maxNewTokens,
            Consumer<String> tokenCallback,
            BooleanSupplier isCancelled) {
        long startedAt = System.currentTimeMillis();
        String previousDecoded = "";
        try (GenerationSession session = startSessionFromTokenIds(promptTokenIds, maxNewTokens)) {
            if (isStreamCancelled(session, isCancelled)) {
                return buildStreamSessionResult(
                        session, promptTokenIds.length, 0L, startedAt,
                        GenerationResult.FinishReason.CANCELLED);
            }
            if (session.state.terminalResult != null || session.state.closed) {
                GenerationResult terminal = session.state.terminalResult != null
                        ? session.state.terminalResult
                        : buildStreamSessionResult(
                                session, promptTokenIds.length, 0L, startedAt,
                                session.state.eosReached
                                        ? GenerationResult.FinishReason.EOS
                                        : GenerationResult.FinishReason.MAX_TOKENS);
                if (tokenCallback != null && terminal.getText() != null && !terminal.getText().isEmpty()) {
                    tokenCallback.accept(terminal.getText());
                }
                return terminal;
            }
            // Tokens #0 and #1 are already sampled during startSessionFromTokenIds; emit them
            // immediately instead of buffering behind the first steady-state decode chunk.
            if (maxNewTokens >= 2) {
                previousDecoded = emitIncrementalDelta(session, previousDecoded, tokenCallback);
            }
            int activeSpecK = effectiveStreamSpeculativeK(session.state);
            int chunkTokens = resolvedStreamChunkTokens(maxNewTokens, activeSpecK);
            int firstChunkTokens = Math.min(chunkTokens, activeSpecK > 0 ? 8 : 4);
            int rem = session.getRemainingCapacity();
            boolean firstSoftStop = activeSpecK > 0 && rem > firstChunkTokens + activeSpecK;
            int firstBudget = firstSoftStop ? (firstChunkTokens + activeSpecK)
                    : (activeSpecK > 0 && rem <= firstChunkTokens + activeSpecK
                            ? rem : Math.min(firstChunkTokens, rem));
            GenerationResult first = session.generateChunk(firstBudget, firstSoftStop);
            GenerationResult last = first;
            long firstTokenLatencyMs = first.getFirstTokenLatencyMs();
            previousDecoded = emitIncrementalDelta(session, previousDecoded, tokenCallback);

            while (last.isTruncated()
                    && !session.isEosReached()
                    && session.getRemainingCapacity() > 0
                    && !isStreamCancelled(session, isCancelled)) {
                int nextRem = session.getRemainingCapacity();
                boolean nextSoftStop = activeSpecK > 0 && nextRem > chunkTokens + activeSpecK;
                int nextBudget = nextSoftStop ? (chunkTokens + activeSpecK)
                        : (activeSpecK > 0 && nextRem <= chunkTokens + activeSpecK ? nextRem : Math.min(chunkTokens, nextRem));
                last = session.continueChunk(nextBudget, nextSoftStop);
                previousDecoded = emitIncrementalDelta(session, previousDecoded, tokenCallback);
            }

            GenerationResult.FinishReason finish = isStreamCancelled(session, isCancelled)
                    ? GenerationResult.FinishReason.CANCELLED
                    : last.getFinishReason();
            return buildStreamSessionResult(
                    session, first.getPromptTokenCount(), firstTokenLatencyMs, startedAt, finish);
        }
    }

    private boolean isStreamCancelled(GenerationSession session, BooleanSupplier isCancelled) {
        if (pipelineCancelRequested.get() || Thread.currentThread().isInterrupted()) {
            return true;
        }
        if (isCancelled != null && isCancelled.getAsBoolean()) {
            return true;
        }
        return session != null && session.state != null && session.state.cancelRequested;
    }

    private static int[] allSessionTokens(GenerationSession session) {
        if (session == null || session.state == null || session.state.generatedSoFar == null) {
            return new int[0];
        }
        return session.state.generatedSoFar.stream().mapToInt(Integer::intValue).toArray();
    }

    private String emitIncrementalDelta(
            GenerationSession session,
            String previousDecoded,
            Consumer<String> tokenCallback) {
        if (tokenCallback == null) {
            return previousDecoded;
        }
        int[] allTokens = allSessionTokens(session);
        if (allTokens.length == 0) {
            return previousDecoded;
        }
        String cumulative = decodeGeneratedText(allTokens, session.state.stopTokenIds);
        if (cumulative == null) {
            return previousDecoded;
        }
        if (cumulative.length() > previousDecoded.length() && cumulative.startsWith(previousDecoded)) {
            String delta = cumulative.substring(previousDecoded.length());
            if (!delta.isEmpty()) {
                tokenCallback.accept(delta);
            }
            return cumulative;
        }
        return previousDecoded;
    }

    private GenerationResult buildStreamSessionResult(
            GenerationSession session,
            int promptTokenCount,
            long firstTokenLatencyMs,
            long startedAt,
            GenerationResult.FinishReason finishReason) {
        int[] allTokens = allSessionTokens(session);
        String fullText = decodeGeneratedText(allTokens, session.state.stopTokenIds);
        long elapsedMs = System.currentTimeMillis() - startedAt;
        int promptCount = Math.max(0, promptTokenCount);
        return GenerationResult.builder()
                .text(fullText != null ? fullText : "")
                .tokenIds(allTokens)
                .generatedTokenCount(allTokens.length)
                .promptTokenCount(promptCount)
                .totalTokenCount(promptCount + allTokens.length)
                .finishReason(finishReason)
                .firstTokenLatencyMs(Math.max(0L, firstTokenLatencyMs))
                .generationTimeMs(elapsedMs)
                .tokensPerSecond(elapsedMs > 0 ? allTokens.length * 1000.0 / elapsedMs : 0.0)
                .sessionId(session.getSessionId())
                .build();
    }

    private int effectiveStreamSpeculativeK(InGraphKvState state) {
        if (state == null || state.terminalResult != null || config == null) {
            return 0;
        }
        DecodePolicy policy = resolveDecodePolicy(state.sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
        if (policy.kind != DecodePolicyKind.SPECULATIVE) {
            return 0;
        }
        int configuredK = config.getMaxSpeculativeTokens();
        if (configuredK <= 0) {
            return 0;
        }
        int adaptive = adaptiveSpecK < 0 ? configuredK : adaptiveSpecK;
        int resolved = state.forcedSpecDepth != null ? state.forcedSpecDepth : adaptive;
        return Math.max(0, Math.min(configuredK, resolved));
    }

    static int resolvedStreamChunkTokens(int maxNewTokens, int activeSpecK) {
        int configured = activeSpecK > 0 ? DEFAULT_SPECULATIVE_STREAM_CHUNK_TOKENS : DEFAULT_STREAM_CHUNK_TOKENS;
        String raw = System.getProperty(STREAM_CHUNK_TOKENS_PROP);
        if (raw != null && !raw.isBlank()) {
            try {
                int parsed = Integer.parseInt(raw.trim());
                if (parsed > 0) {
                    configured = parsed;
                }
            } catch (NumberFormatException ignored) {
                // Fall back to default chunk size.
            }
        }
        return Math.max(1, Math.min(configured, maxNewTokens));
    }

    /**
     * Decode an already-generated assistant string with the same imported
     * template/protocol contract used by {@link #generateChat}.
     */
    public ChatGenerationResult parseChatOutput(
            ChatTemplate.Request request,
            String rawText) {
        if (request == null) {
            throw new IllegalArgumentException("Chat request must not be null");
        }
        ChatTemplate.Request effective =
                resolveChatRequest(request);
        String activeTemplateText = effectiveChatTemplateText();
        String prompt = tokenizer.applyChatTemplate(effective, activeTemplateText);
        List<ChatTemplate.OutputBlockDefinition>
                outputBlocks = prefilledOutputBlocks(effective, activeTemplateText, prompt);
        return parseEffectiveChatOutput(effective, rawText, outputBlocks, null);
    }

    /**
     * @param generation the live {@link GenerationResult} backing this chat turn, or
     *        {@code null} when {@code rawText} was not produced by a generation call on
     *        this pipeline (e.g. {@link #parseChatOutput} replaying a stored string).
     */
    private ChatGenerationResult parseEffectiveChatOutput(
            ChatTemplate.Request effective,
            String rawText,
            List<ChatTemplate.OutputBlockDefinition>
                    outputBlocks,
            GenerationResult generation) {
        ChatTemplate activeTemplate =
                activeChatTemplate();
        ChatTemplate.AssistantOutput normalized =
                activeTemplate.parseAssistantOutput(rawText, outputBlocks);
        return new ChatGenerationResult(rawText, normalized, effective.getTools(),
                effective.getToolCallFormat(), effective.getToolChoice(), generation);
    }

    private List<ChatTemplate.OutputBlockDefinition>
            prefilledOutputBlocks(
                    ChatTemplate.Request request,
                    String activeTemplateText,
                    String promptWithGeneration) {
        if (!request.isAddGenerationPrompt()) {
            return List.of();
        }
        ChatTemplate.Request withoutGeneration =
                ChatTemplate.Request.builder()
                        .messages(request.getMessages())
                        .tools(request.getTools())
                        .addGenerationPrompt(false)
                        .toolDefinitionFormat(request.getToolDefinitionFormat())
                        .toolCallFormat(request.getToolCallFormat())
                        .toolChoice(request.getToolChoice())
                        .templateArguments(request.getTemplateArguments())
                        .build();
        String promptWithoutGeneration =
                tokenizer.applyChatTemplate(withoutGeneration, activeTemplateText);
        return activeChatTemplate().prefilledOutputBlocks(
                promptWithoutGeneration, promptWithGeneration);
    }

    private ChatTemplate.Request resolveChatRequest(
            ChatTemplate.Request request) {
        ChatTemplate.ToolChoice toolChoice =
                request.getToolChoice() == null
                        ? ChatTemplate.ToolChoice.AUTO
                        : request.getToolChoice();
        List<ChatTemplate.Tool> effectiveTools =
                toolChoice == ChatTemplate.ToolChoice.NONE
                        ? List.of() : request.getTools();
        ChatTemplate.ToolCallFormat toolCallFormat =
                request.getToolCallFormat() != null ? request.getToolCallFormat()
                        : config.getToolCallFormat() != null ? config.getToolCallFormat()
                        : modelToolCallFormat();
        return ChatTemplate.Request.builder()
                .messages(request.getMessages())
                .tools(effectiveTools)
                .addGenerationPrompt(request.isAddGenerationPrompt())
                .toolDefinitionFormat(request.getToolDefinitionFormat() == null
                        ? config.getToolDefinitionFormat() : request.getToolDefinitionFormat())
                .toolCallFormat(toolCallFormat)
                .toolChoice(toolChoice)
                .templateArguments(chatTemplateArguments(request.getTemplateArguments(), modelMetadata, tokenizer))
                .build();
    }

    /** Preserve imported special tokens when an artifact supplies the template but not HF config. */
    static Map<String, Object> chatTemplateArguments(Map<String, Object> requested,
                                                    ModelMetadata metadata, Tokenizer tokenizer) {
        Map<String, Object> arguments = new LinkedHashMap<>();
        if (metadata != null) {
            putTemplateToken(arguments, "bos_token", tokenizer.getBosToken(), metadata.getBosTokenId(), tokenizer);
            putTemplateToken(arguments, "eos_token", tokenizer.getEosToken(), metadata.getEosTokenId(), tokenizer);
            int padId = tokenizer.getPadTokenId() >= 0 ? tokenizer.getPadTokenId() : metadata.getPadTokenId();
            putTemplateToken(arguments, "pad_token", "", padId, tokenizer);
        }
        if (requested != null) arguments.putAll(requested);
        return arguments;
    }

    private static void putTemplateToken(Map<String, Object> arguments, String name,
                                         String configured, int importedId, Tokenizer tokenizer) {
        String token = configured;
        if ((token == null || token.isEmpty()) && importedId >= 0) {
            token = tokenizer.getToken(importedId);
            if (token == null || token.isEmpty() || !Objects.equals(tokenizer.getTokenId(token), importedId)) {
                throw new IllegalArgumentException("Imported " + name + " id " + importedId
                        + " does not resolve in the tokenizer vocabulary");
            }
        }
        if (token != null && !token.isEmpty()) arguments.put(name, token);
    }

    private ChatTemplate.ToolCallFormat
            modelToolCallFormat() {
        ChatTemplate.ToolCallFormat templateFormat =
                activeChatTemplate().toolCallFormat();
        Integer nativeStartId = tokenizer.getTokenId(
                ChatTemplate.NATIVE_TOOL_CALL_START);
        Integer nativeEndId = tokenizer.getTokenId(
                ChatTemplate.NATIVE_TOOL_CALL_END);
        return selectModelToolCallFormat(
                templateFormat, nativeStartId, nativeEndId, specialTokenIds,
                specialTokenPieces);
    }

    /**
     * Resolve the output protocol owned by an imported chat template and tokenizer.
     * Compiled/AOT callers use this overload so tokenizer-declared native sentinels
     * receive the same treatment as the standard generation pipeline.
     */
    public static ChatTemplate.ToolCallFormat
            selectModelToolCallFormat(
                    ChatTemplate template,
                    Tokenizer tokenizer) {
        Objects.requireNonNull(template, "template");
        Objects.requireNonNull(tokenizer, "tokenizer");
        Map<String, Integer> addedTokens = tokenizer.getAddedTokens();
        Integer nativeStartId = tokenizer.getTokenId(
                ChatTemplate.NATIVE_TOOL_CALL_START);
        Integer nativeEndId = tokenizer.getTokenId(
                ChatTemplate.NATIVE_TOOL_CALL_END);
        if ((nativeStartId == null || nativeStartId < 0) && addedTokens != null) {
            nativeStartId = addedTokens.get(
                    ChatTemplate.NATIVE_TOOL_CALL_START);
        }
        if ((nativeEndId == null || nativeEndId < 0) && addedTokens != null) {
            nativeEndId = addedTokens.get(
                    ChatTemplate.NATIVE_TOOL_CALL_END);
        }
        Set<Integer> protocolTokens = new LinkedHashSet<>();
        Set<Integer> tokenizerSpecials = tokenizer.getSpecialTokenIds();
        if (tokenizerSpecials != null) {
            protocolTokens.addAll(tokenizerSpecials);
        }
        if (nativeStartId != null && nativeStartId >= 0
                && nativeEndId != null && nativeEndId >= 0) {
            protocolTokens.add(nativeStartId);
            protocolTokens.add(nativeEndId);
        }
        return selectModelToolCallFormat(
                template.toolCallFormat(), nativeStartId, nativeEndId, protocolTokens,
                decodeSpecialTokenPieces(tokenizer, protocolTokens));
    }

    /**
     * Resolve the model-owned output protocol unless the caller explicitly selected one.
     */
    public static ChatTemplate.ToolCallFormat
            selectModelToolCallFormat(
                    ChatTemplate.ToolCallFormat requested,
                    ChatTemplate template,
                    Tokenizer tokenizer) {
        return requested != null ? requested : selectModelToolCallFormat(template, tokenizer);
    }

    static ChatTemplate.ToolCallFormat
            selectModelToolCallFormat(
                    ChatTemplate.ToolCallFormat
                            templateFormat,
                    Integer nativeStartId,
                    Integer nativeEndId,
                    Set<Integer> specialTokenIds) {
        return selectModelToolCallFormat(
                templateFormat, nativeStartId, nativeEndId, specialTokenIds,
                Collections.emptyList());
    }

    static ChatTemplate.ToolCallFormat
            selectModelToolCallFormat(
                    ChatTemplate.ToolCallFormat
                            templateFormat,
                    Integer nativeStartId,
                    Integer nativeEndId,
                    Set<Integer> specialTokenIds,
                    Collection<String> specialTokenPieces) {
        if (templateFormat
                != ChatTemplate.ToolCallFormat.JSON) {
            return templateFormat;
        }
        Set<Integer> specials = specialTokenIds == null
                ? Collections.emptySet() : specialTokenIds;
        if (nativeStartId != null && nativeStartId >= 0
                && nativeEndId != null && nativeEndId >= 0
                && specials.contains(nativeStartId) && specials.contains(nativeEndId)) {
            return ChatTemplate.ToolCallFormat.NATIVE;
        }
        Collection<String> pieces = specialTokenPieces == null
                ? Collections.emptyList() : specialTokenPieces;
        if (pieces.contains(ChatTemplate.NATIVE_TOOL_CALL_START)
                && pieces.contains(ChatTemplate.NATIVE_TOOL_CALL_END)) {
            return ChatTemplate.ToolCallFormat.NATIVE;
        }
        return ChatTemplate.ToolCallFormat.JSON;
    }

    private String effectiveChatTemplateText() {
        if (config.getChatTemplate() != null && !config.getChatTemplate().isBlank()) {
            return config.getChatTemplate();
        }
        if (modelMetadata.getChatTemplate() != null
                && !modelMetadata.getChatTemplate().isBlank()) {
            return modelMetadata.getChatTemplate();
        }
        return tokenizer.getChatTemplate();
    }

    /**
     * True when the metadata carries nothing a caller could not equally derive elsewhere —
     * i.e. it is the shared {@code empty()} sentinel or close to it.
     */
    private static boolean isEmptyMetadata(ModelMetadata metadata) {
        return metadata == null || metadata == ModelMetadata.empty();
    }

    /**
     * Overlay {@code overlay} on top of {@code base}: every field the caller supplied
     * explicitly wins; fields the caller left unset keep the loader/import-derived value.
     */
    private static ModelMetadata mergeMetadata(ModelMetadata base, ModelMetadata overlay) {
        String chatTemplate = overlay.getChatTemplate() != null && !overlay.getChatTemplate().isBlank()
                ? overlay.getChatTemplate() : base.getChatTemplate();
        Set<Integer> stopTokenIds = new LinkedHashSet<>(base.getStopTokenIds());
        stopTokenIds.addAll(overlay.getStopTokenIds());
        Set<Integer> specialTokenIds = new LinkedHashSet<>(base.getSpecialTokenIds());
        specialTokenIds.addAll(overlay.getSpecialTokenIds());
        Boolean addBosToken = overlay.getAddBosToken() != null
                ? overlay.getAddBosToken() : base.getAddBosToken();
        return ModelMetadata.of(
                overlay.getBosTokenId() >= 0 ? overlay.getBosTokenId() : base.getBosTokenId(),
                overlay.getEosTokenId() >= 0 ? overlay.getEosTokenId() : base.getEosTokenId(),
                overlay.getPadTokenId() >= 0 ? overlay.getPadTokenId() : base.getPadTokenId(),
                addBosToken,
                chatTemplate,
                stopTokenIds,
                specialTokenIds)
                .withGeometry(
                        overlay.getContextLength() > 0 ? overlay.getContextLength() : base.getContextLength(),
                        overlay.getNumLayers() > 0 ? overlay.getNumLayers() : base.getNumLayers(),
                        overlay.getAttentionLayers() > 0 ? overlay.getAttentionLayers() : base.getAttentionLayers(),
                        overlay.getHiddenSize() > 0 ? overlay.getHiddenSize() : base.getHiddenSize(),
                        overlay.getNumKvHeads() > 0 ? overlay.getNumKvHeads() : base.getNumKvHeads(),
                        overlay.getHeadDim() > 0 ? overlay.getHeadDim() : base.getHeadDim(),
                        overlay.getModelBytes() > 0 ? overlay.getModelBytes() : base.getModelBytes(),
                        overlay.getKvElementBytes() > 0 ? overlay.getKvElementBytes() : base.getKvElementBytes())
                .withTotalKvChannels(
                        overlay.getTotalKvChannels() > 0 ? overlay.getTotalKvChannels() : base.getTotalKvChannels())
                .withAutoMaxKvCap(
                        overlay.getAutoMaxKvCap() > 0 ? overlay.getAutoMaxKvCap() : base.getAutoMaxKvCap());
    }

    private static ModelMetadata enrichModelMetadata(
            ModelMetadata base,
            SameDiff decoder,
            ModelIOConfig ioConfig,
            long resolvedHiddenSize,
            String decoderPath) {
        ModelMetadata current = base == null ? ModelMetadata.empty() : base;
        int attentionLayers = current.getAttentionLayers();
        int numLayers = current.getNumLayers();
        int numKvHeads = current.getNumKvHeads();
        int headDim = current.getHeadDim();
        int kvElementBytes = current.getKvElementBytes();
        long totalKvChannels = current.getTotalKvChannels();
        int autoMaxKvCap = current.getAutoMaxKvCap();
        long hiddenSize = current.getHiddenSize() > 0 ? current.getHiddenSize() : resolvedHiddenSize;
        long modelBytes = current.getModelBytes();

        if (decoder != null && ioConfig != null) {
            try {
                ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheInputNames(decoder);
                if (kvNames != null && kvNames.keyNames != null && !kvNames.keyNames.isEmpty()) {
                    if (attentionLayers <= 0) {
                        attentionLayers = kvNames.keyNames.size();
                    }
                    long summedKvChannels = 0L;
                    int resolvedKvLayers = 0;
                    for (String keyName : kvNames.keyNames) {
                        SDVariable kvVar = decoder.getVariable(keyName);
                        if (kvVar == null) continue;
                        long[] shape = kvVar.getShape();
                        if (shape != null && shape.length >= 4 && shape[2] > 0 && shape[3] > 0) {
                            if (numKvHeads <= 0) {
                                numKvHeads = (int) shape[2];
                            }
                            if (headDim <= 0) {
                                headDim = (int) shape[3];
                            }
                            summedKvChannels += shape[2] * shape[3];
                            resolvedKvLayers++;
                        }
                        if (kvElementBytes <= 0 && kvVar.dataType() != null && kvVar.dataType() != DataType.UNKNOWN) {
                            int width = kvVar.dataType().width();
                            if (width > 0) {
                                kvElementBytes = width;
                            }
                        }
                    }
                    if (resolvedKvLayers == kvNames.keyNames.size() && summedKvChannels > 0L) {
                        // Authoritative per-layer KV channel sum from decoder placeholders
                        // (accurately handles heterogeneous SWA + global models like Gemma-4).
                        totalKvChannels = summedKvChannels;
                    }
                }
                if (numLayers <= 0 && attentionLayers > 0) {
                    List<ModelIOConfig.RecurrentStatePair> recurrentPairs =
                            ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
                    int recurrentLayerEst = recurrentPairs != null ? (recurrentPairs.size() + 1) / 2 : 0;
                    numLayers = Math.max(attentionLayers, attentionLayers + recurrentLayerEst);
                }
                if (autoMaxKvCap <= 0) {
                    List<ModelIOConfig.RecurrentStatePair> qsaPairs =
                            ModelIOConfig.findQsaKeyCachePairs(decoder);
                    if (qsaPairs != null && !qsaPairs.isEmpty()) {
                        boolean hasFusedDsaIndexer = false;
                        for (DifferentialFunction fn : decoder.ops()) {
                            if (fn != null && "dsa_lightning_indexer".equals(fn.opName())) {
                                hasFusedDsaIndexer = true;
                                break;
                            }
                        }
                        if (!hasFusedDsaIndexer) {
                            // Unfused graph-level QSA sparse-attention indexers (e.g. Qwen4-35B-A3B)
                            // materialize full [1, maxKvLen, idxDim] buffers across dozens of ops per
                            // QSA layer on every decode step. Keep pure AUTO at the 12K sweet spot
                            // unless the caller explicitly configures --max-kv-cache / --max-prefill.
                            autoMaxKvCap = 12288;
                        }
                    }
                }
            } catch (Exception e) {
                log.debug("Could not inspect decoder KV placeholders for ModelMetadata geometry: {}", e.getMessage());
            }
        }
        if (modelBytes <= 0 && decoderPath != null && !decoderPath.isBlank()) {
            try {
                File f = new File(decoderPath);
                if (f.isFile() && f.length() > 0) {
                    modelBytes = f.length();
                }
            } catch (Exception ignored) {
                // ignore
            }
        }
        return current.withGeometry(
                current.getContextLength(),
                numLayers,
                attentionLayers,
                hiddenSize,
                numKvHeads,
                headDim,
                modelBytes,
                kvElementBytes)
                .withTotalKvChannels(totalKvChannels)
                .withAutoMaxKvCap(autoMaxKvCap);
    }

    private ChatTemplate activeChatTemplate() {
        String activeTemplateText = effectiveChatTemplateText();
        if (activeTemplateText == null || activeTemplateText.isBlank()) {
            throw new IllegalStateException(
                    "Neither the model import nor pipeline provides a chat template");
        }
        return new ChatTemplate(
                activeTemplateText, tokenizer.getBosToken(), tokenizer.getEosToken());
    }

    static SamplingConfig samplingForChat(
            ChatTemplate.Request request,
            SamplingConfig sampling) {
        return samplingForChat(request, sampling, List.of());
    }

    static SamplingConfig samplingForChat(
            ChatTemplate.Request request,
            SamplingConfig sampling,
            List<ChatTemplate.OutputBlockDefinition>
                    outputBlocks) {
        SamplingConfig base = sampling == null
                ? SamplingConfig.defaultConfig() : sampling;
        List<ChatTemplate.OutputBlockDefinition>
                blocks = outputBlocks == null ? List.of() : List.copyOf(outputBlocks);
        if (base.hasConstraint() && !blocks.isEmpty()) {
            base = base.toBuilder()
                    .constraintConfig(base.getConstraintConfig().toBuilder()
                            .outputBlocks(blocks)
                            .build())
                    .build();
        }
        ChatTemplate.ToolChoice choice =
                request.getToolChoice() == null
                        ? ChatTemplate.ToolChoice.AUTO
                        : request.getToolChoice();
        if (choice != ChatTemplate.ToolChoice.REQUIRED) {
            return base;
        }
        if (request.getTools() == null || request.getTools().isEmpty()) {
            throw new IllegalArgumentException(
                    "ChatTemplate.ToolChoice.REQUIRED requires at least one declared tool");
        }
        if (base.hasConstraint()) {
            return base;
        }

        String[] toolNames = request.getTools().stream()
                .map(ChatTemplate.Tool::getName)
                .toArray(String[]::new);
        ChatTemplate.ToolCallFormat format =
                request.getToolCallFormat();
        boolean structuredFormat = format
                == ChatTemplate.ToolCallFormat.NATIVE
                || format
                == ChatTemplate.ToolCallFormat.XML
                || format
                == ChatTemplate.ToolCallFormat.GEMMA;
        ConstraintConfig constraint;
        if (structuredFormat) {
            Map<String, List<String>> argumentNamesByTool = new LinkedHashMap<>();
            Map<String, Map<String, List<String>>> argumentValuesByTool =
                    new LinkedHashMap<>();
            Map<String, Map<String, Object>> parameterSchemasByTool =
                    new LinkedHashMap<>();
            for (ChatTemplate.Tool tool
                    : request.getTools()) {
                argumentNamesByTool.put(
                        tool.getName(), requiredToolArgumentNames(tool));
                parameterSchemasByTool.put(tool.getName(), tool.getParameters());
                Map<String, List<String>> allowedValues =
                        toolArgumentValues(tool);
                if (!allowedValues.isEmpty()) {
                    argumentValuesByTool.put(tool.getName(), allowedValues);
                }
            }
            constraint = format
                    == ChatTemplate.ToolCallFormat.XML
                    ? ConstraintConfig.xmlToolCall(
                            argumentNamesByTool, argumentValuesByTool,
                            parameterSchemasByTool)
                    : format == ChatTemplate.ToolCallFormat.GEMMA
                    ? ConstraintConfig.gemmaToolCall(argumentNamesByTool, parameterSchemasByTool)
                    : ConstraintConfig.nativeToolCall(
                            argumentNamesByTool, argumentValuesByTool,
                            parameterSchemasByTool);
        } else {
            constraint = ConstraintConfig.toolCall(toolNames);
        }
        if (!blocks.isEmpty()) {
            constraint = constraint.toBuilder().outputBlocks(blocks).build();
        }
        return base.toBuilder().constraintConfig(constraint).build();
    }

    private static List<String> requiredToolArgumentNames(
            ChatTemplate.Tool tool) {
        Object required = tool.getParameters().get("required");
        if (!(required instanceof Collection<?>)) {
            return List.of();
        }
        List<String> names = new ArrayList<>();
        for (Object value : (Collection<?>) required) {
            if (value instanceof String && !((String) value).isBlank()) {
                names.add((String) value);
            }
        }
        return List.copyOf(names);
    }

    private static Map<String, List<String>> toolArgumentValues(
            ChatTemplate.Tool tool) {
        Object propertiesObject = tool.getParameters().get("properties");
        if (!(propertiesObject instanceof Map<?, ?>)) {
            return Map.of();
        }
        Map<?, ?> properties = (Map<?, ?>) propertiesObject;
        Map<String, List<String>> allowedValues = new LinkedHashMap<>();
        for (String argumentName : requiredToolArgumentNames(tool)) {
            Object schemaObject = properties.get(argumentName);
            if (!(schemaObject instanceof Map<?, ?>)) {
                continue;
            }
            Map<?, ?> schema = (Map<?, ?>) schemaObject;
            List<String> values = new ArrayList<>();
            Object enumObject = schema.get("enum");
            if (enumObject instanceof Collection<?>) {
                for (Object value : (Collection<?>) enumObject) {
                    if (value instanceof String) {
                        values.add((String) value);
                    }
                }
            }
            Object constObject = schema.get("const");
            if (constObject instanceof String) {
                values.add((String) constObject);
            }
            if (!values.isEmpty()) {
                allowedValues.put(argumentName, List.copyOf(values));
            }
        }
        return Collections.unmodifiableMap(allowedValues);
    }

    public ChatGenerationResult generateChat(
            ChatTemplate.Request request,
            int maxNewTokens) {
        return generateChat(request, maxNewTokens, getSamplingConfig());
    }

    /**
     * The sampling configuration currently applied to generation. Never {@code null} — if the active config
     * was cleared (set to {@code null}), {@link SamplingConfig#defaultConfig()} is returned.
     */
    public SamplingConfig getSamplingConfig() {
        return effectiveSampling();
    }

    /**
     * Change the sampling strategy on this already-loaded pipeline. The new config applies to every
     * subsequent {@link #generate(String)} / {@link #generate(String, int)} / {@link #generate(INDArray, int[])}
     * and {@link #startSession(String, int)} call — <b>no model reload, no graph re-optimization, no DSP plan
     * reset</b>. Scalar greedy/sample configs are pure logits post-processing (temperature, top-k, top-p,
     * repetition penalty, stop tokens) and are forwarded to the native {@code autoregressive_decode} op without
     * changing graph shapes. Multi-hypothesis strategies (speculative/contrastive/beam) resolve to ADR 0106
     * masked-substrate dimensions and fail fast until the native B/W substrate is available.
     *
     * <p>Passing {@code null} resets to {@link SamplingConfig#defaultConfig()}. A change does NOT affect a
     * {@link GenerationSession} that is already open — that session keeps the sampler it captured when it was
     * started. Generation on a pipeline is single-threaded; do not call this concurrently with an in-flight
     * {@code generate}.</p>
     *
     * @param sampling the new active sampling configuration, or {@code null} to reset to the default
     */
    public void setSamplingConfig(SamplingConfig sampling) {
        this.activeSamplingConfig = sampling;
        log.info("GenerationPipeline sampling config updated to {} — reusing loaded model (no reload/recompile)",
                sampling != null ? sampling : "default");
    }

    /** Resolve the sampling config for the current generation: the active override, or a default if unset. */
    private SamplingConfig effectiveSampling() {
        return activeSamplingConfig != null ? activeSamplingConfig : SamplingConfig.defaultConfig();
    }

    /** Resolve the sampling config for a decode call and validate the selected strategy. */
    private SamplingConfig activeDecodeSampling() {
        SamplingConfig sampling = effectiveSampling();
        sampling.validate();
        return sampling;
    }

    /** The in-place recurrent commit flag of the decoder graph, or null when it has none. */
    private INDArray recurrentCommitFlag() {
        if (!decoder.hasVariable(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME)) return null;
        if (recurrentCommitFlag == null || recurrentCommitFlag.wasClosed()) {
            recurrentCommitFlag = Nd4j.scalar(DataType.INT, 0);
        }
        return recurrentCommitFlag;
    }

    /**
     * Hands the decode loop the commit flag the target plan was fed, so it can commit GDN
     * states in place (appended last; see AutoregressiveDecode#withRecurrentCommitFlag).
     */
    private void attachRecurrentCommitFlag(AutoregressiveDecode op, InGraphKvState state) {
        INDArray flag = recurrentCommitFlag();
        if (flag != null && state.gdnStateExtIndices != null && state.gdnStateExtIndices.length > 0) {
            op.withRecurrentCommitFlag(flag);
        }
    }

    /**
     * Tells the decode loop the native format of the INT8-stored target KV caches it is handed, so its DSP_DIAG KV
     * row dumps decode them as INT8, FP8 or packed INT4 codes (every one of them is an INT8-typed cache) instead of
     * reading every row as INT8. Only a session whose live caches ARE the quantised INT8 rows carries a format
     * ({@code isQuantizedV2}); a float cache keeps the op's default and is never stamped with a quantised format.
     * The bundled MTP predictor is not a separate op: it rides on this op, and its caches stay float, so the format
     * describes only the target caches. The session holds the CONFIGURED format (1..4); the op takes the native one.
     */
    private void attachKvQuantFormat(AutoregressiveDecode op, InGraphKvState state) {
        if (state.isQuantizedV2 && state.kvQuantFormat > 0) {
            op.withKvQuantFormat(mapConfiguredKvQuantFormat(state.kvQuantFormat));
        }
    }

    /** Feeds the recurrent commit flag (0) to a decoder execution when the graph declares it. */
    private void putRecurrentCommitFlag(Map<String, INDArray> inputs) {
        INDArray flag = recurrentCommitFlag();
        if (flag != null) inputs.put(ModelIOConfig.RECURRENT_STATE_COMMIT_NAME, flag);
    }

    /** Resolve the ADR 0106 decode policy for the current call. */
    private DecodePolicy activeDecodePolicy() {
        return resolveDecodePolicy(effectiveSampling(), config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
    }

    /** Whether this pipeline's loaded decoder exposes a usable bundled NextN/MTP predictor. */
    public boolean hasBundledMtpPredictor() {
        return bundledMtpActive;
    }

    /** Whether the loaded decoder graph contains any bundled MTP branch (even if disabled). */
    public boolean isBundledMtpDetected() {
        return bundledMtpDetected;
    }

    /** Human-readable reason a detected bundled MTP branch was disabled, or {@code null}. */
    public String getBundledMtpDisabledReason() {
        return bundledMtpDisabledReason;
    }

    /** Whether the native speculative decode substrate supports this loaded decoder graph. */
    public boolean isNativeSpeculationSupported() {
        return nativeSpeculationSupported;
    }

    /** Reason native speculative decoding is unavailable for this loaded decoder graph, or {@code null}. */
    public String getNativeSpeculationDisabledReason() {
        return nativeSpeculationDisabledReason;
    }

    /** Whether a separate draft decoder is attached to this pipeline. */
    public boolean hasDraftDecoder() {
        return draftDecoder != null;
    }

    /** Effective speculative drafter name ("MTP", "DRAFT", "NGRAM", or "NONE"). */
    public String getActiveSpeculativeDrafterName() {
        if (config == null || config.getMaxSpeculativeTokens() <= 0 || !nativeSpeculationSupported) {
            return "NONE";
        }
        SamplingConfig sampling = activeSamplingConfig != null ? activeSamplingConfig : SamplingConfig.defaultConfig();
        DecodePolicy policy;
        try {
            policy = resolveDecodePolicy(sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
        } catch (IllegalArgumentException ignored) {
            return "NONE";
        }
        if (policy.kind != DecodePolicyKind.SPECULATIVE) {
            return "NONE";
        }
        SpeculativeDrafter drafter = config.getSpeculativeDrafter() == null
                ? SpeculativeDrafter.AUTO : config.getSpeculativeDrafter();
        switch (drafter) {
            case DRAFT:
                return draftDecoder != null ? "DRAFT" : "NONE";
            case MTP:
            case MTP_AUTO:
                return bundledMtpActive ? "MTP" : "NONE";
            case NGRAM:
                return "NGRAM";
            case AUTO:
            default:
                if (draftDecoder != null) return "DRAFT";
                if (bundledMtpActive) return "MTP";
                return "NGRAM";
        }
    }

    /** Effective high-level decode mode ("SPECULATIVE_MTP", "SPECULATIVE_DRAFT", "SPECULATIVE_NGRAM", "BEAM", "CONTRASTIVE", "SCALAR_GREEDY", "SCALAR_SAMPLE"). */
    public String getActiveDecodeMode() {
        String drafterName = getActiveSpeculativeDrafterName();
        if (!"NONE".equals(drafterName)) {
            return "SPECULATIVE_" + drafterName;
        }
        SamplingConfig sampling = activeSamplingConfig != null ? activeSamplingConfig : SamplingConfig.defaultConfig();
        try {
            DecodePolicy policy = resolveDecodePolicy(sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
            switch (policy.kind) {
                case BEAM:
                    return "BEAM";
                case CONTRASTIVE:
                    return "CONTRASTIVE";
                case GREEDY:
                    return "SCALAR_GREEDY";
                case SAMPLE:
                default:
                    return "SCALAR_SAMPLE";
            }
        } catch (IllegalArgumentException ignored) {
            return sampling.isGreedy() ? "SCALAR_GREEDY" : "SCALAR_SAMPLE";
        }
    }

    /** Structured snapshot of active decoding strategy, MTP/draft capability, and cumulative speculative stats. */
    public Map<String, Object> getDecodingDiagnostics() {
        Map<String, Object> diag = new LinkedHashMap<>();
        String activeDrafter = getActiveSpeculativeDrafterName();
        SpeculativeDrafter configuredDrafter = config != null && config.getSpeculativeDrafter() != null
                ? config.getSpeculativeDrafter() : SpeculativeDrafter.AUTO;
        SamplingConfig sampling = activeSamplingConfig != null ? activeSamplingConfig : SamplingConfig.defaultConfig();
        SamplingConfig.DecodeStrategy decodeStrategy = sampling.getDecodeStrategy() != null
                ? sampling.getDecodeStrategy() : SamplingConfig.DecodeStrategy.AUTO;
        diag.put("activeDecodeMode", getActiveDecodeMode());
        diag.put("activeSpeculativeDrafter", activeDrafter);
        diag.put("configuredSpeculativeDrafter", configuredDrafter.name());
        diag.put("configuredDecodeStrategy", decodeStrategy.name());
        diag.put("maxSpeculativeTokens", config != null ? config.getMaxSpeculativeTokens() : 0);
        diag.put("draftModelLoaded", draftDecoder != null);
        if (config != null && config.getDraftModelPath() != null && !config.getDraftModelPath().isBlank()) {
            diag.put("draftModelPath", config.getDraftModelPath());
        }
        diag.put("bundledMtpDetected", bundledMtpDetected);
        diag.put("bundledMtpActive", bundledMtpActive && "MTP".equals(activeDrafter));
        diag.put("mtpHeadSource", mtpHeadSource != null ? mtpHeadSource : "NONE");
        if (mtpHeadFormat != null && !mtpHeadFormat.isBlank()) {
            diag.put("mtpHeadFormat", mtpHeadFormat);
        }
        if (mtpHeadPath != null && !mtpHeadPath.isBlank()) {
            diag.put("mtpHeadPath", mtpHeadPath);
        }
        if (bundledMtpDisabledReason != null) {
            diag.put("bundledMtpDisabledReason", bundledMtpDisabledReason);
        }
        diag.put("speculativeSupported", nativeSpeculationSupported);
        if (nativeSpeculationDisabledReason != null) {
            diag.put("speculativeDisabledReason", nativeSpeculationDisabledReason);
        }
        long proposed = cumulativeSpeculativeProposed.get();
        long accepted = cumulativeSpeculativeAccepted.get();
        long steps = cumulativeSpeculativeSteps.get();
        diag.put("speculativeProposedTokens", proposed);
        diag.put("speculativeAcceptedTokens", accepted);
        diag.put("speculativeSteps", steps);
        diag.put("speculativeAcceptanceRate", proposed > 0L ? (double) accepted / (double) proposed : lastSpeculativeAcceptanceRate);
        diag.put("meanTokensPerStep", steps > 0L ? (double) (accepted + steps) / (double) steps : 1.0);
        diag.put("lastDecodeTokensPerSecond", lastDecodeTokensPerSecond);
        return diag;
    }

    static DecodePolicy resolveDecodePolicy(SamplingConfig sampling, GenerationPipelineConfig pipelineConfig,
                                            boolean hasBundledMtp) {
        return resolveDecodePolicy(sampling, pipelineConfig, hasBundledMtp, true);
    }

    static DecodePolicy resolveDecodePolicy(SamplingConfig sampling, GenerationPipelineConfig pipelineConfig,
                                            boolean hasBundledMtp, boolean nativeSpeculationSupported) {
        if (sampling == null) sampling = SamplingConfig.defaultConfig();
        SamplingConfig.DecodeStrategy strategy = sampling.getDecodeStrategy();
        if (strategy == null) strategy = SamplingConfig.DecodeStrategy.AUTO;
        boolean mtpAuto = pipelineConfig != null
                && pipelineConfig.getSpeculativeDrafter() == SpeculativeDrafter.MTP_AUTO;
        int effectiveSpecWidth = pipelineConfig != null ? pipelineConfig.getMaxSpeculativeTokens() : 0;
        if (!nativeSpeculationSupported || (mtpAuto && !hasBundledMtp)) {
            effectiveSpecWidth = 0;
        }

        switch (strategy) {
            case GREEDY:
                if (mtpAuto && hasBundledMtp && effectiveSpecWidth > 0
                        && sampling.getXtcProbability() <= 0.0
                        && sampling.getNativeRepetitionLoopMaxPeriod() <= 0) {
                    return new DecodePolicy(DecodePolicyKind.SPECULATIVE, 1, effectiveSpecWidth + 1, false);
                }
                return new DecodePolicy(DecodePolicyKind.GREEDY, 1, 1, false);
            case SAMPLE:
                if (sampling.getTemperature() <= 0.0) {
                    throw new IllegalArgumentException("SamplingConfig.decodeStrategy=SAMPLE requires temperature > 0");
                }
                return sampledPolicy(sampling, effectiveSpecWidth);
            case SPECULATIVE: {
                if (effectiveSpecWidth <= 0) {
                    if (!nativeSpeculationSupported || (mtpAuto && !hasBundledMtp)) {
                        return sampling.isGreedy()
                                ? new DecodePolicy(DecodePolicyKind.GREEDY, 1, 1, false)
                                : sampledPolicy(sampling, 0);
                    }
                    throw new IllegalArgumentException("SamplingConfig.decodeStrategy=SPECULATIVE requires "
                            + "GenerationPipelineConfig.maxSpeculativeTokens > 0");
                }
                return new DecodePolicy(DecodePolicyKind.SPECULATIVE, 1, effectiveSpecWidth + 1, false);
            }
            case CONTRASTIVE:
                if (!sampling.isContrastive()) {
                    throw new IllegalArgumentException("SamplingConfig.decodeStrategy=CONTRASTIVE requires "
                            + "penaltyAlpha > 0 and contrastiveTopK > 1");
                }
                return new DecodePolicy(DecodePolicyKind.CONTRASTIVE, 1, sampling.getContrastiveTopK(), true);
            case BEAM:
                if (!sampling.isBeam()) {
                    throw new IllegalArgumentException("SamplingConfig.decodeStrategy=BEAM requires numBeams > 1");
                }
                if (sampling.getNumReturnSequences() > sampling.getNumBeams()) {
                    throw new IllegalArgumentException("SamplingConfig.numReturnSequences cannot exceed numBeams");
                }
                if (sampling.getNumBeamGroups() > 1) {
                    if (sampling.getNumBeams() % sampling.getNumBeamGroups() != 0) {
                        throw new IllegalArgumentException("SamplingConfig.numBeams must be divisible by numBeamGroups");
                    }
                    if (sampling.getDiversityPenalty() <= 0.0) {
                        throw new IllegalArgumentException("SamplingConfig.numBeamGroups > 1 requires diversityPenalty > 0");
                    }
                }
                return new DecodePolicy(DecodePolicyKind.BEAM, sampling.getNumBeams(), 1, false);
            case AUTO:
            default:
                if (sampling.isGreedy()) {
                    if (effectiveSpecWidth > 0
                            && sampling.getXtcProbability() <= 0.0
                            && sampling.getNativeRepetitionLoopMaxPeriod() <= 0) {
                        return new DecodePolicy(DecodePolicyKind.SPECULATIVE, 1, effectiveSpecWidth + 1, false);
                    }
                    return new DecodePolicy(DecodePolicyKind.GREEDY, 1, 1, false);
                }
                return sampledPolicy(sampling, effectiveSpecWidth);
        }
    }

    /**
     * The policy of a sampling configuration (temperature / top-k / top-p / penalties): scalar sampling, or, when
     * the pipeline configures speculation ({@code maxSpeculativeTokens > 0}), speculative decoding over a window of
     * K+1 rows whose verification follows the sampler. Structural constraints ({@link ConstraintMasker}) remain
     * eligible for speculative windows: {@link #runInGraphConstrainedDecode} verifies drafted tokens row-by-row
     * through {@code ConstraintMasker} (inspired by Strata PR #12378), preserving grammar validity alongside
     * multi-token throughput.
     *
     * <p>Two sampler features have no speculative form and keep the scalar sampling substrate they always ran on:
     * XTC (a randomized exclusion: there is no distribution a drafted window could be verified against) and native
     * repetition-loop termination (checked per committed token).</p>
     */
    private static DecodePolicy sampledPolicy(SamplingConfig sampling, int width) {
        if (width <= 0) {
            return new DecodePolicy(DecodePolicyKind.SAMPLE, 1, 1, false);
        }
        String scalarOnlyFeature = sampling.getXtcProbability() > 0.0 ? "XTC sampling"
                : sampling.getNativeRepetitionLoopMaxPeriod() > 0 ? "native repetition-loop termination"
                : null;
        if (scalarOnlyFeature != null) {
            log.warn("[Spec] maxSpeculativeTokens={} is not applied to this request: {} has no speculative form, "
                    + "so the request decodes with scalar sampling", width, scalarOnlyFeature);
            return new DecodePolicy(DecodePolicyKind.SAMPLE, 1, 1, false);
        }
        return new DecodePolicy(DecodePolicyKind.SPECULATIVE, 1, width + 1, false, true);
    }

    private static void requireNativeSubstrateAvailable(DecodePolicy policy, SamplingConfig sampling) {
        if (sampling != null && sampling.getNumReturnSequences() > 1 && policy.kind != DecodePolicyKind.BEAM) {
            throw new UnsupportedOperationException("SamplingConfig.numReturnSequences > 1 requires BEAM "
                    + "decode; scalar greedy/sample can only return one sequence. Config=" + sampling);
        }
        if (policy.isScalarNativePolicy()) {
            return;
        }
        // ADR 0106 Phase 2: SPECULATIVE uses the window substrate with W=speculativeK+1.
        // The n-gram proposer runs inside the C++ decode loop — no separate draft model needed.
        // windowMax > 1 confirms the substrate has been allocated for the wider window.
        if (policy.kind == DecodePolicyKind.SPECULATIVE && policy.windowMax > 1) {
            return;
        }
        throw new UnsupportedOperationException(
                "Decode strategy " + policy.kind + " resolves to masked substrate B=" + policy.batchMax
                + ", W=" + policy.windowMax + " (hidden=" + policy.needsHiddenState + "), but the current "
                + "native autoregressive_decode op still exposes only the scalar B=1,W=1 contract. "
                + "Do not route through SpeculativeDecodeLoop or TextGenerator; "
                + "finish ADR 0106 by extending the native masked multi-position substrate first. Config="
                + sampling);
    }

    private static int nativeDecodeStrategy(DecodePolicyKind kind) {
        switch (kind) {
            case GREEDY:
                return AutoregressiveDecode.DECODE_STRATEGY_GREEDY;
            case SAMPLE:
                return AutoregressiveDecode.DECODE_STRATEGY_SAMPLE;
            case SPECULATIVE:
                return AutoregressiveDecode.DECODE_STRATEGY_SPECULATIVE;
            case CONTRASTIVE:
                return AutoregressiveDecode.DECODE_STRATEGY_CONTRASTIVE;
            case BEAM:
                return AutoregressiveDecode.DECODE_STRATEGY_BEAM;
            default:
                return AutoregressiveDecode.DECODE_STRATEGY_AUTO;
        }
    }

    private static AutoregressiveDecode applyNativePolicy(AutoregressiveDecode op, DecodePolicy policy,
                                                          SamplingConfig sampling,
                                                          int generatedTokenOffset) {
        return applyNativePolicy(op, policy, sampling, generatedTokenOffset, policy.windowMax);
    }

    private static AutoregressiveDecode applyNativePolicy(AutoregressiveDecode op, DecodePolicy policy,
                                                          SamplingConfig sampling,
                                                          int generatedTokenOffset,
                                                          int windowEnvelope) {
        if (sampling == null) sampling = SamplingConfig.defaultConfig();
        if (windowEnvelope < policy.windowMax) {
            throw new IllegalArgumentException("Frozen decode window W=" + windowEnvelope
                    + " is narrower than requested policy W=" + policy.windowMax);
        }
        long seed = sampling.getSeed() != null ? sampling.getSeed() : 0L;
        int activeWindow = policy.kind == DecodePolicyKind.SPECULATIVE ? 1 : policy.windowMax;
        if (sampling.getNativeRepetitionLoopMaxPeriod() > 0
                && policy.kind == DecodePolicyKind.SPECULATIVE) {
            throw new UnsupportedOperationException(
                    "Native repetition termination is not yet supported with speculative decode");
        }
        // The native sampler strategy of a sampled-verification policy is SAMPLE: SPECULATIVE is the greedy
        // preset there, and speculation itself is selected by the window envelope and speculatorType.
        int nativeStrategy = policy.sampledVerification
                ? AutoregressiveDecode.DECODE_STRATEGY_SAMPLE : nativeDecodeStrategy(policy.kind);
        AutoregressiveDecode configured = op.withDecodePolicy(nativeStrategy,
                        policy.batchMax, windowEnvelope, policy.batchMax, activeWindow,
                        -1, sampling.getNumBeams(), sampling.getLengthPenalty(),
                        sampling.getPenaltyAlpha(), sampling.getContrastiveTopK())
                .withSamplingPolicy(sampling.getMinP(), sampling.getFrequencyPenalty(),
                        sampling.getPresencePenalty(), sampling.getMinNewTokens(),
                        generatedTokenOffset, seed)
                .withTypicalPAndXtc(sampling.getTypicalP(), sampling.getXtcProbability(),
                        sampling.getXtcThreshold());
        if (sampling.getNativeRepetitionLoopMaxPeriod() > 0) {
            configured.withNativeRepetitionLoopTermination(
                    sampling.getNativeRepetitionLoopMaxPeriod(),
                    sampling.getNativeRepetitionLoopMaxRepeats());
        }
        return configured;
    }

    /**
     * P02: adjust the adaptive K bucket at a GENERATION BOUNDARY (called at
     * the top of every generate/generateInternal, never per token). Moves at
     * most one bucket per generation from the previous generation's
     * acceptance; K=0 takes the native no-spec activeWindow=1 case on the
     * same window plan.
     */
    private void adjustAdaptiveSpecK() {
        int maxK = config != null ? config.getMaxSpeculativeTokens() : 0;
        if (maxK <= 0) {
            adaptiveSpecK = 0;
            return;
        }
        int current = adaptiveSpecK < 0 ? maxK : adaptiveSpecK;
        // CONSUME-ON-READ (review finding 6): the adjustment window is exactly
        // the previous generation. Reset here so older requests never bleed
        // into later decisions.
        int proposed = lastGenProposed;
        int accepted = lastGenAccepted;
        lastGenProposed = 0;
        lastGenAccepted = 0;
        if (proposed > 0) {
            double acceptance = (double) accepted / (double) proposed;
            if (acceptance < SPEC_K_ACCEPTANCE_FLOOR && current > 0) {
                current--;
                scalarOnlyStreak = 0;
            } else if (current < maxK) {
                // COMMIT-CAP-AWARE CEILING (review finding 6): emitted
                // acceptance tops out at 1/K per step under the opt-out
                // single-row commit (the multi-row default can exceed it);
                // compare against a reachable ceiling instead of the
                // absolute one so deeper buckets remain climbable.
                double reachable = Math.min(SPEC_K_ACCEPTANCE_CEILING,
                        SPEC_K_CEILING_CAP_FRACTION / Math.max(1, current));
                if (acceptance > reachable) {
                    current++;
                    scalarOnlyStreak = 0;
                }
            }
        } else if (current == 0) {
            // BOUNDED RE-ENABLE PROBE (review finding 6): at K=0 no
            // speculative counters are produced, so a purely passive
            // controller can never leave activeWindow=1. Every
            // PROBE_INTERVAL scalar-only generations, force the bucket to 1
            // for one probe generation; if the workload is still below the
            // floor, the next boundary drops the bucket again (existing
            // logic) and the streak restarts.
            scalarOnlyStreak++;
            if (scalarOnlyStreak >= SPEC_K_PROBE_INTERVAL) {
                current = 1;
                scalarOnlyStreak = 0;
                log.info("[MTP-ADAPTIVE-K] probe: re-enabling K=1 after {} scalar-only generations",
                        SPEC_K_PROBE_INTERVAL);
            }
        }
        if (current != adaptiveSpecK) {
            log.info("[MTP-ADAPTIVE-K] bucket {} -> {} (lastGen accepted={}/{} floor={} ceiling={})",
                    adaptiveSpecK, current, accepted, proposed,
                    SPEC_K_ACCEPTANCE_FLOOR, SPEC_K_ACCEPTANCE_CEILING);
        }
        adaptiveSpecK = current;
    }

    /** Current adaptive speculative depth for metrics/reporting. */
    public int getAdaptiveSpecK() {
        return adaptiveSpecK;
    }

    /**
     * Resolve the EFFECTIVE speculative depth for this native decode call
     * (review round 4, finding 1): the session's forced override wins when
     * set; otherwise the adaptive bucket (max when uninitialized). The result
     * is clamped to the configured maximum and to the frozen plan's actual
     * window capacity (W - 1 proposal slots; {@code frozenWindow} is the
     * frozen input width). A forced value exceeding the frozen capacity is
     * rejected loudly rather than silently clamped - the caller asked for a
     * depth the captured plan cannot serve.
     */
    private int effectiveSpecK(InGraphKvState state) {
        int configuredMax = config != null ? config.getMaxSpeculativeTokens() : 0;
        int adaptive = adaptiveSpecK < 0 ? configuredMax : adaptiveSpecK;
        int resolved = state.forcedSpecDepth != null ? state.forcedSpecDepth : adaptive;
        int effective = Math.min(configuredMax, resolved);
        int frozenWindow = state.decodeInputIds != null ? (int) state.decodeInputIds.size(1) : 1;
        int frozenCapacity = Math.max(0, frozenWindow - 1);
        if (state.forcedSpecDepth != null && effective > frozenCapacity) {
            throw new IllegalStateException("Session forced speculative depth " + state.forcedSpecDepth
                    + " exceeds the frozen plan capacity " + frozenCapacity
                    + " (window " + frozenWindow + "); recapture with a wider window");
        }
        return Math.min(effective, frozenCapacity);
    }

    private GenerationResult generateInternal(int[] promptTokenIds, int maxNewTokens) {
        adjustAdaptiveSpecK();
        // Single-model mode: no separate embedTokens model was provided.
        // The decoder handles its own embedding lookup internally
        // (input_ids → gather → transformer → logits).
        // Use a simple autoregressive loop like TextGenerator.
        // Note: the decoder may still have an inputs_embeds variable, but without
        // a separate embedTokens model, input_ids is the intended entry point.
        if (embedTokens == null) {
            return generateSimple(promptTokenIds, maxNewTokens);
        }

        // Two-model mode: embed tokens externally, then run native decode
        INDArray embeddings = embedTokens(promptTokenIds);
        return generate(embeddings, promptTokenIds, maxNewTokens);
    }

    /**
     * Simple autoregressive generation for single-model GGUF models.
     *
     * <p>The decoder graph handles embedding lookup internally (input_ids → gather → transformer → logits).
     * Each step feeds input_ids and reads logits.</p>
     *
     * <p>Routes to the appropriate decode strategy:</p>
     * <ol>
     *   <li>In-graph KV cache (GGUF with dotProductAttentionV2 built-in scatter): fixed shapes, DSP replay</li>
     *   <li>External KV cache (ONNX with present outputs): static padding, DSP replay</li>
     *   <li>No KV cache: shapes grow each step, no replay</li>
     * </ol>
     */
    private GenerationResult generateSimple(int[] promptTokenIds, int maxNewTokens) {
        SamplingConfig sampling = activeDecodeSampling();
        DecodePolicy decodePolicy = activeDecodePolicy();
        requireNativeSubstrateAvailable(decodePolicy, sampling);

        // Check for in-graph KV cache (GGUF pattern: KV inputs, no present outputs)
        if (ModelIOConfig.isInGraphKvCache(decoder)) {
            ModelIOConfig.KVCacheNames kvInputNames = ModelIOConfig.findKVCacheInputNames(decoder);
            return generateSimpleWithInGraphKvCache(promptTokenIds, maxNewTokens, kvInputNames);
        }

        // All decode is handled by the native autoregressive_decode C++ op.
        // Models without in-graph KV cache must use the two-model (embed + decode) path
        // which also routes through the native op via generateNative().
        throw new UnsupportedOperationException(
                "Model does not have in-graph KV cache. Use a GGUF model or provide a separate " +
                "embedTokens model to use the native autoregressive_decode path.");
    }

    /**
     * In-graph KV cache autoregressive generation for GGUF models using the native
     * {@code autoregressive_decode} C++ op.
     *
     * <p>The decoder's dotProductAttentionV2 ops write K/V into static cache buffers
     * in-place at cachePosition (inputs 5-7). No present outputs, no external scatter.
     * All decode-step tensor shapes are fixed after the first decode step, enabling DSP replay.</p>
     *
     * <p>Flow (mirrors {@link #generateNative}):</p>
     * <ol>
     *   <li>Prefill: full prompt, empty KV cache inputs, extract K/V from per-layer outputs</li>
     *   <li>Initialize static KV buffers from prefill K/V</li>
     *   <li>Warmup decode step: compile DSP plan for decode shapes</li>
     *   <li>Get plan handle, freeze shapes, resolve ext input indices</li>
     *   <li>AutoregressiveDecode native op: full decode loop in C++</li>
     * </ol>
     */
    /**
     * Prefill the prompt, run one warmup decode step, and freeze the DSP plan — producing an
     * {@link InGraphKvState} that retains the static KV / recurrent buffers, decode-step tensors,
     * frozen plan handles, and resolved external-input indices so decoding can later be
     * <em>resumed</em> (see {@link #runInGraphNativeDecode}) without a reset or re-prefill.
     *
     * <p>Shared by the one-shot {@link #generateSimpleWithInGraphKvCache} path and by
     * {@link #startSession(String, int)}. {@code maxNewTokens} here sizes the KV buffer: a fixed-buffer
     * plan takes {@link #resolveFixedBufferMaxKvLen}'s envelope (the configured {@code maxKvCacheLength},
     * else {@code maxPrefillLength + maxNewTokens + (W - 1)}); a variable-shape plan takes
     * {@code actualPrefillLen + maxNewTokens + (W - 1)}, capped by {@code maxKvCacheLength}. For a
     * session this is the total continuation capacity.</p>
     *
     * <p>On the terminal prefill/warmup outcomes (first token is EOS, or no native plan handle) the
     * returned state carries a {@link InGraphKvState#terminalResult} and is already closed — callers
     * return that result directly.</p>
     */
    private InGraphKvState prefillWarmupAndFreeze(int[] promptTokenIds, int maxNewTokens,
                                                  ModelIOConfig.KVCacheNames kvInputNames,
                                                  long startTime, InGraphKvState reuseState) {
        return prefillWarmupAndFreeze(promptTokenIds, maxNewTokens, kvInputNames,
                startTime, reuseState, false);
    }

    private InGraphKvState prefillWarmupAndFreeze(int[] promptTokenIds, int maxNewTokens,
                                                  ModelIOConfig.KVCacheNames kvInputNames,
                                                  long startTime, InGraphKvState reuseState,
                                                  boolean finishOneShotAfterPrefill) {
        // A new prompt replaces the old scalar and MTP repair execution leases before any
        // lifecycle reset; prepareMtp re-captures the repair leases on the reused sessions.
        // Continuation bypasses prefill and retains these bindings unchanged.
        if (pendingFailedBindingCleanup != null) {
            pendingFailedBindingCleanup.closeExecutionLeases();
            pendingFailedBindingCleanup = null;
        }
        if (reuseState != null) reuseState.closeExecutionLeases();
        // Continuation sessions retain their warmup and future-decode state.
        final boolean prefillExhaustsBudget = finishOneShotAfterPrefill && maxNewTokens == 1;

        // ADR 0107 V2 INLINE-SCALE: when INT8 KV quantization is requested, declare the KV cache
        // placeholders as INT8 before any plan is built. A runtime INT8 buffer bound to a FLOAT
        // placeholder is dtype-invisible to the plan — shape/segment cache keys, Triton kernel
        // selection and dot_product_attention_v2's quantised-path detection all see FLOAT — so the
        // quantised decode would reuse the FLOAT attention kernel and skip the quantised write.
        // dot_product_attention_v2 accepts an INT8 keyCache/valueCache (inputs 5/6); with an INT8
        // placeholder the decode takes the quantised-on-write + inline-scale read path and gets a
        // distinct compiled kernel from the float KV plan.
        if (config.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED && config.getKvQuantFormat() > 0) {
            Map<String, DataType> kvInt8 = new LinkedHashMap<>();
            for (String kn : kvInputNames.keyNames) {
                if (decoder.hasVariable(kn) && decoder.getVariable(kn).dataType() != DataType.INT8) {
                    kvInt8.put(kn, DataType.INT8);
                }
            }
            for (String vn : kvInputNames.valueNames) {
                if (decoder.hasVariable(vn) && decoder.getVariable(vn).dataType() != DataType.INT8) {
                    kvInt8.put(vn, DataType.INT8);
                }
            }
            if (!kvInt8.isEmpty()) {
                // The decoder SameDiff may be shared across pipelines (and with future STATIC
                // pipelines) — record the original dtype/shape ONCE so close() can restore them.
                // Without the restore, a later non-quantised pipeline on the same decoder would
                // allocate INT8 KV buffers against the mutated placeholders and take the
                // quantised attention path with a float-sized cache.
                if (kvPlaceholderOriginalDtypes == null) {
                    kvPlaceholderOriginalDtypes = new LinkedHashMap<>();
                    kvPlaceholderOriginalShapes = new LinkedHashMap<>();
                    for (String kvn : kvInt8.keySet()) {
                        kvPlaceholderOriginalDtypes.put(kvn, decoder.getVariable(kvn).dataType());
                        long[] declared = decoder.getVariable(kvn).getShape();
                        kvPlaceholderOriginalShapes.put(kvn, declared != null ? declared.clone() : null);
                    }
                }
                decoder.convertDataTypes(kvInt8);
                // ROW-INLINE: the fed INT8 caches are [batch, maxKvLen, kvHeads, rowWidth] where a row is
                // its code bytes plus the per-row float32 scale inside the tensor:
                // KVCacheQuantize.quantizedRowWidth(format, headDim, true), headDim + 4 for INT8 and FP8
                // and the compact ceil(headDim / 2) + 4 for packed INT4 — relax the declared trailing
                // dim so placeholder validation accepts the quantised rows.
                for (String kvn : kvInt8.keySet()) {
                    long[] declared = decoder.getVariable(kvn).getShape();
                    if (declared != null && declared.length == 4) {
                        decoder.getVariable(kvn).setShape(declared[0], declared[1], declared[2], -1);
                    }
                }
                log.info("[GGUF-KV] Declared {} KV cache placeholders as INT8 (row-inline scale) for quantised decode",
                        kvInt8.size());
            }
            // The INT8 dtype is only the storage: the codes are INT8, FP8 (E4M3 / E5M2) or packed INT4 nibbles,
            // whatever format kv_cache_quantize quantises the prefill caches with (STEP 2). The attention ops
            // that write each new row and read the history must decode with that same format. They take it from
            // the op, never from the cache dtype, so an FP8 or INT4 cache is not read as INT8. Like the
            // placeholder dtypes above, it is set before any plan is built.
            if (!kvQuantFormatApplied) {
                final int nativeKvFormat = mapConfiguredKvQuantFormat(config.getKvQuantFormat());
                final int attentionOps = applyKvQuantFormat(decoder, nativeKvFormat);
                if (attentionOps == 0 && nativeKvFormat != KVCacheQuantize.FORMAT_INT8) {
                    throw new IllegalStateException("KV quantization format " + nativeKvFormat
                            + " is decoded by the dot_product_attention_v2 KV-cache ops, but the decoder has none."
                            + " Its quantised caches would be read as INT8.");
                }
                kvQuantFormatApplied = true;
                log.info("[GGUF-KV] KV quantization format {} applied to {} KV-cache attention ops",
                        nativeKvFormat, attentionOps);
            }
        }

        int maxPrefill = config.getMaxPrefillLength();
        boolean fixedBuffers = maxPrefill > 0;

        if (fixedBuffers) {
            if (reuseState != null) {
                // FORWARD-FIX reuse: keep the plan AND its node-output buffers. Do NOT call
                // clearNodeOutputsOnly() — it closes+nulls the session DynamicShapePlan
                // (InferenceSession.java:455), which frees the native plan handle → the next
                // dispatch is a NEW BORROWER → #52 external-view invalidation → segment reset →
                // full re-warm (~130s). The frozen plan + captured graphs are reused as-is; STEP 1
                // re-prefills in place into the retained (stable-address) buffers.
                log.info("[Lifecycle] Reusing cached fixed-buffer state — keep plan, in-place re-prefill (maxPrefill={})", maxPrefill);
            } else {
                // A frozen fixed-buffer plan is reusable only together with the state that owns its
                // captured external-input addresses. Reaching this branch without reuseState means
                // that ownership was lost (for example after an incompatible-capacity handoff).
                // Tear the stale session down completely; clearNodeOutputsOnly() is not a reset — it
                // closes the Java DynamicShapePlan while leaving native cached allocations behind.
                InferenceSession existSession = decoder.getOrCreateSession();
                if (existSession != null) {
                    DynamicShapePlanExecutor existExecutor = existSession.getDynamicShapePlanExecutor();
                    if (existExecutor != null && existExecutor.isShapesFrozen()) {
                        log.warn("[Lifecycle] Frozen fixed-buffer DSP plan has no retained state; resetting it before fresh prefill");
                        decoder.resetSession();
                        decoder.clearDynamicShapePlanCache();
                        // The cache reset releases plan-owned arrays with cudaFreeAsync.
                        // Drain those frees before allocating the replacement plan or each
                        // independent generation retains another request-sized pool footprint.
                        SameDiffMemoryUtils.trimAllDevicePools();
                    }
                }
            }
        } else {
            // Variable-size buffers: release ALL cached plans/sessions from previous generations.
            System.err.printf("[DSP-TRACE] boundary enter: thread=%d%n", Thread.currentThread().getId());
            // Sessions are per-thread (SameDiff keys them on Thread.getId()) and the IT/adapter
            // dispatches generations on varying worker threads, so the current thread often has
            // NO executor while another thread's session still pins an ~8 GB plan. Prompt shapes
            // are model-owned and vary run to run (and the native cache also keys on placeholder
            // CONTENT hashes), so a fresh one-shot generation commonly misses the native plan
            // cache and builds a SECOND plan while the first stays resident: observed
            // poolReserved 14,944 + 8,160 = 23,104 MiB of 24,084 MiB — 52 MiB free — on
            // ModelToCrawl call 2, where the plan built under that pressure produced NaN
            // gated_delta_rule outputs. This one-shot path rebuilds its plan every call anyway
            // (no cross-call reuse exists to preserve), so unconditionally clear the cache.
            // clearDynamicShapePlanCache() destroys every thread's session FIRST (each releasing
            // plan-owned intermediates while the native plans are still alive — the required
            // ordering; clearing the C++ cache before the sessions would leave executors with
            // dangling nativePlanHandles → free(): invalid pointer), then closes the Java plans
            // and clears the native cache.
            var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            try (LongPointer pu = new LongPointer(1);
                 LongPointer pr = new LongPointer(1)) {
                int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                nativeOps.getMemoryPoolStats(dev, pu, pr);
                System.err.printf("[DSP-TRACE] pre-clear:  poolReserved=%dMB%n", pr.get() / (1024 * 1024));
            }
            // Close this thread's session executor FIRST (resetSession) so its pinned plan
            // lease and Java-side caches (zero-copy outputs, retained inputs) are released
            // deterministically. clearDynamicShapePlanCache() below destroys every thread's
            // session, but a session created on the model-execution lane (a different thread
            // than this boundary thread) was observed to survive the clear and retain a full
            // plan's intermediates (~4 GB per generation, ratcheting reserved memory upward
            // until the card was exhausted). resetSession is a no-op when no session exists.
            try {
                decoder.resetSession();
            } catch (Exception resetFailure) {
                System.err.printf("[DSP-TRACE] boundary resetSession failed: %s%n", resetFailure.getMessage());
            }
            decoder.clearDynamicShapePlanCache();
            try (LongPointer pu = new LongPointer(1);
                 LongPointer pr = new LongPointer(1)) {
                int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                nativeOps.getMemoryPoolStats(dev, pu, pr);
                System.err.printf("[DSP-TRACE] post-clear: poolReserved=%dMB%n", pr.get() / (1024 * 1024));
            }
            // Cache clear enqueues plan-owned frees. Synchronize and return them before this
            // independent generation allocates a new plan.
            SameDiffMemoryUtils.trimAllDevicePools();
            try (LongPointer pu = new LongPointer(1);
                 LongPointer pr = new LongPointer(1)) {
                int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                nativeOps.getMemoryPoolStats(dev, pu, pr);
                System.err.printf("[DSP-TRACE] post-trim:  poolReserved=%dMB (thread=%d)%n",
                        pr.get() / (1024 * 1024), Thread.currentThread().getId());
            }
        }
        SamplingConfig sampling = activeDecodeSampling();
        int eosTokenId = resolveEosTokenId(sampling);
        Set<Integer> stopTokenIds = buildStopTokenIds(eosTokenId);

        DecodePolicy decodePolicy = activeDecodePolicy();
        requireNativeSubstrateAvailable(decodePolicy, sampling);
        Random rng = sampling.getSeed() != null ? new Random(sampling.getSeed()) : new Random();

        String inputIdsName = ioConfig.getInputIdsName() != null ? ioConfig.getInputIdsName() : "input_ids";
        String logitsName = ioConfig.getLogitsOutputName() != null ? ioConfig.getLogitsOutputName() : "lm_logits";
        String posOffsetName = ioConfig.getPositionOffsetName();
        String cachePosName = ioConfig.getCachePositionName();
        String causalMaskName = ioConfig.getCausalMaskName();
        SpeculativeDrafter drafter = config.getSpeculativeDrafter() == null
                ? SpeculativeDrafter.AUTO : config.getSpeculativeDrafter();
        boolean speculating = decodePolicy.kind == DecodePolicyKind.SPECULATIVE
                && config.getMaxSpeculativeTokens() > 0;
        if (drafter == SpeculativeDrafter.MTP && speculating && !hasNativeMtpOrDflashGraph()) {
            throw new IllegalStateException(
                    "speculativeDrafter=MTP requires a decoder with a bundled MTP or DFlash2 predictor");
        }
        // Drafter precedence (AUTO): a configured draft model, then DFlash2 (+ MoHP bundled MTP if both exist),
        // then bundled MTP, then n-gram.
        boolean useNativeDraft = usesNativeDraft(decodePolicy);
        boolean useNativeDflash = speculating && !useNativeDraft && drafter != SpeculativeDrafter.NGRAM
                && drafter != SpeculativeDrafter.DRAFT && hasDflash2Graph();
        boolean useMohp = useNativeDflash && hasBundledMtpGraph()
                && DFlash2SessionState.isMohpEnabled()
                && decoder.hasVariable(DFlash2SessionState.DFLASH_MTP_LOGITS_IN);
        boolean useNativeMtp = useMohp || (speculating && !useNativeDraft && !useNativeDflash
                && drafter != SpeculativeDrafter.NGRAM && drafter != SpeculativeDrafter.DRAFT
                && hasBundledMtpGraph());
        if (useMohp) {
            log.info("[DFLASH2-MOHP] Combined DFlash2 + bundled MTP token-1 fusion enabled (K={})",
                    config.getMaxSpeculativeTokens());
        } else if (useNativeDflash) {
            log.info("[DFLASH2] Parallel block-diffusion drafter enabled (K={})", config.getMaxSpeculativeTokens());
        } else if (useNativeMtp) {
            log.info("[MTP] Bundled NextN predictor enabled (K={})", config.getMaxSpeculativeTokens());
        }
        if (useNativeDraft) {
            log.info("[Draft] Draft-model drafter enabled (K={}, verification={})",
                    config.getMaxSpeculativeTokens(), decodePolicy.sampledVerification ? "sampled" : "greedy");
        }

        int actualPrefillLen = promptTokenIds.length;

        int kvCap = config.getMaxKvCacheLength();
        if (kvCap > 0 && actualPrefillLen >= kvCap) {
            throw new IllegalArgumentException(
                    "Prompt token count "
                            + actualPrefillLen
                            + " leaves no room for generation within "
                            + "maxKvCacheLength="
                            + kvCap
            );
        }
        if (fixedBuffers && kvCap > 0 && maxPrefill >= kvCap) {
            throw new IllegalArgumentException("maxPrefillLength=" + maxPrefill
                    + " must be smaller than maxKvCacheLength=" + kvCap
                    + " so the physical padded prefill leaves decode capacity");
        }

        // Freeze the decode graph at the policy's fixed W envelope. Inactive slots remain
        // allocated and masked, preserving DSP/CUDA-graph pointer and shape stability.
        // A frozen pipeline's window envelope is a property of the compiled plan,
        // not of the per-generation sampling policy: a narrower policy (e.g. greedy
        // selected at runtime after a speculative freeze) runs as activeWindow=1 on
        // the SAME W-wide plan — greedy is the 1x1 special case of the substrate
        // (ADR 0106). Only widening beyond the frozen envelope forces a re-freeze.
        int decodeWidth = frozenDecodeWindow(resolveDecodePolicy(sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported), reuseState);
        if (decodeWidth > 1 && config.isRotatingKvEnabled()) {
            throw new IllegalStateException("Rotating KV decodes one token per native call (its physical "
                    + "write slot wraps per token), so it cannot run the W=" + decodeWidth
                    + " decode window this policy freezes: the window would wrap past the ring end. "
                    + "Use a W=1 decode policy with rotatingKvEnabled=true, or disable rotating KV.");
        }
        // Every frozen decode step writes its whole W-row window at the step's cache position
        // (the in-place K/V writers take all W input rows, masked inactive rows included), and
        // the writers admit a window only when it fits completely. A step can start at the last
        // logical row, so the KV buffer and mask carry W - 1 rows of headroom past the logical
        // capacity; those rows only ever hold masked inactive-row K/V.
        long windowHeadroom = decodeWidth - 1L;
        if (kvCap > 0 && actualPrefillLen + windowHeadroom >= kvCap) {
            throw new IllegalArgumentException("Prompt token count " + actualPrefillLen
                    + " plus the " + windowHeadroom + "-row headroom of the W=" + decodeWidth
                    + " decode window leaves no room for generation within maxKvCacheLength=" + kvCap);
        }
        long requestedMaxKvLen = actualPrefillLen + maxNewTokens + windowHeadroom;
        // A fixed-buffer plan's envelope is the ONE derivation both reuse guards compare against,
        // so a retained state matches every later request with the same capacity and window. It
        // does not depend on the prompt: maxPrefill + maxNewTokens + (W - 1) covers
        // actualPrefillLen + maxNewTokens + (W - 1) for every admitted prompt.
        long maxKvLen = fixedBuffers
                ? resolveFixedBufferMaxKvLen(config, maxNewTokens, decodeWidth)
                : requestedMaxKvLen;
        // Cap to configured KV cache length to keep buffer shapes stable across
        // calls with different maxNewTokens — avoids plan recompilation.
        if (kvCap > 0 && requestedMaxKvLen > kvCap) {
            maxNewTokens = (int) (kvCap - actualPrefillLen - windowHeadroom);
            maxKvLen = kvCap;
        }
        int numLayers = kvInputNames.keyNames.size();

        int configuredChunkSize = config.getPrefillChunkSize();
        boolean chunkedPrefill = fixedBuffers
                && configuredChunkSize > 0
                && canUseChunkedPrefill(config, decoder, kvInputNames, cachePosName, useNativeDraft, useNativeMtp || useNativeDflash)
                && configuredChunkSize < maxKvLen
                && (((long) Math.max(0, actualPrefillLen - 1) / configuredChunkSize) * configuredChunkSize
                        + configuredChunkSize <= maxKvLen);

        // When fixedBuffers is enabled:
        // - Chunked prefill freezes ONE [1, prefillChunkSize] prefill DSP plan and loops chunks.
        // - Monolithic fixed-buffer prefill pads the prompt to maxPrefillLength.
        int prefillSeqLen;
        int[] effectiveTokenIds;
        if (chunkedPrefill) {
            prefillSeqLen = configuredChunkSize;
            effectiveTokenIds = promptTokenIds;
        } else if (fixedBuffers) {
            prefillSeqLen = maxPrefill;
            if (actualPrefillLen < maxPrefill) {
                // Right-pad with pad token (0). The causal mask will prevent
                // attention to padding positions.
                effectiveTokenIds = new int[maxPrefill];
                System.arraycopy(promptTokenIds, 0, effectiveTokenIds, 0, actualPrefillLen);
                // Remaining positions are 0 (pad token)
                log.info("[GGUF-KV] Padded prompt from {} to {} tokens", actualPrefillLen, maxPrefill);
            } else {
                effectiveTokenIds = promptTokenIds;
            }
        } else {
            prefillSeqLen = actualPrefillLen;
            effectiveTokenIds = promptTokenIds;
        }

        // Discover recurrent state input→output pairs from graph structure (+ QSA compressed-key caches)
        List<ModelIOConfig.RecurrentStatePair> recurrentStates = new ArrayList<>(
                ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig));
        recurrentStates.addAll(ModelIOConfig.findQsaKeyCachePairs(decoder));
        log.info("[GGUF-KV] Found {} recurrent state pairs: {} (fixedBuffers={} chunkedPrefill={} prefillSeqLen={} actualPrefillLen={} maxKvLen={})",
                recurrentStates.size(), recurrentStates, fixedBuffers, chunkedPrefill, prefillSeqLen, actualPrefillLen, maxKvLen);

        // ══════════════════════════════════════════════════════════════════════
        // STEP 1: PREFILL -- full prompt, empty KV cache, extract per-layer K/V
        // DSP stays enabled throughout — never disable it.
        // ══════════════════════════════════════════════════════════════════════

        // ── PREFILL EXTERNAL INPUTS ──────────────────────────────────────────────────────────────
        // Forward-fix (Design A): on reuse the prefill plan is already frozen/captured (frozen
        // multi-plan switch freezes it too), so its external inputs MUST keep STABLE device addresses
        // or the captured prefill graph replays against a dangling/stale address → silent gen-3+
        // degeneration. So REUSE the cached prefill tensors and overwrite the VARYING ones in place
        // (input_ids = new prompt, causal mask = new actual length); the CONSTANT ones (zero position /
        // cache-position scalars, empty-KV sentinels, zero recurrent state) are reused as-is and
        // re-zeroed defensively. A fresh tensor per generate is only correct on the non-reused path.
        DataType maskDtype = DataType.FLOAT;
        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
            maskDtype = decoder.getVariable(causalMaskName).dataType();
        }
        boolean elideCausalMask = canElideMaterializedCausalMask(
                decoder, causalMaskName, config, useNativeDraft, useNativeMtp || useNativeDflash, decodeWidth);
        boolean elidePrefillCausalMask = elideCausalMask
                || (chunkedPrefill && (useNativeMtp || useNativeDraft || useNativeDflash)
                        && canElideMaterializedCausalMask(decoder, causalMaskName, config, false, false, 1));
        if (elidePrefillCausalMask) {
            int updated = enableNativeCausalMaskOnDecoder(decoder, causalMaskName);
            log.info("[GGUF-KV] Native DotProductAttentionV2 causal mask enabled ({} ops) — eliding materialized '{}' placeholder (decodeElided={})",
                    updated, causalMaskName, elideCausalMask);
        }

        final String LAST_POS_LOGITS_NAME = "lm_logits_last";
        boolean usePrefillLastPos = config.isEffectivePrefillLastPositionLogitsEnabled()
                && prefillSeqLen > 1
                && decoder.hasVariable(LAST_POS_LOGITS_NAME)
                && decoder.outputs().contains(LAST_POS_LOGITS_NAME);
        String effectiveLogitsName = usePrefillLastPos ? LAST_POS_LOGITS_NAME : logitsName;

        boolean skipChunkedKvReadback = chunkedPrefill
                && canSkipChunkedKvReadback(decoder, kvInputNames, cachePosName);
        if (skipChunkedKvReadback) {
            log.info("[GGUF-KV] Chunked prefill writes {} KV layers in-place via DotProductAttentionV2 — skipping redundant K/V output readback",
                    numLayers);
        }

        final boolean includeMtpHidden = useNativeMtp
                || (reuseState != null && reuseState.decodeOutputNames != null
                        && reuseState.decodeOutputNames.contains(TARGET_HIDDEN_STATES_NAME));
        final boolean includeDflashHidden = useNativeDflash
                || (reuseState != null && reuseState.decodeOutputNames != null
                        && reuseState.decodeOutputNames.contains(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT));
        List<String> prefillOutputNames = new ArrayList<>();
        prefillOutputNames.add(effectiveLogitsName);
        if (includeMtpHidden) prefillOutputNames.add(TARGET_HIDDEN_STATES_NAME);
        if (includeDflashHidden) prefillOutputNames.add(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
        if (!skipChunkedKvReadback) {
            for (int i = 0; i < numLayers; i++) {
                int layerIdx = extractLayerIndex(kvInputNames.keyNames.get(i));
                prefillOutputNames.add("k_rope_" + layerIdx);
                prefillOutputNames.add("v_heads_" + layerIdx);
            }
        }
        PleNgramHasher pleHasher = PleNgramHasher.fromGraph(decoder);
        boolean hasQsaKeyCache = false;
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (!isInPlaceQsaKeyCache(decoder, pair)) {
                prefillOutputNames.add(pair.outputName);
            }
            if (pair.isQsaKeyCache()) {
                hasQsaKeyCache = true;
            }
        }

        Map<String, INDArray> prefillInputMap;
        Map<Integer, Map<String, INDArray>> chunkedPrefillInputMaps = null;
        Map<Integer, Map<String, INDArray>> chunkedMtpPrefillInputMaps = null;
        INDArray prefillInputIds;
        Map<String, INDArray> prefillOutputs = null;
        INDArray prefillLogits = null;
        INDArray targetPrefillHidden = null;
        MtpPreparedState chunkedMtp = null;
        DFlash2SessionState preparedDflash = useNativeDflash
                ? DFlash2SessionState.createOrReuse(decoder, reuseState != null ? reuseState.dflash2 : null, maxKvLen)
                : null;
        int dflashTailStart = (preparedDflash != null && preparedDflash.slidingWindow > 0)
                ? Math.max(0, actualPrefillLen + 1 - preparedDflash.slidingWindow)
                : 0;
        int chunkedMtpLastChunkOffset = 0;
        int chunkedMtpLastChunkLen = 0;
        int chunkedMtpChunkSeqLen = prefillSeqLen;
        boolean chunkedMtpClearOnLast = false;
        int logitsSamplePos = 0;
        Map<String, INDArray> staticKvBuffers = null;
        Map<String, INDArray> quantizedKvBuffers = null;
        Map<String, INDArray> recurrentStateBuffers = null;
        Map<String, INDArray> prefillRecurrentSnapshot =
                reuseState != null ? reuseState.residentPrefillRecurrentSnapshot : null;
        Map<String, INDArray> chunkRecurrentSnapshot =
                reuseState != null ? reuseState.residentChunkRecurrentSnapshot : null;
        int[] chunkCheckpointTokenIds =
                reuseState != null ? reuseState.residentChunkCheckpointTokenIds : null;
        List<INDArray> prefillRecurrentCopyDonors = new ArrayList<>();
        boolean isQuantizedV2 = false;
        int kvQuantFormat = 0;

        if (chunkedPrefill) {
            // ── CHUNKED FIXED-BUFFER PREFILL ─────────────────────────────────────────────────────
            // Freeze ONE constant [1, prefillSeqLen] prefill DSP plan and loop chunks in place over
            // pre-allocated staticKvBuffers [1, maxKvLen, kvH, headDim] and recurrentStateBuffers.
            // When reuseState already holds a matching leading prefix in place (KV + exact recurrent
            // state boundary when recurrent ops are present), skip straight to the suffix chunks.
            boolean hasMtpKv = (!useNativeMtp || (reuseState != null && reuseState.mtpKvBuffers != null
                    && reuseState.mtpKvBuffers.containsKey(MTP_KEY_CACHE_NAME)
                    && reuseState.mtpKvBuffers.containsKey(MTP_VALUE_CACHE_NAME)))
                    && (!useNativeDflash || (reuseState != null && reuseState.dflash2 != null
                    && reuseState.dflash2.hasAllocatedKvBuffers()));
            InPlacePrefixReuse inPlaceReuse = (!useNativeDraft && hasMtpKv)
                    ? resolveInPlaceChunkedReuse(
                            reuseState, promptTokenIds, actualPrefillLen, !recurrentStates.isEmpty(), useNativeMtp || useNativeDflash)
                    : InPlacePrefixReuse.NONE;
            int reusePrefixLen = inPlaceReuse.reusePrefixLen;
            if (reuseState != null && reuseState.deferredPrefixCachePromptIds != null && prefixBlockPool != null) {
                int blockSize = prefixBlockPool.getBlockSize();
                int deferredAligned = blockSize > 0
                        ? (reuseState.deferredPrefixCachePrefillLen / blockSize) * blockSize : 0;
                if (reusePrefixLen < deferredAligned) {
                    // Incoming prompt diverges before the prior conversation's block-aligned prefix end:
                    // snapshot the prior KV prefix into prefixBlockPool + L3 disk store BEFORE overwriting
                    // staticKvBuffers in place so cross-conversation prefix reuse is never lost.
                    flushDeferredPrefixCacheStore(reuseState, kvInputNames);
                } else {
                    // Same-conversation continuation: [0..deferredAligned) stays intact in staticKvBuffers
                    // and will be superseded by this turn's longer deferred snapshot after prefill.
                    reuseState.deferredPrefixCachePromptIds = null;
                    reuseState.deferredPrefixCachePrefillLen = 0;
                }
            }
            if (reuseState != null) {
                reuseState.residentTokenIds = null;
                reuseState.residentChunkCheckpointTokenIds = null;
            }
            if (chunkCheckpointTokenIds != null && reusePrefixLen < chunkCheckpointTokenIds.length) {
                chunkCheckpointTokenIds = null;
            }
            final boolean ownsFreshChunkedBuffers = (reuseState == null);
            prefillInputMap = null;
            try {
            final boolean chunkedQuantizedKv = config.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED
                    && config.getKvQuantFormat() > 0;
            final int chunkedNativeKvFormat = chunkedQuantizedKv
                    ? mapConfiguredKvQuantFormat(config.getKvQuantFormat()) : 0;
            if (chunkedQuantizedKv) {
                if (config.isRotatingKvEnabled()) {
                    throw new IllegalStateException(
                            "KvCacheStrategy.QUANTIZED is not compatible with rotatingKvEnabled=true. "
                            + "Use STATIC strategy with rotating KV, or QUANTIZED without rotating KV.");
                }
                if (!skipChunkedKvReadback) {
                    throw new IllegalStateException(
                            "Chunked fixed-buffer prefill with KvCacheStrategy.QUANTIZED requires in-place DotProductAttentionV2 KV writes.");
                }
                isQuantizedV2 = true;
                kvQuantFormat = config.getKvQuantFormat();
                quantizedKvBuffers = reuseState != null && reuseState.quantizedKvBuffers != null
                        ? reuseState.quantizedKvBuffers : new LinkedHashMap<>();
                staticKvBuffers = null;
            } else {
                staticKvBuffers = reuseState != null && reuseState.staticKvBuffers != null
                        ? reuseState.staticKvBuffers : new LinkedHashMap<>();
            }
            // In-place DotProductAttentionV2 writes slots [currentKvPosition .. currentKvPosition+currentSeq-1]
            // before attending and strictly bounds attention to [0 .. writtenKV-1], so unwritten tail slots
            // beyond writtenKV are never read. Skipping synchronous cudaMemset zero-init of multi-GB fixed
            // KV buffers eliminates 110-510ms of Turn-1 cold TTFT (and new-conversation reset) on GPU.
            boolean skipKvZeroInit = skipChunkedKvReadback
                    && !config.isRotatingKvEnabled()
                    && Nd4j.getBackendDeviceType().isGpu();
            Map<String, INDArray> chunkedKvBuffers = chunkedQuantizedKv ? quantizedKvBuffers : staticKvBuffers;
            for (int i = 0; i < numLayers; i++) {
                String keyName = kvInputNames.keyNames.get(i);
                String valName = kvInputNames.valueNames.get(i);
                INDArray keyBuf = chunkedKvBuffers.get(keyName);
                if (keyBuf != null) {
                    if (reusePrefixLen == 0 && !skipKvZeroInit) {
                        keyBuf.assign(0);
                    }
                } else {
                    SDVariable keyVar = decoder.getVariable(keyName);
                    long[] shape = keyVar.getShape();
                    if (chunkedQuantizedKv) {
                        long[] origShape = kvPlaceholderOriginalShapes != null
                                ? kvPlaceholderOriginalShapes.get(keyName) : null;
                        long headDim = (origShape != null && origShape.length >= 4 && origShape[3] > 0)
                                ? origShape[3] : shape[3];
                        long rowWidth = KVCacheQuantize.quantizedRowWidth(chunkedNativeKvFormat, headDim, true);
                        keyBuf = skipKvZeroInit
                                ? Nd4j.createUninitialized(DataType.INT8, 1, maxKvLen, shape[2], rowWidth)
                                : Nd4j.zeros(DataType.INT8, 1, maxKvLen, shape[2], rowWidth);
                    } else {
                        DataType keyDtype = keyVar.dataType() != null && keyVar.dataType() != DataType.UNKNOWN
                                ? keyVar.dataType() : DataType.FLOAT;
                        keyBuf = skipKvZeroInit
                                ? Nd4j.createUninitialized(keyDtype, 1, maxKvLen, shape[2], shape[3])
                                : Nd4j.zeros(keyDtype, 1, maxKvLen, shape[2], shape[3]);
                    }
                    chunkedKvBuffers.put(keyName, keyBuf);
                }
                INDArray valBuf = chunkedKvBuffers.get(valName);
                if (valBuf != null) {
                    if (reusePrefixLen == 0 && !skipKvZeroInit) {
                        valBuf.assign(0);
                    }
                } else {
                    SDVariable valVar = decoder.getVariable(valName);
                    long[] shape = valVar.getShape();
                    if (chunkedQuantizedKv) {
                        long[] origShape = kvPlaceholderOriginalShapes != null
                                ? kvPlaceholderOriginalShapes.get(valName) : null;
                        long headDim = (origShape != null && origShape.length >= 4 && origShape[3] > 0)
                                ? origShape[3] : shape[3];
                        long rowWidth = KVCacheQuantize.quantizedRowWidth(chunkedNativeKvFormat, headDim, true);
                        valBuf = skipKvZeroInit
                                ? Nd4j.createUninitialized(DataType.INT8, 1, maxKvLen, shape[2], rowWidth)
                                : Nd4j.zeros(DataType.INT8, 1, maxKvLen, shape[2], rowWidth);
                    } else {
                        DataType valDtype = valVar.dataType() != null && valVar.dataType() != DataType.UNKNOWN
                                ? valVar.dataType() : DataType.FLOAT;
                        valBuf = skipKvZeroInit
                                ? Nd4j.createUninitialized(valDtype, 1, maxKvLen, shape[2], shape[3])
                                : Nd4j.zeros(valDtype, 1, maxKvLen, shape[2], shape[3]);
                    }
                    chunkedKvBuffers.put(valName, valBuf);
                }
            }

            recurrentStateBuffers = reuseState != null && reuseState.recurrentStateBuffers != null
                    ? reuseState.recurrentStateBuffers : new LinkedHashMap<>();
            for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                if (!decoder.hasVariable(pair.inputName)) continue;
                INDArray existing = recurrentStateBuffers.get(pair.inputName);
                if (existing != null && pair.isQsaKeyCache() && existing.size(1) != maxKvLen) {
                    if (!existing.wasClosed()) existing.close();
                    existing = null;
                }
                if (existing != null) {
                    if (reusePrefixLen == 0) {
                        existing.assign(0);
                    } else if (inPlaceReuse.restorePrefillRecurrentSnapshot) {
                        INDArray snap = prefillRecurrentSnapshot != null
                                ? prefillRecurrentSnapshot.get(pair.inputName) : null;
                        if (snap == null || snap.wasClosed()) {
                            throw new IllegalStateException(
                                    "Missing prefill recurrent snapshot for " + pair.inputName);
                        }
                        existing.assign(snap);
                    } else if (inPlaceReuse.restoreChunkRecurrentSnapshot) {
                        INDArray snap = chunkRecurrentSnapshot != null
                                ? chunkRecurrentSnapshot.get(pair.inputName) : null;
                        if (snap == null || snap.wasClosed()) {
                            throw new IllegalStateException(
                                    "Missing chunk-boundary recurrent snapshot for " + pair.inputName);
                        }
                        existing.assign(snap);
                    }
                } else {
                    DataType dt = decoder.getVariable(pair.inputName).dataType();
                    long[] stateShape = requireRecurrentStateShape(decoder, pair, maxKvLen);
                    recurrentStateBuffers.put(pair.inputName, Nd4j.zeros(dt, stateShape));
                }
            }

            if (reusePrefixLen == 0 && prefixBlockPool != null && !useNativeDraft && !useNativeMtp && !useNativeDflash
                    && !config.isRotatingKvEnabled() && !isQuantizedV2 && actualPrefillLen > 1) {
                int restoredFromPool = restorePrefixBlockPoolIntoFixedChunkedBuffers(
                        promptTokenIds, actualPrefillLen, prefillSeqLen, maxKvLen,
                        kvInputNames, staticKvBuffers, recurrentStates, recurrentStateBuffers);
                if (restoredFromPool > 0) {
                    reusePrefixLen = restoredFromPool;
                }
            }

            int remainingPrefillLen = actualPrefillLen - reusePrefixLen;
            int firstChunkBucket = resolveChunkedPrefillBucket(
                    prefillSeqLen, remainingPrefillLen, reusePrefixLen, maxKvLen);
            int tailRemainder = remainingPrefillLen % prefillSeqLen;
            int tailChunkBucket = tailRemainder > 0
                    ? resolveChunkedPrefillBucket(
                            prefillSeqLen, tailRemainder, actualPrefillLen - tailRemainder, maxKvLen)
                    : firstChunkBucket;
            chunkedMtpChunkSeqLen = tailChunkBucket;

            chunkedPrefillInputMaps = new HashMap<>();
            if (reuseState != null) {
                chunkedPrefillInputMaps.putAll(reuseState.prefillInputMapsBySeqLen);
                if (reuseState.prefillInputMap != null) {
                    INDArray existingIds = reuseState.prefillInputMap.get(inputIdsName);
                    if (existingIds != null && !existingIds.wasClosed() && existingIds.rank() >= 2) {
                        chunkedPrefillInputMaps.putIfAbsent((int) existingIds.size(1), reuseState.prefillInputMap);
                    }
                }
            }

            Nd4j.getExecutioner().commit();
            for (INDArray buf : chunkedKvBuffers.values()) {
                if (buf != null && !buf.wasClosed() && buf.length() > 0) buf.syncToDevice();
            }
            for (INDArray st : recurrentStateBuffers.values()) {
                if (st != null && !st.wasClosed() && st.length() > 0) st.syncToDevice();
            }

            int totalChunks = (remainingPrefillLen + prefillSeqLen - 1) / prefillSeqLen;
            log.info("[GGUF-KV] Chunked fixed-buffer prefill: actualPrefillLen={} reusedPrefix={} suffixLen={} chunkSize={}..{} (envelope={}) chunks={} maxKvLen={} elideCausalMask={} skipKvReadback={} mtp={}",
                    actualPrefillLen, reusePrefixLen, remainingPrefillLen, firstChunkBucket, tailChunkBucket,
                    prefillSeqLen, totalChunks, maxKvLen, elidePrefillCausalMask, skipChunkedKvReadback, useNativeMtp);

            if (useNativeMtp) {
                chunkedMtp = new MtpPreparedState();
                chunkedMtp.session = reuseState != null && reuseState.mtpSession != null
                        ? reuseState.mtpSession : decoder.getInferenceFactory().create(decoder);
                chunkedMtpPrefillInputMaps = new HashMap<>();
                if (reuseState != null) {
                    chunkedMtpPrefillInputMaps.putAll(reuseState.mtpPrefillInputMapsBySeqLen);
                    if (reuseState.mtpPrefillInputMap != null) {
                        INDArray existingMtpIds = reuseState.mtpPrefillInputMap.get(MTP_INPUT_IDS_NAME);
                        if (existingMtpIds != null && !existingMtpIds.wasClosed() && existingMtpIds.rank() >= 2) {
                            chunkedMtpPrefillInputMaps.putIfAbsent(
                                    (int) existingMtpIds.size(1), reuseState.mtpPrefillInputMap);
                        }
                    }
                }
                chunkedMtp.kvBuffers = reuseState != null && reuseState.mtpKvBuffers != null
                        ? reuseState.mtpKvBuffers : new LinkedHashMap<>();
                chunkedMtp.qsaKeyCache = reuseState != null ? reuseState.mtpQsaKeyCache : null;
            }

            Map<Integer, INDArray> chunkIdsScratchBySeqLen = new HashMap<>();
            List<INDArray> ownedChunkIdsScratches = new ArrayList<>();
            long prefillProgressStartMs = System.currentTimeMillis();
            int chunkNumber = 0;
            try {
                for (int chunkOffset = reusePrefixLen; chunkOffset < actualPrefillLen; ) {
                    chunkNumber++;
                    int remainingAfterOffset = actualPrefillLen - chunkOffset;
                    int activeChunkSeqLen = resolveChunkedPrefillBucket(
                            prefillSeqLen, remainingAfterOffset, chunkOffset, maxKvLen);
                    int actualChunkLen = Math.min(activeChunkSeqLen, remainingAfterOffset);
                    boolean isLastChunk = (chunkOffset + actualChunkLen >= actualPrefillLen);
                    chunkedMtpChunkSeqLen = activeChunkSeqLen;

                    Map<String, INDArray> bucketMap = chunkedPrefillInputMaps.get(activeChunkSeqLen);
                    if (bucketMap != null) {
                        prefillInputMap = bucketMap;
                        prefillInputIds = prefillInputMap.get(inputIdsName);
                    } else {
                        prefillInputIds = Nd4j.zeros(DataType.INT64, 1, activeChunkSeqLen);
                        prefillInputMap = new HashMap<>();
                        prefillInputMap.put(inputIdsName, prefillInputIds);
                        if (pleHasher != null) {
                            prefillInputMap.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT,
                                    Nd4j.zeros(DataType.INT64, 1, activeChunkSeqLen, pleHasher.getTotalHeads()));
                        }
                        if (posOffsetName != null && decoder.hasVariable(posOffsetName)) {
                            prefillInputMap.put(posOffsetName, Nd4j.scalar(DataType.INT64, 0L));
                        }
                        if (cachePosName != null && decoder.hasVariable(cachePosName)) {
                            prefillInputMap.put(cachePosName, Nd4j.scalar(DataType.INT64, 0L));
                        }
                        if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)) {
                            prefillInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, Nd4j.scalar(DataType.INT64, 0L));
                        }
                        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
                            prefillInputMap.put(causalMaskName, elidePrefillCausalMask
                                    ? Nd4j.empty(maskDtype)
                                    : Nd4j.createUninitialized(maskDtype, new long[]{1, 1, activeChunkSeqLen, maxKvLen}, 'c'));
                        }
                        for (String keyName : kvInputNames.keyNames) {
                            INDArray buf = chunkedKvBuffers.get(keyName);
                            if (buf != null && decoder.hasVariable(keyName)) {
                                prefillInputMap.put(keyName, buf);
                            }
                        }
                        for (String valName : kvInputNames.valueNames) {
                            INDArray buf = chunkedKvBuffers.get(valName);
                            if (buf != null && decoder.hasVariable(valName)) {
                                prefillInputMap.put(valName, buf);
                            }
                        }
                        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                            INDArray st = recurrentStateBuffers.get(pair.inputName);
                            if (st != null && decoder.hasVariable(pair.inputName)) {
                                prefillInputMap.put(pair.inputName, st);
                            }
                        }
                        chunkedPrefillInputMaps.put(activeChunkSeqLen, prefillInputMap);
                        if (reuseState != null) {
                            reuseState.prefillInputMapsBySeqLen.put(activeChunkSeqLen, prefillInputMap);
                        }
                    }

                    INDArray chunkIdsScratch = chunkIdsScratchBySeqLen.get(activeChunkSeqLen);
                    if (chunkIdsScratch == null) {
                        String idsScratchKey = "ids:" + activeChunkSeqLen;
                        if (reuseState != null) {
                            chunkIdsScratch = reuseState.reusedScratch.get(idsScratchKey);
                        }
                        if (chunkIdsScratch == null) {
                            chunkIdsScratch = Nd4j.zeros(DataType.INT64, 1, activeChunkSeqLen);
                            if (reuseState != null) {
                                reuseState.reusedScratch.put(idsScratchKey, chunkIdsScratch);
                            } else {
                                ownedChunkIdsScratches.add(chunkIdsScratch);
                            }
                        }
                        chunkIdsScratchBySeqLen.put(activeChunkSeqLen, chunkIdsScratch);
                    }

                    if (useNativeMtp && chunkedMtp != null) {
                        Map<String, INDArray> mtpBucketMap = chunkedMtpPrefillInputMaps.get(activeChunkSeqLen);
                        if (mtpBucketMap == null) {
                            mtpBucketMap = new LinkedHashMap<>();
                            chunkedMtpPrefillInputMaps.put(activeChunkSeqLen, mtpBucketMap);
                            if (reuseState != null) {
                                reuseState.mtpPrefillInputMapsBySeqLen.put(activeChunkSeqLen, mtpBucketMap);
                            }
                        }
                        chunkedMtp.prefillInputMap = mtpBucketMap;
                    }

                    long[] chunkTokenBuf = new long[activeChunkSeqLen];
                    publishPrefillProgress(new PrefillProgress(
                            chunkNumber, totalChunks, chunkOffset, actualPrefillLen,
                            reusePrefixLen, prefillProgressStartMs));

                    for (int i = 0; i < actualChunkLen; i++) {
                        chunkTokenBuf[i] = promptTokenIds[chunkOffset + i];
                    }
                    Nd4j.getAffinityManager().tagLocation(chunkIdsScratch, AffinityManager.Location.HOST);
                    new LongPointer(chunkIdsScratch.data().addressPointer()).put(chunkTokenBuf, 0, activeChunkSeqLen);
                    prefillInputIds.assign(chunkIdsScratch);
                    if (pleHasher != null && prefillInputMap.containsKey(PleNgramHasher.PLE_NGRAM_IDS_INPUT)) {
                        INDArray pleChunk = pleHasher.computeHashIds(
                                promptTokenIds, chunkOffset, actualChunkLen, activeChunkSeqLen,
                                pleHasher.historyBefore(promptTokenIds, chunkOffset), false);
                        prefillInputMap.get(PleNgramHasher.PLE_NGRAM_IDS_INPUT).assign(pleChunk);
                        Nd4j.getExecutioner().commit();
                        pleChunk.close();
                    }
                    if (posOffsetName != null && prefillInputMap.containsKey(posOffsetName)) {
                        prefillInputMap.get(posOffsetName).assign((long) chunkOffset);
                    }
                    if (cachePosName != null && prefillInputMap.containsKey(cachePosName)) {
                        prefillInputMap.get(cachePosName).assign((long) chunkOffset);
                    }
                    if (prefillInputMap.containsKey(ACTUAL_SEQUENCE_LENGTH_NAME)) {
                        prefillInputMap.get(ACTUAL_SEQUENCE_LENGTH_NAME).assign((long) actualChunkLen);
                    }
                    if (!elidePrefillCausalMask && causalMaskName != null && prefillInputMap.containsKey(causalMaskName)) {
                        INDArray targetMask = prefillInputMap.get(causalMaskName);
                        INDArray triTile = getOrBuildLowerTriangularMaskTile(
                                activeChunkSeqLen, maskDtype, reuseState, ownedChunkIdsScratches);
                        int prevDirty = getPrefillCausalMaskDirtyCol(targetMask);
                        int newDirty = fillChunkedPrefillCausalMaskInPlace(
                                targetMask, triTile, prevDirty,
                                chunkOffset, actualChunkLen, activeChunkSeqLen, maxKvLen, maskDtype);
                        setPrefillCausalMaskDirtyCol(targetMask, newDirty);
                    }
                    Nd4j.getExecutioner().commit();
                    prefillInputIds.syncToDevice();
                    if (posOffsetName != null && prefillInputMap.containsKey(posOffsetName)) {
                        prefillInputMap.get(posOffsetName).syncToDevice();
                    }
                    if (cachePosName != null && prefillInputMap.containsKey(cachePosName)) {
                        prefillInputMap.get(cachePosName).syncToDevice();
                    }
                    if (prefillInputMap.containsKey(ACTUAL_SEQUENCE_LENGTH_NAME)) {
                        prefillInputMap.get(ACTUAL_SEQUENCE_LENGTH_NAME).syncToDevice();
                    }
                    if (!elidePrefillCausalMask && causalMaskName != null && prefillInputMap.containsKey(causalMaskName)) {
                        prefillInputMap.get(causalMaskName).syncToDevice();
                    }

                    putRecurrentCommitFlag(prefillInputMap);
                    Map<String, INDArray> chunkOutputs;
                    NativeExpertStreamStore activeExpertStore = this.expertStreamStore;
                    boolean maskPaddedExperts = activeExpertStore != null && actualChunkLen < activeChunkSeqLen;
                    if (maskPaddedExperts) {
                        activeExpertStore.setActiveTokenLimit(actualChunkLen);
                    }
                    try {
                        chunkOutputs = decoder.output(
                                prefillInputMap, prefillOutputNames.toArray(new String[0]));
                    } catch (Exception e) {
                        log.error("[GGUF-KV] Chunked prefill decoder.output() failed at chunkOffset={}", chunkOffset, e);
                        throw e;
                    } finally {
                        if (maskPaddedExperts) {
                            activeExpertStore.setActiveTokenLimit(-1);
                        }
                    }

                    // Scatter real K/V rows [0..actualChunkLen-1] into staticKvBuffers[chunkOffset..chunkOffset+actualChunkLen-1]
                    // (skipped when DotProductAttentionV2 already writes every layer in-place into staticKvBuffers).
                    if (!skipChunkedKvReadback) {
                        for (int i = 0; i < numLayers; i++) {
                            String keyName = kvInputNames.keyNames.get(i);
                            String valName = kvInputNames.valueNames.get(i);
                            int layerIdx = extractLayerIndex(keyName);
                            INDArray kRoped = chunkOutputs.get("k_rope_" + layerIdx);
                            INDArray vHeads = chunkOutputs.get("v_heads_" + layerIdx);
                            if (kRoped == null || vHeads == null) {
                                log.warn("[GGUF-KV] Missing chunked prefill K/V for layer {} at offset {}", layerIdx, chunkOffset);
                                continue;
                            }
                            INDArray keyBuf = staticKvBuffers.get(keyName);
                            INDArray valBuf = staticKvBuffers.get(valName);
                            INDArray k4d = kRoped.rank() == 4
                                    ? kRoped
                                    : kRoped.reshape(kRoped.size(0), activeChunkSeqLen, keyBuf.size(2), keyBuf.size(3));
                            INDArray v4d = vHeads.rank() == 4
                                    ? vHeads
                                    : vHeads.reshape(vHeads.size(0), activeChunkSeqLen, valBuf.size(2), valBuf.size(3));
                            keyBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all())
                                    .assign(k4d.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualChunkLen),
                                            NDArrayIndex.all(), NDArrayIndex.all()));
                            valBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                                    NDArrayIndex.all(), NDArrayIndex.all())
                                    .assign(v4d.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualChunkLen),
                                            NDArrayIndex.all(), NDArrayIndex.all()));
                        }
                    }

                    // Update recurrent state buffers in place for the next chunk / decode
                    for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                        if (isInPlaceQsaKeyCache(decoder, pair)) {
                            continue;  // Updated directly in place inside dsa_lightning_indexer
                        }
                        INDArray stateOut = chunkOutputs.get(pair.outputName);
                        if (stateOut != null) {
                            INDArray existing = recurrentStateBuffers.get(pair.inputName);
                            if (existing != null) {
                                existing.assign(stateOut);
                            }
                            if (isLastChunk) {
                                prefillRecurrentCopyDonors.add(stateOut);
                            }
                        }
                    }

                    // Commit async GPU copies before releasing chunk output buffers
                    if (!skipChunkedKvReadback || !recurrentStates.isEmpty()) {
                        Nd4j.getExecutioner().commit();
                    }

                    // For multi-chunk hybrid GDN/conv prefills, snapshot recurrent state at the
                    // penultimate chunk boundary (e.g. 4096 tokens for a ~5000-token prompt) so a
                    // subsequent prompt sharing the system prefix can skip straight to the final chunk.
                    if (!isLastChunk && !recurrentStates.isEmpty() && !useNativeDraft
                            && !config.isRotatingKvEnabled()
                            && (chunkOffset + actualChunkLen + prefillSeqLen >= actualPrefillLen)) {
                        chunkRecurrentSnapshot = snapshotRecurrentBuffersInPlace(
                                recurrentStateBuffers, chunkRecurrentSnapshot);
                        chunkCheckpointTokenIds = Arrays.copyOf(promptTokenIds, chunkOffset + actualChunkLen);
                    }

                    // Close per-layer K/V chunk outputs now that they are committed into staticKvBuffers
                    if (!skipChunkedKvReadback) {
                        for (int i = 0; i < numLayers; i++) {
                            int layerIdx = extractLayerIndex(kvInputNames.keyNames.get(i));
                            INDArray kOut = chunkOutputs.get("k_rope_" + layerIdx);
                            INDArray vOut = chunkOutputs.get("v_heads_" + layerIdx);
                            if (kOut != null && !kOut.wasClosed()) kOut.close();
                            if (vOut != null && !vOut.wasClosed()) vOut.close();
                        }
                    }

                    if (!isLastChunk) {
                        if (useNativeMtp && chunkedMtp != null) {
                            INDArray chunkHidden = chunkOutputs.get(TARGET_HIDDEN_STATES_NAME);
                            if (chunkHidden == null) {
                                throw new IllegalStateException("Bundled MTP graph did not return "
                                        + TARGET_HIDDEN_STATES_NAME + " during chunked target prefill at offset=" + chunkOffset);
                            }
                            runMtpPrefillChunk(
                                    chunkedMtp, promptTokenIds, -1, chunkHidden,
                                    chunkOffset, actualChunkLen, activeChunkSeqLen, maxKvLen,
                                    reusePrefixLen == 0 && chunkOffset == 0);
                        }
                        if (useNativeDflash && preparedDflash != null) {
                            INDArray chunkHidden = chunkOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
                            if (chunkHidden == null) {
                                throw new IllegalStateException("DFlash2 graph did not return "
                                        + DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT
                                        + " during chunked target prefill at offset=" + chunkOffset);
                            }
                            preparedDflash.materializeContextRange(
                                    chunkHidden, chunkOffset, actualChunkLen, dflashTailStart);
                        }
                        for (INDArray out : chunkOutputs.values()) {
                            if (out != null && !out.wasClosed()) {
                                out.close();
                            }
                        }
                    } else {
                        if (useNativeMtp) {
                            targetPrefillHidden = chunkOutputs.get(TARGET_HIDDEN_STATES_NAME);
                            if (targetPrefillHidden == null) {
                                throw new IllegalStateException("Bundled MTP graph did not return "
                                        + TARGET_HIDDEN_STATES_NAME + " during final chunked target prefill");
                            }
                            chunkedMtpLastChunkOffset = chunkOffset;
                            chunkedMtpLastChunkLen = actualChunkLen;
                            chunkedMtpClearOnLast = (reusePrefixLen == 0 && chunkOffset == 0);
                        } else if (includeMtpHidden) {
                            INDArray unusedMtpHidden = chunkOutputs.get(TARGET_HIDDEN_STATES_NAME);
                            if (unusedMtpHidden != null && !unusedMtpHidden.wasClosed()) {
                                unusedMtpHidden.close();
                            }
                        }
                        if (useNativeDflash && preparedDflash != null) {
                            INDArray lastChunkHidden = chunkOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
                            if (lastChunkHidden == null) {
                                throw new IllegalStateException("DFlash2 graph did not return "
                                        + DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT
                                        + " during final chunked target prefill");
                            }
                            preparedDflash.materializeContextRange(
                                    lastChunkHidden, chunkOffset, actualChunkLen, dflashTailStart);
                        } else if (includeDflashHidden) {
                            INDArray unusedDflashHidden = chunkOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
                            if (unusedDflashHidden != null && !unusedDflashHidden.wasClosed()) {
                                unusedDflashHidden.close();
                            }
                        }
                        prefillLogits = chunkOutputs.get(effectiveLogitsName);
                        if (prefillLogits == null) {
                            throw new RuntimeException("[GGUF-KV] Chunked prefill logits '" + effectiveLogitsName
                                    + "' not found in outputs: " + chunkOutputs.keySet());
                        }
                        logitsSamplePos = usePrefillLastPos
                                ? 0
                                : Math.min(actualChunkLen - 1, (int) prefillLogits.shape()[1] - 1);
                        List<INDArray> retainedLastChunkOutputs = new ArrayList<>(prefillRecurrentCopyDonors.size() + 2);
                        retainedLastChunkOutputs.add(prefillLogits);
                        if (targetPrefillHidden != null) {
                            retainedLastChunkOutputs.add(targetPrefillHidden);
                        }
                        retainedLastChunkOutputs.addAll(prefillRecurrentCopyDonors);
                        closeOutputsExcept(chunkOutputs, retainedLastChunkOutputs);
                    }
                    publishPrefillProgress(new PrefillProgress(
                            chunkNumber, totalChunks, chunkOffset + actualChunkLen, actualPrefillLen,
                            reusePrefixLen, prefillProgressStartMs));
                    chunkOffset += actualChunkLen;
                }
            } finally {
                this.activePrefillProgress = null;
                for (INDArray scratch : ownedChunkIdsScratches) {
                    if (scratch != null && !scratch.wasClosed()) {
                        scratch.close();
                    }
                }
            }
            if (!recurrentStates.isEmpty() && !config.isRotatingKvEnabled() && !useNativeDraft) {
                prefillRecurrentSnapshot = snapshotRecurrentBuffersInPlace(
                        recurrentStateBuffers, prefillRecurrentSnapshot);
            }
            } catch (Throwable prefillFailure) {
                if (ownsFreshChunkedBuffers) {
                    try {
                        decoder.resetSession();
                        decoder.clearDynamicShapePlanCache();
                    } catch (Throwable ignored) {
                        // Best-effort cleanup of partially compiled DSP slots on prefill failure/OOM.
                    }
                    for (INDArray donor : prefillRecurrentCopyDonors) {
                        if (donor != null && !donor.wasClosed()) donor.close();
                    }
                    if (prefillLogits != null && !prefillLogits.wasClosed()) {
                        prefillLogits.close();
                    }
                    if (targetPrefillHidden != null && !targetPrefillHidden.wasClosed()) {
                        targetPrefillHidden.close();
                    }
                    if (chunkedMtpPrefillInputMaps != null) {
                        for (Map<String, INDArray> m : chunkedMtpPrefillInputMaps.values()) {
                            if (m != null) {
                                for (INDArray v : m.values()) {
                                    if (v != null && !v.wasClosed()) v.close();
                                }
                            }
                        }
                    }
                    if (chunkedMtp != null) {
                        if (chunkedMtp.prefillInputMap != null) {
                            for (INDArray v : chunkedMtp.prefillInputMap.values()) {
                                if (v != null && !v.wasClosed()) v.close();
                            }
                        }
                        if (chunkedMtp.kvBuffers != null) {
                            for (INDArray v : chunkedMtp.kvBuffers.values()) {
                                if (v != null && !v.wasClosed()) v.close();
                            }
                        }
                    }
                    if (chunkedPrefillInputMaps != null) {
                        for (Map<String, INDArray> m : chunkedPrefillInputMaps.values()) {
                            if (m != null) {
                                for (INDArray v : m.values()) {
                                    if (v != null && !v.wasClosed()) v.close();
                                }
                            }
                        }
                    }
                    if (prefillInputMap != null) {
                        for (INDArray v : prefillInputMap.values()) {
                            if (v != null && !v.wasClosed()) v.close();
                        }
                    }
                    if (staticKvBuffers != null) {
                        for (INDArray v : staticKvBuffers.values()) {
                            if (v != null && !v.wasClosed()) v.close();
                        }
                    }
                    if (quantizedKvBuffers != null) {
                        for (INDArray v : quantizedKvBuffers.values()) {
                            if (v != null && !v.wasClosed()) v.close();
                        }
                    }
                    if (recurrentStateBuffers != null) {
                        for (INDArray v : recurrentStateBuffers.values()) {
                            if (v != null && !v.wasClosed()) v.close();
                        }
                    }
                    SameDiffMemoryUtils.trimAllDevicePools();
                }
                throw prefillFailure;
            }
        } else {
            if (reuseState != null && reuseState.deferredPrefixCachePromptIds != null) {
                flushDeferredPrefixCacheStore(reuseState, kvInputNames);
            }
            if (reuseState != null && reuseState.prefillInputMap != null) {
                // Reuse path: overwrite in place, keep every address stable.
                prefillInputMap = reuseState.prefillInputMap;
                prefillInputIds = prefillInputMap.get(inputIdsName);
                // Per-sample temporaries (fresh ids, fresh mask) are rebuilt EVERY sample on
                // this path; on Android the native allocator never returns those arenas, so a
                // 24-sample calibration ratchets RSS by the churn. Reuse scratch buffers keyed
                // by (shape,dtype) held on the retained state: fully overwritten before use,
                // closed with the state, and never exposed as stable plan addresses.
                Map<String, INDArray> scratch = reuseState.reusedScratch;
                INDArray freshMask = null;
                String idsScratchKey = "ids:" + prefillSeqLen;
                try {
                    INDArray freshIds = scratch.get(idsScratchKey);
                    if (freshIds == null) {
                        freshIds = Nd4j.createFromArray(effectiveTokenIds)
                                .reshape(1, prefillSeqLen).castTo(DataType.INT64);
                        scratch.put(idsScratchKey, freshIds);
                    } else {
                        for (int i = 0; i < effectiveTokenIds.length; i++) {
                            freshIds.putScalar(i, effectiveTokenIds[i]);
                        }
                    }
                    prefillInputIds.assign(freshIds);
                    if (pleHasher != null && prefillInputMap.containsKey(PleNgramHasher.PLE_NGRAM_IDS_INPUT)) {
                        INDArray plePrefill = pleHasher.computeHashIds(
                                promptTokenIds, 0, actualPrefillLen, prefillSeqLen, null, false);
                        prefillInputMap.get(PleNgramHasher.PLE_NGRAM_IDS_INPUT).assign(plePrefill);
                        Nd4j.getExecutioner().commit();
                        plePrefill.close();
                    }
                    if (posOffsetName != null && prefillInputMap.containsKey(posOffsetName)) {
                        prefillInputMap.get(posOffsetName).assign(0);
                    }
                    if (cachePosName != null && prefillInputMap.containsKey(cachePosName)) {
                        prefillInputMap.get(cachePosName).assign(0);
                    }
                    if (prefillInputMap.containsKey(ACTUAL_SEQUENCE_LENGTH_NAME)) {
                        prefillInputMap.get(ACTUAL_SEQUENCE_LENGTH_NAME).assign(actualPrefillLen);
                    }
                    if (!elideCausalMask && causalMaskName != null && prefillInputMap.containsKey(causalMaskName)) {
                        INDArray targetMask = prefillInputMap.get(causalMaskName);
                        if (fixedBuffers) {
                            INDArray triTile = getOrBuildLowerTriangularMaskTile(
                                    prefillSeqLen, maskDtype, reuseState, null);
                            int prevDirty = getPrefillCausalMaskDirtyCol(targetMask);
                            int newDirty = fillChunkedPrefillCausalMaskInPlace(
                                    targetMask, triTile, prevDirty,
                                    0, actualPrefillLen, prefillSeqLen, maxKvLen, maskDtype);
                            setPrefillCausalMaskDirtyCol(targetMask, newDirty);
                        } else {
                            String maskScratchKey = "mask:" + prefillSeqLen + ":" + maxKvLen + ":" + maskDtype;
                            freshMask = scratch.get(maskScratchKey);
                            INDArray built = DecoderInputBuilder.buildInGraphCausalMask(prefillSeqLen, maxKvLen, maskDtype);
                            if (freshMask == null) {
                                // First sample: adopt the built mask as the pooled scratch buffer.
                                freshMask = built;
                                scratch.put(maskScratchKey, freshMask);
                            } else {
                                // Later samples: copy into the pooled scratch and discard the temp.
                                freshMask.assign(built);
                                built.close();
                            }
                            targetMask.assign(freshMask);
                        }
                    }
                    // Empty-KV sentinels reused as-is (no content). Re-zero recurrent state inputs (no history).
                    for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                        INDArray st = prefillInputMap.get(pair.inputName);
                        if (st != null) st.assign(0);
                    }

                    // CUDA assignment is asynchronous. Keep both source buffers alive through commit;
                    // closing either one earlier lets the allocator reuse its device memory while the
                    // copy into the stable captured-plan input is still queued.
                    Nd4j.getExecutioner().commit();
                } finally {
                    // freshMask may be the pooled scratch buffer (retained for later samples);
                    // close() of this state frees pooled buffers, so nothing to close here.
                }
                for (INDArray input : prefillInputMap.values()) {
                    if (input != null && !input.wasClosed() && input.length() > 0) {
                        input.syncToDevice();
                    }
                }
            } else {
                prefillInputIds = Nd4j.createFromArray(effectiveTokenIds)
                        .reshape(1, prefillSeqLen).castTo(DataType.INT64);

                prefillInputMap = new HashMap<>();
                prefillInputMap.put(inputIdsName, prefillInputIds);
                if (pleHasher != null) {
                    prefillInputMap.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT,
                            pleHasher.computeHashIds(promptTokenIds, 0, actualPrefillLen, prefillSeqLen, null, false));
                }

                if (posOffsetName != null && decoder.hasVariable(posOffsetName)) {
                    prefillInputMap.put(posOffsetName, Nd4j.scalar(DataType.INT64, 0));
                }
                if (cachePosName != null && decoder.hasVariable(cachePosName)) {
                    prefillInputMap.put(cachePosName, Nd4j.scalar(DataType.INT64, 0));
                }
                if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)) {
                    prefillInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME,
                            Nd4j.scalar(DataType.INT64, actualPrefillLen));
                }
                if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
                    if (elideCausalMask) {
                        prefillInputMap.put(causalMaskName, Nd4j.empty(maskDtype));
                    } else if (fixedBuffers) {
                        // Build causal mask that only attends to actual token positions,
                        // masking out the padding region even though the buffer is full-size.
                        prefillInputMap.put(causalMaskName,
                                buildPaddedPrefillCausalMask(actualPrefillLen, prefillSeqLen, maxKvLen, maskDtype));
                    } else {
                        prefillInputMap.put(causalMaskName,
                                DecoderInputBuilder.buildInGraphCausalMask(prefillSeqLen, maxKvLen, maskDtype));
                    }
                }

                // Empty KV cache inputs — signals attention op to skip in-place scatter
                for (String keyName : kvInputNames.keyNames) {
                    if (decoder.hasVariable(keyName)) {
                        prefillInputMap.put(keyName, Nd4j.empty(decoder.getVariable(keyName).dataType()));
                    }
                }
                for (String valName : kvInputNames.valueNames) {
                    if (decoder.hasVariable(valName)) {
                        prefillInputMap.put(valName, Nd4j.empty(decoder.getVariable(valName).dataType()));
                    }
                }

                // Zero-filled recurrent state inputs for prefill (zeros = no prior history)
                // Shapes are derived from the ops that consume each state placeholder.
                // A discovered pair with an underivable shape is a construction error, not
                // a warning: the plan will later refuse the unresolved external input.
                for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                    if (decoder.hasVariable(pair.inputName)) {
                        DataType dt = decoder.getVariable(pair.inputName).dataType();
                        long[] stateShape = requireRecurrentStateShape(decoder, pair, maxKvLen);
                        prefillInputMap.put(pair.inputName, Nd4j.zeros(dt, stateShape));
                    }
                }
            }

            NativeExpertStreamStore activeExpertStore = this.expertStreamStore;
            boolean maskPaddedExperts = activeExpertStore != null && actualPrefillLen < prefillSeqLen;
            if (maskPaddedExperts) {
                activeExpertStore.setActiveTokenLimit(actualPrefillLen);
            }
            try {
                putRecurrentCommitFlag(prefillInputMap);
                prefillOutputs = decoder.output(
                        prefillInputMap, prefillOutputNames.toArray(new String[0]));
            } catch (Exception e) {
                log.error("[GGUF-KV] Prefill decoder.output() failed", e);
                throw e;
            } finally {
                if (maskPaddedExperts) {
                    activeExpertStore.setActiveTokenLimit(-1);
                }
            }

            log.info("[GGUF-KV] Prefill returned {} outputs: {} (prefillLastPos={})",
                    prefillOutputs.size(), prefillOutputs.keySet(), usePrefillLastPos);
            try (LongPointer pu = new LongPointer(1);
                 LongPointer pr = new LongPointer(1)) {
                var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                nativeOps.getMemoryPoolStats(dev, pu, pr);
                System.err.printf("[DSP-TRACE] prefill-done poolReserved=%dMB%n", pr.get() / (1024 * 1024));
            }
            targetPrefillHidden = useNativeMtp ? prefillOutputs.get(TARGET_HIDDEN_STATES_NAME) : null;
            if (!useNativeMtp && includeMtpHidden) {
                INDArray unusedPrefillHidden = prefillOutputs.get(TARGET_HIDDEN_STATES_NAME);
                if (unusedPrefillHidden != null && !unusedPrefillHidden.wasClosed()) {
                    unusedPrefillHidden.close();
                }
            }
            if (useNativeMtp && targetPrefillHidden == null) {
                throw new IllegalStateException("Target decoder did not return " + TARGET_HIDDEN_STATES_NAME
                        + " during target prefill");
            }
            if (useNativeDflash && preparedDflash != null) {
                INDArray dflashPrefillHidden = prefillOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
                if (dflashPrefillHidden == null) {
                    throw new IllegalStateException("Target decoder did not return "
                            + DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT + " during target prefill");
                }
                preparedDflash.materializeContextRange(
                        dflashPrefillHidden, 0, actualPrefillLen, dflashTailStart);
                dflashPrefillHidden.close();
            } else if (includeDflashHidden) {
                INDArray unusedDflashHidden = prefillOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
                if (unusedDflashHidden != null && !unusedDflashHidden.wasClosed()) {
                    unusedDflashHidden.close();
                }
            }

            prefillLogits = prefillOutputs.get(effectiveLogitsName);
            if (prefillLogits == null) {
                throw new RuntimeException("[GGUF-KV] Prefill logits '" + effectiveLogitsName
                        + "' not found in outputs: " + prefillOutputs.keySet());
            }
            logitsSamplePos = Math.min(actualPrefillLen - 1, (int) prefillLogits.shape()[1] - 1);
            if (usePrefillLastPos) {
                // lm_logits_last is already last-position only — always sample from index 0
                logitsSamplePos = 0;
            }
        }

        // The target's logits vocabulary: the draft model's logits must share it (checked when it is prepared).
        final long targetVocabSize = prefillLogits.size(prefillLogits.rank() - 1);
        log.info("[GGUF-KV] Prefill logits shape: {} samplePos={} (actualPrefillLen={} lastPosOpt={})",
                Arrays.toString(prefillLogits.shape()), logitsSamplePos, actualPrefillLen, usePrefillLastPos);
        if (log.isDebugEnabled()) {
            INDArray lastPosLogits = prefillLogits.get(
                    NDArrayIndex.point(0),
                    NDArrayIndex.point(logitsSamplePos),
                    NDArrayIndex.all()).dup();
            log.debug("[GGUF-KV] Prefill last-pos logits: dtype={} min={} max={} mean={} hasNaN={}",
                    lastPosLogits.dataType(), lastPosLogits.minNumber(), lastPosLogits.maxNumber(),
                    lastPosLogits.meanNumber(), Double.isNaN(lastPosLogits.meanNumber().doubleValue()));
            lastPosLogits.close();
        }
        List<Integer> generatedSoFar = new ArrayList<>();
        ConstraintMasker constraintMasker = null;
        if (sampling.hasConstraint()) {
            ConstraintConfig constraintConfig = sampling.getConstraintConfig();
            constraintMasker = new ConstraintMasker(
                    constraintConfig.buildConstraint(),
                    constraintConfig.getEvalTopK(),
                    maxNewTokens,
                    sampling.getMaxOutputBlockTokens(),
                    sampling.getStructuredOutputTokenReserve());
            log.info("[Constraint] Constrained in-graph KV decoding active: type={} evalTopK={} "
                            + "maxOutputBlockTokens={} structuredOutputTokenReserve={}",
                    constraintConfig.getType(), constraintConfig.getEvalTopK(),
                    sampling.getMaxOutputBlockTokens(),
                    sampling.getStructuredOutputTokenReserve());
        }
        int firstTokenId = sampleToken(
                prefillLogits, logitsSamplePos, sampling, generatedSoFar, rng,
                constraintMasker, tokenizer, stopTokenIds,
                stopFloor(sampling, generatedSoFar.size(), stopTokenIds));
        generatedSoFar.add(firstTokenId);
        prefillLogits.close();
        // prefillInputIds is retained in prefillInputMap (cached in the InGraphKvState) for the
        // fixed-buffer reuse path so the frozen prefill plan replays against a stable address —
        // freed via state.close(), not here. The two early-return terminals below close it inline.

        long firstTokenMs = System.currentTimeMillis() - startTime;

        log.info("[GGUF-KV] First token: {} (eos={})", firstTokenId, stopTokenIds.contains(firstTokenId));

        boolean prefillReachedStop = stopTokenIds.contains(firstTokenId)
                || matchesConfiguredStopSequence(generatedSoFar);
        if (prefillReachedStop || prefillExhaustsBudget) {
            if (prefillExhaustsBudget) {
                // No state survives this terminal return, so its captured input addresses
                // cannot be reused. Resetting only the session leaves native cached plans
                // alive. Clear borrowers and then plans before releasing their inputs;
                // model weights and the persistent compiled-plan disk cache are untouched.
                decoder.resetSession();
                decoder.clearDynamicShapePlanCache();
                SameDiffMemoryUtils.trimAllDevicePools();
                log.info("[GGUF-KV] One-shot token budget exhausted by prefill; skipping decode warmup");
            }
            if (prefillOutputs != null) {
                closePrefillOutputs(prefillOutputs, effectiveLogitsName);
            }
            for (INDArray donor : prefillRecurrentCopyDonors) {
                if (donor != null && !donor.wasClosed()) donor.close();
            }
            // Non-reuse owns prefillInputMap and frees it here; on reuse it is the retained state's own
            // field and is freed by the caller via reuseState.close() (the caller drops the cache).
            if (reuseState == null) {
                for (INDArray v : prefillInputMap.values()) { if (v != null && !v.wasClosed()) v.close(); }
                if (staticKvBuffers != null) {
                    for (INDArray v : staticKvBuffers.values()) { if (v != null && !v.wasClosed()) v.close(); }
                }
                if (quantizedKvBuffers != null) {
                    for (INDArray v : quantizedKvBuffers.values()) { if (v != null && !v.wasClosed()) v.close(); }
                }
                if (recurrentStateBuffers != null) {
                    for (INDArray v : recurrentStateBuffers.values()) { if (v != null && !v.wasClosed()) v.close(); }
                }
            }
            List<Integer> tokens = new ArrayList<>();
            tokens.add(firstTokenId);
            InGraphKvState terminal = new InGraphKvState();
            terminal.terminalResult = buildResult(tokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs);
            terminal.generatedSoFar = tokens;
            terminal.eosReached = prefillReachedStop;
            terminal.closed = true;
            terminal.actualPrefillLen = actualPrefillLen;
            terminal.promptTokenCount = prefillSeqLen;
            terminal.maxKvLen = maxKvLen;
            return terminal;
        }

        // ══════════════════════════════════════════════════════════════════════
        // STEP 2: Initialize static KV buffers from prefill K/V outputs
        // Shape: [batch, maxKvLen, numKVHeads, headDim] (BSHD layout)
        // (Skipped for chunked prefill — staticKvBuffers & recurrentStateBuffers
        //  were already populated and committed across chunks in STEP 1.)
        // ══════════════════════════════════════════════════════════════════════

        if (!chunkedPrefill) {
        // QUANTIZED strategy validation: reject combination with rotating KV.
        // Rotating KV changes physical write slots per step; the quantize-archive step (which
        // runs between generate calls, not per-decode-step) would need to track eviction order.
        // Defer support for this combination to v2.
        boolean isQuantizedKv = config.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED
                && config.getKvQuantFormat() > 0;
        int nativeKvQuantFormat = isQuantizedKv
                ? mapConfiguredKvQuantFormat(config.getKvQuantFormat()) : 0;
        if (isQuantizedKv && config.isRotatingKvEnabled()) {
            throw new IllegalStateException(
                    "KvCacheStrategy.QUANTIZED is not compatible with rotatingKvEnabled=true. "
                    + "Use STATIC strategy with rotating KV, or QUANTIZED without rotating KV.");
        }
        kvQuantFormat = isQuantizedKv ? config.getKvQuantFormat() : 0;

        log.info("[GGUF-KV] STEP 2: numLayers={} keyNames.size={} quantized={} format={}",
                numLayers, kvInputNames.keyNames.size(), isQuantizedKv, kvQuantFormat);
        staticKvBuffers = reuseState != null && reuseState.staticKvBuffers != null
                ? reuseState.staticKvBuffers : new LinkedHashMap<>();
        // QUANTIZED: separate INT8-compressed buffers, each row carrying its own FLOAT32 scale
        // (ADR 0107 V2 row-inline), sized only to the active prefill region.
        quantizedKvBuffers = isQuantizedKv
                ? (reuseState != null && reuseState.quantizedKvBuffers != null
                        ? reuseState.quantizedKvBuffers : new LinkedHashMap<>())
                : null;
        for (int i = 0; i < numLayers; i++) {
            String keyName = kvInputNames.keyNames.get(i);
            String valName = kvInputNames.valueNames.get(i);
            int layerIdx = extractLayerIndex(keyName);

            INDArray kRoped = prefillOutputs.get("k_rope_" + layerIdx);
            INDArray vHeads = prefillOutputs.get("v_heads_" + layerIdx);

            if (kRoped == null || vHeads == null) {
                log.warn("Missing prefill K/V for layer {}", layerIdx);
                continue;
            }

            // The decoder input placeholder owns the KV storage contract. Optimized/native
            // prefill outputs can be widened (for example HALF graph inputs with FLOAT output
            // wrappers), but the frozen decode plan and its staging buffers remain typed from
            // the placeholder. Allocating static KV from the output dtype makes a later native
            // handoff substitute a wider buffer into a narrower captured external input.
            // Quantised KV is the exception: see kvStagingDtype.
            DataType keyDtype = kvStagingDtype(keyName, kRoped, isQuantizedKv);
            DataType valDtype = kvStagingDtype(valName, vHeads, isQuantizedKv);
            if (keyDtype != valDtype) {
                throw new IllegalStateException("KV input dtype mismatch for layer " + layerIdx
                        + ": " + keyName + "=" + keyDtype + ", " + valName + "=" + valDtype);
            }

            // kRoped/vHeads shape: [batch, prefillLen, numKVHeads, headDim] (4D) or [batch, prefillLen, dim] (3D)
            long[] kvShape = kRoped.shape();
            long batch, numKVHeads, headDim;
            if (kvShape.length == 4) {
                batch = kvShape[0]; numKVHeads = kvShape[2]; headDim = kvShape[3];
            } else {
                // 3D: infer head dimensions from KV cache placeholder shape
                batch = kvShape[0];
                long[] cacheShape = decoder.getVariable(kvInputNames.keyNames.get(i)).getShape();
                numKVHeads = cacheShape[2]; headDim = cacheShape[3];
                kRoped = kRoped.reshape(batch, prefillSeqLen, numKVHeads, headDim);
                vHeads = vHeads.reshape(batch, prefillSeqLen, numKVHeads, headDim);
            }

            // Full-size buffer; write prefill data at positions 0..prefillLen-1. On reuse, zero the
            // RETAINED buffer (stable address — the frozen decode plan baked it) and re-write in place;
            // otherwise allocate fresh. Padding positions [prefillLen..maxKvLen) stay zero.
            INDArray keyBuf;
            if (reuseState != null && staticKvBuffers.containsKey(keyName)) {
                keyBuf = staticKvBuffers.get(keyName);
                if (keyBuf.dataType() != keyDtype) {
                    throw new IllegalStateException("Retained KV dtype changed for " + keyName
                            + ": cached=" + keyBuf.dataType() + ", decoder=" + keyDtype);
                }
                keyBuf.assign(0);
            } else {
                keyBuf = Nd4j.zeros(keyDtype, batch, maxKvLen, numKVHeads, headDim);
            }
            keyBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(0, prefillSeqLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(kRoped);
            staticKvBuffers.put(keyName, keyBuf);

            INDArray valBuf;
            if (reuseState != null && staticKvBuffers.containsKey(valName)) {
                valBuf = staticKvBuffers.get(valName);
                if (valBuf.dataType() != valDtype) {
                    throw new IllegalStateException("Retained KV dtype changed for " + valName
                            + ": cached=" + valBuf.dataType() + ", decoder=" + valDtype);
                }
                valBuf.assign(0);
            } else {
                valBuf = Nd4j.zeros(valDtype, batch, maxKvLen, numKVHeads, headDim);
            }
            valBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(0, prefillSeqLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(vHeads);
            staticKvBuffers.put(valName, valBuf);

            if (isQuantizedKv) {
                // Quantize the full KV buffer (prefill region + zero padding) into INT8.
                // We quantize the full staticKvBuffer (not just the prefill slice) so
                // scale indices match the flat-row layout of the full [B,maxKvLen,kvH,headDim] tensor.
                // Scale shape: [batch, maxKvLen, numKVHeads] — one scale per token-head row.
                // ADR 0107 V2 ROW-INLINE: quantize into row-inline INT8 tensors
                // [batch, maxKvLen, numKVHeads, KVCacheQuantize.quantizedRowWidth(format, headDim, true)]
                // — each row holds its KVCacheQuantize.rowCodeBytes(format, headDim) quantized bytes
                // (headDim INT8 / FP8 codes, or for INT4 the compact ceil(headDim / 2) packed bytes)
                // followed by that row's float32 scale. The scales live INSIDE the logical tensor,
                // so DSP ext-input staging, H2D re-stage, CUDA-graph capture and device migration
                // all preserve them by construction. No separate scale graph input, no registry.
                INDArray keyQuantInput = keyBuf.dataType() == DataType.FLOAT
                        ? keyBuf : keyBuf.castTo(DataType.FLOAT);
                INDArray valQuantInput = valBuf.dataType() == DataType.FLOAT
                        ? valBuf : valBuf.castTo(DataType.FLOAT);
                INDArray keyCacheInt8;
                INDArray valCacheInt8;
                try {
                    keyCacheInt8 = Nd4j.getExecutioner().exec(
                            new KVCacheQuantize(keyQuantInput, nativeKvQuantFormat, true))[0];
                    valCacheInt8 = Nd4j.getExecutioner().exec(
                            new KVCacheQuantize(valQuantInput, nativeKvQuantFormat, true))[0];
                } finally {
                    if (keyQuantInput != keyBuf) keyQuantInput.close();
                    if (valQuantInput != valBuf) valQuantInput.close();
                }
                // Quantize ran on device — sync to HOST so any forced placeholder H2D re-stages
                // the same bytes (values + in-row scales) instead of stale host zeros.
                Nd4j.getExecutioner().commit();
                keyCacheInt8.syncToHost();
                valCacheInt8.syncToHost();

                String keyQName = keyName + "_q";
                String valQName = valName + "_q";

                // Reuse or replace existing quantized buffers on reuse path
                replaceQuantizedBuffer(quantizedKvBuffers, keyQName, keyCacheInt8);
                replaceQuantizedBuffer(quantizedKvBuffers, valQName, valCacheInt8);

                // The saving is the bytes of the quantised row (code bytes + scale) against the float row it
                // replaces, so it differs by format: about 4x for INT8 / FP8, about 8x for the compact INT4 row.
                final double compression = (double) keyBuf.length() * DataType.FLOAT.width()
                        / (double) keyCacheInt8.length();
                log.info("[GGUF-KV] Layer {} quantized (row-inline scale, format {}): keyCache={} ({}x compression vs float)",
                        layerIdx, nativeKvQuantFormat, Arrays.toString(keyCacheInt8.shape()),
                        Math.round(compression * 100.0) / 100.0);
            }

            if (log.isDebugEnabled()) {
                log.debug("[GGUF-KV] Layer {} KV: kRoped shape={} min={} max={}, keyBuf shape={} min={} max={}",
                        layerIdx, Arrays.toString(kRoped.shape()), kRoped.minNumber(), kRoped.maxNumber(),
                        Arrays.toString(keyBuf.shape()), keyBuf.minNumber(), keyBuf.maxNumber());
            }
            kRoped.close();
            vHeads.close();
        }

        // ── V2 QUANTIZED: free float KV after prefill quantize ────────────────────────────────────
        // ADR 0107 §prefill, §Migration Decision 8: after quantizing the full prefill region into
        // INT8, free the float staticKvBuffers immediately. The quantizedKvBuffers (INT8 rows with
        // their scales inline) become the ONLY live KV storage for the decode phase.
        //
        // V2 wiring: re-index quantizedKvBuffers under the ORIGINAL KV variable names
        // (same as staticKvBuffers keys) so the frozen decode plan's ext-input indices remain valid
        // — the plan sees the same slot index, now pointing to an INT8 buffer.
        isQuantizedV2 = isQuantizedKv && (quantizedKvBuffers != null && !quantizedKvBuffers.isEmpty());
        if (isQuantizedV2) {
            // Build a new INT8 map under ORIGINAL key names (not _q suffixed)
            Map<String, INDArray> int8KvByOrigName = new LinkedHashMap<>();
            for (int i = 0; i < numLayers; i++) {
                String keyName = kvInputNames.keyNames.get(i);
                String valName = kvInputNames.valueNames.get(i);
                INDArray keyQ = quantizedKvBuffers.get(keyName + "_q");
                INDArray valQ = quantizedKvBuffers.get(valName + "_q");
                if (keyQ != null && valQ != null) {
                    int8KvByOrigName.put(keyName, keyQ);
                    int8KvByOrigName.put(valName, valQ);
                }
            }

            // Free the float staticKvBuffers — this is the live-memory reduction.
            // After this point, staticKvBuffers entries are closed and the map is cleared.
            if (reuseState == null) {
                // Fresh session: close all float buffers and release the map.
                for (INDArray arr : staticKvBuffers.values()) {
                    if (arr != null && !arr.wasClosed()) {
                        try { arr.close(); } catch (Exception e) {
                            log.warn("[GGUF-KV-V2] Error closing float KV buffer: {}", e.getMessage());
                        }
                    }
                }
                staticKvBuffers.clear();
                staticKvBuffers = null;
            } else {
                // Reuse path: the retained state's staticKvBuffers already ARE the float buffers
                // (reused in-place above). Close and null them on the retained state.
                if (reuseState.staticKvBuffers != null) {
                    for (INDArray arr : reuseState.staticKvBuffers.values()) {
                        if (arr != null && !arr.wasClosed()) {
                            try { arr.close(); } catch (Exception e) {
                                log.warn("[GGUF-KV-V2] Error closing reuse float KV buffer: {}", e.getMessage());
                            }
                        }
                    }
                    reuseState.staticKvBuffers.clear();
                    reuseState.staticKvBuffers = null;
                }
                staticKvBuffers = null;
            }

            // Replace quantizedKvBuffers with the original-name-keyed INT8 map.
            quantizedKvBuffers = int8KvByOrigName;

            log.info("[GGUF-KV-V2] V2 quantized path active: float KV freed, {} INT8 buffers live",
                    int8KvByOrigName.size());
        }

        // Create recurrent state buffers from prefill outputs (keyed by input name). On reuse, assign
        // the new prefill state into the RETAINED buffer in place (stable address); else dup fresh.
        // CUDA assign/dup is asynchronous, so retain each source until the warmup's host-visible logits
        // prove that the dependent decode work has completed.
        recurrentStateBuffers = reuseState != null && reuseState.recurrentStateBuffers != null
                ? reuseState.recurrentStateBuffers : new LinkedHashMap<>();
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (isInPlaceQsaKeyCache(decoder, pair)) {
                INDArray inPlaceBuf = prefillInputMap.get(pair.inputName);
                if (inPlaceBuf != null) {
                    INDArray existing = recurrentStateBuffers.get(pair.inputName);
                    if (reuseState != null && existing != null && existing != inPlaceBuf) {
                        existing.assign(inPlaceBuf);
                    } else if (existing != inPlaceBuf) {
                        recurrentStateBuffers.put(pair.inputName, inPlaceBuf.dup());
                    }
                }
                continue;
            }
            INDArray stateOut = prefillOutputs.get(pair.outputName);
            if (stateOut != null) {
                INDArray existing = recurrentStateBuffers.get(pair.inputName);
                if (reuseState != null && existing != null) {
                    existing.assign(stateOut);
                } else {
                    recurrentStateBuffers.put(pair.inputName, stateOut.dup());
                }
                prefillRecurrentCopyDonors.add(stateOut);
                log.info("[GGUF-KV] Recurrent state {} → {} shape={}", pair.inputName, pair.outputName,
                        Arrays.toString(recurrentStateBuffers.get(pair.inputName).shape()));
            } else {
                log.warn("[GGUF-KV] Missing prefill output for recurrent state '{}'", pair.outputName);
            }
        }
        // Cross-stream barrier at the state-merge boundary: the assigns above are enqueued on
        // the execution stream, but the warmup/native decode below reads these buffers through
        // a FRESH execution stream (DeviceMemoryManager.getFreshExecutionStream), which has no
        // ordering dependency on this stream's queued work. Without a commit here, the decode
        // can read recurrent state mid-write (observed as all-Inf/NaN at gated_delta_rule on
        // the second generate, timing-dependent). One commit per generate is negligible cost.
        Nd4j.getExecutioner().commit();
        } // end if (!chunkedPrefill)

        // ── Session-owned state rebinding (EXPERIMENTAL, review round 4) ──
        // STATUS: not a validated cross-session fix. The 2026-06 proc-460 run
        // showed the split-session divergence persisting with this rebind and
        // the clearOutputCaches() call both firing. The reviewer also notes the
        // cache clear runs AFTER prefill outputs are produced and copied, so its
        // failure does not exclude prefill-output inheritance. This block is
        // retained as an experimental narrowing, NOT as an established fix.
        // MOVED EARLIER (was after ext-index resolution, too late): this must run
        // BEFORE the warmup decode and any subsequent native execution of this
        // session. The executor's externalInputs cache persists across executions
        // AND across sessions sharing the loaded graph; a warmup decode executed
        {
            Map<String, INDArray> earlyStateBindings = new LinkedHashMap<>();
            for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                INDArray ownedBuf = recurrentStateBuffers.get(pair.inputName);
                if (ownedBuf != null && decoder.hasVariable(pair.inputName)) {
                    earlyStateBindings.put(pair.inputName, ownedBuf);
                }
            }
            if (!earlyStateBindings.isEmpty()) {
                DynamicShapePlanExecutor earlyExecutor = null;
                try {
                    InferenceSession earlySession = decoder.getOrCreateSession();
                    earlyExecutor = earlySession != null
                            ? earlySession.getDynamicShapePlanExecutor() : null;
                } catch (Exception sessionLookupFailure) {
                    log.info("[GGUF-KV] Early state rebind skipped (session unavailable): {}",
                            sessionLookupFailure.getMessage());
                }
                if (earlyExecutor != null
                        && earlyExecutor.getCurrentPlan() != null
                        && earlyExecutor.getExternalInputsSnapshot() != null
                        && earlyExecutor.getExternalInputsSnapshot().length > 0) {
                    try {
                        // EXPERIMENTAL (review round 4): drop the PRIOR session's
                        // zero-copy output cache before rebinding. Unproven — kept
                        // only as an experimental narrowing under investigation.
                        earlyExecutor.clearOutputCaches();
                        earlyExecutor.overrideExternalInputs(earlyStateBindings);
                        log.info("[GGUF-KV] Session-owned state rebind (early, EXPERIMENTAL): "
                                        + "{} recurrent state slots bound; prior output caches cleared",
                                earlyStateBindings.size());
                    } catch (IllegalStateException rebindFailure) {
                        String message = rebindFailure.getMessage();
                        if (message != null && message.contains("no external input named")) {
                            // A live plan that does not know this input name is a
                            // real contract failure: fail loudly.
                            throw rebindFailure;
                        }
                        if (message != null && message.contains("Complete binding use")) {
                            // An active native binding means the executor is
                            // mid-flight for another owner: this is NOT a deferred
                            // fresh-session case. Preserve the failure.
                            throw rebindFailure;
                        }
                        // Expected fresh-graph case only: no plan/inputs resolved
                        // yet ("no external inputs resolved for the current plan").
                        // Everything else propagates (review round 4, finding 5).
                        log.info("[GGUF-KV] Early state rebind deferred (plan not initialized yet): {}",
                                message);
                    }
                }
            }
        }

        // ══════════════════════════════════════════════════════════════════════
        // STEP 3: Warmup decode step -- compile DSP plan for decode shapes
        //
        // When fixedBuffers=true, shapes are ALWAYS the same (seqLen=1 decode,
        // mask width=maxKvLen). Position tracking uses actualPrefillLen so the
        // decode step writes to the correct KV position after real tokens.
        // ══════════════════════════════════════════════════════════════════════
        // The first decode position. With fixed buffers, the model's internal KV
        // cache was filled at 0..prefillSeqLen-1, but only 0..actualPrefillLen-1
        // are real content. We write the first decode token at actualPrefillLen.
        int firstDecodePos = actualPrefillLen;

        // decodeWidth is the frozen W envelope, resolved together with the KV window headroom
        // where maxKvLen is sized.
        INDArray decodeInputIds;
        if (reuseState != null && reuseState.decodeInputIds != null
                && reuseState.decodeInputIds.size(1) == decodeWidth) {
            decodeInputIds = reuseState.decodeInputIds;
            decodeInputIds.assign(0);
        } else {
            decodeInputIds = Nd4j.zeros(DataType.INT64, 1, decodeWidth);
        }
        decodeInputIds.putScalar(new long[]{0, 0}, firstTokenId);
        INDArray decodePleNgramIds = null;
        long[] plePrevTokens = null;
        if (pleHasher != null) {
            if (reuseState != null && reuseState.decodePleNgramIds != null
                    && !reuseState.decodePleNgramIds.wasClosed()
                    && reuseState.decodePleNgramIds.size(1) == decodeWidth
                    && reuseState.decodePleNgramIds.size(2) == pleHasher.getTotalHeads()) {
                decodePleNgramIds = reuseState.decodePleNgramIds;
            } else {
                decodePleNgramIds = Nd4j.zeros(DataType.INT64, 1, decodeWidth, pleHasher.getTotalHeads());
            }
            plePrevTokens = pleHasher.historyBefore(promptTokenIds, actualPrefillLen);
            pleHasher.writeSingleTokenInto(decodePleNgramIds, firstTokenId, plePrevTokens, true);
        }

        INDArray decodeCausalMask = null;
        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
            if (elideCausalMask) {
                if (reuseState != null && reuseState.decodeCausalMask != null
                        && reuseState.decodeCausalMask.isEmpty()
                        && reuseState.decodeCausalMask.dataType() == maskDtype) {
                    decodeCausalMask = reuseState.decodeCausalMask;
                } else {
                    decodeCausalMask = Nd4j.empty(maskDtype);
                }
                log.info("[GGUF-KV] Decode mask elided (empty {} placeholder, native DotProductAttentionV2 causal bounds, firstDecodePos={})",
                        maskDtype, firstDecodePos);
            } else {
                INDArray freshMask = decodeWidth > 1
                        ? DecoderInputBuilder.buildInGraphWindowMask(
                                DecoderInputBuilder.chainParents(1, decodeWidth),
                                firstDecodePos, 1, decodeWidth, maxKvLen, maskDtype)
                        : DecoderInputBuilder.buildInGraphDecodeMask(firstDecodePos, maxKvLen, maskDtype);
                if (reuseState != null && reuseState.decodeCausalMask != null
                        && Arrays.equals(reuseState.decodeCausalMask.shape(), freshMask.shape())) {
                    decodeCausalMask = reuseState.decodeCausalMask;
                    decodeCausalMask.assign(freshMask);
                    freshMask.close();
                } else {
                    decodeCausalMask = freshMask;
                }
                if (log.isDebugEnabled()) {
                    log.debug("[GGUF-KV] Decode mask shape={} dtype={} firstDecodePos={} min={} max={} hasNaN={}",
                            Arrays.toString(decodeCausalMask.shape()), decodeCausalMask.dataType(),
                            firstDecodePos,
                            decodeCausalMask.minNumber(), decodeCausalMask.maxNumber(),
                            Double.isNaN(decodeCausalMask.meanNumber().doubleValue()));
                }
            }
        }
        INDArray decodePositionOffset = null;
        if (posOffsetName != null && decoder.hasVariable(posOffsetName)) {
            if (reuseState != null && reuseState.decodePositionOffset != null) {
                decodePositionOffset = reuseState.decodePositionOffset;
                decodePositionOffset.putScalar(new long[]{}, (long) firstDecodePos);
            } else {
                decodePositionOffset = Nd4j.scalar(DataType.INT64, firstDecodePos);
            }
        }
        INDArray decodeCachePosition = null;
        if (cachePosName != null && decoder.hasVariable(cachePosName)) {
            if (reuseState != null && reuseState.decodeCachePosition != null) {
                decodeCachePosition = reuseState.decodeCachePosition;
                decodeCachePosition.putScalar(new long[]{}, (long) firstDecodePos);
            } else {
                decodeCachePosition = Nd4j.scalar(DataType.INT64, firstDecodePos);
            }
        }
        INDArray decodeActualSequenceLength = null;
        if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)) {
            if (reuseState != null && reuseState.decodeActualSequenceLength != null) {
                decodeActualSequenceLength = reuseState.decodeActualSequenceLength;
                decodeActualSequenceLength.putScalar(new long[]{}, 1L);
            } else {
                decodeActualSequenceLength = Nd4j.scalar(DataType.INT64, 1L);
            }
        }

        Map<String, INDArray> decodeInputMap = new HashMap<>();
        decodeInputMap.put(inputIdsName, decodeInputIds);
        if (decodePleNgramIds != null) {
            decodeInputMap.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT, decodePleNgramIds);
        }
        if (decodeCausalMask != null) decodeInputMap.put(causalMaskName, decodeCausalMask);
        if (decodePositionOffset != null) decodeInputMap.put(posOffsetName, decodePositionOffset);
        if (decodeCachePosition != null) decodeInputMap.put(cachePosName, decodeCachePosition);
        if (decodeActualSequenceLength != null) {
            decodeInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, decodeActualSequenceLength);
        }
        // V2 QUANTIZED: use INT8 quantizedKvBuffers as KV ext inputs (float freed).
        // V1 / non-quantized: use float staticKvBuffers as before.
        Map<String, INDArray> kvSourceMap = (isQuantizedV2 && quantizedKvBuffers != null)
                ? quantizedKvBuffers : staticKvBuffers;
        if (kvSourceMap != null) {
            for (Map.Entry<String, INDArray> entry : kvSourceMap.entrySet()) {
                if (decoder.hasVariable(entry.getKey())) {
                    decodeInputMap.put(entry.getKey(), entry.getValue());
                }
            }
        }
        // Add GDN/conv state buffers to decode input map
        for (Map.Entry<String, INDArray> entry : recurrentStateBuffers.entrySet()) {
            if (decoder.hasVariable(entry.getKey())) {
                decodeInputMap.put(entry.getKey(), entry.getValue());
            }
        }
        // The last-position projection is a prefill-only optimization. Decode is S=1 and must use
        // the canonical logits output; DSP already selects a distinct plan for the decode shape.
        // TWO output lists are built here:
        // - warmupDecodeOutputNames (STEP 3 single warmup decode): includes k_rope_N/v_heads_N so
        //   configureMaxAllocationForKvCache (below, which iterates the RESULT MAP to resolve KV
        //   slots + shapes) can max-length-pin the KV slots. One step only.
        // - decodeOutputNames (persisted to state for the per-step constrained loop): logits (+
        //   MTP hidden) + recurrent states ONLY. The KV outputs are written in-graph for the
        //   next step's attention (in-graph KV) and were previously requested+refreshed+closed
        //   unconsumed on EVERY decode step; the PrefixCache path already used this reduced list.
        // Recurrent state outputs stay in both lists: Java assigns them into retained buffers
        // each step (state.recurrentStateBuffers) — that is the live native recurrent contract.
        List<String> warmupDecodeOutputNames = new ArrayList<>(prefillOutputNames);
        warmupDecodeOutputNames.set(0, logitsName);
        List<String> decodeOutputNames = new ArrayList<>();
        decodeOutputNames.add(logitsName);
        if (includeMtpHidden) decodeOutputNames.add(TARGET_HIDDEN_STATES_NAME);
        if (includeDflashHidden) decodeOutputNames.add(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (!isInPlaceQsaKeyCache(decoder, pair)) {
                decodeOutputNames.add(pair.outputName);
            }
        }
        // Packet 04: when shadow/select is explicitly requested, the checkpoint
        // outputs must be REQUESTED outputs of the verification plan the warmup
        // freezes, and the scalar diagnostic preparation must request the same
        // names (its checkpoint width is one). The plan-request set is what
        // attachPrefixSelect later resolves the prefix indices against. Prefill
        // requests stay untouched - the checkpoint allocation is bounded to the
        // verification window.
        InGraphKvState.PrefixSelectMode requestedPrefixMode = effectivePrefixSelectMode(decoder, recurrentStates);
        if (requestedPrefixMode != InGraphKvState.PrefixSelectMode.OFF) {
            for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                if (pair.isQsaKeyCache()) {
                    continue;
                }
                String prefixName = pair.prefixOutputName();
                if (prefixName == null || !decoder.hasVariable(prefixName)) {
                    throw new IllegalStateException(
                            "nd4j.mtp.prefixSelect=" + requestedPrefixMode
                            + " requires the checkpoint output " + prefixName + " for " + pair);
                }
                if (!warmupDecodeOutputNames.contains(prefixName)) {
                    warmupDecodeOutputNames.add(prefixName);
                }
            }
        }
        int kvBufCount = (isQuantizedV2 && quantizedKvBuffers != null) ? quantizedKvBuffers.size()
                : (staticKvBuffers != null ? staticKvBuffers.size() : 0);
        log.info("[GGUF-KV] STEP 3: warmup decode with {} KV buffers (V2={}), {} recurrent state buffers, {} inputs",
                kvBufCount, isQuantizedV2, recurrentStateBuffers.size(), decodeInputMap.size());

        InGraphKvState ownedState = reuseState != null ? reuseState : new InGraphKvState();
        ownedState.sessionMaxNewTokens = -1;
        try {
        // The window-substrate forward (activeWindow=1 on the frozen [1,1,W,...]
        // geometry the native decode loop itself uses) is the single warmup pass
        // for both MTP and non-MTP models - the native loop never executes a
        // separate width-one plan, so warmup does not prepare one either.
        putRecurrentCommitFlag(decodeInputMap);
        Map<String, INDArray> decodeOutputs =
                decoder.output(decodeInputMap, warmupDecodeOutputNames.toArray(new String[0]));

        INDArray targetWarmupHidden = useNativeMtp ? decodeOutputs.get(TARGET_HIDDEN_STATES_NAME) : null;
        if (!useNativeMtp && includeMtpHidden) {
            INDArray unusedWarmupHidden = decodeOutputs.get(TARGET_HIDDEN_STATES_NAME);
            if (unusedWarmupHidden != null && !unusedWarmupHidden.wasClosed()) {
                unusedWarmupHidden.close();
            }
        }
        if (useNativeMtp && targetWarmupHidden == null) {
            throw new IllegalStateException("Target decoder did not return " + TARGET_HIDDEN_STATES_NAME
                    + " during target warmup");
        }
        INDArray dflashWarmupHidden = useNativeDflash ? decodeOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT) : null;
        if (!useNativeDflash && includeDflashHidden) {
            INDArray unusedDflashWarmup = decodeOutputs.get(DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT);
            if (unusedDflashWarmup != null && !unusedDflashWarmup.wasClosed()) {
                unusedDflashWarmup.close();
            }
        }
        if (useNativeDflash && dflashWarmupHidden == null) {
            throw new IllegalStateException("Target decoder did not return "
                    + DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT + " during target warmup");
        }
        INDArray decodeLogits = decodeOutputs.get(logitsName);
        int secondTokenId = sampleToken(
                decodeLogits, 0, sampling, generatedSoFar, rng,
                constraintMasker, tokenizer,
                stopFloor(sampling, generatedSoFar.size(), stopTokenIds));
        generatedSoFar.add(secondTokenId);
        log.info("[GGUF-KV] STEP 3 second token: {}", secondTokenId);
        try (LongPointer pu = new LongPointer(1);
             LongPointer pr = new LongPointer(1)) {
            var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
            int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
            nativeOps.getMemoryPoolStats(dev, pu, pr);
            System.err.printf("[DSP-TRACE] warmup-done poolReserved=%dMB%n", pr.get() / (1024 * 1024));
        }
        decodeLogits.close();

        // The warmup consumed firstTokenId and sampled secondTokenId. The native loop starts at the
        // following cache position, so its first execution must consume secondTokenId with matching
        // position/cache scalars. The ONNX path performs this same handoff before entering native
        // decode; omitting it here replays stale warmup inputs during DSP phase transitions.
        prepareInGraphNativeDecodeHandoff(
                decodeInputIds, decodePositionOffset, decodeCachePosition,
                secondTokenId, firstDecodePos + 1L);

        // Reading the sampled token is the existing host-visible completion boundary for warmup. The
        // prefill-copy sources (and any prior two-token run's deferred warmup sources) are now safe to
        // release without introducing a manual device or stream synchronization.
        for (INDArray donor : prefillRecurrentCopyDonors) {
            if (donor != null && !donor.wasClosed()) donor.close();
        }
        prefillRecurrentCopyDonors.clear();
        if (reuseState != null) reuseState.releaseRecurrentCopyDonors();

        // ══════════════════════════════════════════════════════════════════════
        // STEP 4: Get native plan handle, freeze shapes, resolve ext indices
        // ══════════════════════════════════════════════════════════════════════
        InferenceSession session = decoder.getOrCreateSession();
        DynamicShapePlanExecutor executor = session != null ? session.getDynamicShapePlanExecutor() : null;
        if (executor != null) this.activeDecoderExecutor = executor;
        Pointer planHandle = executor != null ? executor.getNativePlanHandle() : null;
        boolean nativePlanAvailable = planHandle != null && !planHandle.isNull();

        // Update recurrent state buffers with outputs from warmup decode. Keep each CUDA D2D source
        // alive until the native decode returns host-visible token/timing data.
        List<INDArray> warmupRecurrentCopyDonors = new ArrayList<>();
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (isInPlaceQsaKeyCache(decoder, pair)) {
                continue;  // Updated directly in place inside dsa_lightning_indexer
            }
            INDArray updated = decodeOutputs.get(pair.outputName);
            if (updated != null) {
                INDArray buf = recurrentStateBuffers.get(pair.inputName);
                if (nativePlanAvailable && buf != null) {
                    buf.assign(updated);
                    warmupRecurrentCopyDonors.add(updated);
                } else {
                    updated.close();
                }
            }
        }
        if (!warmupRecurrentCopyDonors.isEmpty()) {
            // assign() is queued on the array's backend stream, while the native decode plan
            // executes on its dedicated DSP stream. Establish a one-time completion boundary
            // before handing these device-managed recurrent inputs to the native loop; retaining
            // the donors protects their lifetime but does not order work between the two streams.
            Nd4j.getExecutioner().commit();
        }

        if (!nativePlanAvailable) {
            closeOutputsExcept(decodeOutputs, Collections.emptyList());
            if (targetPrefillHidden != null && !targetPrefillHidden.wasClosed()) targetPrefillHidden.close();
            if (targetWarmupHidden != null && !targetWarmupHidden.wasClosed()) targetWarmupHidden.close();
            if (preparedDflash != null && (reuseState == null || reuseState.dflash2 != preparedDflash)) {
                preparedDflash.close();
            }
            log.warn("Native plan handle not available for GGUF -- returning partial result");
            // On reuse these buffers are the retained state's own — leave them for the caller to free
            // via reuseState.close(); only the non-reuse path owns and frees them inline here.
            if (reuseState == null) {
                decodeInputIds.close();
                if (decodeCausalMask != null) decodeCausalMask.close();
                if (decodePositionOffset != null) decodePositionOffset.close();
                if (decodeCachePosition != null) decodeCachePosition.close();
                if (decodeActualSequenceLength != null) decodeActualSequenceLength.close();
                for (INDArray kv : staticKvBuffers.values()) kv.close();
                for (INDArray rs : recurrentStateBuffers.values()) rs.close();
                for (INDArray v : prefillInputMap.values()) { if (v != null && !v.wasClosed()) v.close(); }
            }

            List<Integer> tokens = new ArrayList<>();
            tokens.add(firstTokenId);
            if (!stopTokenIds.contains(firstTokenId)
                    && !matchesConfiguredStopSequence(tokens)) tokens.add(secondTokenId);
            InGraphKvState terminal = new InGraphKvState();
            terminal.terminalResult = buildResult(tokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs);
            terminal.generatedSoFar = tokens;
            terminal.closed = true;
            terminal.actualPrefillLen = actualPrefillLen;
            terminal.promptTokenCount = prefillSeqLen;
            terminal.maxKvLen = maxKvLen;
            return terminal;
        }

        if (reuseState == null && executor.getCurrentPlan() != null) {
            // Reuse: the plan is already frozen + KV-cache-configured from the first generate; a second
            // setShapesFrozen(true) / configureMaxAllocation would perturb the live captured plan. Skip.
            executor.setMaxKvCacheLength((int) maxKvLen);
            // Explicit KV output names: the executor's contains("present")/contains("key") heuristic
            // does not match gemma-style k_rope_N / v_heads_N outputs, and unmatched slots are never
            // max-length pinned — every decode step then allocates fresh full-length KV buffers
            // (~120MB/step on gemma4, filling a 24GB card by step ~224). The overload accepting
            // explicit names is the model-agnostic path. When skipChunkedKvReadback omitted KV
            // outputs from decodeOutputs (in-place KV caches are already pre-allocated at maxKvLen
            // via staticKvBuffers), skip the call instead of emitting a false-positive warning.
            List<String> kvOutputNames = kvOutputNamesForMaxAlloc(kvInputNames);
            boolean hasKvOutputs = false;
            for (String kvOut : kvOutputNames) {
                if (decodeOutputs.containsKey(kvOut)) {
                    hasKvOutputs = true;
                    break;
                }
            }
            if (hasKvOutputs) {
                executor.configureMaxAllocationForKvCache(decodeOutputs, kvOutputNames);
                log.info("[Perf] GGUF configured KV cache max-allocation: maxKvLen={}", maxKvLen);
            }
            boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (forcedSlotBySlot) {
                log.info("[Perf] GGUF keeping slot-by-slot plan unfrozen (mode={} tritonSkipKernels={} planPhase={} pointersStable={})",
                        decoder.getGraphExecutionMode(), Nd4j.getEnvironment().tritonSkipKernels(),
                        executor.getPlanPhase(), executor.arePointersStable());
            } else {
                executor.setShapesFrozen(true);
                log.info("[Perf] GGUF shapes frozen after warmup decode (planPhase={} pointersStable={})",
                        executor.getPlanPhase(), executor.arePointersStable());
                if ("true".equalsIgnoreCase(System.getProperty(ND4JSystemProperties.VLM_BENCHMARK_OP_TIMING, "false"))
                        || "true".equalsIgnoreCase(System.getProperty(
                                ND4JSystemProperties.VLM_BENCHMARK_DSP_EXECUTION_TIMING, "false"))) {
                    executor.setExecutionTimingEnabled(true);
                    log.info("[Perf] GGUF decoder execution timing enabled");
                }
            }
        }

        // Close all warmup decode outputs not retained as recurrent copy donors or MTP hidden input.
        // In addition to K/V outputs (k_rope_N / v_heads_N), hybrid GDN/conv models with speculative
        // decode request 96 prefix-capture outputs (gdn_state_prefix_N / conv_state_prefix_N, ~734 MB
        // on Qwen3.8-27B W=5) on the warmup forward so the frozen plan carries their output slots;
        // leaving them open leaks ~736 MB of device pool memory per turn under nopointergc=true.
        List<INDArray> retainedWarmupOutputs = new ArrayList<>(warmupRecurrentCopyDonors.size() + 2);
        retainedWarmupOutputs.addAll(warmupRecurrentCopyDonors);
        if (useNativeMtp && targetWarmupHidden != null) {
            retainedWarmupOutputs.add(targetWarmupHidden);
        }
        if (useNativeDflash && dflashWarmupHidden != null) {
            retainedWarmupOutputs.add(dflashWarmupHidden);
        }
        closeOutputsExcept(decodeOutputs, retainedWarmupOutputs);

        int inputIdsExtIdx = resolveExtInputIdx(executor, inputIdsName);
        int causalMaskExtIdx = (!elideCausalMask && causalMaskName != null)
                ? resolveExtInputIdx(executor, causalMaskName) : -1;
        int posOffsetExtIdx = posOffsetName != null ? resolveExtInputIdx(executor, posOffsetName) : -1;
        int cachePosExtIdx = cachePosName != null ? resolveExtInputIdx(executor, cachePosName) : -1;
        int actualSeqLenExtIdx = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)
                ? resolveExtInputIdx(executor, ACTUAL_SEQUENCE_LENGTH_NAME) : -1;
        int pleNgramExtIdx = (pleHasher != null && decoder.hasVariable(PleNgramHasher.PLE_NGRAM_IDS_INPUT))
                ? resolveExtInputIdx(executor, PleNgramHasher.PLE_NGRAM_IDS_INPUT) : -1;
        int logitsOutputIdx = resolveOutputIdx(executor, logitsName);
        int targetHiddenOutputIdx = useNativeMtp
                ? resolveOutputIdx(executor, TARGET_HIDDEN_STATES_NAME) : -1;
        int dflashTargetHiddenOutputIdx = useNativeDflash
                ? resolveOutputIdx(executor, DFlash2SessionState.DFLASH_TARGET_HIDDEN_OUT) : -1;

        int embeddingsExtIdx = -1;
        int maskExtIdx = -1;
        int posIdsExtIdx = -1;

        int numKvPairs = numLayers;
        int[] kvInputExtIndices = new int[2 * numKvPairs];
        int[] kvOutputIndices = new int[0];
        int ki = 0;
        for (String keyName : kvInputNames.keyNames) {
            kvInputExtIndices[ki++] = resolveExtInputIdx(executor, keyName);
        }
        for (String valName : kvInputNames.valueNames) {
            kvInputExtIndices[ki++] = resolveExtInputIdx(executor, valName);
        }

        // Resolve recurrent state ext input and output indices, split by op type
        // (AutoregressiveDecode C++ op expects GDN and conv indices separately)
        List<Integer> gdnExtList = new ArrayList<>(), gdnOutList = new ArrayList<>();
        List<Integer> convExtList = new ArrayList<>(), convOutList = new ArrayList<>();
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            int extIdx = resolveExtInputIdx(executor, pair.inputName);
            int outIdx = isInPlaceQsaKeyCache(decoder, pair)
                    ? IN_PLACE_STATE_NO_COPY
                    : resolveOutputIdx(executor, pair.outputName);
            if (pair.isGdn()) {
                gdnExtList.add(extIdx);
                gdnOutList.add(outIdx);
            } else {
                // All non-GDN recurrent states (conv, or any future type) go in the conv slot
                convExtList.add(extIdx);
                convOutList.add(outIdx);
            }
        }
        int[] gdnStateExtIndices = gdnExtList.stream().mapToInt(Integer::intValue).toArray();
        int[] gdnStateOutputIndices = gdnOutList.stream().mapToInt(Integer::intValue).toArray();
        int[] convStateExtIndices = convExtList.stream().mapToInt(Integer::intValue).toArray();
        int[] convStateOutputIndices = convOutList.stream().mapToInt(Integer::intValue).toArray();

        // ── Session-owned state rebinding (EXPERIMENTAL, review round 4) ──
        // STATUS: not a validated cross-session fix; retained as an experimental
        // narrowing. Rebind every state input slot to THIS session's own retained
        // buffer so the plan can only ever read buffers owned by
        // state.recurrentStateBuffers.
        {
            Map<String, INDArray> stateBindings = new LinkedHashMap<>();
            for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                INDArray ownedBuf = recurrentStateBuffers.get(pair.inputName);
                if (ownedBuf != null && decoder.hasVariable(pair.inputName)) {
                    stateBindings.put(pair.inputName, ownedBuf);
                }
            }
            if (!stateBindings.isEmpty() && executor != null
                    && executor.getCurrentPlan() != null) {
                try {
                    executor.overrideExternalInputs(stateBindings);
                    log.info("[GGUF-KV] Session-owned state rebind (EXPERIMENTAL): {} recurrent "
                                    + "state slots bound to this session's buffers",
                            stateBindings.size());
                } catch (IllegalStateException rebindFailure) {
                    String message = rebindFailure.getMessage();
                    if (message != null && message.contains("no external input named")) {
                        // A live plan that does not know this input name is a real
                        // contract failure: fail loudly.
                        throw rebindFailure;
                    }
                    if (message != null && message.contains("Complete binding use")) {
                        // Active native binding = executor mid-flight for another
                        // owner: NOT a deferred fresh-session case. Preserve it.
                        throw rebindFailure;
                    }
                    // Expected fresh-graph case only; everything else propagates.
                    log.info("[GGUF-KV] State rebind deferred (plan not yet initialized): {}",
                            message);
                }
            }
        }

        MtpPreparedState preparedMtp = null;
        if (useNativeMtp) {
            preparedMtp = chunkedMtp != null ? chunkedMtp : new MtpPreparedState();
            try {
                if (chunkedMtp != null) {
                    runMtpPrefillChunk(
                            preparedMtp,
                            promptTokenIds,
                            firstTokenId,
                            targetPrefillHidden,
                            chunkedMtpLastChunkOffset,
                            chunkedMtpLastChunkLen,
                            chunkedMtpChunkSeqLen,
                            maxKvLen,
                            chunkedMtpClearOnLast);
                    prepareBundledMtpDecodeFromPrefilled(
                            preparedMtp,
                            reuseState,
                            chunkedMtpChunkSeqLen,
                            actualPrefillLen,
                            maxKvLen,
                            firstTokenId,
                            secondTokenId,
                            targetPrefillHidden,
                            chunkedMtpLastChunkLen - 1,
                            targetWarmupHidden);
                } else {
                    prepareBundledMtp(
                            preparedMtp,
                            reuseState,
                            effectiveTokenIds,
                            prefillSeqLen,
                            actualPrefillLen,
                            maxKvLen,
                            firstDecodePos,
                            firstTokenId,
                            secondTokenId,
                            targetPrefillHidden,
                            targetWarmupHidden);
                }
            } finally {
                // The retained state owns the repair leases from capture on, so a failure here or
                // later in this boundary releases them in this method's catch. Close any superseded
                // prior-turn lease before overwriting so fixed-buffer reuse never leaks native bindings.
                if (ownedState.mtpRepairBinding != null
                        && ownedState.mtpRepairBinding != preparedMtp.repairBinding) {
                    try {
                        ownedState.mtpRepairBinding.close();
                    } catch (RuntimeException ignored) { }
                }
                if (ownedState.mtpRepairBatchBinding != null
                        && ownedState.mtpRepairBatchBinding != preparedMtp.repairBatchBinding) {
                    try {
                        ownedState.mtpRepairBatchBinding.close();
                    } catch (RuntimeException ignored) { }
                }
                ownedState.mtpRepairBinding = preparedMtp.repairBinding;
                ownedState.mtpRepairBatchBinding = preparedMtp.repairBatchBinding;
            }
            // This source backs the queued h_P → MTP carry copy. The native decode's returned token
            // count is the next natural completion boundary, so retain it with the other warmup donors.
            warmupRecurrentCopyDonors.add(targetWarmupHidden);
        }

        if (useNativeDflash && preparedDflash != null) {
            ownedState.dflash2 = preparedDflash;
            preparedDflash.finalizeWarmupAndFreeze(dflashWarmupHidden, firstDecodePos, secondTokenId);
            if (dflashWarmupHidden != null && !dflashWarmupHidden.wasClosed()) {
                dflashWarmupHidden.close();
            }
        }

        // Draft-model drafter: its own prefill over the prompt + the first sampled token through its own decode
        // plan, its own KV caches. The retained state owns it from creation on (a fixed-buffer reuse refills the
        // retained draft state in place, so its frozen plan keeps its addresses).
        if (useNativeDraft) {
            ownedState.draftModel = DraftModelState.prepare(
                    draftDecoder,
                    reuseState != null ? reuseState.draftModel : null,
                    promptTokenIds, prefillSeqLen, maxKvLen, firstTokenId, targetVocabSize,
                    chunkedPrefill ? configuredChunkSize : 0);
        }

        // ══════════════════════════════════════════════════════════════════════
        // Build the retained decode state. The native decode loop (former STEP 5) now lives in
        // runInGraphNativeDecode(), shared by the one-shot path and by continuation. cachePosition
        // starts at firstDecodePos+1 (== actualPrefillLen+1): the position where the warmup's
        // secondToken (the last unwritten token) will be written when it is fed.
        // ══════════════════════════════════════════════════════════════════════
        Pointer contextHandle = executor.getCachedOpContext();
        // Packet 02: capture the ACTUAL native target plan identity at the moment the
        // indices are resolved, BEFORE any later execution could switch the executor's
        // current plan. The warmup executed with the FULL warmupDecodeOutputNames list,
        // so the frozen plan's requested-output set is the full list; declaring the
        // REDUCED decodeOutputNames size to the native op would disagree with the
        // target handle's own getNumRequestedOutputs().
        DynamicShapePlan targetPlan = executor.getCurrentPlan();
        int numPlanExternalInputs = targetPlan != null
                ? targetPlan.getExternalInputKeys().length : 0;
        List<String> nativeTargetOutputs = targetPlan != null
                ? new ArrayList<>(targetPlan.getRequestedOutputs()) : new ArrayList<>();
        String[] nativeTargetInputKeys = targetPlan != null
                ? targetPlan.getExternalInputKeys().clone() : new String[0];
        int numPlanOutputs = nativeTargetOutputs.size();

        // On reuse, write back into the SAME retained state object (its buffers ARE the ones just
        // refilled in place) so no buffer is aliased by two states → no double-free. The index / handle
        // / running-state fields are refreshed below; the buffer fields are identity assignments.
        InGraphKvState state = ownedState;
        // V2 QUANTIZED: float staticKvBuffers are freed; quantizedKvBuffers holds INT8 live storage.
        // V1 / STATIC: staticKvBuffers holds float live storage; quantizedKvBuffers is archive or null.
        state.staticKvBuffers = isQuantizedV2 ? null : staticKvBuffers;
        state.recurrentStateBuffers = recurrentStateBuffers;
        // QUANTIZED KV buffers: in V2, this is the INT8 live store under original variable names.
        state.quantizedKvBuffers = quantizedKvBuffers;
        state.kvQuantFormat = kvQuantFormat;
        state.isQuantizedV2 = isQuantizedV2;
        state.decodeInputIds = decodeInputIds;
        state.decodePleNgramIds = decodePleNgramIds;
        state.pleHasher = pleHasher;
        state.plePrevTokens = plePrevTokens;
        state.pleNgramExtIdx = pleNgramExtIdx;
        state.hasQsaKeyCache = hasQsaKeyCache;
        state.decodeCausalMask = decodeCausalMask;
        state.decodePositionOffset = decodePositionOffset;
        state.decodeCachePosition = decodeCachePosition;
        state.decodeActualSequenceLength = decodeActualSequenceLength;
        state.executor = executor;
        state.planHandle = planHandle;
        state.contextHandle = contextHandle;
        state.inputIdsExtIdx = inputIdsExtIdx;
        state.causalMaskExtIdx = causalMaskExtIdx;
        state.posOffsetExtIdx = posOffsetExtIdx;
        state.cachePosExtIdx = cachePosExtIdx;
        state.actualSeqLenExtIdx = actualSeqLenExtIdx;
        state.logitsOutputIdx = logitsOutputIdx;
        state.targetHiddenOutputIdx = targetHiddenOutputIdx;
        state.dflashTargetHiddenOutputIdx = dflashTargetHiddenOutputIdx;
        state.embeddingsExtIdx = embeddingsExtIdx;
        state.maskExtIdx = maskExtIdx;
        state.posIdsExtIdx = posIdsExtIdx;
        state.kvInputExtIndices = kvInputExtIndices;
        state.kvOutputIndices = kvOutputIndices;
        state.gdnStateExtIndices = gdnStateExtIndices;
        state.gdnStateOutputIndices = gdnStateOutputIndices;
        state.convStateExtIndices = convStateExtIndices;
        state.convStateOutputIndices = convStateOutputIndices;
        state.numPlanExternalInputs = numPlanExternalInputs;
        state.numPlanOutputs = numPlanOutputs;
        state.nativeTargetOutputNames = nativeTargetOutputs;
        state.nativeTargetInputKeys = nativeTargetInputKeys;
        state.numKvPairs = numKvPairs;
        if (preparedMtp != null) {
            state.mtpKvBuffers = preparedMtp.kvBuffers;
            state.mtpPrefillInputMap = preparedMtp.prefillInputMap;
            if (chunkedPrefill) {
                if (chunkedMtpPrefillInputMaps != null) {
                    state.mtpPrefillInputMapsBySeqLen.putAll(chunkedMtpPrefillInputMaps);
                }
                if (preparedMtp.prefillInputMap != null) {
                    state.mtpPrefillInputMapsBySeqLen.put(chunkedMtpChunkSeqLen, preparedMtp.prefillInputMap);
                }
            }
            state.mtpInputIds = preparedMtp.inputIds;
            state.mtpTargetHiddenStates = preparedMtp.targetHiddenStates;
            state.mtpCausalMask = preparedMtp.causalMask;
            state.mtpPositionOffset = preparedMtp.positionOffset;
            state.mtpCachePosition = preparedMtp.cachePosition;
            state.mtpQsaKeyCache = preparedMtp.qsaKeyCache;
            state.mtpSession = preparedMtp.session;
            state.mtpExecutor = preparedMtp.executor;
            state.mtpPlanHandle = preparedMtp.planHandle;
            state.mtpContextHandle = preparedMtp.contextHandle;
            state.mtpInputIdsExtIdx = preparedMtp.inputIdsExtIdx;
            state.mtpTargetHiddenExtIdx = preparedMtp.targetHiddenExtIdx;
            state.mtpCausalMaskExtIdx = preparedMtp.causalMaskExtIdx;
            state.mtpPosOffsetExtIdx = preparedMtp.positionOffsetExtIdx;
            state.mtpCachePosExtIdx = preparedMtp.cachePositionExtIdx;
            state.mtpKvInputExtIndices = preparedMtp.kvInputExtIndices;
            state.mtpLogitsOutputIdx = preparedMtp.logitsOutputIdx;
            state.mtpHiddenOutputIdx = preparedMtp.hiddenOutputIdx;
            state.mtpQsaKeyCacheExtIdx = preparedMtp.qsaKeyCacheExtIdx;
            state.mtpQsaKRawOutputIdx = preparedMtp.qsaKRawOutputIdx;
            state.mtpRepairQsaKRawOutputIdx = preparedMtp.repairQsaKRawOutputIdx;
            state.mtpRepairBatchQsaKRawOutputIdx = preparedMtp.repairBatchQsaKRawOutputIdx;
            state.mtpNumPlanExternalInputs = preparedMtp.numPlanExternalInputs;
            state.mtpNumPlanOutputs = preparedMtp.numPlanOutputs;
            state.mtpRepairSession = preparedMtp.repairSession;
            state.mtpRepairInputIdsExtIdx = preparedMtp.repairInputIdsExtIdx;
            state.mtpRepairTargetHiddenExtIdx = preparedMtp.repairTargetHiddenExtIdx;
            state.mtpRepairCausalMaskExtIdx = preparedMtp.repairCausalMaskExtIdx;
            state.mtpRepairPositionOffsetExtIdx = preparedMtp.repairPositionOffsetExtIdx;
            state.mtpRepairCachePositionExtIdx = preparedMtp.repairCachePositionExtIdx;
            state.mtpRepairKvInputExtIndices = preparedMtp.repairKvInputExtIndices;
            state.mtpRepairKeyOutputIdx = preparedMtp.repairKeyOutputIdx;
            state.mtpRepairValueOutputIdx = preparedMtp.repairValueOutputIdx;
            state.mtpRepairNumPlanExternalInputs = preparedMtp.repairNumPlanExternalInputs;
            state.mtpRepairNumPlanOutputs = preparedMtp.repairNumPlanOutputs;
            state.mtpRepairBatchSession = preparedMtp.repairBatchSession;
            state.mtpRepairBatchInputIds = preparedMtp.repairBatchInputIds;
            state.mtpRepairBatchTargetHiddenStates = preparedMtp.repairBatchTargetHiddenStates;
            state.mtpRepairBatchCausalMask = preparedMtp.repairBatchCausalMask;
            state.mtpRepairBatchPositionOffset = preparedMtp.repairBatchPositionOffset;
            state.mtpRepairBatchCachePosition = preparedMtp.repairBatchCachePosition;
            state.mtpRepairBatchWidth = preparedMtp.repairBatchWidth;
            state.mtpRepairBatchInputIdsExtIdx = preparedMtp.repairBatchInputIdsExtIdx;
            state.mtpRepairBatchTargetHiddenExtIdx = preparedMtp.repairBatchTargetHiddenExtIdx;
            state.mtpRepairBatchCausalMaskExtIdx = preparedMtp.repairBatchCausalMaskExtIdx;
            state.mtpRepairBatchPositionOffsetExtIdx = preparedMtp.repairBatchPositionOffsetExtIdx;
            state.mtpRepairBatchCachePositionExtIdx = preparedMtp.repairBatchCachePositionExtIdx;
            state.mtpRepairBatchKvInputExtIndices = preparedMtp.repairBatchKvInputExtIndices;
            state.mtpRepairBatchKeyOutputIdx = preparedMtp.repairBatchKeyOutputIdx;
            state.mtpRepairBatchValueOutputIdx = preparedMtp.repairBatchValueOutputIdx;
            state.mtpRepairBatchNumPlanExternalInputs = preparedMtp.repairBatchNumPlanExternalInputs;
            state.mtpRepairBatchNumPlanOutputs = preparedMtp.repairBatchNumPlanOutputs;
        }
        state.kvInputNames = kvInputNames;
        state.recurrentStates = recurrentStates;
        state.decodeOutputNames = decodeOutputNames;
        state.cachePosition = firstDecodePos + 1;
        state.lastGeneratedToken = secondTokenId;
        state.generatedSoFar = generatedSoFar;   // holds [firstToken, secondToken] at this point
        state.rng = rng;
        state.sampling = sampling;
        state.constraintMasker = constraintMasker;
        state.stopTokenIds = stopTokenIds;
        state.eosTokenId = eosTokenId;
        state.maxKvLen = maxKvLen;
        state.actualPrefillLen = actualPrefillLen;
        state.prefillSeqLen = prefillSeqLen;
        state.promptTokenCount = actualPrefillLen;
        state.maskDtype = maskDtype;
        Map<String, INDArray> residentKvMap = isQuantizedV2 ? quantizedKvBuffers : staticKvBuffers;
        if (!config.isRotatingKvEnabled() && residentKvMap != null && !residentKvMap.isEmpty()
                && !useNativeDraft) {
            state.residentPrefillTokenIds = (chunkedPrefill || recurrentStates.isEmpty())
                    ? Arrays.copyOf(promptTokenIds, actualPrefillLen)
                    : null;
            state.residentPrefillRecurrentSnapshot = prefillRecurrentSnapshot;
            state.residentChunkCheckpointTokenIds = (chunkedPrefill && !recurrentStates.isEmpty())
                    ? chunkCheckpointTokenIds
                    : null;
            state.residentChunkRecurrentSnapshot = chunkRecurrentSnapshot;
            updateResidentTokenIds(state);
        } else {
            state.residentPrefillTokenIds = null;
            state.residentChunkCheckpointTokenIds = null;
            state.residentTokenIds = null;
        }
        // ── Rotating KV cache wiring ──────────────────────────────────────────────────────────────
        // Only initialise when the config requests it AND when reuse is null (fresh state) — on the
        // fixed-buffer reuse path the slot map is already set on the retained state object.
        if (config.isRotatingKvEnabled() && reuseState == null) {
            int effectiveSinkCount = RotatingKvSlotMap.resolveSinkCount(config.getRotatingKvSinkCount());
            state.rotatingSlotMap = new RotatingKvSlotMap((int) maxKvLen, effectiveSinkCount);
            log.info("[RotatingKV] enabled: maxKvLen={} sinkCount={} ringSize={}",
                    maxKvLen, effectiveSinkCount, state.rotatingSlotMap.getRingSize());
        } else if (reuseState != null) {
            // reuse path: keep whatever was on the state (set during first create)
            state.rotatingSlotMap = reuseState.rotatingSlotMap;
        }
        // else: rotating disabled — rotatingSlotMap stays null (default); all existing paths unchanged.
        state.inputIdsName = inputIdsName;
        state.logitsName = logitsName;
        state.causalMaskName = causalMaskName;
        state.posOffsetName = posOffsetName;
        state.cachePosName = cachePosName;
        state.actualSeqLenName = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME) ? ACTUAL_SEQUENCE_LENGTH_NAME : null;
        state.prefillInputMap = prefillInputMap;
        if (chunkedPrefill) {
            if (chunkedPrefillInputMaps != null) {
                state.prefillInputMapsBySeqLen.putAll(chunkedPrefillInputMaps);
            }
            if (prefillInputMap != null) {
                state.prefillInputMapsBySeqLen.put(chunkedMtpChunkSeqLen, prefillInputMap);
            }
        }
        state.retainRecurrentCopyDonors(warmupRecurrentCopyDonors);
        // Accepted-prefix state selection: resolve the mode and the deterministic
        // checkpoint-output binding (GDN-first then conv, same order as the
        // ordinary state arrays). Explicit shadow/select with an incomplete
        // binding is a preparation error, not a silent OFF.
        state.prefixSelectMode = attachPrefixSelect(state, decoder, recurrentStates, executor);
        if (reuseState != null) {
            // Clear transient per-generate flags carried over from the previous generate.
            state.eosReached = false;
            state.cancelRequested = false;
            state.terminalResult = null;
            state.closed = false;
            // OVERRIDE LIFETIME (review round 5, finding 4): a reused fixed-buffer
            // state entering a NEW logical generation/session must not inherit the
            // previous session's forcedSpecDepth - session A's setSpeculativeDepth(0)
            // would silently keep session B scalar-only. The override lives only for
            // CONTINUATION of the session that set it (that path never passes a
            // reuseState through here); this boundary initializes a new logical
            // generation on retained buffers.
            state.forcedSpecDepth = null;
        }
        return state;
        } catch (RuntimeException | Error failure) {
            try {
                Nd4j.getExecutioner().commit();
                ownedState.closeExecutionLeases();
            } catch (RuntimeException | Error cleanup) {
                pendingFailedBindingCleanup = ownedState;
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
    }

    /** Map public configuration values (1..4) to the native op enum (0..3). */
    public static int mapConfiguredKvQuantFormat(int configuredFormat) {
        if (configuredFormat < 1 || configuredFormat > 4) {
            throw new IllegalArgumentException(
                    "Configured KV quantization format must be in [1,4], got "
                            + configuredFormat);
        }
        return configuredFormat - 1;
    }

    /**
     * Stamp the native KV quantization format on every attention op of {@code decoder} that reads an INT8-stored
     * KV cache ({@code dot_product_attention_v2} in its cache layout: queries, values, keys, masks, key cache, value
     * cache, cache position, ...), so the op writes each new row and reads the cached history as INT8, FP8
     * (E4M3 / E5M2) or packed INT4 codes. The INT8-typed cache storage does not say which, so the format comes from
     * the op.
     * <p>The format names how INT8-stored caches are read (dot_product_attention_v2 rejects a quantised format over
     * a float cache), so only ops whose key cache (input 5) is declared INT8 are stamped. A cache this pipeline
     * keeps in float, such as the bundled MTP predictor's {@code mtp_past_key_values.*}, which
     * {@link ModelIOConfig#findKVCacheInputNames(SameDiff)} leaves to its own executor, keeps its float attention.
     *
     * @param decoder      decoder graph
     * @param nativeFormat {@link KVCacheQuantize#FORMAT_INT8}, {@link KVCacheQuantize#FORMAT_FP8_E4M3},
     *                     {@link KVCacheQuantize#FORMAT_FP8_E5M2} or {@link KVCacheQuantize#FORMAT_INT4}; any
     *                     other value is rejected by {@link DotProductAttentionV2#setKvQuantFormat(int)}
     * @return the number of attention ops updated
     */
    static int applyKvQuantFormat(SameDiff decoder, int nativeFormat) {
        int updated = 0;
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            if (!(samediffOp.getOp() instanceof DotProductAttentionV2)) {
                continue;
            }
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs == null || inputs.size() < 8) {
                continue; // no cache layout: nothing is stored quantised
            }
            SDVariable keyCache = decoder.getVariable(inputs.get(5));
            if (keyCache == null || keyCache.dataType() != DataType.INT8) {
                continue; // a float cache: no quantised codes to decode
            }
            ((DotProductAttentionV2) samediffOp.getOp()).setKvQuantFormat(nativeFormat);
            updated++;
        }
        return updated;
    }

    /**
     * Check whether the decoder's materialized {@code _causal_mask} placeholder can be elided in favor
     * of {@link DotProductAttentionV2}'s built-in causal bounds ({@code useCausalMask=true} using
     * {@code cachePosition + q}) with a 0-byte empty placeholder input.
     *
     * <p>Admits pure causal text decoding ({@code !rotatingKvEnabled}, {@code !useNativeDraft},
     * {@code !useNativeMtp}, {@code decodeWidth <= 1}) where every consumer of {@code causalMaskName}
     * in {@code decoder} is a {@link DotProductAttentionV2} op reading it solely as {@code attentionBias}
     * (input 8 in KV-cache layout or input 5 in non-cache layout).</p>
     */
    public static boolean canElideMaterializedCausalMask(
            SameDiff decoder,
            String causalMaskName,
            GenerationPipelineConfig config,
            boolean useNativeDraft,
            boolean useNativeMtp,
            int decodeWidth) {
        if (decoder == null || causalMaskName == null || !decoder.hasVariable(causalMaskName)) {
            return false;
        }
        if (config == null || config.isRotatingKvEnabled()) {
            return false;
        }
        // Round 185: If no op in the decoder consumes _causal_mask (e.g. compact QSA block list
        // where causal bounds are computed directly from position_offset / cache_position), elide
        // it unconditionally across NONE, MTP, and DFlash2 — saving 6.64..16.8 GB per chunk!
        boolean hasAnyConsumer = false;
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs != null && inputs.contains(causalMaskName)) {
                hasAnyConsumer = true;
                break;
            }
        }
        if (!hasAnyConsumer) {
            return true;
        }
        if (useNativeDraft || useNativeMtp || decodeWidth > 1) {
            return false;
        }
        int dpaConsumers = 0;
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs == null || !inputs.contains(causalMaskName)) {
                continue;
            }
            if (!(samediffOp.getOp() instanceof DotProductAttentionV2)) {
                return false;
            }
            for (int idx = 0; idx < inputs.size(); idx++) {
                if (!causalMaskName.equals(inputs.get(idx))) {
                    continue;
                }
                boolean isAttentionBiasSlot =
                        (inputs.size() >= 9 && idx == 8) || (inputs.size() == 6 && idx == 5);
                if (!isAttentionBiasSlot) {
                    return false;
                }
            }
            dpaConsumers++;
        }
        return dpaConsumers > 0;
    }

    /**
     * Check whether the decoder's materialized {@code causal_mask} placeholder can be elided in favor
     * of {@link OnnxMultiHeadAttention}'s built-in causal bounds ({@code useCausalMask=true} with
     * in-place {@code cache_position} wired) using a 0-byte empty placeholder input.
     *
     * <p>Admits pure causal decoding ({@code !rotatingKvEnabled}) where every consumer of
     * {@code causalMaskName} in {@code decoder} is an {@link OnnxMultiHeadAttention} op with
     * {@code cache_position} wired ({@code inputs.size() >= 7}) reading it solely as {@code attnBias}
     * (input index 3).</p>
     */
    static boolean canElideMaterializedOnnxMhaCausalMask(
            SameDiff decoder,
            String causalMaskName,
            GenerationPipelineConfig config) {
        if (decoder == null || causalMaskName == null || !decoder.hasVariable(causalMaskName)) {
            return false;
        }
        if (config == null || config.isRotatingKvEnabled()) {
            return false;
        }
        int mhaConsumers = 0;
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs == null || !inputs.contains(causalMaskName)) {
                continue;
            }
            if (!(samediffOp.getOp() instanceof OnnxMultiHeadAttention) || inputs.size() < 7) {
                return false;
            }
            for (int idx = 0; idx < inputs.size(); idx++) {
                if (!causalMaskName.equals(inputs.get(idx))) {
                    continue;
                }
                if (idx != 3) {
                    return false;
                }
            }
            mhaConsumers++;
        }
        return mhaConsumers > 0;
    }

    /**
     * Enable native built-in causal masking on every {@link DotProductAttentionV2} or
     * {@link OnnxMultiHeadAttention} op consuming {@code causalMaskName}. Idempotent; paired with
     * binding {@code causalMaskName} to an empty {@link INDArray} so FlashAttention skips bias loads
     * and activates the unmasked fast path.
     */
    public static int enableNativeCausalMaskOnDecoder(SameDiff decoder, String causalMaskName) {
        if (decoder == null || causalMaskName == null) {
            return 0;
        }
        int updated = 0;
        int mutated = 0;
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs == null || !inputs.contains(causalMaskName)) {
                continue;
            }
            if (samediffOp.getOp() instanceof DotProductAttentionV2) {
                DotProductAttentionV2 attn = (DotProductAttentionV2) samediffOp.getOp();
                if (!attn.isUseCausalMask()) {
                    attn.setUseCausalMask(true);
                    mutated++;
                }
                updated++;
            } else if (samediffOp.getOp() instanceof OnnxMultiHeadAttention) {
                OnnxMultiHeadAttention attn = (OnnxMultiHeadAttention) samediffOp.getOp();
                long[] iArgs = attn.iArgs();
                if (iArgs == null || iArgs.length <= 1 || iArgs[1] == 0L) {
                    attn.setUseCausalMask(true);
                    mutated++;
                }
                updated++;
            }
        }
        if (mutated > 0) {
            // Op bArgs/iArgs changed on a graph that may already hold compiled in-memory
            // DynamicShapePlans (with useCausalMask=false). Invalidate so the next execution
            // compiles/loads the causal-masked plan instead of replaying an unmasked plan with
            // an elided causal mask placeholder.
            decoder.invalidateAllPlanCaches();
        }
        return updated;
    }

    /**
     * Check whether every KV cache layer in {@code kvInputNames} is already written in-place by a
     * {@link DotProductAttentionV2} op taking {@code (keyCache=5, valueCache=6, cachePosition=7)}.
     * When true, chunked fixed-buffer prefill does not need to read back {@code k_rope_*} /
     * {@code v_heads_*} outputs or re-scatter them into {@code staticKvBuffers} in Java.
     */
    static boolean canSkipChunkedKvReadback(
            SameDiff decoder,
            ModelIOConfig.KVCacheNames kvInputNames,
            String cachePosName) {
        if (decoder == null || kvInputNames == null || cachePosName == null
                || kvInputNames.keyNames == null || kvInputNames.valueNames == null
                || kvInputNames.keyNames.isEmpty()
                || kvInputNames.keyNames.size() != kvInputNames.valueNames.size()) {
            return false;
        }
        Set<String> inPlaceWrittenKeys = new HashSet<>();
        Set<String> inPlaceWrittenValues = new HashSet<>();
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            if (!(samediffOp.getOp() instanceof DotProductAttentionV2)) {
                continue;
            }
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs == null || inputs.size() < 8) {
                continue;
            }
            if (cachePosName.equals(inputs.get(7))) {
                inPlaceWrittenKeys.add(inputs.get(5));
                inPlaceWrittenValues.add(inputs.get(6));
            }
        }
        for (int i = 0; i < kvInputNames.keyNames.size(); i++) {
            if (!inPlaceWrittenKeys.contains(kvInputNames.keyNames.get(i))
                    || !inPlaceWrittenValues.contains(kvInputNames.valueNames.get(i))) {
                return false;
            }
        }
        return true;
    }

    /**
     * Dtype of the buffer that receives one layer's prefill K or V.
     *
     * <p>A float cache is handed to the frozen decode plan as-is, so it takes the placeholder
     * dtype. A quantised cache is handed over as its INT8 row-inline encoding, and by prefill time
     * its placeholder is already declared INT8. The buffer then only holds the values that
     * encoding is computed from, so it takes the float dtype the placeholder had before the INT8
     * declaration, the same dtype a STATIC cache would hold. Staging into the INT8 declaration
     * truncates every prefill value toward zero before quantisation.</p>
     */
    private DataType kvStagingDtype(String kvName, INDArray prefillKv, boolean quantizedKv) {
        return kvStagingDtype(decoder.getVariable(kvName).dataType(),
                kvPlaceholderOriginalDtypes != null ? kvPlaceholderOriginalDtypes.get(kvName) : null,
                prefillKv.dataType(), quantizedKv);
    }

    /**
     * The staging-dtype decision of {@link #kvStagingDtype(String, INDArray, boolean)}: the declared
     * placeholder dtype for a float cache, the dtype recorded before the INT8 declaration for a
     * quantised one, and the prefill output dtype when neither is known. Package-private for the
     * staging-dtype regression test.
     */
    static DataType kvStagingDtype(DataType declaredDtype, DataType preQuantizationDtype,
                                   DataType prefillDtype, boolean quantizedKv) {
        DataType dtype = quantizedKv ? preQuantizationDtype : declaredDtype;
        return dtype == null || dtype == DataType.UNKNOWN ? prefillDtype : dtype;
    }

    /**
     * Move the Java warmup result into the address-stable arrays consumed by native in-graph decode.
     * Package-private for the handoff regression test.
     */
    static void prepareInGraphNativeDecodeHandoff(
            INDArray decodeInputIds,
            INDArray decodePositionOffset,
            INDArray decodeCachePosition,
            int nextInputTokenId,
            long nextCachePosition) {
        decodeInputIds.putScalar(new long[]{0, 0}, nextInputTokenId);
        if (decodePositionOffset != null) {
            decodePositionOffset.putScalar(new long[]{}, nextCachePosition);
        }
        if (decodeCachePosition != null) {
            decodeCachePosition.putScalar(new long[]{}, nextCachePosition);
        }

        // Preserve the stable array identities used by the frozen plan while making the Java writes
        // visible before the native loop switches to its dedicated DSP stream.
        Nd4j.getExecutioner().commit();
        decodeInputIds.syncToDevice();
        if (decodePositionOffset != null) decodePositionOffset.syncToDevice();
        if (decodeCachePosition != null) decodeCachePosition.syncToDevice();
    }

    /**
     * Tokenize a prompt using the tokenizer-owned chat-template handling.
     * Shared by generation, streaming, continuation sessions, and continuous batching.
     */
    public int[] encodePromptToIds(String prompt) {
        Map<String, Object> templateArgs = chatTemplateArguments(null, modelMetadata, tokenizer);
        int[] promptTokenIds = tokenizer.encodePrompt(
                prompt,
                effectiveChatTemplateText(),
                templateArgs,
                modelMetadata.getAddBosToken(),
                modelMetadata.getBosTokenId()).getIds();
        requirePrefillCapacity(config, requirePromptTokenIds(promptTokenIds).length);
        return promptTokenIds;
    }

    /**
     * Tokenize an already chat-template-rendered prompt using the pipeline's resolved leading-BOS
     * policy without re-applying the chat template or duplicating BOS.
     */
    public int[] encodeFormattedChatToIds(String formattedPrompt) {
        boolean addBos = tokenizer.resolveAddBos(modelMetadata.getAddBosToken());
        int bosId = tokenizer.getBosTokenId() >= 0
                ? tokenizer.getBosTokenId() : modelMetadata.getBosTokenId();
        int[] promptTokenIds = tokenizer.ensureLeadingBos(
                tokenizer.encode(formattedPrompt, false), bosId, addBos).getIds();
        requirePrefillCapacity(config, requirePromptTokenIds(promptTokenIds).length);
        return promptTokenIds;
    }

    /** Reject oversized fixed-buffer input before device access or retained-state handoff. */
    static void requirePrefillCapacity(GenerationPipelineConfig config, long promptLength) {
        int maxPrefill = config.getMaxPrefillLength();
        if (maxPrefill > 0 && promptLength > maxPrefill) {
            throw new IllegalArgumentException("Prompt length " + promptLength
                    + " exceeds maxPrefillLength=" + maxPrefill
                    + "; fixed-buffer prefill cannot truncate input. Supply a shorter prompt or "
                    + "configure sufficient prefill capacity before loading the pipeline.");
        }
        int maxKv = config.getMaxKvCacheLength();
        if (maxPrefill <= 0 && config.getPrefillChunkSize() > 0 && maxKv > 1 && promptLength >= maxKv) {
            throw new IllegalArgumentException("Prompt length " + promptLength
                    + " exceeds maxPrefillLength=" + (maxKv - 1)
                    + "; chunked prefill requires headroom within maxKvCacheLength=" + maxKv + ".");
        }
    }

    private static int[] requirePromptTokenIds(int[] promptTokenIds) {
        if (promptTokenIds == null || promptTokenIds.length == 0) {
            throw new IllegalArgumentException("Prompt encoding produced no tokens");
        }
        return promptTokenIds;
    }

    // ==================== Cross-request KV Prefix Cache ====================

    /**
     * Container returned by {@link #attemptPrefixCacheHit} when the prefix cache
     * has a match and blocks have been restored into pre-allocated static KV buffers.
     */
    private static final class PrefixHitContext {
        /** Number of tokens restored from cache. Always a positive multiple of blockSize. */
        final int matchedTokenCount;
        /** Pre-allocated static KV buffers with blocks 0..matchedTokenCount/blockSize-1 filled. */
        final Map<String, INDArray> restoredKvBuffers;
        /**
         * Recurrent state snapshot from the cached prefix, or null.
         * Non-null only on exact-block-boundary hits where a snapshot was stored.
         * When null, the suffix prefill must use zero recurrent state (correct for non-recurrent
         * models; for GDN models this triggers a full fallback — see attemptPrefixCacheHit docs).
         */
        final Map<String, INDArray> recurrentSnapshot;

        PrefixHitContext(int matchedTokenCount, Map<String, INDArray> restoredKvBuffers,
                         Map<String, INDArray> recurrentSnapshot) {
            this.matchedTokenCount = matchedTokenCount;
            this.restoredKvBuffers = restoredKvBuffers;
            this.recurrentSnapshot = recurrentSnapshot;
        }
    }

    /**
     * Attempt a prefix cache lookup and restore KV blocks.
     *
     * <p>Returns a {@link PrefixHitContext} if the cache has a usable hit, otherwise {@code null}.
     * On a hit, device-resident KV blocks are D2D-copied into freshly allocated static KV buffers
     * (shaped {@code [1, maxKvLen, kvH, headDim]}) and the context carries the number of tokens
     * that were restored.</p>
     *
     * <p><strong>Recurrent-state policy:</strong> a recurrent-state snapshot is included in the
     * context only if the match is an exact block-boundary hit AND a snapshot was registered for
     * that boundary. Callers must check {@code context.recurrentSnapshot != null}:</p>
     * <ul>
     *   <li>Non-null: GDN/recurrent models can reuse the snapshot for the suffix prefill.</li>
     *   <li>Null: the suffix prefill uses zero recurrent state. For non-recurrent models (most
     *       transformers) this is correct. For GDN models on a partial-boundary hit this is
     *       INCORRECT — the caller must fall back to full prefill by ignoring the hit context.</li>
     * </ul>
     *
     * @param promptTokenIds  full prompt token sequence
     * @param kvInputNames    KV cache layer names (keys then values)
     * @param maxKvLen        total KV buffer length (for buffer allocation)
     * @param recurrentStates the recurrent state pairs discovered from the model graph
     * @return hit context or null
     */
    static void attachPrefixCacheDiskStoreIfConfigured(
            KvPrefixBlockPool prefixBlockPool,
            GenerationPipelineConfig config,
            SameDiff decoder,
            ModelIOConfig ioConfig,
            GenerationRuntimeBudget.RuntimeEnvelope runtimeEnvelope,
            int resolvedBlockSize) {
        if (prefixBlockPool == null || config == null || !config.isPrefixCacheDiskEnabled()
                || config.getPrefixCacheDiskDir() == null || decoder == null) {
            return;
        }
        // Prefix block pools key KV layers by input placeholder names (past_key_values.N.{key,value}).
        // For in-graph KV decoders (GGUF/Muse-Glimmer/Gemma/Qwen/Llama), ioConfig.getKvCacheNames()
        // holds present_* output names and is non-null with empty lists — so always check input KV
        // names first and fall back to non-empty ioConfig names only if no input placeholders exist.
        ModelIOConfig.KVCacheNames kvNames = ModelIOConfig.findKVCacheInputNames(decoder);
        if ((kvNames == null || kvNames.keyNames == null || kvNames.keyNames.isEmpty())
                && ioConfig != null && ioConfig.getKvCacheNames() != null
                && ioConfig.getKvCacheNames().keyNames != null
                && !ioConfig.getKvCacheNames().keyNames.isEmpty()) {
            kvNames = ioConfig.getKvCacheNames();
        }
        if (kvNames == null || kvNames.keyNames == null || kvNames.valueNames == null
                || kvNames.keyNames.isEmpty() || kvNames.keyNames.size() != kvNames.valueNames.size()) {
            log.warn("Skipping KvChunkDiskStore attachment: no matching KV cache layer placeholders found");
            return;
        }
        List<String> allLayerNames = new ArrayList<>(kvNames.keyNames.size() + kvNames.valueNames.size());
        allLayerNames.addAll(kvNames.keyNames);
        allLayerNames.addAll(kvNames.valueNames);
        int numLayers = allLayerNames.size();
        DataType[] layerDtypes = new DataType[numLayers];
        long[] layerKvHeads = new long[numLayers];
        long[] layerHeadDims = new long[numLayers];
        for (int i = 0; i < numLayers; i++) {
            String name = allLayerNames.get(i);
            if (!decoder.hasVariable(name)) {
                log.warn("Skipping KvChunkDiskStore attachment: decoder missing KV variable '{}'", name);
                return;
            }
            SDVariable v = decoder.getVariable(name);
            long[] shape = v.getShape();
            if (shape == null || shape.length < 4 || shape[2] <= 0 || shape[3] <= 0) {
                log.warn("Skipping KvChunkDiskStore attachment: unsupported KV placeholder shape for '{}': {}",
                        name, shape != null ? Arrays.toString(shape) : "null");
                return;
            }
            layerDtypes[i] = v.dataType();
            layerKvHeads[i] = shape[2];
            layerHeadDims[i] = shape[3];
        }
        int[] layerWindowSizes = discoverLayerSlidingWindows(decoder, allLayerNames);
        List<String> recurrentNames = new ArrayList<>();
        for (ModelIOConfig.RecurrentStatePair pair : ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig)) {
            if (pair != null && pair.inputName != null) {
                recurrentNames.add(pair.inputName);
            }
        }
        int preferredChunk = runtimeEnvelope != null && runtimeEnvelope.getPrefillChunkSize() > 0
                ? runtimeEnvelope.getPrefillChunkSize()
                : (config.getPrefillChunkSize() > 0
                        ? config.getPrefillChunkSize()
                        : 128 * resolvedBlockSize);
        int chunkTokens = Math.max(resolvedBlockSize, (preferredChunk / resolvedBlockSize) * resolvedBlockSize);
        String fingerprint = resolvePrefixCacheModelFingerprint(config, decoder);
        KvChunkDiskStore.ModelKvSchema schema = new KvChunkDiskStore.ModelKvSchema(
                fingerprint,
                resolvedBlockSize,
                chunkTokens,
                allLayerNames,
                layerDtypes,
                layerKvHeads,
                layerHeadDims,
                layerWindowSizes,
                recurrentNames);
        try {
            KvChunkDiskStore diskStore = new KvChunkDiskStore(
                    config.getPrefixCacheDiskDir(),
                    config.getPrefixCacheDiskMaxBytes(),
                    config.getPrefixCacheDiskMinTokens(),
                    schema);
            prefixBlockPool.attachDiskStore(diskStore);
        } catch (IOException e) {
            log.warn("Failed to initialize KvChunkDiskStore at {} — continuing with VRAM-only prefix cache: {}",
                    config.getPrefixCacheDiskDir(), e.getMessage());
        }
    }

    static int[] discoverLayerSlidingWindows(SameDiff decoder, List<String> allLayerNames) {
        int[] windows = new int[allLayerNames.size()];
        if (decoder == null || allLayerNames.isEmpty()) {
            return windows;
        }
        Map<String, Integer> windowByLayerName = new HashMap<>();
        for (SameDiffOp samediffOp : decoder.getOps().values()) {
            if (!(samediffOp.getOp() instanceof DotProductAttentionV2)) {
                continue;
            }
            DotProductAttentionV2 attn = (DotProductAttentionV2) samediffOp.getOp();
            int windowSize = attn.getWindowSize();
            if (windowSize <= 0) {
                continue;
            }
            List<String> inputs = samediffOp.getInputsToOp();
            if (inputs != null && inputs.size() >= 7) {
                windowByLayerName.put(inputs.get(5), windowSize);
                windowByLayerName.put(inputs.get(6), windowSize);
            }
        }
        for (int i = 0; i < allLayerNames.size(); i++) {
            Integer w = windowByLayerName.get(allLayerNames.get(i));
            windows[i] = w != null && w > 0 ? w : 0;
        }
        return windows;
    }

    private static String resolvePrefixCacheModelFingerprint(GenerationPipelineConfig config, SameDiff decoder) {
        if (config.getPrefixCacheModelFingerprint() != null && !config.getPrefixCacheModelFingerprint().isBlank()) {
            return config.getPrefixCacheModelFingerprint().trim();
        }
        StringBuilder sb = new StringBuilder();
        String decoderPath = config.getDecoderPath();
        if (decoderPath != null && !decoderPath.isBlank()) {
            java.nio.file.Path p = java.nio.file.Path.of(decoderPath).toAbsolutePath().normalize();
            sb.append("path=").append(p);
            try {
                if (Files.exists(p)) {
                    sb.append("|size=").append(Files.size(p))
                            .append("|mtime=").append(Files.getLastModifiedTime(p).toMillis());
                }
            } catch (IOException ignore) {
                // best effort
            }
        } else {
            sb.append("in-memory");
        }
        sb.append("|ops=").append(decoder.getOps().size())
                .append("|vars=").append(decoder.variables().size());
        return sb.toString();
    }

    private PrefixHitContext attemptPrefixCacheHit(int[] promptTokenIds,
                                                    ModelIOConfig.KVCacheNames kvInputNames,
                                                    long maxKvLen,
                                                    List<ModelIOConfig.RecurrentStatePair> recurrentStates) {
        if (prefixBlockPool == null) return null;

        boolean hasRecurrentState = recurrentStates != null && !recurrentStates.isEmpty();
        KvPrefixBlockPool.BestPrefixMatch bestMatch =
                prefixBlockPool.lookupBestPrefix(promptTokenIds, hasRecurrentState);
        if (!bestMatch.hasMatch()) return null;

        int matchedTokenCount = bestMatch.getMatchedTokenCount();
        if (matchedTokenCount <= 0) return null;

        log.info("[PrefixCache] HIT ({}): {} tokens matched, prompt={} tokens",
                bestMatch.isFromDisk() ? "DISK" : "VRAM", matchedTokenCount, promptTokenIds.length);

        if (hasRecurrentState && !bestMatch.isHasRecurrentSnapshot()) {
            log.warn("[PrefixCache] GDN model with partial-boundary prefix hit (matched={} tokens, "
                    + "no recurrent snapshot) — falling back to full prefill.",
                    matchedTokenCount);
            return null;
        }

        // Allocate fresh static KV buffers (zero-initialized) and restore the cached blocks.
        // Buffer shape is inferred from the decoder variable shapes (same as in prefillWarmupAndFreeze).
        List<String> allLayerNames = new ArrayList<>();
        allLayerNames.addAll(kvInputNames.keyNames);
        allLayerNames.addAll(kvInputNames.valueNames);

        Map<String, INDArray> restoredKvBuffers = new LinkedHashMap<>();
        boolean allocFailed = false;
        for (String layerName : allLayerNames) {
            if (!decoder.hasVariable(layerName)) continue;
            long[] varShape = decoder.getVariable(layerName).getShape();
            if (varShape == null || varShape.length < 4) {
                log.warn("[PrefixCache] Cannot determine shape for KV layer '{}' — skipping cache hit", layerName);
                allocFailed = true;
                break;
            }
            long batch = varShape[0] > 0 ? varShape[0] : 1L;
            long kvH = varShape[2];
            long headDim = varShape[3];
            DataType kvDtype = decoder.getVariable(layerName).dataType();
            restoredKvBuffers.put(layerName, Nd4j.zeros(kvDtype, batch, maxKvLen, kvH, headDim));
        }

        if (allocFailed) {
            for (INDArray buf : restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            return null;
        }

        Map<String, INDArray> recurrentSnapshot = hasRecurrentState ? new LinkedHashMap<>() : null;
        int restoredTokens = prefixBlockPool.restoreBestPrefix(
                bestMatch, promptTokenIds, restoredKvBuffers, allLayerNames, recurrentSnapshot);
        if (restoredTokens <= 0 || (hasRecurrentState && (recurrentSnapshot == null || recurrentSnapshot.isEmpty()))) {
            log.warn("[PrefixCache] restoreBestPrefix returned {} — falling back to full prefill", restoredTokens);
            for (INDArray buf : restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            return null;
        }

        // Sync restored buffers to device
        Nd4j.getExecutioner().commit();
        for (INDArray buf : restoredKvBuffers.values()) {
            if (buf != null && !buf.isEmpty()) buf.syncToDevice();
        }

        log.info("[PrefixCache] restored {} tokens into {} KV buffers (recurrentSnapshot={})",
                restoredTokens, restoredKvBuffers.size(), recurrentSnapshot != null ? "yes" : "no");
        return new PrefixHitContext(restoredTokens, restoredKvBuffers, recurrentSnapshot);
    }

    /**
     * Restore cached prefix blocks from {@link #prefixBlockPool} directly into fixed-buffer chunked
     * {@code staticKvBuffers} (and optional {@code recurrentStateBuffers}) without changing buffer
     * shapes, device addresses, or fixed-chunk prefill plan signatures.
     *
     * @return number of leading prompt tokens restored ({@code 0} when no safe hit is available),
     *         always strictly less than {@code actualPrefillLen} so at least one suffix token runs
     *         through the frozen chunked prefill plan to produce logits.
     */
    private int restorePrefixBlockPoolIntoFixedChunkedBuffers(
            int[] promptTokenIds,
            int actualPrefillLen,
            int prefillSeqLen,
            long maxKvLen,
            ModelIOConfig.KVCacheNames kvInputNames,
            Map<String, INDArray> staticKvBuffers,
            List<ModelIOConfig.RecurrentStatePair> recurrentStates,
            Map<String, INDArray> recurrentStateBuffers) {
        if (prefixBlockPool == null || promptTokenIds == null || actualPrefillLen <= 1) {
            return 0;
        }
        // Leave at least 1 suffix token so the final chunk always computes prefill logits.
        int[] lookupIds = Arrays.copyOf(promptTokenIds, actualPrefillLen - 1);
        boolean hasRecurrent = recurrentStates != null && !recurrentStates.isEmpty();
        KvPrefixBlockPool.BestPrefixMatch bestMatch =
                prefixBlockPool.lookupBestPrefix(lookupIds, hasRecurrent);
        if (!bestMatch.hasMatch()) {
            return 0;
        }
        int matched = bestMatch.getMatchedTokenCount();
        if (matched <= 0 || matched >= actualPrefillLen) {
            return 0;
        }
        long remaining = actualPrefillLen - matched;
        long lastChunkStart = matched + ((remaining - 1L) / prefillSeqLen) * prefillSeqLen;
        if (lastChunkStart + prefillSeqLen > maxKvLen) {
            return 0;
        }
        if (hasRecurrent && !bestMatch.isHasRecurrentSnapshot()) {
            return 0;
        }
        List<String> allLayerNames = new ArrayList<>(kvInputNames.keyNames.size() + kvInputNames.valueNames.size());
        allLayerNames.addAll(kvInputNames.keyNames);
        allLayerNames.addAll(kvInputNames.valueNames);
        int restored = prefixBlockPool.restoreBestPrefix(
                bestMatch,
                lookupIds,
                staticKvBuffers,
                allLayerNames,
                hasRecurrent ? recurrentStateBuffers : null);
        if (restored <= 0 || restored >= actualPrefillLen
                || (hasRecurrent && restored != matched)) {
            if (restored > 0) {
                for (INDArray buf : staticKvBuffers.values()) {
                    if (buf != null && !buf.wasClosed()) buf.assign(0);
                }
                if (hasRecurrent && recurrentStateBuffers != null) {
                    for (INDArray st : recurrentStateBuffers.values()) {
                        if (st != null && !st.wasClosed()) st.assign(0);
                    }
                }
            }
            return 0;
        }
        long restoredRemaining = actualPrefillLen - restored;
        long restoredLastChunkStart = restored + ((restoredRemaining - 1L) / prefillSeqLen) * prefillSeqLen;
        if (restoredLastChunkStart + prefillSeqLen > maxKvLen) {
            for (INDArray buf : staticKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.assign(0);
            }
            if (hasRecurrent && recurrentStateBuffers != null) {
                for (INDArray st : recurrentStateBuffers.values()) {
                    if (st != null && !st.wasClosed()) st.assign(0);
                }
            }
            return 0;
        }
        // Trim any stale KV tail beyond the restored prefix (Strata 4b72a4e105) and scrub
        // stale tail rows in DSA indexer caches (Strata PR #12848) when reusing static buffers.
        int trimmedKvLayers = DsaIndexerCacheRebuilder.trimStaleKvTail(
                staticKvBuffers, allLayerNames, restored, -1);
        DsaIndexerCacheRebuilder.RebuildSummary dsaSummary = hasRecurrent && recurrentStateBuffers != null
                ? DsaIndexerCacheRebuilder.invalidateOrRebuildDsaIndexerCaches(
                        recurrentStateBuffers, null, restored, false)
                : null;
        if (bestMatch.isFromDisk() || trimmedKvLayers > 0) {
            Nd4j.getExecutioner().commit();
            for (INDArray buf : staticKvBuffers.values()) {
                if (buf != null && !buf.isEmpty()) buf.syncToDevice();
            }
            if (hasRecurrent && recurrentStateBuffers != null) {
                for (INDArray st : recurrentStateBuffers.values()) {
                    if (st != null && !st.isEmpty()) st.syncToDevice();
                }
            }
        }
        log.info("[PrefixCache] Restored {} prefix tokens ({}) into fixed-buffer chunked KV (chunkSize={} maxKvLen={} recurrent={} trimmedKvLayers={} dsaTrimmed={})",
                restored, bestMatch.isFromDisk() ? "DISK" : "VRAM", prefillSeqLen, maxKvLen, hasRecurrent,
                trimmedKvLayers, dsaSummary != null ? dsaSummary.getTrimmedTailLayers() : 0);
        return restored;
    }

    /**
     * Run suffix-only prefill for a prefix cache hit, then complete warmup and freeze.
     *
     * <p>Called when a prefix cache lookup found a hit covering tokens 0..M-1 where M =
     * {@code hit.matchedTokenCount}. The caller provides pre-filled static KV buffers for the
     * prefix region; this method fills positions M..P-1 (the suffix) by running the decoder on
     * suffix tokens with position offset M, then proceeds with the warmup decode and plan freeze
     * exactly as in {@link #prefillWarmupAndFreeze}.</p>
     *
     * @param promptTokenIds  full original prompt token IDs (not just the suffix)
     * @param maxNewTokens    decode budget (used to size the KV buffer)
     * @param kvInputNames    KV cache layer names
     * @param startTime       wall-clock start time for TTFT calculation
     * @param hit             the prefix hit context from {@link #attemptPrefixCacheHit}
     * @return an {@link InGraphKvState} ready for native decode, identical in contract to
     *         {@link #prefillWarmupAndFreeze}'s return value
     */
    private InGraphKvState prefillSuffixOnlyAndFreeze(int[] promptTokenIds, int maxNewTokens,
                                                       ModelIOConfig.KVCacheNames kvInputNames,
                                                       long startTime,
                                                       PrefixHitContext hit) {
        int matchedLen = hit.matchedTokenCount;
        int fullLen = promptTokenIds.length;
        int suffixLen = fullLen - matchedLen;

        // If the entire prompt is cached (suffix is empty), skip suffix prefill entirely —
        // the next token is sampled from a decode step on the last cached token's logits.
        // We still need warmup + freeze, so we treat the last cached position as the "prefill" result.
        // For simplicity, if suffixLen == 0, treat it as matchedLen-1 suffix of length 1 (the last token).
        // This is unusual (exact full-prompt hit), but handle gracefully.
        if (suffixLen <= 0) {
            // Fall back to full prefill — the prompt exactly matches a cached prefix (all P tokens).
            // The warmup step will re-sample, but we still save P-1 tokens of prefill time.
            // We do the warmup on just the last token (position P-1) rather than full prefill.
            // Simplest correct approach: just run full prefill (cache hit saves nothing if suffix=0,
            // but this is an edge case; correctness trumps optimization here).
            log.info("[PrefixCache] Exact full-prompt cache hit (suffixLen=0) — using full prefill for warmup correctness");
            for (INDArray buf : hit.restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            return prefillWarmupAndFreeze(promptTokenIds, maxNewTokens, kvInputNames, startTime, null);
        }

        int[] suffixTokenIds = new int[suffixLen];
        System.arraycopy(promptTokenIds, matchedLen, suffixTokenIds, 0, suffixLen);

        // Compute the KV buffer length (same logic as in prefillWarmupAndFreeze)
        int actualPrefillLen = fullLen;  // the full prompt is the "prefill" from the model's perspective
        int prefillSeqLen = fullLen;
        long maxKvLen = prefillSeqLen + maxNewTokens;
        int kvCap = config.getMaxKvCacheLength();
        if (kvCap > 0 && maxKvLen > kvCap) {
            maxKvLen = kvCap;
            maxNewTokens = (int) (maxKvLen - prefillSeqLen);
            if (maxNewTokens < 1) maxNewTokens = 1;
        }
        int numLayers = kvInputNames.keyNames.size();
        SamplingConfig sampling = activeDecodeSampling();
        int eosTokenId = resolveEosTokenId(sampling);
        Set<Integer> stopTokenIds = buildStopTokenIds(eosTokenId);
        DecodePolicy decodePolicy = activeDecodePolicy();
        requireNativeSubstrateAvailable(decodePolicy, sampling);
        Random rng = sampling.getSeed() != null
                ? new Random(sampling.getSeed()) : new Random();

        String inputIdsName  = ioConfig.getInputIdsName() != null ? ioConfig.getInputIdsName() : "input_ids";
        String logitsName    = ioConfig.getLogitsOutputName() != null ? ioConfig.getLogitsOutputName() : "lm_logits";
        String posOffsetName = ioConfig.getPositionOffsetName();
        String cachePosName  = ioConfig.getCachePositionName();
        String causalMaskName = ioConfig.getCausalMaskName();

        List<ModelIOConfig.RecurrentStatePair> recurrentStates =
                ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);

        DataType maskDtype = DataType.FLOAT;
        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
            maskDtype = decoder.getVariable(causalMaskName).dataType();
        }
        boolean elideCausalMask = canElideMaterializedCausalMask(
                decoder, causalMaskName, config, false, false, 1);
        if (elideCausalMask) {
            enableNativeCausalMaskOnDecoder(decoder, causalMaskName);
        }

        // ── SUFFIX PREFILL ─────────────────────────────────────────────────────────────────────────
        // Run the decoder on suffix tokens M..P-1.  Position offset = M so RoPE is correct.
        // The causal mask must allow the suffix to attend to ALL of 0..P-1:
        //   - Lower-left block (0..M-1) is already filled by the cached KV — attention mask = 0 (attend)
        //   - Causal within the suffix: standard lower-triangular
        // Shape: [1, suffixLen, P] where P = fullLen.
        // We represent this as a standard [1,1,suffixLen,P] mask per the model convention.
        // DecoderInputBuilder.buildInGraphCausalMask builds [1,1,seqLen,kvLen] where the rightmost
        // kvLen-seqLen columns are masked. We want kvLen=fullLen, seqLen=suffixLen, but positions
        // within [0..matchedLen-1] must be UN-masked (cached KV present). buildInGraphCausalMask
        // does NOT do this — it masks columns > seqLen-1. We need a custom mask.
        INDArray suffixCausalMask = elideCausalMask
                ? Nd4j.empty(maskDtype)
                : buildSuffixPrefillMask(suffixLen, matchedLen, (int) maxKvLen, maskDtype);

        Map<String, INDArray> suffixInputMap = new HashMap<>();
        suffixInputMap.put(inputIdsName,
                Nd4j.createFromArray(suffixTokenIds).reshape(1, suffixLen).castTo(DataType.INT64));
        if (posOffsetName != null && decoder.hasVariable(posOffsetName)) {
            suffixInputMap.put(posOffsetName, Nd4j.scalar(DataType.INT64, (long) matchedLen));
        }
        if (cachePosName != null && decoder.hasVariable(cachePosName)) {
            suffixInputMap.put(cachePosName, Nd4j.scalar(DataType.INT64, (long) matchedLen));
        }
        if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)) {
            suffixInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, Nd4j.scalar(DataType.INT64, (long) suffixLen));
        }
        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
            suffixInputMap.put(causalMaskName, suffixCausalMask);
        }

        // Feed ALREADY-FILLED KV buffers (not empty sentinels) so the attention op can attend to
        // cached prefix positions.  The in-graph scatter will write the suffix K/V at positions
        // matchedLen..fullLen-1 in place.
        for (String keyName : kvInputNames.keyNames) {
            INDArray buf = hit.restoredKvBuffers.get(keyName);
            if (buf != null && decoder.hasVariable(keyName)) suffixInputMap.put(keyName, buf);
        }
        for (String valName : kvInputNames.valueNames) {
            INDArray buf = hit.restoredKvBuffers.get(valName);
            if (buf != null && decoder.hasVariable(valName)) suffixInputMap.put(valName, buf);
        }

        // Recurrent state: use snapshot for exact-boundary hits, zeros otherwise.
        Map<String, INDArray> recurrentStateBuffers = new LinkedHashMap<>();
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (!decoder.hasVariable(pair.inputName)) continue;
            INDArray initState = null;
            if (hit.recurrentSnapshot != null) {
                INDArray snap = hit.recurrentSnapshot.get(pair.inputName);
                if (snap != null) {
                    initState = snap.dup();
                }
            }
            if (initState == null) {
                DataType dt = decoder.getVariable(pair.inputName).dataType();
                long[] stateShape = requireRecurrentStateShape(decoder, pair);
                initState = Nd4j.zeros(dt, stateShape);
            }
            if (initState != null) {
                suffixInputMap.put(pair.inputName, initState);
                recurrentStateBuffers.put(pair.inputName, initState);
            }
        }

        // Request outputs: logits + per-layer KV outputs (at suffix positions) + recurrent state
        List<String> suffixOutputNames = new ArrayList<>();
        suffixOutputNames.add(logitsName);
        for (int i = 0; i < numLayers; i++) {
            int layerIdx = extractLayerIndex(kvInputNames.keyNames.get(i));
            suffixOutputNames.add("k_rope_" + layerIdx);
            suffixOutputNames.add("v_heads_" + layerIdx);
        }
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (!isInPlaceQsaKeyCache(decoder, pair)) {
                suffixOutputNames.add(pair.outputName);
            }
        }

        log.info("[PrefixCache] Suffix prefill: suffixLen={} matchedLen={} maxKvLen={} inputs={}",
                suffixLen, matchedLen, maxKvLen, suffixInputMap.keySet());

        Map<String, INDArray> suffixOutputs;
        try {
            putRecurrentCommitFlag(suffixInputMap);
            suffixOutputs = decoder.output(suffixInputMap, suffixOutputNames.toArray(new String[0]));
        } catch (Exception e) {
            log.error("[PrefixCache] Suffix prefill failed — falling back to full prefill", e);
            // Clean up and fall back
            for (INDArray v : suffixInputMap.values()) { if (v != null && !v.wasClosed()) v.close(); }
            for (INDArray buf : hit.restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            suffixCausalMask.close();
            return prefillWarmupAndFreeze(promptTokenIds, maxNewTokens, kvInputNames, startTime, null);
        }

        // All per-layer suffix K/V outputs are REQUIRED before we mutate any state. A missing
        // layer would leave zeros in that layer's KV region past matchedLen and silently corrupt
        // attention (the zeroed-KV garbage-decode failure class) — abort the suffix path and
        // recompute the full prefill instead.
        List<String> missingSuffixKv = new ArrayList<>();
        for (int i = 0; i < numLayers; i++) {
            int layerIdx = extractLayerIndex(kvInputNames.keyNames.get(i));
            if (suffixOutputs.get("k_rope_" + layerIdx) == null) missingSuffixKv.add("k_rope_" + layerIdx);
            if (suffixOutputs.get("v_heads_" + layerIdx) == null) missingSuffixKv.add("v_heads_" + layerIdx);
        }
        if (!missingSuffixKv.isEmpty()) {
            log.warn("[PrefixCache] Suffix prefill missing required K/V outputs {} — model output naming "
                    + "does not match k_rope_N/v_heads_N; falling back to full prefill", missingSuffixKv);
            for (INDArray v : suffixInputMap.values()) { if (v != null && !v.wasClosed()) v.close(); }
            for (INDArray out : suffixOutputs.values()) { if (out != null && !out.wasClosed()) out.close(); }
            for (INDArray buf : hit.restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            suffixCausalMask.close();
            return prefillWarmupAndFreeze(promptTokenIds, maxNewTokens, kvInputNames, startTime, null);
        }

        // ── Sample first token from suffix prefill logits ────────────────────────────────────────────
        INDArray prefillLogits = suffixOutputs.get(logitsName);
        if (prefillLogits == null) {
            log.warn("[PrefixCache] Suffix prefill logits not found — falling back to full prefill");
            for (INDArray v : suffixInputMap.values()) { if (v != null && !v.wasClosed()) v.close(); }
            for (INDArray buf : hit.restoredKvBuffers.values()) {
                if (buf != null && !buf.wasClosed()) buf.close();
            }
            suffixCausalMask.close();
            return prefillWarmupAndFreeze(promptTokenIds, maxNewTokens, kvInputNames, startTime, null);
        }
        // The target's logits vocabulary: the draft model's logits must share it (checked when it is prepared).
        final long targetVocabSize = prefillLogits.size(prefillLogits.rank() - 1);
        // Last position in suffix logits corresponds to the last prompt token (index suffixLen-1)
        int logitsSamplePos = suffixLen - 1;
        List<Integer> generatedSoFar = new ArrayList<>();
        int firstTokenId = sampleToken(prefillLogits, logitsSamplePos, sampling, generatedSoFar, rng,
                stopFloor(sampling, 0, stopTokenIds));
        generatedSoFar.add(firstTokenId);
        prefillLogits.close();

        long firstTokenMs = System.currentTimeMillis() - startTime;
        log.info("[PrefixCache] Suffix prefill complete: firstToken={} ({}ms TTFT — prefix was {} tokens)",
                firstTokenId, firstTokenMs, matchedLen);

        // ── Populate static KV buffers with suffix K/V at positions matchedLen..fullLen-1 ─────────
        // The restored buffers already have prefix data at 0..matchedLen-1.
        // The suffix prefill ran the attention ops against those restored buffers AND wrote the
        // suffix K/V into the same buffers in place (since we passed the restored buffers as inputs).
        // However, the model outputs k_rope_N / v_heads_N are the suffix K/V values — we must write
        // them into the static buffers at the correct positions.
        Map<String, INDArray> staticKvBuffers = hit.restoredKvBuffers;
        for (int i = 0; i < numLayers; i++) {
            int layerIdx = extractLayerIndex(kvInputNames.keyNames.get(i));
            INDArray kSuffix = suffixOutputs.get("k_rope_" + layerIdx);
            INDArray vSuffix = suffixOutputs.get("v_heads_" + layerIdx);
            if (kSuffix == null || vSuffix == null) {
                // Unreachable: the pre-scan above already falls back to full prefill on any
                // missing layer output. Continuing here would leave zeroed KV — hard-fail.
                throw new IllegalStateException("[PrefixCache] Suffix K/V for layer " + layerIdx
                        + " missing after pre-scan — invariant violation");
            }
            // kSuffix shape: [1, suffixLen, kvH, headDim]
            // Write into the static buffer at positions matchedLen..matchedLen+suffixLen-1
            String keyName = kvInputNames.keyNames.get(i);
            String valName = kvInputNames.valueNames.get(i);
            INDArray keyBuf = staticKvBuffers.get(keyName);
            INDArray valBuf = staticKvBuffers.get(valName);
            if (keyBuf == null) {
                // Allocate if not present (shouldn't happen given pre-allocation above)
                long[] bufShape = {1, maxKvLen, kSuffix.shape()[2], kSuffix.shape()[3]};
                DataType keyDtype = decoder.getVariable(keyName).dataType();
                keyBuf = Nd4j.zeros(keyDtype != null && keyDtype != DataType.UNKNOWN
                        ? keyDtype : kSuffix.dataType(), bufShape);
                staticKvBuffers.put(keyName, keyBuf);
            }
            if (valBuf == null) {
                long[] bufShape = {1, maxKvLen, vSuffix.shape()[2], vSuffix.shape()[3]};
                DataType valDtype = decoder.getVariable(valName).dataType();
                valBuf = Nd4j.zeros(valDtype != null && valDtype != DataType.UNKNOWN
                        ? valDtype : vSuffix.dataType(), bufShape);
                staticKvBuffers.put(valName, valBuf);
            }
            keyBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(matchedLen, matchedLen + suffixLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(kSuffix);
            valBuf.get(NDArrayIndex.all(), NDArrayIndex.interval(matchedLen, matchedLen + suffixLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).assign(vSuffix);
            kSuffix.close();
            vSuffix.close();
        }

        // Update recurrent state buffers from suffix outputs
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            INDArray updated = suffixOutputs.get(pair.outputName);
            if (updated != null) {
                INDArray buf = recurrentStateBuffers.get(pair.inputName);
                if (buf != null) {
                    buf.assign(updated);
                } else {
                    recurrentStateBuffers.put(pair.inputName, updated.dup());
                }
                updated.close();
            }
        }

        // Close suffix input scalars (not the KV buffers which are now staticKvBuffers)
        closeSuffixInputScalars(suffixInputMap, kvInputNames, recurrentStateBuffers);
        suffixCausalMask.close();

        // Handle EOS on first token
        if (stopTokenIds.contains(firstTokenId) || matchesConfiguredStopSequence(generatedSoFar)) {
            for (INDArray buf : staticKvBuffers.values()) { if (buf != null && !buf.wasClosed()) buf.close(); }
            for (INDArray buf : recurrentStateBuffers.values()) { if (buf != null && !buf.wasClosed()) buf.close(); }
            List<Integer> tokens = new ArrayList<>();
            tokens.add(firstTokenId);
            InGraphKvState terminal = new InGraphKvState();
            terminal.terminalResult = buildResult(tokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs);
            terminal.generatedSoFar = tokens;
            terminal.eosReached = true;
            terminal.closed = true;
            terminal.actualPrefillLen = actualPrefillLen;
            terminal.promptTokenCount = prefillSeqLen;
            terminal.maxKvLen = maxKvLen;
            return terminal;
        }

        // ── Store the completed prefill in the prefix cache ────────────────────────────────────────
        // We store the FULL prompt (not just suffix) so future requests with longer shared prefixes
        // can get a bigger hit. For non-recurrent models, defer the KV copy/disk snapshot until after
        // decode finishes (matching startSession()) so D2D/D2H copies and commit() never delay TTFT
        // or contend with decode bandwidth (decode only appends at >= actualPrefillLen).
        boolean deferSuffixPrefixStore = recurrentStates.isEmpty();
        if (!deferSuffixPrefixStore) {
            storePrefillInPrefixCache(promptTokenIds, actualPrefillLen, staticKvBuffers,
                    kvInputNames, recurrentStateBuffers, recurrentStates);
        }

        // ── Warmup decode step (STEP 3 of prefillWarmupAndFreeze) ────────────────────────────────
        // Use cachePosition = actualPrefillLen (the slot for the first decode token).
        int firstDecodePos = actualPrefillLen;
        INDArray decodeInputIds = Nd4j.createFromArray(new int[]{firstTokenId})
                .reshape(1, 1).castTo(DataType.INT64);
        INDArray decodeCausalMask = null;
        if (causalMaskName != null && decoder.hasVariable(causalMaskName)) {
            decodeCausalMask = elideCausalMask
                    ? Nd4j.empty(maskDtype)
                    : DecoderInputBuilder.buildInGraphDecodeMask(firstDecodePos, maxKvLen, maskDtype);
        }
        INDArray decodePositionOffset = null;
        if (posOffsetName != null && decoder.hasVariable(posOffsetName)) {
            decodePositionOffset = Nd4j.scalar(DataType.INT64, firstDecodePos);
        }
        INDArray decodeCachePosition = null;
        if (cachePosName != null && decoder.hasVariable(cachePosName)) {
            decodeCachePosition = Nd4j.scalar(DataType.INT64, firstDecodePos);
        }
        INDArray decodeActualSequenceLength = null;
        if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)) {
            decodeActualSequenceLength = Nd4j.scalar(DataType.INT64, 1L);
        }

        Map<String, INDArray> decodeInputMap = new HashMap<>();
        decodeInputMap.put(inputIdsName, decodeInputIds);
        if (decodeCausalMask != null) decodeInputMap.put(causalMaskName, decodeCausalMask);
        if (decodePositionOffset != null) decodeInputMap.put(posOffsetName, decodePositionOffset);
        if (decodeCachePosition != null) decodeInputMap.put(cachePosName, decodeCachePosition);
        if (decodeActualSequenceLength != null) decodeInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, decodeActualSequenceLength);
        for (Map.Entry<String, INDArray> e : staticKvBuffers.entrySet()) {
            if (decoder.hasVariable(e.getKey())) decodeInputMap.put(e.getKey(), e.getValue());
        }
        for (Map.Entry<String, INDArray> e : recurrentStateBuffers.entrySet()) {
            if (decoder.hasVariable(e.getKey())) decodeInputMap.put(e.getKey(), e.getValue());
        }

        List<String> decodeOutputNames = new ArrayList<>();
        decodeOutputNames.add(logitsName);
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (!isInPlaceQsaKeyCache(decoder, pair)) {
                decodeOutputNames.add(pair.outputName);
            }
        }
        // Packet 04: same checkpoint-request requirement as the main warmup path -
        // the suffix warmup freezes this plan, and attachPrefixSelect resolves the
        // prefix indices against its requested outputs.
        InGraphKvState.PrefixSelectMode requestedPrefixMode = effectivePrefixSelectMode(decoder, recurrentStates);
        if (requestedPrefixMode != InGraphKvState.PrefixSelectMode.OFF) {
            for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
                if (pair.isQsaKeyCache()) {
                    continue;
                }
                String prefixName = pair.prefixOutputName();
                if (prefixName == null || !decoder.hasVariable(prefixName)) {
                    throw new IllegalStateException(
                            "nd4j.mtp.prefixSelect=" + requestedPrefixMode
                            + " requires the checkpoint output " + prefixName + " for " + pair);
                }
                if (!decodeOutputNames.contains(prefixName)) {
                    decodeOutputNames.add(prefixName);
                }
            }
        }

        Map<String, INDArray> decodeOutputs;
        try {
            putRecurrentCommitFlag(decodeInputMap);
            decodeOutputs = decoder.output(decodeInputMap, decodeOutputNames.toArray(new String[0]));
        } catch (Exception e) {
            log.error("[PrefixCache] Warmup decode failed after suffix prefill", e);
            throw new RuntimeException("Warmup decode failed after prefix-cache suffix prefill", e);
        }

        INDArray decodeLogits = decodeOutputs.get(logitsName);
        int secondTokenId = sampleToken(decodeLogits, 0, sampling, generatedSoFar, rng,
                stopFloor(sampling, generatedSoFar.size(), stopTokenIds));
        generatedSoFar.add(secondTokenId);
        decodeLogits.close();

        // Update recurrent state with warmup decode output
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            INDArray updated = decodeOutputs.get(pair.outputName);
            if (updated != null) {
                INDArray buf = recurrentStateBuffers.get(pair.inputName);
                if (buf != null) buf.assign(updated);
                updated.close();
            }
        }
        // The prefix checkpoint outputs are copies this method owns too. The max-allocation
        // call below matches only KV output names, which this warmup does not request.
        closePrefillOutputs(decodeOutputs, logitsName);

        // ── Freeze plan (STEP 4) — same as in prefillWarmupAndFreeze ────────────────────────────
        InferenceSession session = decoder.getOrCreateSession();
        DynamicShapePlanExecutor executor = session != null ? session.getDynamicShapePlanExecutor() : null;
        if (executor != null) this.activeDecoderExecutor = executor;
        Pointer planHandle = executor != null ? executor.getNativePlanHandle() : null;

        if (planHandle == null || planHandle.isNull()) {
            log.warn("[PrefixCache] Native plan handle not available after suffix prefill warmup");
            decodeInputIds.close();
            if (decodeCausalMask != null) decodeCausalMask.close();
            if (decodePositionOffset != null) decodePositionOffset.close();
            if (decodeCachePosition != null) decodeCachePosition.close();
            if (decodeActualSequenceLength != null) decodeActualSequenceLength.close();
            for (INDArray kv : staticKvBuffers.values()) kv.close();
            for (INDArray rs : recurrentStateBuffers.values()) rs.close();
            List<Integer> tokens = new ArrayList<>();
            tokens.add(firstTokenId);
            if (!stopTokenIds.contains(firstTokenId)
                    && !matchesConfiguredStopSequence(tokens)) tokens.add(secondTokenId);
            InGraphKvState terminal = new InGraphKvState();
            terminal.terminalResult = buildResult(tokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs);
            terminal.generatedSoFar = tokens;
            terminal.closed = true;
            terminal.actualPrefillLen = actualPrefillLen;
            terminal.promptTokenCount = prefillSeqLen;
            terminal.maxKvLen = maxKvLen;
            return terminal;
        }

        if (executor.getCurrentPlan() != null) {
            executor.setMaxKvCacheLength((int) maxKvLen);
            // Prefix-cache suffix warmup requests only logits/recurrent outputs; no KV output
            // slots are present in decodeOutputs to max-allocate on this plan.
            executor.configureMaxAllocationForKvCache(decodeOutputs);
            boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (!forcedSlotBySlot) {
                executor.setShapesFrozen(true);
                log.info("[PrefixCache] Shapes frozen after suffix prefill warmup (planPhase={} pointersStable={})",
                        executor.getPlanPhase(), executor.arePointersStable());
            }
        }

        // Build InGraphKvState (mirrors the tail of prefillWarmupAndFreeze)
        int inputIdsExtIdx = resolveExtInputIdx(executor, inputIdsName);
        int causalMaskExtIdx = (!elideCausalMask && causalMaskName != null)
                ? resolveExtInputIdx(executor, causalMaskName) : -1;
        int posOffsetExtIdx = posOffsetName != null ? resolveExtInputIdx(executor, posOffsetName) : -1;
        int cachePosExtIdx = cachePosName != null ? resolveExtInputIdx(executor, cachePosName) : -1;
        int actualSeqLenExtIdx = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME)
                ? resolveExtInputIdx(executor, ACTUAL_SEQUENCE_LENGTH_NAME) : -1;
        int logitsOutputIdx = resolveOutputIdx(executor, logitsName);
        int numKvPairs = numLayers;
        int[] kvInputExtIndices = new int[2 * numKvPairs];
        int ki = 0;
        for (String keyName : kvInputNames.keyNames) kvInputExtIndices[ki++] = resolveExtInputIdx(executor, keyName);
        for (String valName : kvInputNames.valueNames) kvInputExtIndices[ki++] = resolveExtInputIdx(executor, valName);

        List<Integer> gdnExtList = new ArrayList<>(), gdnOutList = new ArrayList<>();
        List<Integer> convExtList = new ArrayList<>(), convOutList = new ArrayList<>();
        // Packet 03: restore the ORDINARY recurrent feedback index population. This
        // runs regardless of prefix mode - OFF mode still needs per-step recurrent
        // feedback - and only the ordinary state handoff participates. The
        // checkpoint outputs are excluded upstream by findRecurrentStatePairs
        // (isPrefixCaptureOutput); prefix resolution (attachPrefixSelect) is a
        // separate concern and never contributes to these lists.
        resolveRecurrentFeedbackIndices(decoder, executor, recurrentStates,
                gdnExtList, gdnOutList, convExtList, convOutList);

        Pointer contextHandle = executor.getCachedOpContext();
        // Packet 02: same native plan identity capture as the main warmup path - the
        // suffix warmup executes the full output request and freezes that plan.
        DynamicShapePlan targetPlan = executor.getCurrentPlan();
        int numPlanExternalInputs = targetPlan != null
                ? targetPlan.getExternalInputKeys().length : 0;
        List<String> nativeTargetOutputs = targetPlan != null
                ? new ArrayList<>(targetPlan.getRequestedOutputs()) : new ArrayList<>();
        String[] nativeTargetInputKeys = targetPlan != null
                ? targetPlan.getExternalInputKeys().clone() : new String[0];
        int numPlanOutputs = nativeTargetOutputs.size();

        // Build a fresh prefillInputMap (the suffix-prefill path didn't use a retained one)
        Map<String, INDArray> prefillInputMap = new HashMap<>();
        prefillInputMap.put(inputIdsName,
                Nd4j.createFromArray(promptTokenIds).reshape(1, fullLen).castTo(DataType.INT64));
        if (posOffsetName != null && decoder.hasVariable(posOffsetName))
            prefillInputMap.put(posOffsetName, Nd4j.scalar(DataType.INT64, 0L));
        if (cachePosName != null && decoder.hasVariable(cachePosName))
            prefillInputMap.put(cachePosName, Nd4j.scalar(DataType.INT64, 0L));
        if (decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME))
            prefillInputMap.put(ACTUAL_SEQUENCE_LENGTH_NAME, Nd4j.scalar(DataType.INT64, (long) actualPrefillLen));
        if (causalMaskName != null && decoder.hasVariable(causalMaskName))
            prefillInputMap.put(causalMaskName, elideCausalMask
                    ? Nd4j.empty(maskDtype)
                    : DecoderInputBuilder.buildInGraphCausalMask(fullLen, (int) maxKvLen, maskDtype));
        for (String keyName : kvInputNames.keyNames) {
            if (decoder.hasVariable(keyName))
                prefillInputMap.put(keyName, Nd4j.empty(decoder.getVariable(keyName).dataType()));
        }
        for (String valName : kvInputNames.valueNames) {
            if (decoder.hasVariable(valName))
                prefillInputMap.put(valName, Nd4j.empty(decoder.getVariable(valName).dataType()));
        }
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (decoder.hasVariable(pair.inputName)) {
                DataType dt = decoder.getVariable(pair.inputName).dataType();
                long[] sh = requireRecurrentStateShape(decoder, pair);
                prefillInputMap.put(pair.inputName, Nd4j.zeros(dt, sh));
            }
        }

        InGraphKvState state = new InGraphKvState();
        state.staticKvBuffers = staticKvBuffers;
        state.recurrentStateBuffers = recurrentStateBuffers;
        state.quantizedKvBuffers = null;
        state.kvQuantFormat = 0;
        state.decodeInputIds = decodeInputIds;
        state.decodeCausalMask = decodeCausalMask;
        state.decodePositionOffset = decodePositionOffset;
        state.decodeCachePosition = decodeCachePosition;
        state.decodeActualSequenceLength = decodeActualSequenceLength;
        state.executor = executor;
        state.planHandle = planHandle;
        state.contextHandle = contextHandle;
        state.inputIdsExtIdx = inputIdsExtIdx;
        state.causalMaskExtIdx = causalMaskExtIdx;
        state.posOffsetExtIdx = posOffsetExtIdx;
        state.cachePosExtIdx = cachePosExtIdx;
        state.actualSeqLenExtIdx = actualSeqLenExtIdx;
        state.pleNgramExtIdx = decoder.hasVariable(PleNgramHasher.PLE_NGRAM_IDS_INPUT)
                ? resolveExtInputIdx(executor, PleNgramHasher.PLE_NGRAM_IDS_INPUT) : -1;
        state.logitsOutputIdx = logitsOutputIdx;
        state.embeddingsExtIdx = -1;
        state.maskExtIdx = -1;
        state.posIdsExtIdx = -1;
        state.kvInputExtIndices = kvInputExtIndices;
        state.kvOutputIndices = new int[0];
        state.gdnStateExtIndices = gdnExtList.stream().mapToInt(Integer::intValue).toArray();
        state.gdnStateOutputIndices = gdnOutList.stream().mapToInt(Integer::intValue).toArray();
        state.convStateExtIndices = convExtList.stream().mapToInt(Integer::intValue).toArray();
        state.convStateOutputIndices = convOutList.stream().mapToInt(Integer::intValue).toArray();
        state.numPlanExternalInputs = numPlanExternalInputs;
        state.numPlanOutputs = numPlanOutputs;
        state.nativeTargetOutputNames = nativeTargetOutputs;
        state.nativeTargetInputKeys = nativeTargetInputKeys;
        state.numKvPairs = numKvPairs;
        state.kvInputNames = kvInputNames;
        state.recurrentStates = recurrentStates;
        state.decodeOutputNames = decodeOutputNames;
        state.cachePosition = firstDecodePos + 1;
        state.lastGeneratedToken = secondTokenId;
        state.generatedSoFar = generatedSoFar;
        state.rng = rng;
        state.sampling = sampling;
        state.stopTokenIds = stopTokenIds;
        state.eosTokenId = eosTokenId;
        state.maxKvLen = maxKvLen;
        state.actualPrefillLen = actualPrefillLen;
        state.prefillSeqLen = prefillSeqLen;
        state.promptTokenCount = prefillSeqLen;
        state.maskDtype = maskDtype;
        state.rotatingSlotMap = null;   // prefix cache + rotating KV is rejected at config creation time
        state.inputIdsName = inputIdsName;
        state.logitsName = logitsName;
        state.causalMaskName = causalMaskName;
        state.posOffsetName = posOffsetName;
        state.cachePosName = cachePosName;
        state.actualSeqLenName = decoder.hasVariable(ACTUAL_SEQUENCE_LENGTH_NAME) ? ACTUAL_SEQUENCE_LENGTH_NAME : null;
        state.prefillInputMap = prefillInputMap;
        state.eosReached = false;
        state.cancelRequested = false;
        state.terminalResult = null;
        state.closed = false;
        if (deferSuffixPrefixStore && prefixBlockPool != null) {
            state.deferredPrefixCachePromptIds = Arrays.copyOf(promptTokenIds, actualPrefillLen);
            state.deferredPrefixCachePrefillLen = actualPrefillLen;
        }
        // Draft-model drafter (see prefillWarmupAndFreeze): the draft prefills the whole prompt through its own
        // plan, so a prefix-cache hit on the target changes nothing for it.
        if (usesNativeDraft(decodePolicy)) {
            try {
                state.draftModel = DraftModelState.prepare(
                        draftDecoder, null, promptTokenIds, prefillSeqLen, maxKvLen, firstTokenId, targetVocabSize);
            } catch (RuntimeException | Error draftFailure) {
                state.close();
                throw draftFailure;
            }
        }
        // Accepted-prefix state selection: resolve the mode and the deterministic
        // checkpoint-output binding. Explicit shadow/select with an incomplete
        // binding is a preparation error, not a silent OFF.
        state.prefixSelectMode = attachPrefixSelect(state, decoder, recurrentStates, executor);
        return state;
    }

    /**
     * Build a causal mask for suffix-only prefill of tokens at positions [matchedLen..matchedLen+suffixLen-1].
     *
     * <p>Shape: {@code [1, 1, suffixLen, maxKvLen]}.
     * - Columns 0..matchedLen-1: all 0.0 (prefix KV is present — attend freely)
     * - Columns matchedLen..matchedLen+suffixLen-1: standard lower-triangular causal within suffix
     * - Columns matchedLen+suffixLen..maxKvLen-1: masked (-1e9)
     */
    private static INDArray buildSuffixPrefillMask(int suffixLen, int matchedLen, int maxKvLen, DataType dtype) {
        float maskVal = (dtype == DataType.HALF || dtype == DataType.FLOAT16) ? -65504.0f : -1e9f;
        float[] data = new float[suffixLen * maxKvLen];
        // Default: all masked
        Arrays.fill(data, maskVal);
        for (int row = 0; row < suffixLen; row++) {
            int absPos = matchedLen + row;   // absolute position of this suffix token
            // Attend to all prefix positions (0..matchedLen-1)
            for (int col = 0; col < matchedLen; col++) {
                data[row * maxKvLen + col] = 0.0f;
            }
            // Causal within suffix: attend to suffix tokens at positions <= absPos
            for (int col = matchedLen; col <= absPos && col < maxKvLen; col++) {
                data[row * maxKvLen + col] = 0.0f;
            }
        }
        INDArray mask = Nd4j.create(data, new long[]{1, 1, suffixLen, maxKvLen}, 'c');
        if (dtype != DataType.FLOAT) {
            INDArray cast = mask.castTo(dtype);
            mask.close();
            return cast;
        }
        return mask;
    }

    /**
     * Close suffix-prefill input scalars without closing the KV buffers or recurrent state buffers
     * that are now owned by the InGraphKvState.
     */
    private static void closeSuffixInputScalars(Map<String, INDArray> inputMap,
                                                 ModelIOConfig.KVCacheNames kvInputNames,
                                                 Map<String, INDArray> recurrentStateBuffers) {
        // By identity: a value set would run the native HashCode op over every state buffer (throwing on a closed one)
        // and keep alive any input whose values equal a state buffer's.
        Set<INDArray> keepAlive = Collections.newSetFromMap(new IdentityHashMap<>());
        // KV buffers are now owned by static KV state — do NOT close
        // Recurrent state inputs were moved to recurrentStateBuffers — do NOT close
        if (recurrentStateBuffers != null) keepAlive.addAll(recurrentStateBuffers.values());

        Set<String> kvKeys = new HashSet<>();
        if (kvInputNames != null) {
            kvKeys.addAll(kvInputNames.keyNames);
            kvKeys.addAll(kvInputNames.valueNames);
        }

        for (Map.Entry<String, INDArray> e : inputMap.entrySet()) {
            if (kvKeys.contains(e.getKey())) continue;   // KV buffer — skip
            INDArray v = e.getValue();
            if (v != null && keepAlive.contains(v)) continue;
            if (v != null && !v.wasClosed()) {
                try { v.close(); } catch (Exception ignore) {}
            }
        }
    }

    /**
     * Store completed prefill KV data into the cross-request prefix block pool.
     *
     * <p>Called after a successful prefill (both full and suffix paths) when
     * {@code prefixBlockPool != null}. Extracts block-aligned slices from the static KV
     * buffers and registers them in the radix trie for future prefix lookups.</p>
     */
    private void storePrefillInPrefixCache(int[] promptTokenIds, int prefillLen,
                                            Map<String, INDArray> staticKvBuffers,
                                            ModelIOConfig.KVCacheNames kvInputNames,
                                            Map<String, INDArray> recurrentStateBuffers,
                                            List<ModelIOConfig.RecurrentStatePair> recurrentStates) {
        if (prefixBlockPool == null) return;
        List<String> allLayerNames = new ArrayList<>();
        allLayerNames.addAll(kvInputNames.keyNames);
        allLayerNames.addAll(kvInputNames.valueNames);
        // Build recurrent snapshot map (input-name → state INDArray)
        Map<String, INDArray> recurrentSnapshot = null;
        if (recurrentStates != null && !recurrentStates.isEmpty() && recurrentStateBuffers != null) {
            recurrentSnapshot = new LinkedHashMap<>(recurrentStateBuffers);
        }
        prefixBlockPool.storeCompletedPrefill(
                promptTokenIds, prefillLen, staticKvBuffers, allLayerNames, recurrentSnapshot);
    }

    private void flushDeferredPrefixCacheStore(InGraphKvState state, ModelIOConfig.KVCacheNames kvInputNames) {
        if (prefixBlockPool == null || state == null || state.deferredPrefixCachePromptIds == null
                || state.staticKvBuffers == null || state.closed) {
            return;
        }
        int[] deferredIds = state.deferredPrefixCachePromptIds;
        int deferredLen = state.deferredPrefixCachePrefillLen;
        state.deferredPrefixCachePromptIds = null;
        state.deferredPrefixCachePrefillLen = 0;
        storePrefillInPrefixCache(deferredIds, deferredLen, state.staticKvBuffers,
                kvInputNames, state.recurrentStateBuffers, Collections.emptyList());
    }

    /**
     * One-shot in-graph-KV generation: prefill + warmup + freeze, then run the native decode loop
     * once and free everything. Behaviorally identical to the pre-refactor implementation.
     * For resumable ("continue generation") decoding, use {@link #startSession(String, int)}.
     */
    private GenerationResult generateSimpleWithInGraphKvCache(int[] promptTokenIds, int maxNewTokens,
                                                              ModelIOConfig.KVCacheNames kvInputNames) {
        long startTime = System.currentTimeMillis();
        if (activeSession.get() != null) {
            throw new IllegalStateException(
                    "A GenerationSession is active on this pipeline; close it before calling generate(). "
                    + "While a session is open, decode through the session's generate()/continueGeneration().");
        }

        // SHAPE-SIGNATURE GUARD (hoisted ABOVE the prefix-cache block): reuse is only sound when the
        // retained plan matches the incoming request. Both requests here are FIXED-BUFFER, so the
        // plan's prefill dimension is always maxPrefill — the signature reduces to equal maxKvLen.
        // This must run BEFORE attemptPrefixCacheHit: on GDN models a partial-boundary prefix hit
        // falls back to a full prefill internally and previously CLOSED the built state without
        // retaining it, so cachedFixedBufferState stayed null forever and every generate was a cold
        // ~15.7GB prefill (the slot-410 capacity wall). When signatures match we reuse in place;
        // the native plan cache's LRU + real-bytes budget plus error-path reclamation handle any
        // residual accumulation the old unconditional teardown guarded against.
        boolean fixedBuffers = config.getMaxPrefillLength() > 0;
        InGraphKvState reuse = null;
        if (fixedBuffers && cachedFixedBufferState != null) {
            // Expected envelope via the SHARED resolver (same contract as startSession's reuse
            // at ~4840): when maxKvCacheLength is configured the physical plan shape is the FULL
            // configured envelope regardless of this call's maxNewTokens. The earlier inline
            // min(prompt+maxNewTokens, cap) computed a smaller number than any retained state
            // could ever carry (r35: expected ~4700 vs actual 8192) and reuse never fired.
            // The window is the one the sizing freezes for this request: the policy's, widened to
            // a wider retained plan's. Resolved before the cache is taken so a policy error leaves
            // the retained state cached rather than orphaned.
            DecodePolicy requestPolicy = activeDecodePolicy();
            InGraphKvState candidate = cachedFixedBufferState;
            cachedFixedBufferState = null;
            long expectedMaxKv = resolveFixedBufferMaxKvLen(
                    config, maxNewTokens, frozenDecodeWindow(requestPolicy, candidate));
            int expectedPrefillSeqLen = expectedFixedBufferPrefillSeqLen(
                    kvInputNames, requestPolicy, expectedMaxKv, promptTokenIds.length);
            boolean signatureMatches = !candidate.closed
                    && candidate.prefillSeqLen == expectedPrefillSeqLen
                    && candidate.maxKvLen == expectedMaxKv;
            if (signatureMatches) {
                // Retained state transfers into this generate: same plan, same buffers,
                // STEP 1 re-prefills in place. Do NOT close it — prefillWarmupAndFreeze
                // treats a non-null reuseState as keep-plan/re-bind.
                reuse = candidate;
                log.info("[Lifecycle] Fixed-buffer shape signature matches (prefillLen={}, maxKvLen={}) — reusing frozen prefill plan in place",
                        reuse.prefillSeqLen, reuse.maxKvLen);
            } else {
                // Mismatch (or already-closed candidate): flush any deferred prefix snapshot before
                // closing and tearing down so the prior conversation's blocks persist for future reuse.
                try {
                    flushDeferredPrefixCacheStore(candidate, candidate.kvInputNames != null ? candidate.kvInputNames : kvInputNames);
                } catch (Exception e) {
                    log.warn("[KvPrefixBlockPool] deferred store on shape-mismatch teardown failed: {}", e.getMessage());
                }
                candidate.close();
                // Best-effort teardown: resetSession and the plan-cache clear reclaim the
                // previous generation's plan. A failure here (session buffers already
                // released, degraded stream) must not abort this generate — the fresh
                // prefill below builds a replacement plan either way.
                try {
                    decoder.resetSession();
                } catch (Exception resetFailure) {
                    log.warn("[Lifecycle] one-shot teardown resetSession failed: {}", resetFailure.getMessage());
                }
                try {
                    decoder.clearDynamicShapePlanCache();
                } catch (Exception clearFailure) {
                    log.warn("[Lifecycle] one-shot teardown clearDynamicShapePlanCache failed: {}",
                            clearFailure.getMessage());
                }
                SameDiffMemoryUtils.trimAllDevicePools();
            }
        }

        // ── Prefix cache lookup ──────────────────────────────────────────────────────────────────
        // Variable-shape suffix prefill (prefillSuffixOnlyAndFreeze) runs unpadded [1, suffixLen]
        // and maxKvLen = fullLen + maxNewTokens, which shatters fixed-buffer plans and poisons
        // cachedFixedBufferState on subsequent turns. In fixed-buffer mode, prefillWarmupAndFreeze
        // restores prefixBlockPool blocks directly into the fixed [1, maxKvLen] KV buffers and runs
        // only the suffix chunks on the frozen [1, prefillChunkSize] plan.
        if (!fixedBuffers && prefixBlockPool != null && reuse == null) {
            // A prefix-cache hit builds a fresh suffix-prefill (or GDN-fallback full prefill) with its
            // own executor freeze. Skipped entirely when the shape signature matched above — the
            // retained state IS the better reuse (same plan, zero re-warm).
            // Discover recurrent state pairs for the GDN guard in attemptPrefixCacheHit
            List<ModelIOConfig.RecurrentStatePair> recurrentStates =
                    ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
            // Rough maxKvLen estimate for buffer allocation (will be refined in the suffix path)
            long roughMaxKvLen = promptTokenIds.length + maxNewTokens;
            int kvCap = config.getMaxKvCacheLength();
            if (kvCap > 0 && roughMaxKvLen > kvCap) roughMaxKvLen = kvCap;
            PrefixHitContext hit = attemptPrefixCacheHit(promptTokenIds, kvInputNames, roughMaxKvLen, recurrentStates);
            if (hit != null) {
                InGraphKvState state = prefillSuffixOnlyAndFreeze(promptTokenIds, maxNewTokens,
                        kvInputNames, startTime, hit);
                if (state.terminalResult != null) return state.terminalResult;
                if (fixedBuffers) {
                    // RETAIN (was close): on GDN models this branch builds a full prefill via the
                    // fallback; retaining it lets the next same-signature generate reuse the frozen
                    // plan instead of paying a cold prefill every chunk. Retain only AFTER decode
                    // succeeds — a failed decode must not poison the cache.
                    GenerationResult result;
                    try {
                        result = runInGraphNativeDecode(state, maxNewTokens, false, startTime);
                    } catch (RuntimeException decodeFailure) {
                        state.close();
                        throw decodeFailure;
                    }
                    cachedFixedBufferState = state;
                    SameDiffMemoryUtils.trimAllDevicePools();
                    return result;
                }
                try {
                    GenerationResult result = runInGraphNativeDecode(state, maxNewTokens, false, startTime);
                    flushDeferredPrefixCacheStore(state, kvInputNames);
                    return result;
                } finally {
                    state.close();
                }
            }
        }

        // FORWARD-FIX: on the fixed-buffer path, reuse the cached frozen state across generates so the
        // captured decode plan replays (no per-generate re-warm). The reuse path keeps the plan, refills
        // the retained (stable-address) buffers in place, and skips the re-freeze. Fresh path otherwise.
        // (The signature guard above already extracted `reuse`; nothing to tear down here.)
        InGraphKvState state;
        try {
            state = prefillWarmupAndFreeze(
                    promptTokenIds, maxNewTokens, kvInputNames, startTime, reuse, true);
        } catch (RuntimeException prefillFailure) {
            // Prefill/warmup/freeze threw: the retained state (if any) may be half-rebound and the
            // session is in an unknown phase. Drop it — the next generate rebuilds cold rather than
            // reusing a possibly-poisoned plan. r35 evidence: the reused-session path surfaced
            // KERNEL_FAILURE on constrained decode after a prior failure.
            if (reuse != null) reuse.close();
            cachedFixedBufferState = null;
            throw prefillFailure;
        }
        if (state.terminalResult != null) {
            // Terminal (early-EOS / no plan handle): the reused state is spent — close it and drop the
            // cache so the next generate rebuilds from scratch. (state is a fresh terminal, != reuse.)
            if (reuse != null) reuse.close();
            cachedFixedBufferState = null;
            return state.terminalResult;
        }
        if (fixedBuffers) {
            // Store the completed prefill in the prefix cache (skip MTP/draft pipelines whose
            // fixed-buffer prefill does not restore from prefixBlockPool). For non-recurrent
            // models, defer the KV snapshot (D2D slab dup + L3 disk D2H + commit) until AFTER
            // decode finishes (matching startSession()) so prefix-cache copies never add latency
            // to TTFT or contend with decode bandwidth; decode only appends at >= actualPrefillLen.
            boolean deferPrefixStore = false;
            List<ModelIOConfig.RecurrentStatePair> recurrentStatesForCache = null;
            if (prefixBlockPool != null && state.staticKvBuffers != null
                    && state.mtpSession == null && state.draftModel == null) {
                recurrentStatesForCache = ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
                if (recurrentStatesForCache.isEmpty()) {
                    deferPrefixStore = true;
                } else {
                    storePrefillInPrefixCache(promptTokenIds, state.actualPrefillLen,
                            state.staticKvBuffers, kvInputNames, state.recurrentStateBuffers, recurrentStatesForCache);
                }
            }
            GenerationResult result;
            try {
                result = runInGraphNativeDecode(state, maxNewTokens, false, startTime);
            } catch (RuntimeException decodeFailure) {
                // Do NOT retain a state whose decode just failed: the plan/session may be mid-failure
                // (passivated plan, torn external views). Close it so the next generate rebuilds cold.
                state.close();
                cachedFixedBufferState = null;
                throw decodeFailure;
            }
            if (deferPrefixStore) {
                // Keep the deferred prefix snapshot attached to cachedFixedBufferState across
                // same-conversation continuations (flushed automatically on divergence, eviction, or close()).
                state.deferredPrefixCachePromptIds = Arrays.copyOf(promptTokenIds, state.actualPrefillLen);
                state.deferredPrefixCachePrefillLen = state.actualPrefillLen;
            }
            // Retain for the next generate; do NOT close here — the buffers/plan are reused in place.
            cachedFixedBufferState = state;
            // Return reserved-but-unused pool blocks so the device counters do not ratchet to
            // the peak transient high-water mark across calls. Live state (frozen plans, KV
            // and retained buffers) is still strongly referenced and is untouched; only free
            // blocks go back to the driver. Without this, repeated one-shot generates pin the
            // counter at the ceiling and later small allocations fail at the device limit.
            SameDiffMemoryUtils.trimAllDevicePools();
            return result;
        }
        // Store the completed prefill in the prefix cache (skip MTP/draft pipelines).
        // Defer non-recurrent snapshots until after decode finishes so they never delay TTFT.
        boolean deferPrefixStore = false;
        List<ModelIOConfig.RecurrentStatePair> recurrentStatesForCache = null;
        if (prefixBlockPool != null && state.staticKvBuffers != null
                && state.mtpSession == null && state.draftModel == null) {
            recurrentStatesForCache = ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
            if (recurrentStatesForCache.isEmpty()) {
                deferPrefixStore = true;
            } else {
                storePrefillInPrefixCache(promptTokenIds, state.actualPrefillLen,
                        state.staticKvBuffers, kvInputNames, state.recurrentStateBuffers, recurrentStatesForCache);
            }
        }
        try {
            GenerationResult result = runInGraphNativeDecode(state, maxNewTokens, false, startTime);
            if (deferPrefixStore) {
                storePrefillInPrefixCache(promptTokenIds, state.actualPrefillLen,
                        state.staticKvBuffers, kvInputNames, state.recurrentStateBuffers, recurrentStatesForCache);
            }
            return result;
        } finally {
            state.close();
        }
    }

    /**
     * Execute the native {@code autoregressive_decode} loop against a retained {@link InGraphKvState},
     * WITHOUT freeing the retained buffers (the caller / session owns their lifecycle).
     *
     * <p>On the first (non-continuation) call this reproduces the original decode handoff exactly: the
     * two tokens already sampled in Java (prefill + warmup) prefix the native tokens and
     * {@code remainingTokens = maxNewTokens - 2}. On a continuation call there is no Java prefill/warmup,
     * so the result carries only the native tokens, {@code remainingTokens = maxNewTokens}, and decode
     * resumes by feeding {@code state.lastGeneratedToken} at {@code state.cachePosition}.</p>
     *
     * <p>Advances {@code state.cachePosition}, {@code state.lastGeneratedToken},
     * {@code state.generatedSoFar} and {@code state.eosReached} in place.</p>
     */
    private GenerationResult runInGraphNativeDecode(InGraphKvState state, int maxNewTokens,
                                                    boolean isContinuation, long startTime) {
        return runInGraphNativeDecode(state, maxNewTokens, isContinuation, startTime, false);
    }

    private GenerationResult runInGraphNativeDecode(InGraphKvState state, int maxNewTokens,
                                                    boolean isContinuation, long startTime,
                                                    boolean softChunkStop) {
        int remainingTokens = isContinuation ? maxNewTokens : (maxNewTokens - 2);
        // Every native decode producer stops at the KV capacity. A continuation is clamped by
        // decodeInSession; a session's FIRST call carries the caller's request, which may exceed
        // the capacity the session was started with. On the one-shot path remainingCapacity()
        // is at least maxNewTokens - 2, so this never binds there. Rotating KV is unbounded.
        if (state.rotatingSlotMap == null) {
            remainingTokens = Math.min(remainingTokens, Math.max(0, state.remainingCapacity()));
        }
        long traceLastReserved = -1;

        // ── Stage-1 handoff record: actual values this call will encode into the native op ──
        // Gated behind DEBUG because counting visible mask columns and reading decodeActualSequenceLength
        // issue synchronous GPU reductions/D2H readbacks on every streaming chunk boundary.
        if (log.isDebugEnabled()) {
            DecodePolicy recPolicy = resolveDecodePolicy(state.sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
            int recConfiguredK = config != null ? config.getMaxSpeculativeTokens() : 0;
            int recAdaptive = adaptiveSpecK < 0 ? recConfiguredK : adaptiveSpecK;
            int recResolved = state.forcedSpecDepth != null ? state.forcedSpecDepth : recAdaptive;
            int recEffective = Math.min(recConfiguredK, recResolved);
            int recFrozenWindow = state.decodeInputIds != null ? (int) state.decodeInputIds.size(1) : 1;
            int recActiveWindow = recPolicy.kind == DecodePolicyKind.SPECULATIVE ? 1 : recPolicy.windowMax;
            // Bounded mask visibility probe: count unmasked columns per window row of row 0
            // (and row 1 when W>1) of the prepared causal mask. Exposes over/under-masking
            // at a continuation boundary without dumping tensors.
            String maskVisibility = "null";
            if (state.decodeCausalMask != null && state.decodeCausalMask.rank() == 4) {
                long cols = state.decodeCausalMask.size(3);
                long rows = Math.min(2, state.decodeCausalMask.size(2));
                StringBuilder sb = new StringBuilder();
                for (long r = 0; r < rows; r++) {
                    // Device count of the visible (> -1e9) columns: one scalar readback per row.
                    final long visible = DecodeStepDiagnostics.countMatches(
                            state.decodeCausalMask.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                                    NDArrayIndex.point(r), NDArrayIndex.all()),
                            Conditions.greaterThan(-1e9f));
                    if (r > 0) sb.append('/');
                    sb.append(visible).append('/').append(cols);
                }
                maskVisibility = sb.toString();
            }
            log.debug("[MTP-HANDOFF] caller={} continuation={} budget={} remaining={} genOffset={} soFar={} "
                            + "lastTok={} cachePos={} prefillLen={} maxKvLen={} "
                            + "strategy={} configuredK={} adaptiveK={} forcedK={} effectiveK={} speculator={} "
                            + "windowW={} activeWindow={} "
                            + "maskShape={} maskVisible(row/cols)={} posOffsetShape={} cachePosShape={} actualLenShape={} actualLenExtIdx={} actualLenVal={} "
                            + "mtpPlan={} repair={} prefixMode={} gdnOuts={} convOuts={} "
                            + "planHandle@{} ctxHandle@{} planInputs={} planOutputs={} manifestInputs={} manifestOutputs={} planPhase={} "
                            + "minNewTokens={} temp={} doSample={} repPenalty={} freqPenalty={} presencePenalty={} topK={} topP={} "
                            + "stopIds={} seed={}",
                    isContinuation ? "SESSION" : "ONE-SHOT",
                    isContinuation, maxNewTokens, remainingTokens,
                    state.generatedSoFar != null ? state.generatedSoFar.size() : -1,
                    state.generatedSoFar != null ? state.generatedSoFar.size() : -1,
                    state.lastGeneratedToken, state.cachePosition,
                    state.actualPrefillLen, state.maxKvLen,
                    recPolicy.kind, recConfiguredK, adaptiveSpecK, state.forcedSpecDepth,
                    recEffective,
                    state.draftModel != null ? "DRAFT"
                            : state.dflash2 != null ? "DFLASH2"
                            : state.mtpPlanHandle != null && !state.mtpPlanHandle.isNull()
                            ? (config != null && config.getMaxSpeculativeTokens() > 0 ? "MTP" : "NGRAM") : "NONE",
                    recFrozenWindow, recActiveWindow,
                    state.decodeCausalMask != null ? Arrays.toString(state.decodeCausalMask.shape()) : "null",
                    maskVisibility,
                    state.decodePositionOffset != null ? Arrays.toString(state.decodePositionOffset.shape()) : "null",
                    state.decodeCachePosition != null ? Arrays.toString(state.decodeCachePosition.shape()) : "null",
                    state.decodeActualSequenceLength != null
                            ? Arrays.toString(state.decodeActualSequenceLength.shape()) : "null",
                    state.actualSeqLenExtIdx,
                    state.decodeActualSequenceLength != null ? state.decodeActualSequenceLength.getLong(0) : -1L,
                    state.mtpPlanHandle != null && !state.mtpPlanHandle.isNull(),
                    state.mtpRepairBinding != null,
                    state.prefixSelectMode,
                    state.gdnStateOutputIndices != null ? state.gdnStateOutputIndices.length : 0,
                    state.convStateOutputIndices != null ? state.convStateOutputIndices.length : 0,
                    state.planHandle != null ? state.planHandle.address() : 0L,
                    state.contextHandle != null ? state.contextHandle.address() : 0L,
                    state.nativeTargetInputKeys != null ? state.nativeTargetInputKeys.length : -1,
                    state.nativeTargetOutputNames != null ? state.nativeTargetOutputNames.size() : -1,
                    state.executor != null && state.executor.getCurrentPlan() != null
                            ? state.executor.getCurrentPlan().getExternalInputKeys().length : -1,
                    state.executor != null && state.executor.getCurrentPlan() != null
                            ? state.executor.getCurrentPlan().getRequestedOutputs().size() : -1,
                    state.executor != null ? state.executor.getPlanPhase() : "null",
                    state.sampling.getMinNewTokens(), state.sampling.getTemperature(),
                    state.sampling.isDoSample(), state.sampling.getRepetitionPenalty(),
                    state.sampling.getFrequencyPenalty(), state.sampling.getPresencePenalty(),
                    state.sampling.getTopK(), state.sampling.getTopP(),
                    state.stopTokenIds, state.sampling.getSeed());
        }

        // ── Prepare the current decode-step inputs: feed the last generated token at cachePosition ──
        state.decodeInputIds.assign(0);
        state.decodeInputIds.putScalar(new long[]{0, 0}, state.lastGeneratedToken);
        if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
            if (state.rotatingSlotMap != null) {
                // ── Rotating KV mask: build per-step based on which physical slots are live ──────
                // Always rebuild from scratch (the ring may have wrapped since the last step).
                // CUDA-graph safe: same buffer address, only values change via D2D staging.
                float maskVal = (state.maskDtype == DataType.HALF || state.maskDtype == DataType.FLOAT16)
                        ? -65504.0f : -1e9f;
                float[] maskData = state.rotatingSlotMap.buildRotatingDecodeMask(
                        state.cachePosition, maskVal);
                INDArray fresh = Nd4j.create(maskData, new long[]{1, 1, 1, state.maxKvLen}, 'c');
                if (state.maskDtype != DataType.FLOAT) {
                    INDArray cast = fresh.castTo(state.maskDtype);
                    fresh.close();
                    fresh = cast;
                }
                state.decodeCausalMask.assign(fresh);
                fresh.close();
            } else if (isContinuation) {
                // Standard (non-rotating) resume: rebuild the mask fresh to unmask exactly
                // 0..cachePosition-1 (all committed K/V), independent of whatever the prior native op
                // left it in. Reuse the SAME buffer (assign, not realloc) to keep the frozen-plan
                // ext-input pointer stable.
                int decodeWidth = (int) state.decodeInputIds.size(1);
                INDArray fresh = decodeWidth > 1
                        ? DecoderInputBuilder.buildInGraphWindowMask(
                                DecoderInputBuilder.chainParents(1, decodeWidth),
                                state.cachePosition - 1, 1, decodeWidth,
                                state.maxKvLen, state.maskDtype)
                        : DecoderInputBuilder.buildInGraphDecodeMask(
                                state.cachePosition - 1, state.maxKvLen, state.maskDtype);
                state.decodeCausalMask.assign(fresh);
                fresh.close();
            } else {
                // Standard first call: the warmup already built the decode mask; unmask the firstToken
                // position (== cachePosition-1) so the second token attends to it.
                state.decodeCausalMask.putScalar(new long[]{0, 0, 0, state.cachePosition - 1}, 0.0f);
            }
        }
        if (state.decodePositionOffset != null) {
            // positionOffset drives RoPE on the NEW token being fed — always the global position.
            state.decodePositionOffset.putScalar(new long[]{}, (long) state.cachePosition);
        }
        if (state.decodeCachePosition != null) {
            // cachePosition fed to the C++ op is the PHYSICAL slot where the current token's K/V will
            // be written. In non-rotating mode this equals the global position. In rotating mode it may
            // be a recycled slot (ring wrap). The fixed KV buffer shape is unchanged — only the write
            // target changes.
            long physicalWriteSlot = (state.rotatingSlotMap != null)
                    ? state.rotatingSlotMap.physicalSlot(state.cachePosition)
                    : state.cachePosition;
            state.decodeCachePosition.putScalar(new long[]{}, physicalWriteSlot);
        }
        if (state.decodeActualSequenceLength != null) {
            state.decodeActualSequenceLength.putScalar(new long[]{}, 1L);
        }

        Nd4j.getExecutioner().commit();
        state.decodeInputIds.syncToDevice();
        if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) state.decodeCausalMask.syncToDevice();
        if (state.decodePositionOffset != null) state.decodePositionOffset.syncToDevice();
        if (state.decodeCachePosition != null) state.decodeCachePosition.syncToDevice();
        if (state.decodeActualSequenceLength != null) state.decodeActualSequenceLength.syncToDevice();
        // V2 QUANTIZED: sync INT8 live buffers (scales are inside the rows); float staticKvBuffers are null.
        if (state.isQuantizedV2 && state.quantizedKvBuffers != null) {
            for (INDArray kvBuf : state.quantizedKvBuffers.values()) {
                if (kvBuf != null && !kvBuf.isEmpty()) kvBuf.syncToDevice();
            }
        } else if (state.staticKvBuffers != null) {
            for (INDArray kvBuf : state.staticKvBuffers.values()) kvBuf.syncToDevice();
        }
        for (INDArray rsBuf : state.recurrentStateBuffers.values()) rsBuf.syncToDevice();

        if (requiresJavaConstrainedDecode(state.constraintMasker != null, state.pleHasher != null, state.pleNgramExtIdx)) {
            return runInGraphConstrainedDecode(
                    state, remainingTokens, isContinuation, startTime);
        }

        int firstTokenId = !state.generatedSoFar.isEmpty() ? state.generatedSoFar.get(0) : state.lastGeneratedToken;
        int secondTokenId = state.generatedSoFar.size() > 1 ? state.generatedSoFar.get(1) : state.lastGeneratedToken;

        // Assemble the KV buffer array in (all keys, then all values) order — same object refs as the
        // frozen plan's ext inputs, so the device pointers stay stable across calls.
        // V2 QUANTIZED: use INT8 quantizedKvBuffers (under original variable names).
        // V1 / STATIC: use float staticKvBuffers.
        Map<String, INDArray> kvLiveMap = state.isQuantizedV2 ? state.quantizedKvBuffers : state.staticKvBuffers;
        INDArray[] staticKvArray = new INDArray[2 * state.numKvPairs];
        int idx = 0;
        for (String keyName : state.kvInputNames.keyNames) {
            staticKvArray[idx++] = kvLiveMap != null ? kvLiveMap.get(keyName) : null;
        }
        for (String valName : state.kvInputNames.valueNames) {
            staticKvArray[idx++] = kvLiveMap != null ? kvLiveMap.get(valName) : null;
        }

        INDArray[] mtpKvArray = state.mtpKvBuffers != null
                ? new INDArray[]{
                        state.mtpKvBuffers.get(MTP_KEY_CACHE_NAME),
                        state.mtpKvBuffers.get(MTP_VALUE_CACHE_NAME)}
                : null;

        List<Integer> nativeTokens = new ArrayList<>();   // tokens produced by the native op this call
        int nativeCount = 0;
        float tokPerSec = 0f;
        NativeDecodeTiming decodeTiming = new NativeDecodeTiming();
        int totalSpeculative = 0, totalAccepted = 0, speculativeSteps = 0;
        boolean nativeRepetitionDetected = false;
        // The native loop drove the draft model (depth > 0): it advanced the draft KV through every committed token.
        boolean draftAdvancedNatively = false;

        if (remainingTokens > 0 && !matchesConfiguredStopSequence(state.generatedSoFar)
                && (state.generatedSoFar.isEmpty()
                || !state.stopTokenIds.contains(state.generatedSoFar.get(state.generatedSoFar.size() - 1)))) {
            if (state.rotatingSlotMap != null) {
                // ── Rotating KV: single-step Java loop ──────────────────────────────────────────
                // The C++ inner loop increments currentPosition monotonically. With rotating KV the
                // physical write slot wraps modulo ringSize, so we cannot pass remainingTokens > 1 to
                // the native op — it would use global positions beyond maxKvLen as physical write
                // offsets and corrupt the attention mask. Instead we call the op one step at a time
                // from Java, recalculating the physical slot and rotating mask before each step.
                // CUDA-graph safety: each single-step exec is a replay of the same frozen graph (the
                // plan shape is fixed: 1 input token, 1 output token). No shape change occurs.
                DecodePolicy decodePolicy = resolveDecodePolicy(state.sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
                if (decodePolicy.kind == DecodePolicyKind.SPECULATIVE
                        && ((state.mtpPlanHandle != null && !state.mtpPlanHandle.isNull()) || state.dflash2 != null)) {
                    throw new IllegalStateException(
                            "Bundled MTP / DFlash2 requires the standard monotonic KV cache; rotating KV uses "
                                    + "a per-token physical-slot loop and cannot preserve the drafter cache prefix.");
                }
                int generatedTokenOffset = state.generatedSoFar != null ? state.generatedSoFar.size() : 0;

                for (int step = 0; step < remainingTokens; step++) {
                    if (step % 32 == 0 || step == remainingTokens - 1) {
                        try (LongPointer pu = new LongPointer(1);
                             LongPointer pr = new LongPointer(1)) {
                            var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                            int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                            nativeOps.getMemoryPoolStats(dev, pu, pr);
                            long reservedNow = pr.get() / (1024 * 1024);
                            long jumped = (traceLastReserved > 0 && reservedNow - traceLastReserved > 2048)
                                    ? reservedNow - traceLastReserved : 0;
                            System.err.printf("[DSP-TRACE] native-decode step=%d poolReserved=%dMB%s%n",
                                    step, reservedNow, jumped > 0 ? "  <<< JUMP +" + jumped + "MB" : "");
                            traceLastReserved = reservedNow;
                        }
                    }
                    if (state.pleHasher != null && state.decodePleNgramIds != null) {
                        state.pleHasher.writeSingleTokenInto(
                                state.decodePleNgramIds, state.lastGeneratedToken, state.plePrevTokens, true);
                        state.decodePleNgramIds.syncToDevice();
                    }
                    INDArray dummyEmbeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
                    INDArray dummyEmbTable = Nd4j.zeros(DataType.FLOAT, 1, 1);

                    // The physical write slot for this step — passed as startingCachePosition.
                    // The C++ op runs exactly 1 step (maxNewTokens=1) so it uses this position once.
                    int physSlot = state.rotatingSlotMap.physicalSlot(state.cachePosition);

                    AutoregressiveDecode op = new AutoregressiveDecode(
                            dummyEmbeddings, dummyEmbTable, state.decodeInputIds,
                            nativeDecodeAttentionMask(state.decodeCausalMask), null, staticKvArray,
                            state.planHandle, state.contextHandle,
                            state.numPlanExternalInputs, state.numPlanOutputs,
                            state.embeddingsExtIdx, state.maskExtIdx, state.causalMaskExtIdx,
                            state.posIdsExtIdx, state.inputIdsExtIdx, state.logitsOutputIdx,
                            -1,                       // attnMaskReformatExtIdx
                            state.posOffsetExtIdx,    // position_offset ext index
                            state.cachePosExtIdx,     // cache_position ext index
                            state.kvInputExtIndices, state.kvOutputIndices,
                            state.gdnStateExtIndices, state.gdnStateOutputIndices,
                            state.convStateExtIndices, state.convStateOutputIndices,
                            1 /* single step */, state.eosTokenId, state.numKvPairs,
                            physSlot,    // starting physical slot for this one step
                            state.sampling.isGreedy() ? 0.0 : state.sampling.getTemperature(),
                            state.sampling.isGreedy() ? 0 : state.sampling.getTopK(),
                            state.sampling.isGreedy() ? 0.0 : state.sampling.getTopP(),
                            state.sampling.getRepetitionPenalty(),
                            state.stopTokenIds);
                    applyNativePolicy(op, decodePolicy, state.sampling, generatedTokenOffset + step,
                            (int) state.decodeInputIds.size(1));
                    // ADR 0106 Phase 2: wire n-gram speculation when the policy uses the window substrate.
                    // specK > 0 only when decodePolicy.kind == SPECULATIVE and windowMax = specK+1.
                    if (decodePolicy.kind == DecodePolicyKind.SPECULATIVE && config != null
                            && config.getMaxSpeculativeTokens() > 0) {
                        // Review round 4, finding 1: the session's forced depth
                        // override wins over the adaptive bucket.
                        int effK = effectiveSpecK(state);
                        op.withSpeculativeDecoding(effK, 1 /* NGRAM */);
                        op.withActualSequenceLengthExtIdx(state.actualSeqLenExtIdx);
                    }
                    applyConfiguredStopSequences(op,
                            combinedGeneratedHistory(state.generatedSoFar, nativeTokens));
                    attachRecurrentCommitFlag(op, state);
                    attachKvQuantFormat(op, state);

                    INDArray[] results = Nd4j.getExecutioner().exec(op);
                    INDArray nativeTokenIds = results[0];
                    INDArray nativeTokenCount = results[1];
                    INDArray nativeTimingInfo = results[2];
                    int stepCount = nativeTokenCount.getInt(0);
                    tokPerSec = nativeTimingInfo.getFloat(2);
                    decodeTiming.accept(nativeTimingInfo);
                    nativeRepetitionDetected = nativeTimingInfo.length() > 6
                            && nativeTimingInfo.getFloat(6) < 0.0f;
                    if (nativeTimingInfo.length() > 9) {
                        totalSpeculative += nativeTimingInfo.getInt(7);
                        totalAccepted += nativeTimingInfo.getInt(8);
                        speculativeSteps += nativeTimingInfo.getInt(9);
                    }
                    int tok = stepCount > 0 ? (int) nativeTokenIds.getLong(0) : 0;

                    closeOutputs(results);
                    dummyEmbeddings.close();
                    dummyEmbTable.close();

                    if (stepCount <= 0) break;
                    nativeTokens.add(tok);
                    nativeCount++;
                    state.cachePosition++;

                    if (nativeRepetitionDetected || state.stopTokenIds.contains(tok)
                            || matchesConfiguredStopSequence(
                            combinedGeneratedHistory(state.generatedSoFar, nativeTokens))) break;

                    // Update inputs for next step: new token, rotating mask, physical slot.
                    state.decodeInputIds.putScalar(new long[]{0, 0}, tok);
                    if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                        float maskVal = (state.maskDtype == DataType.HALF || state.maskDtype == DataType.FLOAT16)
                                ? -65504.0f : -1e9f;
                        float[] maskData = state.rotatingSlotMap.buildRotatingDecodeMask(
                                state.cachePosition, maskVal);
                        INDArray fresh = Nd4j.create(maskData, new long[]{1, 1, 1, state.maxKvLen}, 'c');
                        if (state.maskDtype != DataType.FLOAT) {
                            INDArray cast = fresh.castTo(state.maskDtype);
                            fresh.close();
                            fresh = cast;
                        }
                        state.decodeCausalMask.assign(fresh);
                        fresh.close();
                    }
                    if (state.decodePositionOffset != null)
                        state.decodePositionOffset.putScalar(new long[]{}, (long) state.cachePosition);
                    if (state.decodeCachePosition != null) {
                        long nextPhysSlot = state.rotatingSlotMap.physicalSlot(state.cachePosition);
                        state.decodeCachePosition.putScalar(new long[]{}, nextPhysSlot);
                    }
                    Nd4j.getExecutioner().commit();
                    state.decodeInputIds.syncToDevice();
                    if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                        state.decodeCausalMask.syncToDevice();
                    }
                    if (state.decodePositionOffset != null) state.decodePositionOffset.syncToDevice();
                    if (state.decodeCachePosition != null) state.decodeCachePosition.syncToDevice();
                }
                // cachePosition already advanced inside the loop — don't advance again below.
                // Adjust nativeCount already counted; set nativeCountForAdvance = 0 so the advance
                // below (state.cachePosition += nativeCount) is a no-op.
                nativeCount = 0;   // suppress the post-loop advance; done per-step above
            } else {
                // ── Standard (non-rotating) multi-step native op ─────────────────────────────────
                INDArray dummyEmbeddings = Nd4j.zeros(DataType.FLOAT, 1, 1, 1);
                INDArray dummyEmbTable = Nd4j.zeros(DataType.FLOAT, 1, 1);

                // Packet 02 handoff assert: the prepared target plan identity captured at
                // preparation time must still describe the executor's current plan. Same
                // count but different order is an error; a replaced plan is an error. The
                // plan handle/context were captured alongside these lists.
                DynamicShapePlan currentPlan = state.executor.getCurrentPlan();
                if (currentPlan == null) {
                    throw new IllegalStateException(
                            "Native decode handoff: executor has no current target plan");
                }
                String[] currentInputKeys = currentPlan.getExternalInputKeys();
                List<String> currentOutputs = new ArrayList<>(currentPlan.getRequestedOutputs());
                if (state.nativeTargetInputKeys == null || state.nativeTargetOutputNames == null
                        || !Arrays.equals(state.nativeTargetInputKeys, currentInputKeys)) {
                    throw new IllegalStateException(
                            "Native decode handoff: target external-input identity changed since "
                            + "preparation (prepared=" + state.nativeTargetInputKeys.length
                            + " keys, current=" + currentInputKeys.length + " keys)");
                }
                if (!state.nativeTargetOutputNames.equals(currentOutputs)) {
                    throw new IllegalStateException(
                            "Native decode handoff: target requested-output identity changed since "
                            + "preparation (prepared=" + state.nativeTargetOutputNames
                            + ", current=" + currentOutputs + ")");
                }
                if (state.numPlanOutputs != currentOutputs.size()) {
                    throw new IllegalStateException(
                            "Native decode handoff: declared numPlanOutputs " + state.numPlanOutputs
                            + " disagrees with the current plan's requested outputs "
                            + currentOutputs.size());
                }

                long[] savedPlePrev = (state.pleHasher != null && state.plePrevTokens != null)
                        ? Arrays.copyOf(state.plePrevTokens, state.plePrevTokens.length) : null;
                if (state.pleHasher != null && state.decodePleNgramIds != null) {
                    state.pleHasher.writeSingleTokenInto(
                            state.decodePleNgramIds, state.lastGeneratedToken, state.plePrevTokens, true);
                    state.decodePleNgramIds.syncToDevice();
                }

                AutoregressiveDecode op = new AutoregressiveDecode(
                        dummyEmbeddings, dummyEmbTable, state.decodeInputIds,
                        nativeDecodeAttentionMask(state.decodeCausalMask), null, staticKvArray,
                        state.planHandle, state.contextHandle,
                        state.numPlanExternalInputs, state.numPlanOutputs,
                        state.embeddingsExtIdx, state.maskExtIdx, state.causalMaskExtIdx,
                        state.posIdsExtIdx, state.inputIdsExtIdx, state.logitsOutputIdx,
                        -1,                       // attnMaskReformatExtIdx
                        state.posOffsetExtIdx,    // position_offset ext index
                        state.cachePosExtIdx,     // cache_position ext index
                        state.kvInputExtIndices, state.kvOutputIndices,
                        state.gdnStateExtIndices, state.gdnStateOutputIndices,
                        state.convStateExtIndices, state.convStateOutputIndices,
                        remainingTokens, state.eosTokenId, state.numKvPairs,
                        state.cachePosition,      // starting cachePosition for the C++ decode loop
                        state.sampling.isGreedy() ? 0.0 : state.sampling.getTemperature(),
                        state.sampling.isGreedy() ? 0 : state.sampling.getTopK(),
                        state.sampling.isGreedy() ? 0.0 : state.sampling.getTopP(),
                        state.sampling.getRepetitionPenalty(),
                        state.stopTokenIds);
                int generatedTokenOffset = state.generatedSoFar != null ? state.generatedSoFar.size() : 0;
                DecodePolicy decodePolicy = resolveDecodePolicy(state.sampling, config, hasNativeMtpOrDflashGraph(), nativeSpeculationSupported);
                applyNativePolicy(op, decodePolicy, state.sampling, generatedTokenOffset,
                        (int) state.decodeInputIds.size(1));
                if (decodePolicy.kind == DecodePolicyKind.SPECULATIVE && config != null
                        && config.getMaxSpeculativeTokens() > 0) {
                    // Review round 4, finding 1: the session's forced depth
                    // override wins over the adaptive bucket. The MTP RESOURCES
                    // are attached whenever the session owns a plan REGARDLESS of
                    // effK (including effK=0): the native K=0 maintenance path is
                    // defined by "MTP resources present, drafting disabled",
                    // which the native loop detects from metadata presence while
                    // specK=0.
                    int effK = effectiveSpecK(state);
                    boolean hasMtpPlan = state.mtpPlanHandle != null && !state.mtpPlanHandle.isNull();
                    boolean hasDraftPlan = state.draftModel != null;
                    boolean hasDflashPlan = state.dflash2 != null;
                    boolean isMohpCombo = hasMtpPlan && hasDflashPlan && !hasDraftPlan && state.dflash2.isMohpReady();
                    int drafterCount = (hasMtpPlan ? 1 : 0) + (hasDraftPlan ? 1 : 0) + (hasDflashPlan ? 1 : 0);
                    if (drafterCount > 1 && !isMohpCombo) {
                        throw new IllegalStateException(
                                "A decode state cannot hold multiple drafters (MTP/Draft/DFlash2)");
                    }
                    if (hasDraftPlan) {
                        // The draft KV rows [0, cachePosition) must equal the committed tokens when the native loop
                        // starts: appended tokens, a constrained decode or an earlier zero-depth call moved the
                        // target without the draft. The loop itself keeps them current from here on.
                        if (effK > 0) state.draftModel.syncTo(state.generatedSoFar, state.cachePosition);
                        state.draftModel.attachTo(op, effK, state.actualSeqLenExtIdx);
                        draftAdvancedNatively = effK > 0;
                    } else if (hasDflashPlan && !isMohpCombo) {
                        int dfTargetIdx = state.dflashTargetHiddenOutputIdx >= 0
                                ? state.dflashTargetHiddenOutputIdx : state.targetHiddenOutputIdx;
                        state.dflash2.attachTo(op, effK, state.actualSeqLenExtIdx, dfTargetIdx);
                    } else {
                        int specKArg = isMohpCombo ? Math.min(effK, state.dflash2.blockSize - 1) : effK;
                        op.withSpeculativeDecoding(
                                specKArg,
                                hasMtpPlan ? AutoregressiveDecode.SPECULATOR_TYPE_MTP
                                        : AutoregressiveDecode.SPECULATOR_TYPE_NGRAM);
                        op.withActualSequenceLengthExtIdx(state.actualSeqLenExtIdx);
                    }
                    if (hasMtpPlan) {
                        op.withMtpPlan(
                                state.mtpInputIds,
                                state.mtpTargetHiddenStates,
                                state.mtpCausalMask,
                                state.mtpPositionOffset,
                                state.mtpCachePosition,
                                mtpKvArray,
                                state.mtpPlanHandle,
                                state.mtpContextHandle,
                                state.mtpNumPlanExternalInputs,
                                state.mtpNumPlanOutputs,
                                state.mtpInputIdsExtIdx,
                                state.mtpTargetHiddenExtIdx,
                                state.mtpCausalMaskExtIdx,
                                state.mtpPosOffsetExtIdx,
                                state.mtpCachePosExtIdx,
                                state.mtpKvInputExtIndices,
                                state.mtpLogitsOutputIdx,
                                state.mtpHiddenOutputIdx,
                                state.targetHiddenOutputIdx);
                    }
                    if (state.mtpRepairBinding != null) {
                        NativeExecutionBinding repairBinding = state.mtpRepairBinding;
                        op.withMtpRepairPlan(
                                repairBinding.getPlanHandle(), repairBinding.getContextHandle(),
                                state.mtpRepairNumPlanExternalInputs,
                                state.mtpRepairNumPlanOutputs,
                                state.mtpRepairInputIdsExtIdx,
                                state.mtpRepairTargetHiddenExtIdx,
                                state.mtpRepairCausalMaskExtIdx,
                                state.mtpRepairPositionOffsetExtIdx,
                                state.mtpRepairCachePositionExtIdx,
                                state.mtpRepairKeyOutputIdx,
                                state.mtpRepairValueOutputIdx,
                                state.mtpRepairKvInputExtIndices[0],
                                state.mtpRepairKvInputExtIndices[1]);
                    }
                    if (state.mtpRepairBatchBinding != null) {
                        NativeExecutionBinding batchRepairBinding = state.mtpRepairBatchBinding;
                        op.withMtpBatchedRepairPlan(
                                state.mtpRepairBatchInputIds,
                                state.mtpRepairBatchTargetHiddenStates,
                                state.mtpRepairBatchCausalMask,
                                state.mtpRepairBatchPositionOffset,
                                state.mtpRepairBatchCachePosition,
                                state.mtpRepairBatchWidth,
                                batchRepairBinding.getPlanHandle(), batchRepairBinding.getContextHandle(),
                                state.mtpRepairBatchNumPlanExternalInputs,
                                state.mtpRepairBatchNumPlanOutputs,
                                state.mtpRepairBatchInputIdsExtIdx,
                                state.mtpRepairBatchTargetHiddenExtIdx,
                                state.mtpRepairBatchCausalMaskExtIdx,
                                state.mtpRepairBatchPositionOffsetExtIdx,
                                state.mtpRepairBatchCachePositionExtIdx,
                                state.mtpRepairBatchKeyOutputIdx,
                                state.mtpRepairBatchValueOutputIdx,
                                state.mtpRepairBatchKvInputExtIndices[0],
                                state.mtpRepairBatchKvInputExtIndices[1]);
                    }
                    if (isMohpCombo) {
                        int dfTargetIdx = state.dflashTargetHiddenOutputIdx >= 0
                                ? state.dflashTargetHiddenOutputIdx : state.targetHiddenOutputIdx;
                        state.dflash2.attachMohpTo(op, dfTargetIdx);
                    }
                    // Accepted-prefix capture metadata: the deterministic GDN-first
                    // then conv checkpoint-output binding resolved at preparation time.
                    // Shadow mode captures without selecting; select commits
                    // checkpoint[consumed-1].
                    if (state.prefixSelectMode != InGraphKvState.PrefixSelectMode.OFF) {
                        if (state.gdnPrefixOutputIndices == null
                                || state.convPrefixOutputIndices == null) {
                            throw new IllegalStateException(
                                    "prefix mode " + state.prefixSelectMode
                                    + " without a resolved checkpoint-output binding");
                        }
                        int mode = state.prefixSelectMode == InGraphKvState.PrefixSelectMode.SELECT ? 2 : 1;
                        int[] prefixOutIdx = new int[state.gdnPrefixOutputIndices.length
                                + state.convPrefixOutputIndices.length];
                        int p = 0;
                        for (int gdnIdx : state.gdnPrefixOutputIndices) prefixOutIdx[p++] = gdnIdx;
                        for (int convIdx : state.convPrefixOutputIndices) prefixOutIdx[p++] = convIdx;
                        int[] convPrefixExt = state.convPrefixInputExtIndices != null
                                ? state.convPrefixInputExtIndices : state.convStateExtIndices;
                        int[] convPrefixStateOut = state.convPrefixStateOutputIndices != null
                                ? state.convPrefixStateOutputIndices : state.convStateOutputIndices;
                        op.withMtpPrefixSelect(mode,
                                state.gdnStateExtIndices, state.gdnStateOutputIndices,
                                convPrefixExt, convPrefixStateOut,
                                prefixOutIdx);
                    }
                }
                applyConfiguredStopSequences(op, state.generatedSoFar);
                if (state.pleHasher != null && state.pleNgramExtIdx >= 0) {
                    boolean pleWindow = state.decodePleNgramIds != null && state.decodePleNgramIds.size(1) > 1;
                    long[] pleInitHist = (pleWindow && savedPlePrev != null) ? savedPlePrev : state.plePrevTokens;
                    op.withPleNgramHasher(
                            state.pleNgramExtIdx,
                            state.pleHasher.getNgramSize(),
                            state.pleHasher.getHeadsPerNgram(),
                            state.pleHasher.getEosTokenId(),
                            state.pleHasher.getMultipliers(),
                            state.pleHasher.getHeadVocabSizes(),
                            state.pleHasher.getHeadOffsets(),
                            pleInitHist);
                }
                if (decodePolicy.kind == DecodePolicyKind.SPECULATIVE && config != null
                        && config.getMaxSpeculativeTokens() > 0
                        && state.mtpPlanHandle != null && !state.mtpPlanHandle.isNull()
                        && state.mtpQsaKeyCache != null
                        && state.mtpQsaKeyCacheExtIdx >= 0 && state.mtpQsaKRawOutputIdx >= 0) {
                    state.mtpQsaKeyCache.syncToDevice();
                    op.withMtpQsaKeyCache(
                            state.mtpQsaKeyCacheExtIdx,
                            state.mtpQsaKRawOutputIdx,
                            state.mtpRepairQsaKRawOutputIdx,
                            state.mtpRepairBatchQsaKRawOutputIdx);
                }

                attachRecurrentCommitFlag(op, state);
                attachKvQuantFormat(op, state);
                if (softChunkStop && op.getSpeculativeK() > 0) {
                    op.withSoftChunkStop(true);
                }
                INDArray[] results = Nd4j.getExecutioner().exec(op);
                INDArray nativeTokenIds = results[0];
                INDArray nativeTokenCount = results[1];
                INDArray nativeTimingInfo = results[2];
                nativeCount = nativeTokenCount.getInt(0);
                for (int i = 0; i < nativeCount; i++) {
                    int tok = (int) nativeTokenIds.getLong(i);
                    nativeTokens.add(tok);
                    if (state.stopTokenIds.contains(tok)) break;
                }
                tokPerSec = nativeTimingInfo.getFloat(2);
                decodeTiming.accept(nativeTimingInfo);
                nativeRepetitionDetected = nativeTimingInfo.length() > 6
                        && nativeTimingInfo.getFloat(6) < 0.0f;
                if (nativeTimingInfo.length() > 9) {
                    totalSpeculative = nativeTimingInfo.getInt(7);
                    totalAccepted = nativeTimingInfo.getInt(8);
                    speculativeSteps = nativeTimingInfo.getInt(9);
                }

                if (state.pleHasher != null && state.plePrevTokens != null) {
                    if (nativeTokens.isEmpty() && savedPlePrev != null) {
                        System.arraycopy(savedPlePrev, 0, state.plePrevTokens, 0, savedPlePrev.length);
                    } else if (nativeTokens.size() > 1) {
                        state.pleHasher.advanceHistory(state.plePrevTokens, nativeTokens, nativeTokens.size() - 1);
                    }
                }
                closeOutputs(results);
                dummyEmbeddings.close();
                dummyEmbTable.close();
            }
            // Token count/timing reads above are the native op's existing host-visible boundary.
            state.releaseRecurrentCopyDonors();
        }

        // ── Assemble this call's returned tokens + advance the session state ──
        List<Integer> callTokens = new ArrayList<>();
        if (!isContinuation) {
            // First call: prefix with the two Java-sampled tokens, honoring early stops (matches original).
            callTokens.add(firstTokenId);
            if (!state.stopTokenIds.contains(firstTokenId)
                    && !matchesConfiguredStopSequence(callTokens)) {
                callTokens.add(secondTokenId);
                if (!state.stopTokenIds.contains(secondTokenId)
                        && !matchesConfiguredStopSequence(callTokens)) {
                    callTokens.addAll(nativeTokens);
                }
            }
            state.generatedSoFar = new ArrayList<>(callTokens);
        } else {
            callTokens.addAll(nativeTokens);
            state.generatedSoFar.addAll(nativeTokens);
        }
        // Each native step advances the write position by one; the last sampled token stays unwritten.
        state.cachePosition += nativeCount;
        if (!nativeTokens.isEmpty()) {
            state.lastGeneratedToken = nativeTokens.get(nativeTokens.size() - 1);
        }
        updateResidentTokenIds(state);
        // The native loop leaves draft KV rows [0, currentPosition) valid; currentPosition is the new cachePosition.
        if (draftAdvancedNatively) state.draftModel.commitNative(state.cachePosition);

        int[] tokenIds = callTokens.stream().mapToInt(Integer::intValue).toArray();
        boolean hitEos = tokenIds.length > 0 && state.stopTokenIds.contains(tokenIds[tokenIds.length - 1]);
        int[] allGeneratedIds = state.generatedSoFar.stream().mapToInt(Integer::intValue).toArray();
        boolean hitStopSequence = matchesConfiguredStopSequence(allGeneratedIds);
        state.eosReached = state.eosReached || hitEos || hitStopSequence;

        String text = decodeGeneratedText(tokenIds, state.stopTokenIds);
        long timeMs = System.currentTimeMillis() - startTime;
        log.info("[GGUF-KV] decode complete (continuation={}): nativeCount={} callTokens={} cachePosition={} eos={}",
                isContinuation, nativeCount, callTokens.size(), state.cachePosition, hitEos);

        // P02: feed the adaptive-K hysteresis. The counters accumulate across
        // continuation calls of one generation; the next generation BOUNDARY
        // reads them via adjustAdaptiveSpecK().
        lastGenProposed += totalSpeculative;
        lastGenAccepted += totalAccepted;
        if (totalSpeculative > 0) {
            cumulativeSpeculativeProposed.addAndGet(totalSpeculative);
            cumulativeSpeculativeAccepted.addAndGet(totalAccepted);
            lastSpeculativeAcceptanceRate = (double) totalAccepted / (double) totalSpeculative;
        }
        if (speculativeSteps > 0) {
            cumulativeSpeculativeSteps.addAndGet(speculativeSteps);
        }
        if (tokPerSec > 0f) {
            lastDecodeTokensPerSecond = tokPerSec;
        }

        if (nativeCount > 0) log.info("[Perf] Native decode {}", decodeTiming);
        return decodeTiming.applyTo(GenerationResult.builder())
                .text(text).tokenIds(tokenIds)
                .generatedTokenCount(tokenIds.length)
                .promptTokenCount(state.promptTokenCount)
                .totalTokenCount(state.promptTokenCount + state.generatedSoFar.size())
                .finishReason(hitStopSequence ? GenerationResult.FinishReason.STOP_SEQUENCE
                        : hitEos ? GenerationResult.FinishReason.EOS
                        : nativeRepetitionDetected ? GenerationResult.FinishReason.REPETITION
                        : GenerationResult.FinishReason.MAX_TOKENS)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? (tokenIds.length * 1000.0 / timeMs) : 0)
                .steadyStateTokensPerSecond(tokPerSec)
                .totalSpeculativeTokens(totalSpeculative)
                .totalAcceptedTokens(totalAccepted)
                .speculativeSteps(speculativeSteps)
                .averageAcceptanceRate(totalSpeculative > 0 ? (double) totalAccepted / totalSpeculative : 0.0)
                .effectiveTokensPerSecond(timeMs > 0 ? (tokenIds.length * 1000.0 / timeMs) : 0.0)
                .sessionId(state.sessionId)   // 0 for one-shot state; the real id for any session call
                .build();
    }

    /**
     * Decode an in-graph KV state with token-level structural masking.
     *
     * <p>The native autoregressive loop cannot invoke the Java constraint automaton between
     * tokens, so constrained requests execute the already-frozen decode graph one token at a
     * time through {@link SameDiff#outputDirect(Map, String...)}. This is still the configured
     * DSP plan and the same retained KV/recurrent buffers; only token selection stays in Java
     * so invalid tool names or envelopes are never sampled.</p>
     */
    /**
     * Whether a decode state must stay in the Java per-token loop rather than the native
     * {@code autoregressive_decode} loop. Both non-PLE QSA models (NemoChonk-Nano-95B) and
     * PLE models with a resolved {@code ple_ngram_ids} external input (Qwen4-35B-A3B) run
     * directly in native C++ {@code autoregressive_decode}; only grammar-constrained decoding
     * or synthetic PLE graphs lacking a resolved plan input remain in the Java loop.
     */
    static boolean requiresJavaConstrainedDecode(boolean hasConstraintMasker, boolean hasPleHasher, int pleNgramExtIdx) {
        return hasConstraintMasker || (hasPleHasher && pleNgramExtIdx < 0);
    }

    static final class ConstrainedSpecVerifyResult {
        final List<Integer> emittedTokens;
        final int draftAccepted;
        final boolean stopped;

        ConstrainedSpecVerifyResult(List<Integer> emittedTokens, int draftAccepted, boolean stopped) {
            this.emittedTokens = emittedTokens;
            this.draftAccepted = draftAccepted;
            this.stopped = stopped;
        }
    }

    /**
     * Verify a drafted speculative window {@code [lastToken, drafts[0], ..., drafts[d-1]]} against
     * target logits {@code [1, W, V]} while enforcing {@link ConstraintMasker} at every committed step.
     *
     * <p>Inspired by Strata PR #12378: instead of discarding speculative/MTP windows whenever a JSON or
     * tool-call constraint is active, each row {@code j = 0..d} is masked and sampled through
     * {@link #sampleToken}. As long as the constrained target pick matches {@code drafts[j]}, the draft
     * survives and verification continues to {@code j + 1}; on the first mismatch (or completion / stop
     * token), the grammar-valid target correction token is emitted and remaining drafted slots are
     * discarded so the next step overwrites any speculative KV tail cleanly.</p>
     */
    static ConstrainedSpecVerifyResult verifyConstrainedDraftWindow(
            INDArray logits,
            int[] draftedTokens,
            int draftCount,
            int remainingBudget,
            SamplingConfig sampling,
            List<Integer> generatedSoFar,
            Random rng,
            ConstraintMasker constraintMasker,
            Tokenizer tokenizer,
            Set<Integer> stopTokenIds,
            BooleanSupplier stopSequenceMatcher) {
        List<Integer> emitted = new ArrayList<>();
        int acceptedDrafts = 0;
        boolean stopped = false;
        int maxRows = Math.min(draftCount + 1, Math.max(0, remainingBudget));
        DecodeTokenSampler sampler = DecodeTokenSampler.builder().build();
        for (int j = 0; j < maxRows; j++) {
            StopTokenSuppression floor = stopFloor(sampling, generatedSoFar.size(), stopTokenIds);
            INDArray rowView = logits.get(
                    NDArrayIndex.point(0),
                    NDArrayIndex.point(j),
                    NDArrayIndex.all());
            int targetToken = sampler.sample(
                    rowView, sampling, generatedSoFar, rng,
                    constraintMasker, tokenizer, stopTokenIds, floor);
            emitted.add(targetToken);
            generatedSoFar.add(targetToken);

            boolean hitStop = (stopTokenIds != null && stopTokenIds.contains(targetToken))
                    || (constraintMasker != null && constraintMasker.isComplete())
                    || (stopSequenceMatcher != null && stopSequenceMatcher.getAsBoolean());
            if (hitStop) {
                stopped = true;
                break;
            }
            if (j < draftCount) {
                if (targetToken == draftedTokens[j]) {
                    acceptedDrafts++;
                } else {
                    break;
                }
            }
        }
        return new ConstrainedSpecVerifyResult(emitted, acceptedDrafts, stopped);
    }

    private GenerationResult runInGraphConstrainedDecode(
            InGraphKvState state,
            int remainingTokens,
            boolean isContinuation,
            long startTime) {
        int decodeWidth = (int) state.decodeInputIds.size(1);
        if (decodeWidth > 1
                && state.constraintMasker != null
                && state.rotatingSlotMap == null
                && state.recurrentStates.isEmpty()
                && state.pleHasher == null) {
            return runInGraphConstrainedSpeculativeDecode(
                    state, remainingTokens, isContinuation, startTime);
        }

        List<Integer> callGenerated = new ArrayList<>();
        Map<String, INDArray> liveKv =
                state.isQuantizedV2 ? state.quantizedKvBuffers : state.staticKvBuffers;
        int steps = Math.max(0, remainingTokens);

        // Build the address-stable decode input map and output array once for the whole call.
        Map<String, INDArray> decodeInputs = new HashMap<>();
        decodeInputs.put(state.inputIdsName, state.decodeInputIds);
        if (state.decodePleNgramIds != null) {
            decodeInputs.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT, state.decodePleNgramIds);
        }
        if (state.causalMaskName != null && state.decodeCausalMask != null) {
            decodeInputs.put(state.causalMaskName, state.decodeCausalMask);
        }
        if (state.posOffsetName != null && state.decodePositionOffset != null) {
            decodeInputs.put(state.posOffsetName, state.decodePositionOffset);
        }
        if (state.cachePosName != null && state.decodeCachePosition != null) {
            decodeInputs.put(state.cachePosName, state.decodeCachePosition);
        }
        if (state.actualSeqLenName != null
                && state.decodeActualSequenceLength != null) {
            state.decodeActualSequenceLength.putScalar(new long[]{}, 1L);
            state.decodeActualSequenceLength.syncToDevice();
            decodeInputs.put(
                    state.actualSeqLenName, state.decodeActualSequenceLength);
        }
        if (liveKv != null) {
            for (Map.Entry<String, INDArray> entry : liveKv.entrySet()) {
                if (decoder.hasVariable(entry.getKey())) {
                    decodeInputs.put(entry.getKey(), entry.getValue());
                }
            }
        }
        for (Map.Entry<String, INDArray> entry
                : state.recurrentStateBuffers.entrySet()) {
            if (decoder.hasVariable(entry.getKey())) {
                decodeInputs.put(entry.getKey(), entry.getValue());
            }
        }
        putRecurrentCommitFlag(decodeInputs);
        String[] decodeOutputsArr = state.decodeOutputNames.toArray(new String[0]);

        log.info("[Constraint] Entering constrained in-graph KV decode loop: remainingTokens={} width={}",
                steps, decodeWidth);
        long traceLastReserved = -1;
        for (int step = 0; step < steps; step++) {
            if (step % 32 == 0 || step == steps - 1) {
                try (LongPointer pu = new LongPointer(1);
                     LongPointer pr = new LongPointer(1)) {
                    var nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
                    int dev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
                    nativeOps.getMemoryPoolStats(dev, pu, pr);
                    long reservedNow = pr.get() / (1024 * 1024);
                    long jumped = (traceLastReserved > 0 && reservedNow - traceLastReserved > 2048)
                            ? reservedNow - traceLastReserved : 0;
                    System.err.printf("[DSP-TRACE] cdecode step=%d poolReserved=%dMB%s%n",
                            step, reservedNow, jumped > 0 ? "  <<< JUMP +" + jumped + "MB" : "");
                    traceLastReserved = reservedNow;
                }
            }
            if (state.stopTokenIds.contains(state.lastGeneratedToken)
                    || state.cachePosition >= state.maxKvLen
                    || (decodeWidth > 1 && state.cachePosition + decodeWidth > state.maxKvLen)) {
                break;
            }

            state.decodeInputIds.putScalar(
                    new long[]{0, 0}, state.lastGeneratedToken);
            for (int padCol = 1; padCol < decodeWidth; padCol++) {
                state.decodeInputIds.putScalar(new long[]{0, padCol}, state.lastGeneratedToken);
            }
            if (state.pleHasher != null && state.decodePleNgramIds != null) {
                state.pleHasher.writeSingleTokenInto(
                        state.decodePleNgramIds, state.lastGeneratedToken, state.plePrevTokens, true);
            }

            INDArray freshMask = null;
            boolean maskUpdatedOnDevice = false;
            if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                if (decodeWidth > 1) {
                    freshMask = DecoderInputBuilder.buildInGraphWindowMask(
                            DecoderInputBuilder.chainParents(1, decodeWidth),
                            state.cachePosition, 1, decodeWidth, state.maxKvLen, state.maskDtype);
                    state.decodeCausalMask.assign(freshMask);
                } else if (state.rotatingSlotMap != null) {
                    float maskValue =
                            state.maskDtype == DataType.HALF
                                    || state.maskDtype == DataType.FLOAT16
                                    ? -65504.0f : -1e9f;
                    float[] maskData = state.rotatingSlotMap.buildRotatingDecodeMask(
                            state.cachePosition, maskValue);
                    freshMask = Nd4j.create(
                            maskData, new long[]{1, 1, 1, state.maxKvLen}, 'c');
                    if (state.maskDtype != DataType.FLOAT) {
                        INDArray cast = freshMask.castTo(state.maskDtype);
                        freshMask.close();
                        freshMask = cast;
                    }
                    state.decodeCausalMask.assign(freshMask);
                } else if (step > 0 && state.decodeCausalMask.rank() == 4
                        && state.cachePosition >= 0 && state.cachePosition < state.decodeCausalMask.size(3)) {
                    // Monotonic KV: unmask only the newly written column in-place on device,
                    // avoiding a 48KB CPU allocation + H2D upload on every decode token.
                    state.decodeCausalMask.get(
                            NDArrayIndex.point(0), NDArrayIndex.point(0),
                            NDArrayIndex.point(0), NDArrayIndex.point(state.cachePosition)).assign(0.0f);
                    maskUpdatedOnDevice = true;
                } else {
                    // In-graph attention writes this token's KV before attending.
                    // Unlike external-scatter decode, self must already be visible.
                    freshMask = DecoderInputBuilder.buildInGraphDecodeMask(
                            state.cachePosition, state.maxKvLen, state.maskDtype);
                    state.decodeCausalMask.assign(freshMask);
                }
            }
            if (state.decodePositionOffset != null) {
                state.decodePositionOffset.putScalar(
                        new long[]{}, (long) state.cachePosition);
            }
            if (state.decodeCachePosition != null) {
                long physicalSlot = state.rotatingSlotMap != null
                        ? state.rotatingSlotMap.physicalSlot(state.cachePosition)
                        : state.cachePosition;
                state.decodeCachePosition.putScalar(new long[]{}, physicalSlot);
            }

            if (freshMask != null) {
                Nd4j.getExecutioner().commit();
                freshMask.close();
            }
            state.decodeInputIds.syncToDevice();
            if (state.decodePleNgramIds != null) {
                state.decodePleNgramIds.syncToDevice();
            }
            if (!maskUpdatedOnDevice && state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                state.decodeCausalMask.syncToDevice();
            }
            if (state.decodePositionOffset != null) {
                state.decodePositionOffset.syncToDevice();
            }
            if (state.decodeCachePosition != null) {
                state.decodeCachePosition.syncToDevice();
            }

            Map<String, INDArray> outputs = decoder.outputDirect(
                    decodeInputs, decodeOutputsArr);
            INDArray logits = outputs.get(state.logitsName);
            if (logits == null) {
                throw new IllegalStateException(
                        "Constrained decode did not return logits '" + state.logitsName
                                + "': " + outputs.keySet());
            }
            int nextToken = sampleToken(
                    logits, 0, state.sampling, state.generatedSoFar, state.rng,
                    state.constraintMasker, tokenizer, state.stopTokenIds,
                    stopFloor(state.sampling, state.generatedSoFar.size(), state.stopTokenIds));
            logits.close();

            boolean copiedRecurrentState = false;
            for (ModelIOConfig.RecurrentStatePair pair : state.recurrentStates) {
                INDArray updated = outputs.get(pair.outputName);
                INDArray retained = state.recurrentStateBuffers.get(pair.inputName);
                if (updated != null && retained != null) {
                    retained.assign(updated);
                    copiedRecurrentState = true;
                }
            }
            if (copiedRecurrentState) {
                Nd4j.getExecutioner().commit();
            }
            closeGeneratedKvOutputs(outputs, state.kvInputNames);
            for (INDArray output : outputs.values()) {
                if (output != null && !output.wasClosed()) {
                    output.close();
                }
            }

            state.releaseRecurrentCopyDonors();
            state.cachePosition++;
            state.lastGeneratedToken = nextToken;
            state.generatedSoFar.add(nextToken);
            callGenerated.add(nextToken);

            if (state.stopTokenIds.contains(nextToken)
                    || matchesConfiguredStopSequence(state.generatedSoFar)) {
                break;
            }
        }

        List<Integer> callTokens = isContinuation
                ? callGenerated
                : new ArrayList<>(state.generatedSoFar);
        int[] tokenIds = callTokens.stream().mapToInt(Integer::intValue).toArray();
        boolean hitEos = tokenIds.length > 0
                && state.stopTokenIds.contains(tokenIds[tokenIds.length - 1]);
        boolean hitStopSequence = matchesConfiguredStopSequence(state.generatedSoFar);
        state.eosReached = state.eosReached || hitEos || hitStopSequence;
        updateResidentTokenIds(state);

        String text = decodeGeneratedText(tokenIds, state.stopTokenIds);
        long timeMs = System.currentTimeMillis() - startTime;
        if (state.constraintMasker != null) {
            log.info("[Constraint] Constrained in-graph KV decode complete: "
                            + "callTokens={} cachePosition={} eos={} emittedText={}",
                    callTokens.size(), state.cachePosition, hitEos,
                    state.constraintMasker.getEmittedText());
        } else {
            log.info("[GGUF-KV] Per-step in-graph KV decode complete: "
                            + "callTokens={} cachePosition={} eos={} ({} ms)",
                    callTokens.size(), state.cachePosition, hitEos, timeMs);
        }

        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(tokenIds.length)
                .promptTokenCount(state.promptTokenCount)
                .totalTokenCount(state.promptTokenCount + state.generatedSoFar.size())
                .finishReason(hitStopSequence ? GenerationResult.FinishReason.STOP_SEQUENCE
                        : hitEos ? GenerationResult.FinishReason.EOS
                        : GenerationResult.FinishReason.MAX_TOKENS)
                .generationTimeMs(timeMs)
                .tokensPerSecond(
                        timeMs > 0 ? tokenIds.length * 1000.0 / timeMs : 0.0)
                .steadyStateTokensPerSecond(0.0)
                .lateSteadyStateTokensPerSecond(0.0)
                .effectiveTokensPerSecond(
                        timeMs > 0 ? tokenIds.length * 1000.0 / timeMs : 0.0)
                .sessionId(state.sessionId)
                .build();
    }

    /**
     * Multi-token speculative verification loop for constrained in-graph KV decoding (JSON schemas,
     * tool-call grammars). Keeps the frozen {@code [1, decodeWidth]} DSP/CUDA-graph plan shape stable
     * across rounds while verifying drafted tokens through {@link ConstraintMasker}.
     */
    private GenerationResult runInGraphConstrainedSpeculativeDecode(
            InGraphKvState state,
            int remainingTokens,
            boolean isContinuation,
            long startTime) {
        int decodeWidth = (int) state.decodeInputIds.size(1);
        int maxDraftK = decodeWidth - 1;
        NgramSpeculator speculator = NgramSpeculator.withWideSuffixCopy(
                3, Math.min(8, Math.max(1, maxDraftK)), Math.max(1, maxDraftK));

        List<Integer> callGenerated = new ArrayList<>();
        List<Integer> historyForDraft = new ArrayList<>();
        if (state.residentTokenIds != null) {
            for (int tid : state.residentTokenIds) {
                historyForDraft.add(tid);
            }
        }
        if (historyForDraft.isEmpty() && state.generatedSoFar != null) {
            historyForDraft.addAll(state.generatedSoFar);
        }

        Map<String, INDArray> liveKv =
                state.isQuantizedV2 ? state.quantizedKvBuffers : state.staticKvBuffers;
        Map<String, INDArray> decodeInputs = new HashMap<>();
        decodeInputs.put(state.inputIdsName, state.decodeInputIds);
        if (state.causalMaskName != null && state.decodeCausalMask != null) {
            decodeInputs.put(state.causalMaskName, state.decodeCausalMask);
        }
        if (state.posOffsetName != null && state.decodePositionOffset != null) {
            decodeInputs.put(state.posOffsetName, state.decodePositionOffset);
        }
        if (state.cachePosName != null && state.decodeCachePosition != null) {
            decodeInputs.put(state.cachePosName, state.decodeCachePosition);
        }
        if (state.actualSeqLenName != null && state.decodeActualSequenceLength != null) {
            decodeInputs.put(state.actualSeqLenName, state.decodeActualSequenceLength);
        }
        if (liveKv != null) {
            for (Map.Entry<String, INDArray> entry : liveKv.entrySet()) {
                if (decoder.hasVariable(entry.getKey())) {
                    decodeInputs.put(entry.getKey(), entry.getValue());
                }
            }
        }
        putRecurrentCommitFlag(decodeInputs);
        String[] decodeOutputsArr = state.decodeOutputNames.toArray(new String[0]);

        int remaining = Math.max(0, remainingTokens);
        int totalProposed = 0;
        int totalAccepted = 0;
        int specRounds = 0;

        log.info("[Constraint-Spec] Entering constrained speculative in-graph KV decode loop: remainingTokens={} width={}",
                remaining, decodeWidth);

        while (remaining > 0) {
            if (state.stopTokenIds.contains(state.lastGeneratedToken)
                    || state.cachePosition + decodeWidth > state.maxKvLen
                    || (state.constraintMasker != null && state.constraintMasker.isComplete())) {
                break;
            }

            int[] rawDrafts = speculator.speculate(historyForDraft);
            int maxAllowedDrafts = Math.min(maxDraftK, Math.max(0, remaining - 1));
            int draftCount = rawDrafts != null ? Math.min(rawDrafts.length, maxAllowedDrafts) : 0;
            int wActive = draftCount + 1;

            state.decodeInputIds.putScalar(new long[]{0, 0}, state.lastGeneratedToken);
            for (int j = 0; j < draftCount; j++) {
                state.decodeInputIds.putScalar(new long[]{0, j + 1}, rawDrafts[j]);
            }
            for (int j = wActive; j < decodeWidth; j++) {
                state.decodeInputIds.putScalar(new long[]{0, j}, state.lastGeneratedToken);
            }

            INDArray freshMask = null;
            if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                freshMask = DecoderInputBuilder.buildInGraphWindowMask(
                        DecoderInputBuilder.chainParents(wActive, decodeWidth),
                        state.cachePosition, wActive, decodeWidth, state.maxKvLen, state.maskDtype);
                state.decodeCausalMask.assign(freshMask);
            }
            if (state.decodePositionOffset != null) {
                state.decodePositionOffset.putScalar(new long[]{}, (long) state.cachePosition);
            }
            if (state.decodeCachePosition != null) {
                state.decodeCachePosition.putScalar(new long[]{}, (long) state.cachePosition);
            }
            if (state.decodeActualSequenceLength != null) {
                state.decodeActualSequenceLength.putScalar(new long[]{}, (long) wActive);
                state.decodeActualSequenceLength.syncToDevice();
            }
            if (freshMask != null) {
                Nd4j.getExecutioner().commit();
                freshMask.close();
            }
            state.decodeInputIds.syncToDevice();
            if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                state.decodeCausalMask.syncToDevice();
            }
            if (state.decodePositionOffset != null) {
                state.decodePositionOffset.syncToDevice();
            }
            if (state.decodeCachePosition != null) {
                state.decodeCachePosition.syncToDevice();
            }

            Map<String, INDArray> outputs = decoder.outputDirect(decodeInputs, decodeOutputsArr);
            INDArray logits = outputs.get(state.logitsName);
            if (logits == null) {
                throw new IllegalStateException(
                        "Constrained speculative decode did not return logits '" + state.logitsName
                                + "': " + outputs.keySet());
            }

            ConstrainedSpecVerifyResult verified = verifyConstrainedDraftWindow(
                    logits, rawDrafts, draftCount, remaining,
                    state.sampling, state.generatedSoFar, state.rng,
                    state.constraintMasker, tokenizer, state.stopTokenIds,
                    () -> matchesConfiguredStopSequence(state.generatedSoFar));
            logits.close();

            closeGeneratedKvOutputs(outputs, state.kvInputNames);
            for (INDArray output : outputs.values()) {
                if (output != null && !output.wasClosed()) {
                    output.close();
                }
            }

            state.releaseRecurrentCopyDonors();
            int emittedCount = verified.emittedTokens.size();
            state.cachePosition += emittedCount;
            if (emittedCount > 0) {
                state.lastGeneratedToken = verified.emittedTokens.get(emittedCount - 1);
                callGenerated.addAll(verified.emittedTokens);
                historyForDraft.addAll(verified.emittedTokens);
            }
            remaining -= emittedCount;
            if (draftCount > 0) {
                totalProposed += draftCount;
                totalAccepted += verified.draftAccepted;
                specRounds++;
                speculator.recordOutcome(draftCount, verified.draftAccepted);
            }

            if (verified.stopped || emittedCount == 0) {
                break;
            }
        }

        if (totalProposed > 0) {
            cumulativeSpeculativeProposed.addAndGet(totalProposed);
            cumulativeSpeculativeAccepted.addAndGet(totalAccepted);
            cumulativeSpeculativeSteps.addAndGet(specRounds);
            lastSpeculativeAcceptanceRate = (double) totalAccepted / (double) totalProposed;
        }

        List<Integer> callTokens = isContinuation
                ? callGenerated
                : new ArrayList<>(state.generatedSoFar);
        int[] tokenIds = callTokens.stream().mapToInt(Integer::intValue).toArray();
        boolean hitEos = tokenIds.length > 0
                && state.stopTokenIds.contains(tokenIds[tokenIds.length - 1]);
        boolean hitStopSequence = matchesConfiguredStopSequence(state.generatedSoFar);
        state.eosReached = state.eosReached || hitEos || hitStopSequence;
        updateResidentTokenIds(state);

        String text = decodeGeneratedText(tokenIds, state.stopTokenIds);
        long timeMs = System.currentTimeMillis() - startTime;
        log.info("[Constraint-Spec] Complete: callTokens={} proposed={} accepted={} rounds={} cachePosition={} ({} ms)",
                callTokens.size(), totalProposed, totalAccepted, specRounds, state.cachePosition, timeMs);

        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(tokenIds.length)
                .promptTokenCount(state.promptTokenCount)
                .totalTokenCount(state.promptTokenCount + state.generatedSoFar.size())
                .finishReason(hitStopSequence ? GenerationResult.FinishReason.STOP_SEQUENCE
                        : hitEos ? GenerationResult.FinishReason.EOS
                        : GenerationResult.FinishReason.MAX_TOKENS)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? tokenIds.length * 1000.0 / timeMs : 0.0)
                .steadyStateTokensPerSecond(0.0)
                .lateSteadyStateTokensPerSecond(0.0)
                .effectiveTokensPerSecond(timeMs > 0 ? tokenIds.length * 1000.0 / timeMs : 0.0)
                .sessionId(state.sessionId)
                .build();
    }

    // ==================== Continue-generation session API ====================

    /**
     * Start a resumable {@link GenerationSession}, sized to the pipeline's context ceiling.
     * Capacity is resolved as (first non-zero): {@code config.sessionCapacity}, then
     * {@code config.maxKvCacheLength - promptLen}, then {@code config.maxNewTokens}. To use the model's
     * full context window as the ceiling, set {@code maxKvCacheLength} to the context window (e.g. 512).
     *
     * @see #startSession(String, int)
     */
    public GenerationSession startSession(String prompt) {
        return startSession(prompt, -1);
    }

    /**
     * Start a resumable generation session with an explicit total continuation capacity (in new tokens).
     *
     * <p>The session prefills the prompt ONCE and pre-sizes its STATIC KV buffer to
     * {@code promptLen + capacity}. Subsequent {@link GenerationSession#continueGeneration(int)} calls
     * resume autoregressive decoding from the retained in-graph KV cache and current cache position —
     * no session reset, no re-prefill. Decoding is hard-bounded by the buffer: once it fills, continue
     * returns {@link GenerationResult.FinishReason#MAX_TOKENS} ("context full").</p>
     *
     * <p><b>Continuation contract.</b> For greedy decoding with the default repetition penalty, one
     * logical generation spread over K session calls is <em>numerically identical</em> to a single
     * {@code generate()} of the summed budget — {@code generate(N)} then {@code continueGeneration(M)}
     * equals {@code generate(N+M)}, token-for-token. With sampling ({@code temperature>0}) or a
     * repetition penalty {@code != 1.0} the continuation is valid but not bit-identical to a single call
     * (the Java/C++ RNG and the per-invocation penalty history do not carry across the seam).</p>
     *
     * <p><b>Threading.</b> A session is thread-confined: it must be driven from the thread that created
     * it (the decoder's {@code InferenceSession} and frozen plan are thread-affine). Only one session may
     * be active on a pipeline at a time; opening a second, or calling {@code generate(String,int)} while a
     * session is open, throws. Coordination is lock-free — no monitor is held across a native decode, so
     * misuse fails fast rather than deadlocking.</p>
     *
     * @param prompt   the input text prompt (chat template applied if configured)
     * @param capacity total new-token capacity for the session's lifetime; {@code <= 0} resolves from config
     * @return an open {@link GenerationSession}; call {@code generate(...)} to produce the first tokens
     */
    public GenerationSession startSession(String prompt, int capacity) {
        int[] promptTokenIds = encodePromptToIds(prompt);
        return startSessionFromTokenIds(promptTokenIds, capacity);
    }

    private GenerationSession startSessionFromTokenIds(int[] promptTokenIds, int capacity) {
        int restoreDevice = switchToDecoderDevice("start-session");
        try {
            if (embedTokens != null || !ModelIOConfig.isInGraphKvCache(decoder)) {
                throw new UnsupportedOperationException(
                        "GenerationSession continuation is currently supported only for single-model "
                        + "in-graph-KV (GGUF) decoders.");
            }
            if (config.getKvContinuationMode() == KvContinuationMode.GROWABLE) {
                throw new UnsupportedOperationException(
                        "KvContinuationMode.GROWABLE is not yet implemented (follow-up ADR). Use "
                        + "STATIC_CONTEXT_CEILING and size maxKvCacheLength to the model's context window.");
            }
            if (activeSession.get() != null) {
                throw new IllegalStateException("A GenerationSession is already active on this pipeline; close it first.");
            }
            int resolvedCapacity = resolveSessionCapacity(capacity, promptTokenIds.length);
            long startTime = System.currentTimeMillis();
            ModelIOConfig.KVCacheNames kvInputNames = ModelIOConfig.findKVCacheInputNames(decoder);

            // Transfer a compatible fixed-buffer state from the pipeline cache into this session.
            // Capacity participates in the native plan shape, so a mismatch requires a full teardown;
            // identical capacities reuse the plan, CUDA graph, KV/recurrent buffers, and input addresses.
            boolean fixedBuffers = config.getMaxPrefillLength() > 0;
            InGraphKvState reuseState = null;
            if (cachedFixedBufferState != null) {
                InGraphKvState candidate = cachedFixedBufferState;
                cachedFixedBufferState = null;
                // The frozen window is part of the plan shape too. Reusing a W-wide
                // speculative plan for a scalar policy computes W rows per token to keep
                // one (27B NVFP4 greedy: 9.94 vs 10.36 tok/s on a width-1 plan), so a
                // policy whose window differs re-freezes at its own width.
                DecodePolicy sessionPolicy = activeDecodePolicy();
                int expectedWindow = Math.max(1, sessionPolicy.windowMax);
                long expectedMaxKvLen = resolveFixedBufferMaxKvLen(config, resolvedCapacity, expectedWindow);
                int expectedPrefillSeqLen = expectedFixedBufferPrefillSeqLen(
                        kvInputNames, sessionPolicy, expectedMaxKvLen, promptTokenIds.length);
                boolean windowMatches = candidate.decodeInputIds != null
                        && candidate.decodeInputIds.size(1) == expectedWindow;
                // Same signature as the one-shot guard: a prefix-cache suffix state (prefillSeqLen =
                // its prompt length) reaches this cache through closeSession, and with a configured
                // maxKvCacheLength its envelope equals the expected one.
                if (fixedBuffers && !candidate.closed
                        && candidate.prefillSeqLen == expectedPrefillSeqLen
                        && candidate.maxKvLen == expectedMaxKvLen && windowMatches) {
                    reuseState = candidate;
                    log.info("[GenerationSession] reusing fixed-buffer DSP state (maxKvLen={})",
                            expectedMaxKvLen);
                } else {
                    try {
                        flushDeferredPrefixCacheStore(candidate, candidate.kvInputNames != null ? candidate.kvInputNames : kvInputNames);
                    } catch (Exception e) {
                        log.warn("[KvPrefixBlockPool] deferred store on session signature mismatch failed: {}", e.getMessage());
                    }
                    candidate.close();
                }
            }

            // ── Prefix cache lookup for session start ──────────────────────────────────────────
            // Variable-shape suffix prefill (prefillSuffixOnlyAndFreeze) is only for non-fixed-buffer
            // pipelines; fixed-buffer chunked prefill restores prefixBlockPool blocks in-place inside
            // prefillWarmupAndFreeze without breaking the frozen [1, prefillSeqLen]/[1, maxKvLen] envelope.
            InGraphKvState state = null;
            if (!fixedBuffers && prefixBlockPool != null && reuseState == null) {
                List<ModelIOConfig.RecurrentStatePair> recurrentStates =
                        ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
                long roughMaxKvLen = (long) promptTokenIds.length + resolvedCapacity;
                int kvCap = config.getMaxKvCacheLength();
                if (kvCap > 0 && roughMaxKvLen > kvCap) roughMaxKvLen = kvCap;
                PrefixHitContext hit = attemptPrefixCacheHit(
                        promptTokenIds, kvInputNames, roughMaxKvLen, recurrentStates);
                if (hit != null) {
                    state = prefillSuffixOnlyAndFreeze(promptTokenIds, resolvedCapacity, kvInputNames, startTime, hit);
                }
            }
            if (state == null) {
                state = prefillWarmupAndFreeze(
                        promptTokenIds, resolvedCapacity, kvInputNames, startTime, reuseState);
                if (state.terminalResult != null && reuseState != null && state != reuseState) {
                    reuseState.close();
                }
                // Store completed prefill in prefix cache for future reuse.
                // Skip MTP/draft pipelines (fixed-buffer restore excludes them), and defer
                // non-recurrent sessions until session close so D2H/disk KV copies never delay TTFT
                // (decode only appends at >= actualPrefillLen, leaving [0..actualPrefillLen) intact).
                if (prefixBlockPool != null && state.staticKvBuffers != null && state.terminalResult == null
                        && state.mtpSession == null && state.draftModel == null) {
                    List<ModelIOConfig.RecurrentStatePair> recurrentStates =
                            ModelIOConfig.findRecurrentStatePairs(decoder, ioConfig);
                    if (recurrentStates.isEmpty()) {
                        state.deferredPrefixCachePromptIds = Arrays.copyOf(promptTokenIds, state.actualPrefillLen);
                        state.deferredPrefixCachePrefillLen = state.actualPrefillLen;
                    } else {
                        storePrefillInPrefixCache(promptTokenIds, state.actualPrefillLen,
                                state.staticKvBuffers, kvInputNames, state.recurrentStateBuffers, recurrentStates);
                    }
                }
            }
            state.sessionId = SESSION_ID_COUNTER.incrementAndGet();
            state.ownerThreadId = Thread.currentThread().getId();
            state.sessionMaxNewTokens = resolvedCapacity;

            GenerationSession session = new GenerationSession(this, state, startTime);
            if (!activeSession.compareAndSet(null, session)) {
                state.close();
                throw new IllegalStateException("A GenerationSession opened concurrently on this pipeline.");
            }
            log.info("[GenerationSession] started id={} promptLen={} capacity={} maxKvLen={}",
                    state.sessionId, promptTokenIds.length, resolvedCapacity, state.maxKvLen);
            return session;
        } finally {
            restoreDevice(restoreDevice, "start-session");
        }
    }

    /**
     * Continue decoding from the pipeline's active session — a result-threaded convenience over
     * {@link GenerationSession#continueGeneration(int)}. The downstream self-heal loop calls this while
     * {@code prior.isTruncated()} and there is remaining context budget.
     *
     * @param prior         the previous result from the active session (its {@code sessionId} is validated)
     * @param maxNewTokens  up to this many additional tokens
     */
    public GenerationResult continueFrom(GenerationResult prior, int maxNewTokens) {
        GenerationSession session = activeSession.get();
        if (session == null) {
            throw new IllegalStateException("No active GenerationSession on this pipeline; call startSession() first.");
        }
        if (prior != null && prior.getSessionId() != 0L && prior.getSessionId() != session.getSessionId()) {
            throw new IllegalArgumentException("prior GenerationResult does not belong to the active session (id "
                    + prior.getSessionId() + " != " + session.getSessionId() + ").");
        }
        return session.continueGeneration(maxNewTokens);
    }

    private int resolveSessionCapacity(int capacityArg, int prefillLen) {
        if (capacityArg > 0) return capacityArg;
        if (config.getSessionCapacity() > 0) return config.getSessionCapacity();
        int kvCap = config.getMaxKvCacheLength();
        if (kvCap > 0) return Math.max(1, kvCap - prefillLen);
        return config.getMaxNewTokens();
    }

    static final long PREFIX_CACHE_MIN_AUTO_BYTES = 64L * 1024L * 1024L;
    static final long PREFIX_CACHE_STANDARD_CAP_BYTES = 512L * 1024L * 1024L;
    static final long PREFIX_CACHE_MAX_AUTO_BYTES = 4L * 1024L * 1024L * 1024L;

    /**
     * Resolve the default byte budget for the cross-request KV prefix block pool.
     *
     * <p>When a planned {@link GenerationRuntimeBudget.RuntimeEnvelope} is available, scales from
     * actual post-admission free memory headroom ({@code headroom / 4}) up to the model's full
     * KV envelope (capped at 4 GiB, floored at 64 MiB), so full-attention large-KV models on
     * high-VRAM hosts (e.g. 128 GiB Spark) cache long multi-turn prompts instead of evicting after
     * a few thousand tokens, while constrained GPUs never exceed safe headroom.</p>
     */
    static long resolvePrefixCacheDefaultBytes(GenerationRuntimeBudget.RuntimeEnvelope runtimeEnvelope) {
        if (runtimeEnvelope != null) {
            AutoFitAdmissionPlanner.AdmissionReceipt receipt = runtimeEnvelope.getAdmissionReceipt();
            long headroomBytes = (receipt != null && receipt.isAdmitted() && receipt.getHeadroomBytes() > 0L)
                    ? receipt.getHeadroomBytes()
                    : Math.max(0L, runtimeEnvelope.getAvailableMemoryBytes()
                            - runtimeEnvelope.estimatedWorkingMemoryBytes());
            if (headroomBytes > 0L) {
                long quarterHeadroom = headroomBytes / 4L;
                long estimatedKv = runtimeEnvelope.getEstimatedKvBytes();
                long targetCap = estimatedKv > 0L
                        ? Math.max(PREFIX_CACHE_STANDARD_CAP_BYTES,
                                Math.min(PREFIX_CACHE_MAX_AUTO_BYTES, estimatedKv))
                        : PREFIX_CACHE_MAX_AUTO_BYTES;
                return Math.max(PREFIX_CACHE_MIN_AUTO_BYTES, Math.min(targetCap, quarterHeadroom));
            }
        }
        return resolvePrefixCacheDefaultBytes();
    }

    private static long estimatePrefixBlockBytes(ModelMetadata meta, int blockSize) {
        if (meta != null && meta.getNumKvHeads() > 0 && meta.getHeadDim() > 0) {
            int attnLayers = meta.getAttentionLayers() > 0
                    ? meta.getAttentionLayers()
                    : Math.max(1, meta.getNumLayers());
            int elemBytes = meta.getKvElementBytes() > 0 ? meta.getKvElementBytes() : 2;
            long perToken = 2L * attnLayers * meta.getNumKvHeads() * meta.getHeadDim() * elemBytes;
            if (perToken > 0L) {
                return perToken * Math.max(1, blockSize);
            }
        }
        return Math.max(1, blockSize) * 4096L;
    }

    /**
     * Fallback heuristic when no runtime envelope is available: 10% of the device's total memory,
     * capped at 512 MB, minimum 64 MB.
     */
    private static long resolvePrefixCacheDefaultBytes() {
        try {
            DeviceMemoryManager mgr = DeviceMemoryManager.getInstance();
            var dev = mgr.getDefaultDevice();
            long totalDeviceBytes = (dev != null) ? dev.getTotalMemory() : 0L;
            if (totalDeviceBytes <= 0) return 256L * 1024 * 1024; // 256 MB fallback
            long tenPercent = totalDeviceBytes / 10;
            return Math.max(PREFIX_CACHE_MIN_AUTO_BYTES, Math.min(PREFIX_CACHE_STANDARD_CAP_BYTES, tenPercent));
        } catch (Exception e) {
            return 256L * 1024 * 1024; // 256 MB fallback
        }
    }

    /**
     * Resolve the physical KV/mask rows of a fixed-buffer plan: the ONE derivation shared by the
     * fixed-buffer sizing ({@code prefillWarmupAndFreeze}, {@code generateNative}) and both reuse
     * guards ({@code generateSimpleWithInGraphKvCache}, {@link #startSession(String, int)}).
     *
     * <p>When {@code maxKvCacheLength} is configured, prefill allocates that complete envelope
     * regardless of the call's decode capacity and window; later calls with a smaller active decode
     * length compare against the configured envelope instead of shrinking the expected shape and
     * discarding a reusable plan. Without an explicit ceiling the envelope is
     * {@code maxPrefillLength + requestedDecodeCapacity + (decodeWindow - 1)}. It does not depend on
     * the prompt, so a retained state matches every later request with the same capacity and window,
     * and it fits every admitted prompt ({@code promptLength <= maxPrefillLength}, see
     * {@link #requirePrefillCapacity}): such a prompt decodes {@code requestedDecodeCapacity} tokens
     * and its last step still writes its whole W-row window. The requested decode capacity and window
     * remain part of the frozen shape.</p>
     */
    static long resolveFixedBufferMaxKvLen(
            GenerationPipelineConfig config, int requestedDecodeCapacity, int decodeWindow) {
        Objects.requireNonNull(config, "config");
        if (config.getMaxPrefillLength() <= 0) {
            throw new IllegalArgumentException("Fixed-buffer capacity requires maxPrefillLength > 0");
        }
        if (requestedDecodeCapacity < 0) {
            throw new IllegalArgumentException("Requested decode capacity cannot be negative");
        }
        if (decodeWindow < 1) {
            throw new IllegalArgumentException("Decode window must be at least one row, got " + decodeWindow);
        }
        int configuredKvCap = config.getMaxKvCacheLength();
        return configuredKvCap > 0
                ? configuredKvCap
                : (long) config.getMaxPrefillLength() + requestedDecodeCapacity + (decodeWindow - 1L);
    }

    /**
     * The decode window W a fixed-buffer plan freezes for a request: the policy's window, widened to a
     * retained plan's wider window (a narrower policy runs on that plan as activeWindow = 1, ADR 0106).
     */
    private static int frozenDecodeWindow(DecodePolicy policy, InGraphKvState retained) {
        int width = Math.max(1, policy.windowMax);
        if (retained != null && retained.decodeInputIds != null && retained.decodeInputIds.size(1) > width) {
            width = (int) retained.decodeInputIds.size(1);
        }
        return width;
    }

    /** Package-visible retained fixed-buffer state accessor for reuse inspection fixtures. */
    InGraphKvState retainedFixedBufferStateForInspection() {
        return cachedFixedBufferState;
    }

    /** Returns the prefix block pool holding hit/miss statistics, or null when prefix caching is disabled. */
    public KvPrefixBlockPool getPrefixCacheStats() {
        return prefixBlockPool;
    }

    /** Device-guarded native decode step for a session (with capacity clamp for continuation). */
    GenerationResult decodeInSession(InGraphKvState state, int maxNewTokens, boolean isContinuation) {
        return decodeInSession(state, maxNewTokens, isContinuation, false);
    }

    /** Device-guarded native decode step for a session with optional streaming soft-stop boundary. */
    GenerationResult decodeInSession(InGraphKvState state, int maxNewTokens,
                                     boolean isContinuation, boolean softChunkStop) {
        int restoreDevice = switchToDecoderDevice("session-decode");
        try {
            if (isContinuation) {
                int available = state.remainingCapacity();
                if (available <= 0 || maxNewTokens <= 0) {
                    return GenerationResult.builder()
                            .text("").tokenIds(new int[0]).generatedTokenCount(0)
                            .promptTokenCount(state.promptTokenCount)
                            .totalTokenCount(state.promptTokenCount + state.generatedSoFar.size())
                            .finishReason(GenerationResult.FinishReason.MAX_TOKENS)
                            .sessionId(state.sessionId)
                            .build();
                }
                if (maxNewTokens > available) {
                    maxNewTokens = available;
                    softChunkStop = false;
                }
            }
            return runInGraphNativeDecode(state, maxNewTokens, isContinuation,
                    System.currentTimeMillis(), softChunkStop);
        } finally {
            restoreDevice(restoreDevice, "session-decode");
        }
    }

    /**
     * Feed tokens into the frozen decode graph WITHOUT sampling (a "continue:" nudge), writing their
     * K/V and advancing the cache position so the next continueGeneration() resumes after them.
     *
     * <p>To keep the resume invariant ("the last token is unwritten"), this writes the current
     * last-generated token plus all but the final appended token, and designates the final appended
     * token as the new unwritten last.</p>
     */
    void appendInSession(InGraphKvState state, int[] tokens) {
        if (tokens == null || tokens.length == 0) return;
        int restoreDevice = switchToDecoderDevice("session-append");
        try {
            // Tokens whose K/V must be committed now: [oldLast, tokens[0..k-2]]. tokens[k-1] becomes the
            // new unwritten last.
            List<Integer> toFeed = new ArrayList<>();
            toFeed.add(state.lastGeneratedToken);
            for (int i = 0; i < tokens.length - 1; i++) toFeed.add(tokens[i]);

            for (int feed : toFeed) {
                if (state.remainingCapacity() <= 0) {
                    log.warn("[GenerationSession] append hit KV capacity at cachePosition={}", state.cachePosition);
                    break;
                }
                state.decodeInputIds.putScalar(new long[]{0, 0}, feed);
                if (state.pleHasher != null && state.decodePleNgramIds != null) {
                    state.pleHasher.writeSingleTokenInto(
                            state.decodePleNgramIds, feed, state.plePrevTokens, true);
                }
                if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                    if (state.rotatingSlotMap != null) {
                        float maskVal = (state.maskDtype == DataType.HALF || state.maskDtype == DataType.FLOAT16)
                                ? -65504.0f : -1e9f;
                        float[] maskData = state.rotatingSlotMap.buildRotatingDecodeMask(
                                state.cachePosition, maskVal);
                        INDArray fresh = Nd4j.create(maskData, new long[]{1, 1, 1, state.maxKvLen}, 'c');
                        if (state.maskDtype != DataType.FLOAT) {
                            INDArray cast = fresh.castTo(state.maskDtype);
                            fresh.close();
                            fresh = cast;
                        }
                        state.decodeCausalMask.assign(fresh);
                        fresh.close();
                    } else {
                        INDArray fresh = DecoderInputBuilder.buildInGraphDecodeMask(
                                state.cachePosition - 1, state.maxKvLen, state.maskDtype);
                        state.decodeCausalMask.assign(fresh);
                        fresh.close();
                    }
                }
                if (state.decodePositionOffset != null) state.decodePositionOffset.putScalar(new long[]{}, (long) state.cachePosition);
                if (state.decodeCachePosition != null) {
                    long physSlot = (state.rotatingSlotMap != null)
                            ? state.rotatingSlotMap.physicalSlot(state.cachePosition)
                            : state.cachePosition;
                    state.decodeCachePosition.putScalar(new long[]{}, physSlot);
                }
                if (state.decodeActualSequenceLength != null) state.decodeActualSequenceLength.putScalar(new long[]{}, 1L);
                Nd4j.getExecutioner().commit();
                state.decodeInputIds.syncToDevice();
                if (state.decodePleNgramIds != null) state.decodePleNgramIds.syncToDevice();
                if (state.decodeCausalMask != null && !state.decodeCausalMask.isEmpty()) {
                    state.decodeCausalMask.syncToDevice();
                }
                if (state.decodePositionOffset != null) state.decodePositionOffset.syncToDevice();
                if (state.decodeCachePosition != null) state.decodeCachePosition.syncToDevice();
                if (state.decodeActualSequenceLength != null) state.decodeActualSequenceLength.syncToDevice();
                for (INDArray kv : state.staticKvBuffers.values()) kv.syncToDevice();
                for (INDArray rs : state.recurrentStateBuffers.values()) rs.syncToDevice();

                Map<String, INDArray> decodeInputMap = new HashMap<>();
                decodeInputMap.put(state.inputIdsName, state.decodeInputIds);
                if (state.decodePleNgramIds != null) {
                    decodeInputMap.put(PleNgramHasher.PLE_NGRAM_IDS_INPUT, state.decodePleNgramIds);
                }
                if (state.causalMaskName != null && state.decodeCausalMask != null) decodeInputMap.put(state.causalMaskName, state.decodeCausalMask);
                if (state.posOffsetName != null && state.decodePositionOffset != null) decodeInputMap.put(state.posOffsetName, state.decodePositionOffset);
                if (state.cachePosName != null && state.decodeCachePosition != null) decodeInputMap.put(state.cachePosName, state.decodeCachePosition);
                if (state.actualSeqLenName != null && state.decodeActualSequenceLength != null) {
                    decodeInputMap.put(state.actualSeqLenName, state.decodeActualSequenceLength);
                }
                for (Map.Entry<String, INDArray> e : state.staticKvBuffers.entrySet()) {
                    if (decoder.hasVariable(e.getKey())) decodeInputMap.put(e.getKey(), e.getValue());
                }
                for (Map.Entry<String, INDArray> e : state.recurrentStateBuffers.entrySet()) {
                    if (decoder.hasVariable(e.getKey())) decodeInputMap.put(e.getKey(), e.getValue());
                }

                // outputDirect stays on the frozen plan (plain output() may clear session caches).
                // Request exactly the frozen target plan's outputs: the plan is keyed on its
                // requested-output set, so the reduced per-step list would select (and leave
                // current) a different plan, which the next native decode handoff rejects.
                List<String> appendOutputs = state.nativeTargetOutputNames != null
                        && !state.nativeTargetOutputNames.isEmpty()
                        ? state.nativeTargetOutputNames : state.decodeOutputNames;
                putRecurrentCommitFlag(decodeInputMap);
                Map<String, INDArray> outputs = decoder.outputDirect(
                        decodeInputMap, appendOutputs.toArray(new String[0]));
                INDArray logits = outputs.get(state.logitsName);
                if (logits != null) logits.close();   // appended tokens are given, not sampled
                for (ModelIOConfig.RecurrentStatePair pair : state.recurrentStates) {
                    INDArray updated = outputs.get(pair.outputName);
                    if (updated != null) {
                        INDArray buf = state.recurrentStateBuffers.get(pair.inputName);
                        if (buf != null) buf.assign(updated);
                        updated.close();
                    }
                }
                closeGeneratedKvOutputs(outputs, state.kvInputNames);
                // Other target outputs (accepted-prefix checkpoints) are not consumed by append.
                for (INDArray unconsumed : outputs.values()) closeOutput(unconsumed);
                state.cachePosition += 1;
            }
            for (int t : tokens) state.generatedSoFar.add(t);
            state.lastGeneratedToken = tokens[tokens.length - 1];
            if (state.stopTokenIds.contains(state.lastGeneratedToken)) state.eosReached = true;
            updateResidentTokenIds(state);
        } finally {
            restoreDevice(restoreDevice, "session-append");
        }
    }

    /**
     * End a logical session. Fixed-buffer state is returned to the pipeline cache instead of being
     * destroyed, because the frozen DSP plan captures its device addresses. Variable-shape and
     * terminal states are released immediately.
     */
    void closeSession(GenerationSession session, InGraphKvState state) {
        clearActiveSession(session);
        int restoreDevice = switchToDecoderDevice("session-close");
        try {
            if (config.getMaxPrefillLength() > 0
                    && !state.closed
                    && state.terminalResult == null) {
                // Keep state.deferredPrefixCachePromptIds attached to the retained fixed-buffer state so
                // consecutive same-conversation turns avoid multi-GB D2D + L3 disk D2H stalls between
                // turns. Flushes automatically on prompt divergence, state replacement, or pipeline close().
                InGraphKvState previous = cachedFixedBufferState;
                cachedFixedBufferState = state;
                if (previous != null && previous != state) {
                    try {
                        flushDeferredPrefixCacheStore(previous, previous.kvInputNames);
                    } catch (Exception e) {
                        log.warn("[KvPrefixBlockPool] deferred store on replaced session state failed: {}", e.getMessage());
                    }
                    previous.close();
                }
                log.info("[GenerationSession] returned fixed-buffer DSP state to pipeline cache (maxKvLen={})",
                        state.maxKvLen);
            } else {
                try {
                    flushDeferredPrefixCacheStore(state, state.kvInputNames);
                } catch (Exception e) {
                    log.warn("[KvPrefixBlockPool] deferred store on session close failed: {}", e.getMessage());
                }
                state.close();
            }
        } finally {
            restoreDevice(restoreDevice, "session-close");
        }
    }

    /** Lock-free clear of the active session (only if {@code session} is still the current one). */
    void clearActiveSession(GenerationSession session) {
        activeSession.compareAndSet(session, null);
    }

    /**
     * A resumable text-generation session that owns the retained in-graph KV cache and cache position,
     * so decoding can be continued across multiple calls without a session reset or re-prefill.
     *
     * <p>Obtain one via {@link GenerationPipeline#startSession(String, int)}. The first
     * {@link #generate(int)} runs the initial decode (prefill + warmup happened at start); subsequent
     * {@link #generate(int)} / {@link #continueGeneration(int)} continue from the retained cache. See the
     * continuation contract and threading notes on {@code startSession}. Always {@link #close()} the
     * session (try-with-resources) to release or return its native buffers to the fixed-buffer pool.</p>
     */
    public static final class GenerationSession implements AutoCloseable {
        private final GenerationPipeline pipeline;
        private final InGraphKvState state;
        private final long sessionId;
        private boolean firstGenerateDone;
        private boolean closed;

        /** Package-visible retained-state accessor for bootstrap/state inspection fixtures. */
        InGraphKvState retainedStateForInspection() {
            requireOpen();
            return state;
        }

        GenerationSession(GenerationPipeline pipeline, InGraphKvState state, long createTime) {
            this.pipeline = pipeline;
            this.state = state;
            this.sessionId = state.sessionId;
        }

        /** Opaque id used by {@link GenerationPipeline#continueFrom(GenerationResult, int)}. */
        public long getSessionId() { return sessionId; }
        /** True once a real EOS / stop token has been produced — continuation is then refused. */
        public boolean isEosReached() { requireOpen(); return state.eosReached; }
        /** Absolute position of the next-fed token in the KV buffer. */
        public int getCachePosition() { requireOpen(); return state.cachePosition; }
        /** New-token capacity remaining before the KV buffer or session token budget is full. */
        public int getRemainingCapacity() {
            requireOpen();
            int remaining = Math.max(0, state.remainingCapacity());
            if (!firstGenerateDone && state.sessionMaxNewTokens > 0) {
                int undelivered = state.generatedSoFar != null ? state.generatedSoFar.size() : 0;
                return Math.min(state.sessionMaxNewTokens, remaining + undelivered);
            }
            return remaining;
        }
        /** All tokens generated so far across every call in this session (prompt excluded). */
        public int[] getAllTokens() {
            requireOpen();
            return state.generatedSoFar == null ? new int[0]
                    : state.generatedSoFar.stream().mapToInt(Integer::intValue).toArray();
        }
        /** The clean cumulative text of the whole session (decoded from all tokens at once). */
        public String getFullText() { return pipeline.tokenizer.decode(getAllTokens(), false); }
        /** Cooperatively stop a running {@link #continueToCompletion(int)} loop at the next boundary. */
        public void cancel() { requireOpen(); state.cancelRequested = true; }

        private void requireOpen() {
            if (closed || state.closed) {
                throw new IllegalStateException("GenerationSession is closed.");
            }
        }

        private void checkThread() {
            if (Thread.currentThread().getId() != state.ownerThreadId) {
                throw new IllegalStateException("GenerationSession is thread-confined: created on thread "
                        + state.ownerThreadId + " but used on thread " + Thread.currentThread().getId()
                        + ". Drive the session from its creating thread.");
            }
        }

        /**
         * Generate up to {@code maxNewTokens} tokens. The FIRST call runs the initial decode (prefill and
         * warmup were done at {@code startSession}); subsequent calls continue from the retained KV cache
         * (equivalent to {@link #continueGeneration(int)}).
         */
        public GenerationResult generate(int maxNewTokens) {
            return generateChunk(maxNewTokens, false);
        }

        GenerationResult generateChunk(int maxNewTokens, boolean softChunkStop) {
            checkThread();
            requireOpen();
            if (!firstGenerateDone) {
                firstGenerateDone = true;
                if (state.terminalResult != null) {
                    state.eosReached = true;
                    return state.terminalResult;   // prefill produced EOS / no plan handle
                }
                return pipeline.decodeInSession(state, maxNewTokens, false, softChunkStop);
            }
            return continueChunk(maxNewTokens, softChunkStop);
        }

        /**
         * Continue decoding from the retained KV cache; up to {@code maxNewTokens} more tokens. The
         * returned result's {@code tokenIds} are only this call's new tokens (concatenate across calls to
         * reconstruct a single-shot sequence). Throws if the session has reached EOS.
         */
        public GenerationResult continueGeneration(int maxNewTokens) {
            return continueChunk(maxNewTokens, false);
        }

        GenerationResult continueChunk(int maxNewTokens, boolean softChunkStop) {
            checkThread();
            requireOpen();
            if (!firstGenerateDone) {
                throw new IllegalStateException("Call generate() first to run the initial decode.");
            }
            if (state.eosReached) {
                throw new IllegalStateException("Session reached EOS/stop; cannot continue past end-of-sequence.");
            }
            return pipeline.decodeInSession(state, maxNewTokens, true, softChunkStop);
        }

        /**
         * Continue in fixed-size steps until EOS, buffer-full, degenerate repetition, or {@link #cancel()}.
         * Returns a single combined result whose {@code tokenIds} are all tokens produced by this loop's
         * continuation calls. Uses the pipeline's configured {@link RepetitionGuard}.
         */
        public GenerationResult continueToCompletion(int stepTokens) {
            return continueToCompletion(stepTokens, pipeline.config.getRepetitionGuard());
        }

        /** As {@link #continueToCompletion(int)} but with an explicit degenerate-loop guard. */
        public GenerationResult continueToCompletion(int stepTokens, RepetitionGuard guard) {
            checkThread();
            requireOpen();
            if (stepTokens <= 0) stepTokens = 1;
            List<Integer> loopTokens = new ArrayList<>();
            long start = System.currentTimeMillis();
            RepetitionGuard.ThinkingLoopWatch thinkWatch =
                    (guard != null && guard.isThinkingLoopWatchEnabled()) ? guard.newThinkingLoopWatch() : null;
            if (thinkWatch != null && !state.generatedSoFar.isEmpty()) {
                for (int tok : state.generatedSoFar) {
                    thinkWatch.observeToken(tok);
                }
            }
            while (!state.eosReached && !state.cancelRequested && getRemainingCapacity() > 0) {
                GenerationResult step = continueGeneration(stepTokens);
                int[] stepIds = step.getTokenIds();
                for (int t : stepIds) loopTokens.add(t);
                if (stepIds.length == 0) break;   // nothing produced (capacity exhausted)
                if (thinkWatch != null) {
                    RepetitionGuard.TriggerReason reason = RepetitionGuard.TriggerReason.NONE;
                    for (int t : stepIds) {
                        reason = thinkWatch.observeToken(t);
                        if (reason != RepetitionGuard.TriggerReason.NONE) {
                            break;
                        }
                    }
                    if (reason != RepetitionGuard.TriggerReason.NONE) {
                        if (guard.hasGracefulThinkWrapUp() && !thinkWatch.isWrappedUp()
                                && !state.eosReached && getRemainingCapacity() > 0) {
                            int[] closeIds = guard.getThinkCloseTokenIds();
                            if (closeIds != null && closeIds.length > 0 && closeIds.length <= getRemainingCapacity()) {
                                log.info("ThinkingLoopWatch tripped ({}) in session {}; injecting graceful </think> wrap-up ({} tokens)",
                                        reason, state.sessionId, closeIds.length);
                                append(closeIds);
                                for (int cid : closeIds) {
                                    loopTokens.add(cid);
                                }
                                thinkWatch.markWrappedUp();
                                continue;
                            }
                        }
                        return buildLoopResult(loopTokens, GenerationResult.FinishReason.REPETITION, start);
                    }
                }
                if (guard != null && !guard.hasGracefulThinkWrapUp() && guard.isDegenerate(state.generatedSoFar)) {
                    return buildLoopResult(loopTokens, GenerationResult.FinishReason.REPETITION, start);
                }
            }
            GenerationResult.FinishReason reason =
                    state.eosReached ? GenerationResult.FinishReason.EOS
                    : state.cancelRequested ? GenerationResult.FinishReason.CANCELLED
                    : GenerationResult.FinishReason.MAX_TOKENS;
            return buildLoopResult(loopTokens, reason, start);
        }

        private GenerationResult buildLoopResult(List<Integer> loopTokens,
                                                 GenerationResult.FinishReason reason, long start) {
            int[] ids = loopTokens.stream().mapToInt(Integer::intValue).toArray();
            long timeMs = System.currentTimeMillis() - start;
            return GenerationResult.builder()
                    .text(pipeline.decodeGeneratedText(ids, state.stopTokenIds))
                    .tokenIds(ids).generatedTokenCount(ids.length)
                    .promptTokenCount(state.promptTokenCount)
                    .totalTokenCount(state.promptTokenCount + state.generatedSoFar.size())
                    .finishReason(reason)
                    .generationTimeMs(timeMs)
                    .tokensPerSecond(timeMs > 0 ? (ids.length * 1000.0 / timeMs) : 0)
                    .sessionId(state.sessionId)
                    .build();
        }

        /**
         * Feed {@code tokens} into the model WITHOUT sampling (a "continue:" nudge), writing their K/V and
         * advancing the cache position so the next {@link #continueGeneration(int)} resumes after them.
         * Must be called after the first {@link #generate(int)}.
         */
        public void append(int[] tokens) {
            checkThread();
            requireOpen();
            if (!firstGenerateDone) throw new IllegalStateException("Call generate() before append().");
            if (state.eosReached) throw new IllegalStateException("Session reached EOS; cannot append.");
            pipeline.appendInSession(state, tokens);
        }

        /**
         * Override the speculative draft depth (K) for the NEXT session decode calls, at this invocation
         * boundary. The session retains the sampling configuration captured at start (see
         * {@link GenerationPipeline#setSamplingConfig}); this control exists for the same-session K-transition
         * contract: the reviewer's P02 evidence requires forcing K=1 → K=0 → K=1 within one continuing
         * session with the retained predictor state, which the pipeline-level setter cannot reach (an open
         * session deliberately keeps its captured sampler).
         *
         * <p>REAL DEPTH CONTROL (review round 4, finding 1): the requested integer is retained on the
         * session state and resolved at each decode call against the adaptive bucket and the frozen plan
         * capacity. The decode strategy is NOT rewritten here: a session that owns MTP predictor resources
         * keeps them attached at K=0, so the native loop takes the resource-present K=0 path (scalar-only
         * target steps WITH predictor maintenance) instead of bypassing the maintenance implementation.
         * The override affects only the depth/strategy resolution for subsequent
         * {@code continueGeneration}/{@code generate} calls and does not touch pipeline-level configuration,
         * plan capture, or the native plan.</p>
         *
         * @param specK the forced speculative depth for this session (0 = scalar-only target steps with
         *              predictor maintenance when MTP resources exist); must be within
         *              [0, configured maxSpeculativeTokens]
         */
        public void setSpeculativeDepth(int specK) {
            checkThread();
            requireOpen();
            int maxK = pipeline.config != null ? pipeline.config.getMaxSpeculativeTokens() : 0;
            if (specK < 0 || specK > maxK) {
                throw new IllegalArgumentException("Speculative depth " + specK
                        + " outside [0," + maxK + "]");
            }
            // Depth validation happens again at each decode call against the ACTUAL
            // frozen plan capacity (the state's frozen window envelope minus the
            // carry row); the configured maximum is only a first gate here.
            state.forcedSpecDepth = specK;
        }

        /** The session's forced speculative depth override; null = follow the adaptive bucket. */
        Integer forcedSpecDepthForInspection() {
            requireOpen();
            return state.forcedSpecDepth;
        }

        /**
         * Total byte count of the static (float) KV buffers retained for this session.
         * Returns 0 if no buffers have been allocated yet.
         */
        public long getStaticKvTotalBytes() {
            requireOpen();
            if (state.staticKvBuffers == null) return 0L;
            long total = 0L;
            for (INDArray a : state.staticKvBuffers.values()) {
                if (a != null && !a.wasClosed()) total += a.length() * a.dataType().width();
            }
            return total;
        }

        /**
         * Total byte count of the INT8/FP8-compressed quantized KV buffers for this session.
         * Returns 0 when {@code kvCacheStrategy != QUANTIZED} or before prefill completes.
         */
        public long getQuantizedKvTotalBytes() {
            requireOpen();
            if (state.quantizedKvBuffers == null) return 0L;
            long total = 0L;
            for (INDArray a : state.quantizedKvBuffers.values()) {
                if (a != null && !a.wasClosed()) total += a.length() * a.dataType().width();
            }
            return total;
        }

        /**
         * The KV quantization format active for this session (0 = not quantized, 1 = INT8, etc.).
         */
        public int getKvQuantFormat() {
            requireOpen();
            return state.kvQuantFormat;
        }

        /**
         * Whether this session is running with V2 live-quantized KV (float buffers freed, INT8 is live).
         * Returns true when {@link KvCacheStrategy#QUANTIZED} is active with {@code kvQuantFormat > 0}
         * and the float {@code staticKvBuffers} have been freed after prefill.
         * ADR 0107: when true, {@code getStaticKvTotalBytes()} returns 0 and the live KV footprint
         * is measurably smaller than an equivalent STATIC session.
         */
        public boolean isQuantizedV2() {
            requireOpen();
            return state.isQuantizedV2;
        }

        /**
         * Bytes held by KV scale storage outside the KV buffers. Always 0: V2 INT8 rows carry their
         * FLOAT32 scale inline (ADR 0107), so {@link #getQuantizedKvTotalBytes()} already counts it.
         */
        public long getKvScaleTotalBytes() {
            requireOpen();
            return 0L;
        }

        /**
         * End this logical session. Idempotent and thread-confined. In fixed-buffer mode ownership of
         * the retained native buffers transfers back to the pipeline for the next compatible request;
         * the state is physically released when replaced or when the pipeline closes.
         */
        @Override
        public void close() {
            if (closed) return;
            checkThread();
            closed = true;
            pipeline.closeSession(this, state);
        }
    }

    /** Extract layer index from a KV cache input name like "past_key_values.3.key" → 3. */
    static int extractLayerIndex(String kvInputName) {
        // Pattern: past_key_values.{N}.key or past_key_values.{N}.value
        String[] parts = kvInputName.split("\\.");
        for (int i = 0; i < parts.length; i++) {
            try {
                return Integer.parseInt(parts[i]);
            } catch (NumberFormatException ignore) {
            }
        }
        return 0;
    }

    /**
     * Derive the KV OUTPUT names requested from the graph (the same derivation this pipeline
     * uses everywhere else: {@code k_rope_<layer>} / {@code v_heads_<layer>}) for the
     * executor's KV max-allocation pinning.
     *
     * <p>The executor's built-in heuristic only matches outputs named
     * {@code present…key} / {@code present…value}. Architectures whose KV outputs use
     * different names (gemma4's {@code k_rope_N} / {@code v_heads_N}) would never be
     * pinned to {@code maxKvCacheLength}, so every decode step allocates fresh full-length
     * KV buffers (~120 MB/step on gemma4-E2B), filling the GPU. Passing the explicit names
     * through the {@code Collection<String>} overload is the model-agnostic fix.</p>
     */
    private static List<String> kvOutputNamesForMaxAlloc(ModelIOConfig.KVCacheNames kvInputNames) {
        List<String> out = new ArrayList<>();
        if (kvInputNames == null) return out;
        for (String keyName : kvInputNames.keyNames) {
            out.add("k_rope_" + extractLayerIndex(keyName));
        }
        for (String valueName : kvInputNames.valueNames) {
            out.add("v_heads_" + extractLayerIndex(valueName));
        }
        return out;
    }

    /**
     * Derive the initial shape for a recurrent state placeholder by walking the graph.
     * Dispatches to GDN or conv derivation based on the consuming op type.
     */
    /**
     * Derive the zero-state shape for a recurrent state placeholder (GDN or causal-conv)
     * from the ops that consume it. Public so external teacher-forcing/scoring callers
     * (distillation target extraction, perplexity over hybrid architectures) can build
     * complete prefill input maps: {@link DecoderInputBuilder#buildDecoderInputMap}
     * covers ids/masks/positions/KV caches, and recurrent states are zero-filled with
     * the shape this method returns.
     */
    public static long[] deriveRecurrentStateShape(SameDiff sd, String stateName) {
        Variable var = sd.getVariables().get(stateName);
        if (var == null || var.getInputsForOp() == null || var.getInputsForOp().isEmpty()) {
            return null;
        }

        for (String opName : var.getInputsForOp()) {
            DifferentialFunction op;
            try { op = sd.getOpById(opName); } catch (Exception e) { log.debug("deriveRecurrentStateShape: getOpById('{}') failed", opName, e); continue; }
            if (op == null) continue;

            // Dispatch by op NAME, not class: the accepted-prefix capture companions
            // (gated_delta_rule_with_prefix / causal_conv1d_with_prefix) extend
            // DynamicCustomOp, not the legacy op classes, and they share the exact
            // same input roles as their two-output originals. Class-based dispatch
            // fell through to null for the companions, so the prefill input map
            // omitted the state placeholder and plan execution failed later with
            // "missing external input past_gdn_state.N".
            String opType = op.opName();
            if ("gated_delta_rule".equals(opType)
                    || "gated_delta_rule_with_prefix".equals(opType)) {
                return deriveGdnStateShapeFromOp(sd, op, stateName);
            }
            if ("causal_conv1d".equals(opType)
                    || "causal_conv1d_with_prefix".equals(opType)) {
                return deriveConvStateShapeFromOp(sd, op);
            }
        }
        return null;
    }

    /**
     * Require a derivable recurrent state shape for an already-discovered required
     * pair. A discovered pair means the plan treats this placeholder as a recurrent
     * state input; an unresolved shape here would later surface as a missing
     * external input during plan execution. Fail at input-map construction with the
     * input name, the consuming ops and the declared placeholder shape instead.
     */
    private static long[] requireRecurrentStateShape(SameDiff decoder,
                                                     ModelIOConfig.RecurrentStatePair pair) {
        return requireRecurrentStateShape(decoder, pair, -1L);
    }

    public static long[] requireRecurrentStateShape(SameDiff decoder,
                                                    ModelIOConfig.RecurrentStatePair pair,
                                                    long maxKvLen) {
        long[] shape;
        if (pair.isQsaKeyCache() && maxKvLen > 0) {
            long[] declared = decoder.hasVariable(pair.inputName)
                    ? decoder.getVariable(pair.inputName).getShape() : null;
            shape = (declared != null && declared.length == 3 && declared[2] > 0)
                    ? new long[]{1, maxKvLen, declared[2]} : null;
        } else {
            shape = deriveRecurrentStateShape(decoder, pair.inputName);
        }
        if ((shape == null || shape.length == 0) && !pair.isQsaKeyCache() && decoder.hasVariable(pair.inputName)) {
            long[] declared = decoder.getVariable(pair.inputName).getShape();
            if (declared != null && declared.length >= 2) {
                boolean innerConcrete = true;
                for (int d = 1; d < declared.length; d++) {
                    if (declared[d] <= 0) {
                        innerConcrete = false;
                        break;
                    }
                }
                if (innerConcrete) {
                    shape = Arrays.copyOf(declared, declared.length);
                    if (shape[0] <= 0) {
                        shape[0] = 1L;
                    }
                }
            }
        }
        if (shape == null || shape.length == 0) {
            StringBuilder consumers = new StringBuilder();
            Variable var = decoder.getVariables().get(pair.inputName);
            if (var != null && var.getInputsForOp() != null) {
                for (String opId : var.getInputsForOp()) {
                    if (consumers.length() > 0) consumers.append(", ");
                    consumers.append(opId);
                }
            }
            long[] declared = decoder.hasVariable(pair.inputName)
                    ? decoder.getVariable(pair.inputName).getShape() : null;
            throw new IllegalStateException(
                    "Cannot derive recurrent state shape for required pair " + pair
                    + ": no recognized consuming op among [" + consumers + "]"
                    + " (declared placeholder shape="
                    + (declared == null ? "dynamic" : Arrays.toString(declared)) + ")");
        }
        for (long dim : shape) {
            if (dim <= 0) {
                throw new IllegalStateException(
                        "Derived nonpositive recurrent state shape " + Arrays.toString(shape)
                        + " for required pair " + pair);
            }
        }
        return shape;
    }

    /**
     * Derive GDN state shape [1, H_v, D_k, D_v] from a GatedDeltaRule op: value heads and
     * D_v from V, D_k from Q. Walks Q and V input chains backward through reshapes to find
     * the constant H/D values.
     */
    private static long[] deriveGdnStateShapeFromOp(SameDiff sd, DifferentialFunction op, String stateName) {
        String[] inputNames = sd.getInputsForOp(op);
        if (inputNames == null || inputNames.length < 3) return null;

        long[] qDims = resolveReshapeHeadDims(sd, inputNames[0]);
        long[] vDims = resolveReshapeHeadDims(sd, inputNames[2]);
        if (qDims != null && vDims != null) {
            // The state has one [D_k, D_v] matrix per VALUE head; Q/K may carry fewer
            // (grouped) heads, shared by consecutive value heads.
            return new long[]{1, vDims[0], qDims[1], vDims[1]};
        }
        // NemoChonk GDP feeds gated_delta_rule from gdp_prepare_inputs (iArgs: [H, D_k, D_v, r]).
        Variable qVar = sd.getVariables().get(inputNames[0]);
        if (qVar != null && qVar.getOutputOfOp() != null) {
            DifferentialFunction prod = sd.getOpById(qVar.getOutputOfOp());
            if (prod instanceof CustomOp && "gdp_prepare_inputs".equals(prod.opName())) {
                long[] iArgs = ((CustomOp) prod).iArgs();
                if (iArgs != null && iArgs.length >= 3 && iArgs[0] > 0 && iArgs[1] > 0 && iArgs[2] > 0) {
                    return new long[]{1, iArgs[0], iArgs[1], iArgs[2]};
                }
            }
        }
        log.warn("[state-shape] Could not resolve Q/V dims for GDN state '{}'", stateName);
        return null;
    }

    /**
     * Derive conv state shape [1, D, (K-1)*dilation] from a CausalConv1d op's weight input and iArgs.
     */
    private static long[] deriveConvStateShapeFromOp(SameDiff sd, DifferentialFunction op) {
        String[] inputNames = sd.getInputsForOp(op);
        if (inputNames == null || inputNames.length < 2) return null;

        SDVariable weightVar = sd.getVariable(inputNames[1]);
        if (weightVar != null && weightVar.getArr() != null) {
            long[] wShape = weightVar.getArr().shape();
            if (wShape.length == 2) {
                long dilation = 1L;
                if (op instanceof CustomOp) {
                    long[] iArgs = ((CustomOp) op).iArgs();
                    if (iArgs != null && iArgs.length > 2 && iArgs[2] > 0) {
                        dilation = iArgs[2];
                    }
                }
                return new long[]{1, wShape[0], (wShape[1] - 1) * dilation};
            }
        }
        return null;
    }

    /**
     * Walk backwards from a variable through its producing ops to find a reshape
     * whose shape argument is a stack of [batchDim, seqDim, const(H), const(D)].
     * Returns [H, D] extracted from the constant elements.
     */
    private static long[] resolveReshapeHeadDims(SameDiff sd, String varName) {
        String current = varName;
        for (int depth = 0; depth < 15; depth++) {
            DifferentialFunction producingOp = sd.getVariableOutputOp(current);
            if (producingOp == null) return null;

            String[] inputs = sd.getInputsForOp(producingOp);
            if (inputs == null || inputs.length == 0) return null;

            if ("reshape".equals(producingOp.opName()) && inputs.length >= 2) {
                long[] result = tryExtractStackConstants(sd, inputs[1]);
                if (result != null) return result;
            }

            current = inputs[0];
        }
        return null;
    }

    /**
     * Given a variable name that should be the output of a stack op with
     * [batchDim, seqDim, const(H), const(D)], extract [H, D].
     */
    private static long[] tryExtractStackConstants(SameDiff sd, String shapeVarName) {
        DifferentialFunction shapeOp = sd.getVariableOutputOp(shapeVarName);
        if (shapeOp == null || !"stack".equals(shapeOp.opName())) return null;

        String[] stackInputs = sd.getInputsForOp(shapeOp);
        if (stackInputs == null || stackInputs.length < 4) return null;

        SDVariable hVar = sd.getVariable(stackInputs[2]);
        SDVariable dVar = sd.getVariable(stackInputs[3]);
        if (hVar == null || dVar == null) return null;
        if (hVar.getVariableType() != VariableType.CONSTANT || dVar.getVariableType() != VariableType.CONSTANT) {
            return null;
        }

        INDArray hArr = hVar.getArr();
        INDArray dArr = dVar.getArr();
        if (hArr == null || dArr == null) return null;

        return new long[]{hArr.getLong(0), dArr.getLong(0)};
    }

    /**
     * Select the request-level EOS token when one is configured; otherwise use
     * the tokenizer metadata. Package-private for lightweight precedence tests.
     */
    static int selectEosTokenId(SamplingConfig sampling, int tokenizerEosTokenId) {
        return selectEosTokenId(sampling, -1, tokenizerEosTokenId);
    }

    /**
     * EOS precedence is request override, imported model metadata, then tokenizer metadata.
     * The importer value is distinct because a source container can carry protocol metadata
     * that is not present in a separately supplied tokenizer.json.
     */
    static int selectEosTokenId(
            SamplingConfig sampling,
            int importedEosTokenId,
            int tokenizerEosTokenId) {
        if (sampling != null && sampling.getEosTokenId() >= 0) {
            return sampling.getEosTokenId();
        }
        return importedEosTokenId >= 0 ? importedEosTokenId : tokenizerEosTokenId;
    }

    private int resolveEosTokenId(SamplingConfig sampling) {
        if (!config.isInheritDefaultEos()
                && (sampling == null || sampling.getEosTokenId() < 0)) {
            log.info("[Generation] Default model/tokenizer EOS disabled by the active protocol");
            return -1;
        }
        int tokenizerEosTokenId = tokenizer.getEosTokenId();
        int importedEosTokenId = modelMetadata.getEosTokenId();
        int eosTokenId = selectEosTokenId(
                sampling, importedEosTokenId, tokenizerEosTokenId);
        if (sampling != null && sampling.getEosTokenId() >= 0) {
            log.info("[Generation] Resolved eosTokenId={} from active sampling config", eosTokenId);
        } else if (importedEosTokenId >= 0) {
            log.info("[Generation] Resolved eosTokenId={} from imported model metadata", eosTokenId);
        } else {
            log.info("[Generation] Resolved eosTokenId={} from tokenizer", eosTokenId);
        }
        return eosTokenId;
    }

    /**
     * Build the stop-token set from the already-resolved EOS token and configured
     * additional stop tokens.
     */
    private Set<Integer> buildStopTokenIds(int eosTokenId) {
        return buildStopTokenIds(eosTokenId, config, modelMetadata, tokenizer, activeChatStopTokenIds);
    }

    static Set<Integer> buildStopTokenIds(int eosTokenId, GenerationPipelineConfig config,
            ModelMetadata modelMetadata, Tokenizer tokenizer, Set<Integer> activeChatStopTokenIds) {
        Set<Integer> stopTokenIds = new HashSet<>();
        if (eosTokenId >= 0) {
            stopTokenIds.add(eosTokenId);
        }
        if (config.isInheritModelStopTokenIds()) {
            stopTokenIds.addAll(modelMetadata.getStopTokenIds());
            stopTokenIds.addAll(tokenizer.getGenerationStopTokenIds());
        }
        if (config.isInheritChatTemplateStopTokenIds()) stopTokenIds.addAll(activeChatStopTokenIds);
        if (config.getAdditionalStopTokenIds() != null) {
            stopTokenIds.addAll(config.getAdditionalStopTokenIds());
        }
        return stopTokenIds;
    }

    /** Close non-logits prefill outputs. */
    /**
     * Build a causal mask for padded prefill: positions within the actual prompt
     * attend causally to each other, but padding positions are fully masked out
     * so they don't corrupt attention scores.
     *
     * <p>Shape: [1, 1, prefillSeqLen, maxKvLen] — same as the un-padded mask
     * from {@link DecoderInputBuilder#buildInGraphCausalMask}. Padding queries retain key 0 as a
     * numerically safe attention target; fully masked rows become all {@code -Infinity} after an
     * FP32 mask is cast inside FP16 attention, and softmax over such a row is undefined. Real query
     * rows still mask every future and padding key, so padding cannot affect real-token outputs.</p>
     *
     * @param actualLen  real token count (un-padded)
     * @param paddedLen  padded prefill length (= maxPrefillLength)
     * @param maxKvLen   total KV buffer size (paddedLen + maxNewTokens)
     * @param dtype      mask data type (FLOAT or HALF)
     * @return attention bias [1, 1, paddedLen, maxKvLen]
     */
    static INDArray buildPaddedPrefillCausalMask(int actualLen, int paddedLen,
                                                  long maxKvLen, DataType dtype) {
        int Q = paddedLen;
        int K = (int) maxKvLen;
        float maskVal = (dtype == DataType.HALF || dtype == DataType.FLOAT16) ? -65504.0f : -1e9f;
        // Write directly into off-heap storage via a single L1d-resident row buffer to avoid
        // allocating a Q*K float[] on the JVM heap (e.g. 56.6 MB for 3072x4608) + JNI copy.
        INDArray mask = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, 1, paddedLen, maxKvLen}, 'c');
        if (Q > 0 && K > 0) {
            // Tag HOST BEFORE taking addressPointer() so CUDA never copies uninitialized device
            // memory D2H just before we overwrite every float on the host.
            Nd4j.getAffinityManager().tagLocation(mask, AffinityManager.Location.HOST);
            FloatPointer fp = new FloatPointer(mask.data().addressPointer());
            float[] row = new float[K];
            Arrays.fill(row, maskVal);
            int limitReal = Math.min(actualLen, Q);
            for (int q = 0; q < limitReal; q++) {
                if (q < K) {
                    row[q] = 0.0f;
                }
                fp.position((long) q * K).put(row, 0, K);
            }
            if (limitReal < Q) {
                row[0] = 0.0f;
                if (K > 1) {
                    Arrays.fill(row, 1, K, maskVal);
                }
                for (int q = limitReal; q < Q; q++) {
                    fp.position((long) q * K).put(row, 0, K);
                }
            }
        }
        if (dtype != DataType.FLOAT) {
            INDArray cast = mask.castTo(dtype);
            mask.close();
            return cast;
        }
        return mask;
    }

    /**
     * Build a causal attention bias mask for one fixed-size chunk of chunked prefill.
     *
     * <p>Shape: {@code [1, 1, chunkSize, maxKvLen]}. Real query row {@code q}
     * ({@code 0 <= q < actualChunkLen}) corresponds to logical sequence position
     * {@code chunkOffset + q} and attends to keys {@code 0 .. chunkOffset + q} (unmasked {@code 0.0f})
     * while masking all future keys ({@code maskVal}). Padding query rows
     * ({@code actualChunkLen <= q < chunkSize}) attend only to key {@code 0} so FP16 softmax
     * remains numerically finite without influencing any real query row.</p>
     */
    /**
     * Returns the attention mask argument for {@link AutoregressiveDecode}. When {@code _causal_mask}
     * is elided to a 0-byte empty placeholder (because {@link DotProductAttentionV2} applies native
     * causal bounds), passing that empty array would make native {@code requireDecodeKvCapacity} read
     * {@code attentionMask->sizeAt(-1) == 0} and reject decode with "KV capacity is 0 rows". Returning
     * {@code null} leaves optional-input bit 0 unset so native decode uses the KV capacity directly.
     */
    static INDArray nativeDecodeAttentionMask(INDArray decodeCausalMask) {
        return (decodeCausalMask != null && !decodeCausalMask.isEmpty()) ? decodeCausalMask : null;
    }

    static final class InPlacePrefixReuse {
        static final InPlacePrefixReuse NONE = new InPlacePrefixReuse(0, false, false);
        final int reusePrefixLen;
        final boolean restorePrefillRecurrentSnapshot;
        final boolean restoreChunkRecurrentSnapshot;

        InPlacePrefixReuse(int reusePrefixLen, boolean restorePrefillRecurrentSnapshot) {
            this(reusePrefixLen, restorePrefillRecurrentSnapshot, false);
        }

        InPlacePrefixReuse(int reusePrefixLen, boolean restorePrefillRecurrentSnapshot,
                boolean restoreChunkRecurrentSnapshot) {
            this.reusePrefixLen = reusePrefixLen;
            this.restorePrefillRecurrentSnapshot = restorePrefillRecurrentSnapshot;
            this.restoreChunkRecurrentSnapshot = restoreChunkRecurrentSnapshot;
        }
    }

    static int commonPrefixLength(int[] resident, int[] prompt, int maxLen) {
        if (resident == null || prompt == null || maxLen <= 0) return 0;
        int limit = Math.min(Math.min(resident.length, prompt.length), maxLen);
        int i = 0;
        while (i < limit && resident[i] == prompt[i]) {
            i++;
        }
        return i;
    }

    private static boolean mtpShiftBoundaryMatches(int[] fullTokens, int reuseLen, int[] promptTokenIds) {
        return fullTokens != null && reuseLen > 0
                && reuseLen < fullTokens.length
                && reuseLen < promptTokenIds.length
                && fullTokens[reuseLen] == promptTokenIds[reuseLen];
    }

    static InPlacePrefixReuse resolveInPlaceChunkedReuse(
            InGraphKvState reuseState, int[] promptTokenIds, int actualPrefillLen, boolean hasRecurrentStates) {
        return resolveInPlaceChunkedReuse(reuseState, promptTokenIds, actualPrefillLen, hasRecurrentStates, false);
    }

    static InPlacePrefixReuse resolveInPlaceChunkedReuse(
            InGraphKvState reuseState, int[] promptTokenIds, int actualPrefillLen,
            boolean hasRecurrentStates, boolean requireMtpShiftBoundary) {
        Map<String, INDArray> liveKv = reuseState != null
                ? (reuseState.isQuantizedV2 ? reuseState.quantizedKvBuffers : reuseState.staticKvBuffers)
                : null;
        if (reuseState == null || liveKv == null
                || reuseState.isRotatingKvEnabled()
                || promptTokenIds == null || actualPrefillLen <= 1) {
            return InPlacePrefixReuse.NONE;
        }
        // Always leave at least 1 suffix token for the final chunk so prefill logits are produced.
        int maxReusable = actualPrefillLen - 1;
        int[] live = reuseState.residentTokenIds;
        int[] pre = reuseState.residentPrefillTokenIds;
        if (!hasRecurrentStates) {
            if (requireMtpShiftBoundary) {
                // MTP row (reusePrefixLen - 1) pairs (token[reusePrefixLen], h[reusePrefixLen - 1]).
                // Restrict to prefill-populated MTP rows [0, pre.length) and require the token AT
                // reusePrefixLen to match the shifted token that was paired during the prior turn.
                if (pre == null || pre.length == 0) {
                    return InPlacePrefixReuse.NONE;
                }
                int lcp = commonPrefixLength(pre, promptTokenIds, Math.min(maxReusable, pre.length));
                if (lcp <= 0) {
                    return InPlacePrefixReuse.NONE;
                }
                int[] shiftRef = (live != null && live.length > pre.length) ? live : pre;
                if (mtpShiftBoundaryMatches(shiftRef, lcp, promptTokenIds)) {
                    return new InPlacePrefixReuse(lcp, false);
                }
                return lcp > 1 ? new InPlacePrefixReuse(lcp - 1, false) : InPlacePrefixReuse.NONE;
            }
            int lcp = commonPrefixLength(live, promptTokenIds, maxReusable);
            if (lcp <= 0) {
                lcp = commonPrefixLength(pre, promptTokenIds, maxReusable);
            }
            return lcp > 0 ? new InPlacePrefixReuse(lcp, false) : InPlacePrefixReuse.NONE;
        }
        // Hybrid recurrent/conv models require an exact sequential state boundary:
        // 1. Live post-decode state (zero copy: recurrentStateBuffers already sit at residentTokenIds.length).
        //    Skipped when requireMtpShiftBoundary=true because MTP KV row (live.length - 1) pairs the
        //    next token after live, which was not yet known/committed during decode; fall through to #2/#3.
        if (!requireMtpShiftBoundary
                && live != null && live.length > 0 && live.length <= maxReusable
                && commonPrefixLength(live, promptTokenIds, live.length) == live.length) {
            return new InPlacePrefixReuse(live.length, false);
        }
        // 2. Post-prefill recurrent snapshot (tiny restore: handles reply re-tokenization/edits and
        //    tool-call continuations; for MTP, row pre.length - 1 paired tailFirstTokenId == live[pre.length]).
        if (pre != null && pre.length > 0 && pre.length <= maxReusable
                && reuseState.residentPrefillRecurrentSnapshot != null
                && !reuseState.residentPrefillRecurrentSnapshot.isEmpty()
                && commonPrefixLength(pre, promptTokenIds, pre.length) == pre.length
                && (!requireMtpShiftBoundary || mtpShiftBoundaryMatches(live, pre.length, promptTokenIds))) {
            return new InPlacePrefixReuse(pre.length, true, false);
        }
        // 3. Penultimate chunk-boundary recurrent snapshot (handles new prompts sharing a long
        //    system prompt whose divergence falls inside the final chunk; for MTP, row chunk.length - 1
        //    paired pre[chunk.length]).
        int[] chunk = reuseState.residentChunkCheckpointTokenIds;
        if (chunk != null && chunk.length > 0 && chunk.length <= maxReusable
                && reuseState.residentChunkRecurrentSnapshot != null
                && !reuseState.residentChunkRecurrentSnapshot.isEmpty()
                && commonPrefixLength(chunk, promptTokenIds, chunk.length) == chunk.length
                && (!requireMtpShiftBoundary || mtpShiftBoundaryMatches(pre, chunk.length, promptTokenIds))) {
            return new InPlacePrefixReuse(chunk.length, false, true);
        }
        return InPlacePrefixReuse.NONE;
    }

    private static Map<String, INDArray> snapshotRecurrentBuffersInPlace(
            Map<String, INDArray> liveBuffers, Map<String, INDArray> existingSnapshot) {
        if (liveBuffers == null || liveBuffers.isEmpty()) return existingSnapshot;
        Map<String, INDArray> snap = existingSnapshot != null ? existingSnapshot : new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : liveBuffers.entrySet()) {
            INDArray src = entry.getValue();
            if (src == null || src.wasClosed()) continue;
            INDArray dst = snap.get(entry.getKey());
            if (dst != null && !dst.wasClosed()
                    && Arrays.equals(dst.shape(), src.shape())
                    && dst.dataType() == src.dataType()) {
                dst.assign(src);
            } else {
                if (dst != null && !dst.wasClosed()) dst.close();
                snap.put(entry.getKey(), src.dup());
            }
        }
        Nd4j.getExecutioner().commit();
        return snap;
    }

    private static void updateResidentTokenIds(InGraphKvState state) {
        Map<String, INDArray> kvBufs = state == null ? null
                : (state.isQuantizedV2 ? state.quantizedKvBuffers : state.staticKvBuffers);
        if (state == null || state.isRotatingKvEnabled()
                || kvBufs == null || kvBufs.isEmpty() || state.residentPrefillTokenIds == null) {
            if (state != null) state.residentTokenIds = null;
            return;
        }
        int prefillLen = state.residentPrefillTokenIds.length;
        int committedTotal = state.cachePosition;
        int committedGen = committedTotal - prefillLen;
        if (committedTotal < prefillLen || state.generatedSoFar == null
                || committedGen < 0 || committedGen > state.generatedSoFar.size()) {
            state.residentTokenIds = null;
            return;
        }
        int[] resident = new int[committedTotal];
        System.arraycopy(state.residentPrefillTokenIds, 0, resident, 0, prefillLen);
        for (int i = 0; i < committedGen; i++) {
            resident[prefillLen + i] = state.generatedSoFar.get(i);
        }
        state.residentTokenIds = resident;
    }

    static INDArray buildLowerTriangularMaskTile(int size, DataType dtype) {
        float maskVal = (dtype == DataType.HALF || dtype == DataType.FLOAT16) ? -65504.0f : -1e9f;
        INDArray tile = Nd4j.createUninitialized(DataType.FLOAT, new long[]{size, size}, 'c');
        if (size > 0) {
            Nd4j.getAffinityManager().tagLocation(tile, AffinityManager.Location.HOST);
            FloatPointer fp = new FloatPointer(tile.data().addressPointer());
            float[] row = new float[size];
            Arrays.fill(row, maskVal);
            for (int q = 0; q < size; q++) {
                row[q] = 0.0f;
                fp.position((long) q * size).put(row, 0, size);
            }
        }
        if (dtype != DataType.FLOAT) {
            INDArray cast = tile.castTo(dtype);
            tile.close();
            cast.syncToDevice();
            return cast;
        }
        tile.syncToDevice();
        return tile;
    }

    /**
     * Populate {@code target} (shape {@code [1, 1, chunkSize, maxKvLen]}, dtype {@code dtype})
     * in-place on-device for chunk {@code [chunkOffset .. chunkOffset + actualChunkLen)}.
     *
     * <p>Avoids allocating, CPU-filling, and H2D-copying a fresh 1+ GiB mask on every prefill
     * chunk (e.g. {@code [1, 1, 2048, 131072]} on NemoChonk 131K) by initializing {@code target}
     * to {@code maskVal} once on GPU and only updating the active prefix columns
     * {@code [0 .. min(maxKvLen, chunkOffset + actualChunkLen))} in-place.</p>
     *
     * @return new exclusive upper bound of dirty columns (all columns {@code >= return} are {@code maskVal})
     */
    static int fillChunkedPrefillCausalMaskInPlace(
            INDArray target,
            INDArray lowerTriTile,
            int prevDirtyCol,
            int chunkOffset,
            int actualChunkLen,
            int chunkSize,
            long maxKvLen,
            DataType dtype) {
        int Q = chunkSize;
        int K = (int) maxKvLen;
        if (Q <= 0 || K <= 0) {
            return 0;
        }
        float maskVal = (dtype == DataType.HALF || dtype == DataType.FLOAT16) ? -65504.0f : -1e9f;
        int clampedActual = Math.min(Q, Math.max(0, actualChunkLen));
        int activeEnd = Math.min(K, Math.max(1, chunkOffset + clampedActual));

        if (prevDirtyCol < 0) {
            target.assign(maskVal);
        } else if (prevDirtyCol > chunkOffset) {
            int resetStart = Math.min(K, Math.max(0, chunkOffset));
            int resetEnd = Math.min(K, prevDirtyCol);
            if (resetStart < resetEnd) {
                target.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                        NDArrayIndex.all(), NDArrayIndex.interval(resetStart, resetEnd)).assign(maskVal);
            }
        }

        if (clampedActual > 0) {
            int prefixEnd = Math.min(K, Math.max(0, chunkOffset));
            if (prefixEnd > 0) {
                target.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                        NDArrayIndex.interval(0, clampedActual),
                        NDArrayIndex.interval(0, prefixEnd)).assign(0.0f);
            }
            int diagCols = Math.min(clampedActual, Math.max(0, K - chunkOffset));
            if (diagCols > 0) {
                INDArray triSlice = (clampedActual == lowerTriTile.size(0) && diagCols == lowerTriTile.size(1))
                        ? lowerTriTile
                        : lowerTriTile.get(
                                NDArrayIndex.interval(0, clampedActual),
                                NDArrayIndex.interval(0, diagCols));
                target.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                        NDArrayIndex.interval(0, clampedActual),
                        NDArrayIndex.interval(chunkOffset, chunkOffset + diagCols)).assign(triSlice);
            }
        }

        if (clampedActual < Q) {
            int padCleanEnd = Math.min(K, Math.max(activeEnd, Math.max(0, prevDirtyCol)));
            if (padCleanEnd > 1) {
                target.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                        NDArrayIndex.interval(clampedActual, Q),
                        NDArrayIndex.interval(1, padCleanEnd)).assign(maskVal);
            }
            target.get(NDArrayIndex.point(0), NDArrayIndex.point(0),
                    NDArrayIndex.interval(clampedActual, Q),
                    NDArrayIndex.point(0)).assign(0.0f);
        }

        return activeEnd;
    }

    static INDArray buildChunkedPrefillCausalMask(
            int chunkOffset, int actualChunkLen, int chunkSize, long maxKvLen, DataType dtype) {
        int Q = chunkSize;
        int K = (int) maxKvLen;
        float maskVal = (dtype == DataType.HALF || dtype == DataType.FLOAT16) ? -65504.0f : -1e9f;
        INDArray mask = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, 1, chunkSize, maxKvLen}, 'c');
        if (Q > 0 && K > 0) {
            // Tag HOST BEFORE taking addressPointer() so CUDA never copies 1 GiB of uninitialized
            // device memory D2H just before we overwrite every float on the host.
            Nd4j.getAffinityManager().tagLocation(mask, AffinityManager.Location.HOST);
            FloatPointer fp = new FloatPointer(mask.data().addressPointer());
            float[] row = new float[K];
            for (int q = 0; q < Q; q++) {
                fillChunkedPrefillCausalMaskRow(row, chunkOffset, actualChunkLen, q, maskVal);
                fp.position((long) q * K).put(row, 0, K);
            }
        }
        if (dtype != DataType.FLOAT) {
            INDArray cast = mask.castTo(dtype);
            mask.close();
            return cast;
        }
        return mask;
    }

    /**
     * Populate one row ({@code row.length == maxKvLen}) of a chunked-prefill causal attention mask.
     * Pure-Java helper shared with unit tests so mask semantics are verified independent of native backend loading.
     */
    static void fillChunkedPrefillCausalMaskRow(
            float[] row, int chunkOffset, int actualChunkLen, int q, float maskVal) {
        int K = row.length;
        if (K == 0) {
            return;
        }
        Arrays.fill(row, maskVal);
        if (q < actualChunkLen) {
            int unmaskedEnd = Math.min(K, Math.max(0, chunkOffset + q + 1));
            if (unmaskedEnd > 0) {
                Arrays.fill(row, 0, unmaskedEnd, 0.0f);
            }
        } else {
            // Padding query row attends ONLY key 0 for FP16 softmax safety.
            row[0] = 0.0f;
        }
    }

    /**
     * Check whether the decoder graph and pipeline config satisfy all structural preconditions for
     * fixed-chunk prefill.
     */
    static boolean canUseChunkedPrefill(
            GenerationPipelineConfig config,
            SameDiff decoder,
            ModelIOConfig.KVCacheNames kvInputNames,
            boolean useNativeDraft,
            boolean useNativeMtp) {
        return canUseChunkedPrefill(config, decoder, kvInputNames, null, useNativeDraft, useNativeMtp);
    }

    static boolean canUseChunkedPrefill(
            GenerationPipelineConfig config,
            SameDiff decoder,
            ModelIOConfig.KVCacheNames kvInputNames,
            String cachePosName,
            boolean useNativeDraft,
            boolean useNativeMtp) {
        if (config == null || decoder == null || kvInputNames == null) {
            return false;
        }
        boolean quantizedChunked = config.getKvCacheStrategy() == KvCacheStrategy.QUANTIZED
                && config.getKvQuantFormat() > 0;
        if (config.getPrefillChunkSize() <= 0
                || (config.getKvCacheStrategy() != KvCacheStrategy.STATIC && !quantizedChunked)
                || config.isRotatingKvEnabled()) {
            return false;
        }
        if (quantizedChunked
                && !canSkipChunkedKvReadback(decoder, kvInputNames, cachePosName)) {
            return false;
        }
        if (kvInputNames.keyNames == null || kvInputNames.keyNames.isEmpty()
                || kvInputNames.valueNames == null
                || kvInputNames.keyNames.size() != kvInputNames.valueNames.size()) {
            return false;
        }
        for (int i = 0; i < kvInputNames.keyNames.size(); i++) {
            SDVariable kVar = decoder.getVariable(kvInputNames.keyNames.get(i));
            SDVariable vVar = decoder.getVariable(kvInputNames.valueNames.get(i));
            if (kVar == null || vVar == null) {
                return false;
            }
            long[] ks = kVar.getShape();
            long[] vs = vVar.getShape();
            // For QUANTIZED row-inline KV, line 2802 relaxes the trailing headDim axis (ks[3]/vs[3])
            // to -1 and records the original shape in kvPlaceholderOriginalShapes before prefill runs.
            if (ks == null || ks.length < 4 || ks[2] <= 0 || (!quantizedChunked && ks[3] <= 0)
                    || vs == null || vs.length < 4 || vs[2] <= 0 || (!quantizedChunked && vs[3] <= 0)) {
                return false;
            }
        }
        return true;
    }

    private int expectedFixedBufferPrefillSeqLen(
            ModelIOConfig.KVCacheNames kvInputNames,
            DecodePolicy policy,
            long expectedMaxKvLen,
            int actualPrefillLen) {
        int chunkSize = config.getPrefillChunkSize();
        if (chunkSize > 0) {
            SpeculativeDrafter drafter = config.getSpeculativeDrafter() == null
                    ? SpeculativeDrafter.AUTO : config.getSpeculativeDrafter();
            boolean speculating = policy.kind == DecodePolicyKind.SPECULATIVE
                    && config.getMaxSpeculativeTokens() > 0;
            boolean useNativeDraft = usesNativeDraft(policy);
            boolean useNativeMtp = speculating && !useNativeDraft && drafter != SpeculativeDrafter.NGRAM
                    && drafter != SpeculativeDrafter.DRAFT && hasNativeMtpOrDflashGraph();
            if (canUseChunkedPrefill(config, decoder, kvInputNames, ioConfig.getCachePositionName(), useNativeDraft, useNativeMtp)
                    && chunkSize < expectedMaxKvLen
                    && (((long) Math.max(0, actualPrefillLen - 1) / chunkSize) * chunkSize + chunkSize
                            <= expectedMaxKvLen)) {
                return chunkSize;
            }
        }
        return config.getMaxPrefillLength();
    }

    private boolean hasBundledMtpGraph() {
        return hasBundledMtpGraph(decoder);
    }

    private boolean hasDflash2Graph() {
        return hasDflash2Graph(decoder);
    }

    private boolean hasNativeMtpOrDflashGraph() {
        return hasDflash2Graph(decoder) || hasBundledMtpGraph(decoder);
    }

    static boolean hasDflash2Graph(SameDiff decoder) {
        return DFlash2SessionState.hasDflash2Graph(decoder);
    }

    private static ExternalMtpHeadProvider.InjectionResult injectExternalMtpHead(
            SameDiff decoder, String rawHeadPath) throws IOException {
        java.nio.file.Path headPath = java.nio.file.Path.of(rawHeadPath);
        if (!Files.exists(headPath)) {
            throw new IOException("Configured external MTP head path does not exist: " + headPath);
        }
        java.util.ServiceLoader<ExternalMtpHeadProvider> loader =
                java.util.ServiceLoader.load(ExternalMtpHeadProvider.class);
        for (ExternalMtpHeadProvider provider : loader) {
            if (provider.supports(headPath)) {
                ExternalMtpHeadProvider.InjectionResult result = provider.inject(decoder, headPath);
                log.info("[EXT-MTP] Injected external MTP head from '{}' via {}: {}",
                        headPath, provider.getClass().getSimpleName(), result);
                return result;
            }
        }
        throw new IOException(
                "No ExternalMtpHeadProvider supports '" + headPath
                        + "' (expected a SafeTensors directory / .safetensors file or .gguf sidecar head)");
    }

    /**
     * Backward-compatibility rewrite for Qwen4 {@code .sdz} models imported prior to Round 154b where
     * {@code mtp_eh_proj_4d} invoked {@code ggml_qmatmul} directly on the rank-4 tensor
     * {@code mtp_eh_concat [B, S, hc, 2*D]} before immediately reshaping to {@code [B, S, hc*D]}.
     * Native {@code ggml_qmatmul} requires rank 2 or 3 activations; inserting a zero-copy C-order
     * {@code reshape([-1, K])} before {@code mtp_eh_proj_4d} collapses the leading dimensions to
     * rank 2 ({@code [B*S*hc, K] -> [B*S*hc, N]}) without altering any downstream shape.
     */
    static boolean repairLegacyRank4MtpEhProj(SameDiff sd) {
        if (sd == null || !sd.hasVariable("mtp_eh_proj_4d") || !sd.hasVariable("mtp_eh_concat")) {
            return false;
        }
        Variable projVar = sd.getVariables().get("mtp_eh_proj_4d");
        if (projVar == null || projVar.getOutputOfOp() == null) {
            return false;
        }
        SameDiffOp projOp = sd.getOps().get(projVar.getOutputOfOp());
        if (projOp == null || projOp.getOp() == null || !"ggml_qmatmul".equals(projOp.getOp().opName())) {
            return false;
        }
        if (!(projOp.getOp() instanceof CustomOp)) {
            return false;
        }
        List<String> opInputs = projOp.getInputsToOp();
        if (opInputs == null || opInputs.size() < 2 || !"mtp_eh_concat".equals(opInputs.get(0))) {
            return false;
        }
        long[] iArgs = ((CustomOp) projOp.getOp()).iArgs();
        if (iArgs == null || iArgs.length < 3 || iArgs[2] <= 0) {
            return false;
        }
        List<String> consumers = projVar.getInputsForOp();
        if (consumers == null || consumers.isEmpty()) {
            return false;
        }
        for (String consumerName : consumers) {
            SameDiffOp cOp = sd.getOps().get(consumerName);
            if (cOp == null || cOp.getOp() == null || !"reshape".equals(cOp.getOp().opName())) {
                return false;
            }
        }
        long kDim = iArgs[2];
        SDVariable ehIn = sd.getVariable("mtp_eh_concat");
        SDVariable eh2d = sd.hasVariable("mtp_eh_concat_2d_compat")
                ? sd.getVariable("mtp_eh_concat_2d_compat")
                : sd.reshape("mtp_eh_concat_2d_compat", ehIn, new long[]{-1L, kDim});
        List<String> newInputs = new ArrayList<>(opInputs);
        newInputs.set(0, eh2d.name());
        projOp.setInputsToOp(newInputs);
        Variable ehInVar = sd.getVariables().get("mtp_eh_concat");
        if (ehInVar != null && ehInVar.getInputsForOp() != null) {
            ehInVar.getInputsForOp().remove(projOp.getName());
        }
        Variable eh2dVar = sd.getVariables().get(eh2d.name());
        if (eh2dVar != null) {
            List<String> eh2dConsumers = eh2dVar.getInputsForOp();
            if (eh2dConsumers == null) {
                eh2dConsumers = new ArrayList<>();
                eh2dVar.setInputsForOp(eh2dConsumers);
            }
            if (!eh2dConsumers.contains(projOp.getName())) {
                eh2dConsumers.add(projOp.getName());
            }
        }
        log.info("[MTP-COMPAT] Rewrote legacy rank-4 ggml_qmatmul 'mtp_eh_proj_4d' input 'mtp_eh_concat' -> rank-2 '{}' [-1, {}]",
                eh2d.name(), kDim);
        return true;
    }

    /**
     * Sentinel passed in {@code convStateOutputIndices} to native {@code autoregressive_decode} for
     * caller-owned state inputs updated directly in place inside the graph (e.g., {@code dsa_lightning_indexer}
     * with {@code iArg(1) == 1}): registers the input as device-managed passthrough while skipping
     * {@code stateCommitCopyKernel} D2D copy-back. Distinct from {@code -1}, which remains fail-closed.
     */
    static final int IN_PLACE_STATE_NO_COPY = -2;

    /**
     * Round 155B: Enable zero-copy in-place {@code past_qsa_k_cache.*} updates on every
     * {@code dsa_lightning_indexer} op whose output 0 ({@code qsa_k_cache_out_*}) has no in-graph
     * consumers. Works on already-staged {@code .sdz} models without re-import: avoids both
     * {@code dsaUpdateQsaKCacheVec128Kernel} full-cache copy and {@code stateCommitCopyKernel} copy-back
     * (4.58 ms/token saved on 131K NemoChonk-95B) and shrinks dummy output 0 to shape {@code [1]}.
     */
    static int enableInPlaceDsaQsaKeyCache(SameDiff sd) {
        if (sd == null || sd.getOps() == null) {
            return 0;
        }
        int enabled = 0;
        for (SameDiffOp op : sd.getOps().values()) {
            if (op == null || op.getOp() == null) {
                continue;
            }
            String opName = op.getOp().opName();
            boolean isDsa = "dsa_lightning_indexer".equals(opName);
            boolean isQsaBlock = "qsa_block_indexer".equals(opName);
            if (!isDsa && !isQsaBlock) {
                continue;
            }
            if (!(op.getOp() instanceof CustomOp)) {
                continue;
            }
            List<String> inputs = op.getInputsToOp();
            List<String> outputs = op.getOutputsOfOp();
            if (inputs == null || inputs.size() < 6 || outputs == null || outputs.isEmpty()) {
                continue;
            }
            String pastName = inputs.get(3);
            if (pastName == null || !pastName.startsWith("past_qsa_k_cache.")) {
                continue;
            }
            String outName = outputs.get(0);
            Variable outVar = sd.getVariables().get(outName);
            if (outVar != null && outVar.getInputsForOp() != null && !outVar.getInputsForOp().isEmpty()) {
                continue;
            }
            CustomOp cop = (CustomOp) op.getOp();
            long[] iArgs = cop.iArgs();
            if (iArgs != null && iArgs.length >= 2) {
                if (iArgs[1] == 1L) {
                    enabled++;
                    continue;
                }
                if (isQsaBlock && cop instanceof org.nd4j.linalg.api.ops.DynamicCustomOp) {
                    long[] updated = Arrays.copyOf(iArgs, iArgs.length);
                    updated[1] = 1L;
                    ((org.nd4j.linalg.api.ops.DynamicCustomOp) cop).clearIArguments();
                    cop.addIArgument(updated);
                    enabled++;
                }
                continue;
            }
            if (iArgs == null || iArgs.length == 0) {
                cop.addIArgument(0L, 1L);
            } else {
                cop.addIArgument(1L);
            }
            enabled++;
        }
        if (enabled > 0) {
            log.info("[QSA-INPLACE] Enabled zero-copy in-place past_qsa_k_cache on {} fused QSA/DSA indexer layer(s)",
                    enabled);
        }
        return enabled;
    }

    public static boolean isInPlaceQsaKeyCache(SameDiff sd, ModelIOConfig.RecurrentStatePair pair) {
        if (sd == null || pair == null || !pair.isQsaKeyCache() || pair.outputName == null) {
            return false;
        }
        Variable outVar = sd.getVariables().get(pair.outputName);
        if (outVar == null || outVar.getOutputOfOp() == null) {
            return false;
        }
        SameDiffOp op = sd.getOps().get(outVar.getOutputOfOp());
        if (op == null || op.getOp() == null) {
            return false;
        }
        String opName = op.getOp().opName();
        if ((!"dsa_lightning_indexer".equals(opName) && !"qsa_block_indexer".equals(opName))
                || !(op.getOp() instanceof CustomOp)) {
            return false;
        }
        long[] iArgs = ((CustomOp) op.getOp()).iArgs();
        return iArgs != null && iArgs.length >= 2 && iArgs[1] == 1L;
    }

    /**
     * Whether a decode under {@code policy} runs the draft-model drafter: speculation is active, a draft decoder
     * is attached, and the configured drafter selects it. {@code AUTO} prefers a configured draft model over the
     * bundled MTP predictor and the n-gram proposer; the constructor rejects a draft model configured together
     * with an explicit {@code MTP} or {@code NGRAM} drafter, so no draft model is ever silently unused.
     */
    private boolean usesNativeDraft(DecodePolicy policy) {
        if (draftDecoder == null || policy.kind != DecodePolicyKind.SPECULATIVE
                || config.getMaxSpeculativeTokens() <= 0) {
            return false;
        }
        SpeculativeDrafter drafter = config.getSpeculativeDrafter() == null
                ? SpeculativeDrafter.AUTO : config.getSpeculativeDrafter();
        return drafter == SpeculativeDrafter.DRAFT || drafter == SpeculativeDrafter.AUTO;
    }

    /**
     * Whether {@code decoder} bundles the NextN/MTP predictor ABI (the trunk's
     * {@code target_hidden_states} export plus every {@code mtp_*} placeholder and output).
     * The ABI is family-independent: Qwen3.5, DeepSeek-V3 (MLA) and GLM-4.5 predictors all
     * expose these names. A graph with the target export but only part of the predictor
     * is a construction defect and throws instead of silently disabling MTP.
     */
    private static final String MTP_QSA_KEY_CACHE_NAME = "mtp_past_qsa_k_cache";

    /**
     * Resolve the pre-attention raw QSA indexer key variable ({@code qsa_k_raw_<layerIdx>}) paired
     * with {@code mtp_past_qsa_k_cache} (e.g. Qwen4-35B-A3B blk.40), or {@code null} when absent.
     */
    static String findMtpQsaKRawOutputName(SameDiff decoder) {
        if (decoder == null || !decoder.hasVariable(MTP_QSA_KEY_CACHE_NAME)) return null;
        Variable v = decoder.getVariables().get(MTP_QSA_KEY_CACHE_NAME);
        if (v != null && v.getInputsForOp() != null) {
            for (String opId : v.getInputsForOp()) {
                DifferentialFunction fn = decoder.getOpById(opId);
                if (fn != null) {
                    String[] outs = decoder.getOutputsForOp(fn);
                    if (outs != null) {
                        for (String outName : outs) {
                            if (outName != null && outName.startsWith("qsa_k_cache_out_")) {
                                String suffix = outName.substring("qsa_k_cache_out_".length());
                                String kRaw = "qsa_k_raw_" + suffix;
                                if (decoder.hasVariable(kRaw)) return kRaw;
                            }
                        }
                    }
                }
            }
        }
        return null;
    }

    static boolean hasBundledMtpGraph(SameDiff decoder) {
        if (!decoder.hasVariable(TARGET_HIDDEN_STATES_NAME)) return false;

        boolean unsupportedQsaMtp = decoder.hasVariable(MTP_QSA_KEY_CACHE_NAME)
                && findMtpQsaKRawOutputName(decoder) == null;
        if (unsupportedQsaMtp
                || (!decoder.hasVariable(MTP_KEY_CACHE_NAME) && decoder.hasVariable("mtp_past_key_values.key"))) {
            log.warn("Disabling bundled MTP predictor: graph requires unsupported MTP placeholder "
                    + "(unsupportedQsaMtp={} legacyKv={}); running trunk-only decoding.",
                    unsupportedQsaMtp,
                    decoder.hasVariable("mtp_past_key_values.key"));
            return false;
        }

        String[] required = {
                MTP_INPUT_IDS_NAME,
                MTP_TARGET_HIDDEN_NAME,
                MTP_POSITION_OFFSET_NAME,
                MTP_CACHE_POSITION_NAME,
                MTP_CAUSAL_MASK_NAME,
                MTP_KEY_CACHE_NAME,
                MTP_VALUE_CACHE_NAME,
                MTP_KEY_STATES_NAME,
                MTP_VALUE_STATES_NAME,
                MTP_HIDDEN_STATES_NAME,
                MTP_LOGITS_NAME
        };
        for (String name : required) {
            if (!decoder.hasVariable(name)) {
                throw new IllegalStateException("Incomplete bundled MTP graph: missing variable '" + name + "'");
            }
        }
        return true;
    }

    /**
     * Execute a SameDiff branch through an explicitly supplied session. This is the same inference
     * contract used by SameDiff.output(), but lets the target and MTP branches own independent DSP
     * executors while sharing immutable graph weights.
     */
    private static Map<String, INDArray> outputWithSession(
            InferenceSession session, Map<String, INDArray> placeholders, List<String> outputs) {
        for (INDArray array : placeholders.values()) {
            if (array != null) array.setCloseable(false);
        }
        try {
            ExecutionResult result = session.output(
                    outputs,
                    placeholders,
                    Collections.emptyMap(),
                    null,
                    Collections.emptyList(),
                    Collections.emptyList(),
                    At.defaultAt());
            if (result.getOutputs() != null) {
                return ExecutionResult.unpack(result.getOutputs());
            }
            Map<String, INDArray> unpacked = new LinkedHashMap<>();
            if (result.getValueOutputs() != null) {
                result.getValueOutputs().forEach((name, value) ->
                        unpacked.put(name, value != null ? value.getTensorValue() : null));
            }
            return unpacked;
        } finally {
            for (INDArray array : placeholders.values()) {
                if (array != null) {
                    try {
                        array.setCloseable(true);
                    } catch (Exception ignored) {
                        // Match SameDiff.output(): placeholder ownership always returns to the caller.
                    }
                }
            }
        }
    }

    /** Resolve a retained-plan input by the exact buffer owner captured at completion. */
    private static int findBoundInputIndex(
            NativeExecutionBinding binding, INDArray expected) {
        if (binding == null || expected == null) return -1;
        INDArray[] inputs = binding.getExternalInputsSnapshot();
        for (int index = 0; index < inputs.length; index++) {
            INDArray candidate = inputs[index];
            if (candidate == expected) return index;
            if (candidate != null && candidate.data() != null
                    && expected.data() != null && candidate.data() == expected.data()) {
                return index;
            }
        }
        return -1;
    }

    static final class MtpPreparedState {
        Map<String, INDArray> kvBuffers;
        Map<String, INDArray> prefillInputMap;
        INDArray inputIds;
        INDArray targetHiddenStates;
        INDArray causalMask;
        INDArray positionOffset;
        INDArray cachePosition;
        INDArray qsaKeyCache;
        InferenceSession session;
        DynamicShapePlanExecutor executor;
        Pointer planHandle;
        Pointer contextHandle;
        int inputIdsExtIdx;
        int targetHiddenExtIdx;
        int causalMaskExtIdx;
        int positionOffsetExtIdx;
        int cachePositionExtIdx;
        int[] kvInputExtIndices;
        int logitsOutputIdx;
        int hiddenOutputIdx;
        int qsaKeyCacheExtIdx = -1;
        int qsaKRawOutputIdx = -1;
        int repairQsaKRawOutputIdx = -1;
        int repairBatchQsaKRawOutputIdx = -1;
        int numPlanExternalInputs;
        int numPlanOutputs;
        NativeExecutionBinding repairBinding;
        InferenceSession repairSession;
        int repairInputIdsExtIdx = -1;
        int repairTargetHiddenExtIdx = -1;
        int repairCausalMaskExtIdx = -1;
        int repairPositionOffsetExtIdx = -1;
        int repairCachePositionExtIdx = -1;
        int[] repairKvInputExtIndices;
        int repairKeyOutputIdx = -1;
        int repairValueOutputIdx = -1;
        int repairNumPlanExternalInputs;
        int repairNumPlanOutputs;

        NativeExecutionBinding repairBatchBinding;
        InferenceSession repairBatchSession;
        INDArray repairBatchInputIds;
        INDArray repairBatchTargetHiddenStates;
        INDArray repairBatchCausalMask;
        INDArray repairBatchPositionOffset;
        INDArray repairBatchCachePosition;
        int repairBatchWidth;
        int repairBatchInputIdsExtIdx = -1;
        int repairBatchTargetHiddenExtIdx = -1;
        int repairBatchCausalMaskExtIdx = -1;
        int repairBatchPositionOffsetExtIdx = -1;
        int repairBatchCachePositionExtIdx = -1;
        int[] repairBatchKvInputExtIndices;
        int repairBatchKeyOutputIdx = -1;
        int repairBatchValueOutputIdx = -1;
        int repairBatchNumPlanExternalInputs;
        int repairBatchNumPlanOutputs;
    }

    /**
     * Build or replay the isolated NextN/MTP prefill and scalar-decode plans of any decoder that exposes
     * the {@code mtp_*} placeholder ABI (Qwen3.5, DeepSeek-V3/R1, GLM-4.5/4.6).
     *
     * <p>PREDICTOR ROW CONVENTION (vLLM set_inputs_first_pass / qwen3_5_mtp,
     * reviewer-ruled): with x_t the token at TARGET position t and h_t the target
     * hidden output after consuming x_t,
     * <ul>
     *   <li>predictor row r consumes the pair (x_(r+1), h_r);</li>
     *   <li>predictor RoPE position = r;</li>
     *   <li>predictor KV slot = r.</li>
     * </ul>
     * A native helper argument P in TARGET input-token coordinates maps to
     * predictor row r = P - 1 exactly once, inside the predictor geometry
     * boundary (the decode helper), never at call sites.
     *
     * <p>With N = actualPrefillLen, y0 = firstTokenId (target position N) and
     * y1 = secondTokenId (target position N+1):</p>
     * <ul>
     *   <li>prefill rows r = 0..N-2 carry (x_(r+1), h_r) at rope=r, slot=r
     *       (prefill position ORIGIN 0, not 1);</li>
     *   <li>the final live prefill row r = N-1 carries (y0, h_(N-1)) at
     *       rope=N-1, slot=N-1;</li>
     *   <li>the scalar predictor warmup consumes (y0, h_(N-1)) at rope=N-1,
     *       slot=N-1 — it REWRITES the same tail slot; it does not append a
     *       logical row, so exactly N live predictor rows [0,N) exist and the
     *       pair (y0, h_(N-1)) is stored once;</li>
     *   <li>after the warmup the retained pending pair is (y1, h_N) at
     *       rope=N, next write slot=N — BOTH retained predictor scalars equal N,
     *       i.e. state.cachePosition - 1.</li>
     * </ul>
     * The target's own state.cachePosition stays N+1: the first native target
     * position is N+1 (it is passed to the native op as prefillSeqLen), which
     * maps to predictor row N under r = P - 1 - the pending row. There is NO
     * all-zero bootstrap row. Before returning, the retained target-hidden input
     * is advanced to the target warmup hidden and the retained id to the second
     * sampled token so native drafting starts from the second sampled token.</p>
     *
     * <p>The plans, buffers and repair leases land in {@code prepared}. A repair lease is live
     * from its capture, so the caller takes the leases even when this method throws.</p>
     */
    void prepareBundledMtp(
            MtpPreparedState prepared,
            InGraphKvState reuseState,
            int[] effectiveTokenIds,
            int prefillSeqLen,
            int actualPrefillLen,
            long maxKvLen,
            int firstDecodePos,
            int firstTokenId,
            int secondTokenId,
            INDArray targetPrefillHidden,
            INDArray targetWarmupHidden) {

        if (targetPrefillHidden.rank() != 3 || targetWarmupHidden.rank() != 3) {
            throw new IllegalStateException("MTP target hidden outputs must be rank 3, got prefill="
                    + Arrays.toString(targetPrefillHidden.shape()) + " warmup="
                    + Arrays.toString(targetWarmupHidden.shape()));
        }
        long hidden = targetPrefillHidden.size(2);
        if (targetWarmupHidden.size(2) != hidden || actualPrefillLen < 1
                || actualPrefillLen > targetPrefillHidden.size(1)) {
            throw new IllegalStateException("Invalid MTP hidden alignment: prefill="
                    + Arrays.toString(targetPrefillHidden.shape()) + " warmup="
                    + Arrays.toString(targetWarmupHidden.shape()) + " actualPrefillLen="
                    + actualPrefillLen);
        }

        // PREDICTOR COORDINATES (packet J1): the predictor's final live prefill row
        // (rewritten by the scalar warmup) and the post-warmup pending row. The
        // target's firstDecodePos == actualPrefillLen stays untouched; target
        // pending position is actualPrefillLen + 1.
        final long predictorTailRow = (long) actualPrefillLen - 1L;
        final long predictorPendingRow = (long) actualPrefillLen;
        prepared.session = reuseState != null && reuseState.mtpSession != null
                ? reuseState.mtpSession : decoder.getInferenceFactory().create(decoder);
        prepared.prefillInputMap = reuseState != null && reuseState.mtpPrefillInputMap != null
                ? reuseState.mtpPrefillInputMap : new LinkedHashMap<>();
        prepared.kvBuffers = reuseState != null && reuseState.mtpKvBuffers != null
                ? reuseState.mtpKvBuffers : new LinkedHashMap<>();

        DataType mtpDtype = decoder.getVariable(MTP_TARGET_HIDDEN_NAME).dataType();

        INDArray prefillIds = prepared.prefillInputMap.get(MTP_INPUT_IDS_NAME);
        // vLLM-style shift: predictor prefill ids are the prompt ids shifted left by
        // one (x1..xN-1) with the first generated token in the final slot, so row t
        // pairs id x_(t+1) with hidden h_t. The previous bootstrap fed the UNSHIFTED
        // ids and compensated with an all-zero hidden row, corrupting row 0.
        // LIVE-PREFIX LAYOUT (review finding 3): the predictor KV cache retains
        // rows [0, actualPrefillLen) — the LOGICAL length — so the shifted sequence
        // and the sampled tail token are laid out over that live prefix and padding
        // rows [actualPrefillLen, prefillSeqLen) stay inert (masked, outside the
        // retained window). The previous physical-length shift placed firstTokenId
        // at padded column prefillSeqLen-1, outside the retained cache, leaving the
        // last live row paired with a prompt/pad id instead of the first generated
        // token — a concrete padded-bootstrap misalignment that degrades draft
        // quality independently of the decode-loop state machinery.
        // SINGLE-OCCURRENCE BOOTSTRAP: the
        // pair (firstGen, h_(N-1)) is the prefill's tail row actualPrefillLen-1, and
        // the scalar warmup rewrites that same slot instead of appending at slot N,
        // so the pair is retained exactly once and slot N stays the unwritten
        // pending row the first native draft writes.
        if (prefillSeqLen > 1) {
            try (INDArray sourceIds = Nd4j.createFromArray(effectiveTokenIds)
                    .reshape(1, prefillSeqLen).castTo(DataType.INT64);
                 INDArray shifted = Nd4j.zeros(DataType.INT64, 1, prefillSeqLen)) {
                if (actualPrefillLen > 1) {
                    shifted.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualPrefillLen - 1)).assign(
                            sourceIds.get(NDArrayIndex.all(), NDArrayIndex.interval(1, actualPrefillLen)));
                }
                // Sampled tail token at the last LIVE row; when the prompt is
                // unpadded (actualPrefillLen == prefillSeqLen) this is exactly the
                // historical physical behavior. For actualPrefillLen == 1 the live
                // region is this single row. The tail row IS the (firstGen, h_(N-1))
                // pair at predictor slot actualPrefillLen-1 / RoPE position N —
                // see the SLOT = POSITION - 1 invariant note at the warmup below.
                shifted.putScalar(new long[]{0, actualPrefillLen - 1}, firstTokenId);
                if (prefillIds == null) {
                    prefillIds = shifted.dup();
                    prepared.prefillInputMap.put(MTP_INPUT_IDS_NAME, prefillIds);
                } else {
                    prefillIds.assign(shifted);
                }
            }
        } else {
            // Single-token prompt: the only predictor id IS the first generated token.
            if (prefillIds == null) {
                prefillIds = Nd4j.zeros(DataType.INT64, 1, 1);
                prepared.prefillInputMap.put(MTP_INPUT_IDS_NAME, prefillIds);
            }
            prefillIds.putScalar(new long[]{0, 0}, firstTokenId);
        }

        INDArray shiftedHidden = prepared.prefillInputMap.get(MTP_TARGET_HIDDEN_NAME);
        // vLLM-style alignment: hidden row t is h_t with NO all-zero bootstrap row.
        // The warmup pair (firstGen, h_(N-1)) overwrites the last row afterwards, so
        // the prefill cache holds exactly N meaningful rows (previous bootstrap:
        // N-1 shifted rows + one junk all-zero row + one appended warmup row).
        if (shiftedHidden == null) {
            shiftedHidden = Nd4j.zeros(mtpDtype, 1, prefillSeqLen, hidden);
            prepared.prefillInputMap.put(MTP_TARGET_HIDDEN_NAME, shiftedHidden);
        }
        shiftedHidden.assign(targetPrefillHidden.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, prefillSeqLen),
                NDArrayIndex.all()));

        INDArray prefillPosition = prepared.prefillInputMap.get(MTP_POSITION_OFFSET_NAME);
        // PREDICTOR ROW CONVENTION (packet 1, step 2): predictor row r = slot r
        // consumes (x_(r+1), h_r) with RoPE position r — the prefill position
        // ORIGIN is 0, not 1. Row t of the shifted id sequence IS row r = t.
        // The native decode loop rewrites this scalar per call from the target
        // position grid; only the prefill execution reads it here.
        if (prefillPosition == null) {
            prefillPosition = Nd4j.scalar(DataType.INT64, 0L);
            prepared.prefillInputMap.put(MTP_POSITION_OFFSET_NAME, prefillPosition);
        } else {
            prefillPosition.assign(0);
        }
        INDArray prefillCachePosition = prepared.prefillInputMap.get(MTP_CACHE_POSITION_NAME);
        if (prefillCachePosition == null) {
            prefillCachePosition = Nd4j.scalar(DataType.INT64, 0L);
            prepared.prefillInputMap.put(MTP_CACHE_POSITION_NAME, prefillCachePosition);
        } else {
            prefillCachePosition.assign(0);
        }

        INDArray freshPrefillMask = config.getMaxPrefillLength() > 0
                ? buildPaddedPrefillCausalMask(
                        actualPrefillLen, prefillSeqLen, maxKvLen, DataType.FLOAT)
                : DecoderInputBuilder.buildInGraphCausalMask(
                        prefillSeqLen, maxKvLen, DataType.FLOAT);
        INDArray prefillMask = prepared.prefillInputMap.get(MTP_CAUSAL_MASK_NAME);
        if (prefillMask == null) {
            prefillMask = freshPrefillMask;
            prepared.prefillInputMap.put(MTP_CAUSAL_MASK_NAME, prefillMask);
        } else {
            prefillMask.assign(freshPrefillMask);
            freshPrefillMask.close();
        }

        if (!prepared.prefillInputMap.containsKey(MTP_KEY_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_KEY_CACHE_NAME, Nd4j.empty(mtpDtype));
        }
        if (!prepared.prefillInputMap.containsKey(MTP_VALUE_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_VALUE_CACHE_NAME, Nd4j.empty(mtpDtype));
        }

        String mtpQsaKRawName = findMtpQsaKRawOutputName(decoder);
        if (mtpQsaKRawName != null && !prepared.prefillInputMap.containsKey(MTP_QSA_KEY_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_QSA_KEY_CACHE_NAME, Nd4j.empty(mtpDtype));
        }

        List<String> prefillOutputsRequested = mtpQsaKRawName != null
                ? Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME, mtpQsaKRawName)
                : Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME);
        NativeExpertStreamStore activeExpertStore = this.expertStreamStore;
        boolean maskPaddedExperts = activeExpertStore != null && actualPrefillLen < prefillSeqLen;
        if (maskPaddedExperts) {
            activeExpertStore.setActiveTokenLimit(actualPrefillLen);
        }
        Map<String, INDArray> mtpPrefillOutputs;
        try {
            mtpPrefillOutputs = outputWithSession(
                    prepared.session, prepared.prefillInputMap, prefillOutputsRequested);
        } finally {
            if (maskPaddedExperts) {
                activeExpertStore.setActiveTokenLimit(-1);
            }
        }
        INDArray keyStates = mtpPrefillOutputs.get(MTP_KEY_STATES_NAME);
        INDArray valueStates = mtpPrefillOutputs.get(MTP_VALUE_STATES_NAME);
        INDArray qsaKRawPrefill = mtpQsaKRawName != null ? mtpPrefillOutputs.get(mtpQsaKRawName) : null;
        if (keyStates == null || valueStates == null || keyStates.rank() != 4 || valueStates.rank() != 4) {
            throw new IllegalStateException("MTP prefill did not return rank-4 K/V states: "
                    + mtpPrefillOutputs.keySet());
        }
        if (mtpQsaKRawName != null && (qsaKRawPrefill == null || qsaKRawPrefill.rank() != 3)) {
            throw new IllegalStateException("MTP prefill did not return rank-3 QSA k_raw '" + mtpQsaKRawName + "'");
        }

        long kvHeads = keyStates.size(2);
        long headDim = keyStates.size(3);
        INDArray keyCache = prepared.kvBuffers.get(MTP_KEY_CACHE_NAME);
        if (keyCache == null) {
            keyCache = Nd4j.zeros(keyStates.dataType(), 1, maxKvLen, kvHeads, headDim);
            prepared.kvBuffers.put(MTP_KEY_CACHE_NAME, keyCache);
        } else {
            keyCache.assign(0);
        }
        INDArray valueCache = prepared.kvBuffers.get(MTP_VALUE_CACHE_NAME);
        if (valueCache == null) {
            valueCache = Nd4j.zeros(valueStates.dataType(), 1, maxKvLen, kvHeads, headDim);
            prepared.kvBuffers.put(MTP_VALUE_CACHE_NAME, valueCache);
        } else {
            valueCache.assign(0);
        }
        if (qsaKRawPrefill != null) {
            long idxDim = qsaKRawPrefill.size(2);
            INDArray qsaCache = prepared.qsaKeyCache != null ? prepared.qsaKeyCache
                    : (reuseState != null ? reuseState.mtpQsaKeyCache : null);
            if (qsaCache == null || qsaCache.wasClosed()
                    || qsaCache.size(1) != maxKvLen || qsaCache.size(2) != idxDim
                    || qsaCache.dataType() != qsaKRawPrefill.dataType()) {
                qsaCache = Nd4j.zeros(qsaKRawPrefill.dataType(), 1, maxKvLen, idxDim);
            } else {
                qsaCache.assign(0);
            }
            qsaCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualPrefillLen), NDArrayIndex.all())
                    .assign(qsaKRawPrefill.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualPrefillLen), NDArrayIndex.all()));
            prepared.qsaKeyCache = qsaCache;
        }
        keyCache.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, actualPrefillLen),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(
                keyStates.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(0, actualPrefillLen),
                        NDArrayIndex.all(),
                        NDArrayIndex.all()));
        valueCache.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(0, actualPrefillLen),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(
                valueStates.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(0, actualPrefillLen),
                        NDArrayIndex.all(),
                        NDArrayIndex.all()));

        try {
            prepareBundledMtpDecodeFromPrefilled(
                    prepared, reuseState, prefillSeqLen, actualPrefillLen, maxKvLen,
                    firstTokenId, secondTokenId, targetPrefillHidden, actualPrefillLen - 1, targetWarmupHidden);
        } finally {
            keyStates.close();
            valueStates.close();
            if (qsaKRawPrefill != null) qsaKRawPrefill.close();
        }
    }

    /**
     * Run one fixed-chunk MTP prefill slice (computing pre-attention {@code mtp_key_states} /
     * {@code mtp_value_states} only) and scatter rows {@code [0, actualChunkLen)} into
     * {@code prepared.kvBuffers} at {@code [chunkOffset, chunkOffset + actualChunkLen)}.
     *
     * <p>Because Qwen3.5's bundled NextN predictor has a single layer, its K/V states at row {@code r}
     * depend solely on {@code (x_(r+1), h_r, RoPE(r))} and never read {@code mtp_causal_mask} or prior
     * MTP KV rows — enabling exact chunked prefill and prefix-cache reuse with zero 1+ GB causal mask
     * allocation.</p>
     */
    private void runMtpPrefillChunk(
            MtpPreparedState prepared,
            int[] promptTokenIds,
            int tailFirstTokenId,
            INDArray chunkTargetHidden,
            int chunkOffset,
            int actualChunkLen,
            int chunkSeqLen,
            long maxKvLen,
            boolean clearExistingKv) {
        if (chunkTargetHidden == null || chunkTargetHidden.rank() != 3) {
            throw new IllegalStateException("MTP chunk target hidden must be rank 3, got "
                    + (chunkTargetHidden == null ? "null" : Arrays.toString(chunkTargetHidden.shape())));
        }
        long hidden = chunkTargetHidden.size(2);
        DataType mtpDtype = decoder.getVariable(MTP_TARGET_HIDDEN_NAME).dataType();

        long[] shiftedIds = new long[chunkSeqLen];
        for (int i = 0; i < actualChunkLen; i++) {
            int nextPos = chunkOffset + i + 1;
            if (tailFirstTokenId >= 0 && i == actualChunkLen - 1) {
                shiftedIds[i] = tailFirstTokenId;
            } else {
                shiftedIds[i] = nextPos < promptTokenIds.length ? promptTokenIds[nextPos] : 0L;
            }
        }
        INDArray prefillIds = prepared.prefillInputMap.get(MTP_INPUT_IDS_NAME);
        try (INDArray tmpIds = Nd4j.createFromArray(shiftedIds).reshape(1, chunkSeqLen)) {
            if (prefillIds == null || !Arrays.equals(prefillIds.shape(), tmpIds.shape())) {
                if (prefillIds != null && !prefillIds.wasClosed()) prefillIds.close();
                prefillIds = tmpIds.dup();
                prepared.prefillInputMap.put(MTP_INPUT_IDS_NAME, prefillIds);
            } else {
                prefillIds.assign(tmpIds);
            }
        }

        INDArray shiftedHidden = prepared.prefillInputMap.get(MTP_TARGET_HIDDEN_NAME);
        if (shiftedHidden == null
                || shiftedHidden.size(1) != chunkSeqLen
                || shiftedHidden.size(2) != hidden
                || shiftedHidden.dataType() != mtpDtype) {
            if (shiftedHidden != null && !shiftedHidden.wasClosed()) shiftedHidden.close();
            shiftedHidden = Nd4j.zeros(mtpDtype, 1, chunkSeqLen, hidden);
            prepared.prefillInputMap.put(MTP_TARGET_HIDDEN_NAME, shiftedHidden);
        }
        if (chunkTargetHidden.size(1) == chunkSeqLen) {
            shiftedHidden.assign(chunkTargetHidden);
        } else {
            shiftedHidden.assign(chunkTargetHidden.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(0, chunkSeqLen), NDArrayIndex.all()));
        }

        INDArray prefillPosition = prepared.prefillInputMap.get(MTP_POSITION_OFFSET_NAME);
        if (prefillPosition == null) {
            prefillPosition = Nd4j.scalar(DataType.INT64, (long) chunkOffset);
            prepared.prefillInputMap.put(MTP_POSITION_OFFSET_NAME, prefillPosition);
        } else {
            prefillPosition.assign((long) chunkOffset);
        }
        INDArray prefillCachePosition = prepared.prefillInputMap.get(MTP_CACHE_POSITION_NAME);
        if (prefillCachePosition == null) {
            prefillCachePosition = Nd4j.scalar(DataType.INT64, (long) chunkOffset);
            prepared.prefillInputMap.put(MTP_CACHE_POSITION_NAME, prefillCachePosition);
        } else {
            prefillCachePosition.assign((long) chunkOffset);
        }
        INDArray prefillMask = prepared.prefillInputMap.get(MTP_CAUSAL_MASK_NAME);
        if (prefillMask == null || !prefillMask.isEmpty()) {
            if (prefillMask != null && !prefillMask.wasClosed()) prefillMask.close();
            prepared.prefillInputMap.put(MTP_CAUSAL_MASK_NAME, Nd4j.empty(DataType.FLOAT));
        }
        if (!prepared.prefillInputMap.containsKey(MTP_KEY_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_KEY_CACHE_NAME, Nd4j.empty(mtpDtype));
        }
        if (!prepared.prefillInputMap.containsKey(MTP_VALUE_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_VALUE_CACHE_NAME, Nd4j.empty(mtpDtype));
        }

        String mtpQsaKRawName = findMtpQsaKRawOutputName(decoder);
        if (mtpQsaKRawName != null && !prepared.prefillInputMap.containsKey(MTP_QSA_KEY_CACHE_NAME)) {
            prepared.prefillInputMap.put(MTP_QSA_KEY_CACHE_NAME, Nd4j.empty(mtpDtype));
        }

        List<String> prefillOutputsRequested = mtpQsaKRawName != null
                ? Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME, mtpQsaKRawName)
                : Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME);
        NativeExpertStreamStore activeExpertStore = this.expertStreamStore;
        boolean maskPaddedExperts = activeExpertStore != null && actualChunkLen < chunkSeqLen;
        if (maskPaddedExperts) {
            activeExpertStore.setActiveTokenLimit(actualChunkLen);
        }
        Map<String, INDArray> mtpPrefillOutputs;
        try {
            mtpPrefillOutputs = outputWithSession(
                    prepared.session, prepared.prefillInputMap, prefillOutputsRequested);
        } finally {
            if (maskPaddedExperts) {
                activeExpertStore.setActiveTokenLimit(-1);
            }
        }
        INDArray keyStates = mtpPrefillOutputs.get(MTP_KEY_STATES_NAME);
        INDArray valueStates = mtpPrefillOutputs.get(MTP_VALUE_STATES_NAME);
        INDArray qsaKRawChunk = mtpQsaKRawName != null ? mtpPrefillOutputs.get(mtpQsaKRawName) : null;
        if (keyStates == null || valueStates == null || keyStates.rank() != 4 || valueStates.rank() != 4) {
            throw new IllegalStateException("MTP chunked prefill did not return rank-4 K/V states: "
                    + mtpPrefillOutputs.keySet());
        }
        if (mtpQsaKRawName != null && (qsaKRawChunk == null || qsaKRawChunk.rank() != 3)) {
            throw new IllegalStateException("MTP chunked prefill did not return rank-3 QSA k_raw '" + mtpQsaKRawName + "'");
        }

        long kvHeads = keyStates.size(2);
        long headDim = keyStates.size(3);
        INDArray keyCache = prepared.kvBuffers.get(MTP_KEY_CACHE_NAME);
        if (keyCache == null) {
            keyCache = Nd4j.zeros(keyStates.dataType(), 1, maxKvLen, kvHeads, headDim);
            prepared.kvBuffers.put(MTP_KEY_CACHE_NAME, keyCache);
        } else if (clearExistingKv) {
            keyCache.assign(0);
        }
        INDArray valueCache = prepared.kvBuffers.get(MTP_VALUE_CACHE_NAME);
        if (valueCache == null) {
            valueCache = Nd4j.zeros(valueStates.dataType(), 1, maxKvLen, kvHeads, headDim);
            prepared.kvBuffers.put(MTP_VALUE_CACHE_NAME, valueCache);
        } else if (clearExistingKv) {
            valueCache.assign(0);
        }
        if (qsaKRawChunk != null) {
            long idxDim = qsaKRawChunk.size(2);
            INDArray qsaCache = prepared.qsaKeyCache;
            if (qsaCache == null || qsaCache.wasClosed()
                    || qsaCache.size(1) != maxKvLen || qsaCache.size(2) != idxDim
                    || qsaCache.dataType() != qsaKRawChunk.dataType()) {
                qsaCache = Nd4j.zeros(qsaKRawChunk.dataType(), 1, maxKvLen, idxDim);
                prepared.qsaKeyCache = qsaCache;
            } else if (clearExistingKv) {
                qsaCache.assign(0);
            }
            qsaCache.get(NDArrayIndex.all(), NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen), NDArrayIndex.all())
                    .assign(qsaKRawChunk.get(NDArrayIndex.all(), NDArrayIndex.interval(0, actualChunkLen), NDArrayIndex.all()));
        }
        keyCache.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(
                keyStates.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(0, actualChunkLen),
                        NDArrayIndex.all(),
                        NDArrayIndex.all()));
        valueCache.get(
                NDArrayIndex.all(),
                NDArrayIndex.interval(chunkOffset, chunkOffset + actualChunkLen),
                NDArrayIndex.all(),
                NDArrayIndex.all()).assign(
                valueStates.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(0, actualChunkLen),
                        NDArrayIndex.all(),
                        NDArrayIndex.all()));
        Nd4j.getExecutioner().commit();
        keyStates.close();
        valueStates.close();
        if (qsaKRawChunk != null) qsaKRawChunk.close();
    }

    private void prepareBundledMtpDecodeFromPrefilled(
            MtpPreparedState prepared,
            InGraphKvState reuseState,
            int prefillSeqLen,
            int actualPrefillLen,
            long maxKvLen,
            int firstTokenId,
            int secondTokenId,
            INDArray targetPrefillHidden,
            int tailHiddenIndex,
            INDArray targetWarmupHidden) {
        if (targetPrefillHidden == null || targetPrefillHidden.rank() != 3
                || targetWarmupHidden == null || targetWarmupHidden.rank() != 3) {
            throw new IllegalStateException("MTP target hidden outputs must be rank 3");
        }
        long hidden = targetPrefillHidden.size(2);
        DataType mtpDtype = decoder.getVariable(MTP_TARGET_HIDDEN_NAME).dataType();
        final long predictorTailRow = (long) actualPrefillLen - 1L;
        final long predictorPendingRow = (long) actualPrefillLen;
        INDArray keyCache = prepared.kvBuffers.get(MTP_KEY_CACHE_NAME);
        INDArray valueCache = prepared.kvBuffers.get(MTP_VALUE_CACHE_NAME);
        long kvHeads = keyCache.size(2);
        long headDim = keyCache.size(3);

        prepared.inputIds = reuseState != null ? reuseState.mtpInputIds : null;
        if (prepared.inputIds == null) prepared.inputIds = Nd4j.zeros(DataType.INT64, 1, 1);
        prepared.inputIds.putScalar(new long[]{0, 0}, firstTokenId);

        prepared.targetHiddenStates = reuseState != null ? reuseState.mtpTargetHiddenStates : null;
        if (prepared.targetHiddenStates == null) {
            prepared.targetHiddenStates = Nd4j.zeros(mtpDtype, 1, 1, hidden);
        }
        // PREDICTOR ROW CONVENTION (packet 1): the warmup consumes the pair
        // (y0, h_(N-1)) = (firstTokenId, targetPrefillHidden row N-1) - the same
        // pair the final live prefill row r=N-1 stores. Under the convention
        // (row r consumes x_(r+1) at rope=r, slot=r) the warmup's predictor row
        // is r = N-1: it REWRITES the tail slot with the same content instead of
        // appending, so the pair (y0, h_(N-1)) is stored exactly once.
        prepared.targetHiddenStates.assign(
                targetPrefillHidden.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(tailHiddenIndex, tailHiddenIndex + 1),
                        NDArrayIndex.all()));

        // Packet 1, step 5: the warmup's decode mask is built at PREDICTOR slot
        // predictorTailRow (its own write row): the rewritten self-row stays visible and
        // slots >= N remain inaccessible - matching the N live rows [0,N).
        INDArray freshDecodeMask = DecoderInputBuilder.buildInGraphDecodeMask(
                predictorTailRow, maxKvLen, DataType.FLOAT);
        prepared.causalMask = reuseState != null ? reuseState.mtpCausalMask : null;
        if (prepared.causalMask == null
                || !Arrays.equals(prepared.causalMask.shape(), freshDecodeMask.shape())) {
            prepared.causalMask = freshDecodeMask;
        } else {
            prepared.causalMask.assign(freshDecodeMask);
            freshDecodeMask.close();
        }

        // Packet 1, step 4: BOTH predictor warmup scalars are predictorTailRow
        // (the tail predictor row the warmup rewrites): rope = N-1, slot = N-1.
        // The previous bootstrap set rope = cache = N, which appended a logical row
        // past the N live prefill rows and duplicated the (y0, h_(N-1)) pair.
        prepared.positionOffset = reuseState != null ? reuseState.mtpPositionOffset : null;
        if (prepared.positionOffset == null) {
            prepared.positionOffset = Nd4j.scalar(DataType.INT64, predictorTailRow);
        } else {
            prepared.positionOffset.putScalar(new long[]{}, predictorTailRow);
        }
        prepared.cachePosition = reuseState != null ? reuseState.mtpCachePosition : null;
        if (prepared.cachePosition == null) {
            prepared.cachePosition = Nd4j.scalar(DataType.INT64, predictorTailRow);
        } else {
            prepared.cachePosition.putScalar(new long[]{}, predictorTailRow);
        }

        String mtpQsaKRawName = findMtpQsaKRawOutputName(decoder);
        if (mtpQsaKRawName != null && prepared.qsaKeyCache == null) {
            if (reuseState != null && reuseState.mtpQsaKeyCache != null && !reuseState.mtpQsaKeyCache.wasClosed()
                    && reuseState.mtpQsaKeyCache.size(1) == maxKvLen) {
                prepared.qsaKeyCache = reuseState.mtpQsaKeyCache;
            } else {
                long[] qsaDecl = decoder.getVariable(MTP_QSA_KEY_CACHE_NAME).getShape();
                long idxDim = (qsaDecl != null && qsaDecl.length == 3 && qsaDecl[2] > 0) ? qsaDecl[2] : headDim;
                prepared.qsaKeyCache = Nd4j.zeros(mtpDtype, 1, maxKvLen, idxDim);
            }
        }

        Map<String, INDArray> decodeInputs = new LinkedHashMap<>();
        decodeInputs.put(MTP_INPUT_IDS_NAME, prepared.inputIds);
        decodeInputs.put(MTP_TARGET_HIDDEN_NAME, prepared.targetHiddenStates);
        decodeInputs.put(MTP_POSITION_OFFSET_NAME, prepared.positionOffset);
        decodeInputs.put(MTP_CACHE_POSITION_NAME, prepared.cachePosition);
        decodeInputs.put(MTP_CAUSAL_MASK_NAME, prepared.causalMask);
        decodeInputs.put(MTP_KEY_CACHE_NAME, keyCache);
        decodeInputs.put(MTP_VALUE_CACHE_NAME, valueCache);
        if (mtpQsaKRawName != null && prepared.qsaKeyCache != null) {
            decodeInputs.put(MTP_QSA_KEY_CACHE_NAME, prepared.qsaKeyCache);
        }

        List<String> decodeOutputsRequested = mtpQsaKRawName != null
                ? Arrays.asList(MTP_LOGITS_NAME, MTP_HIDDEN_STATES_NAME, mtpQsaKRawName)
                : Arrays.asList(MTP_LOGITS_NAME, MTP_HIDDEN_STATES_NAME);
        Map<String, INDArray> mtpDecodeOutputs = outputWithSession(
                prepared.session, decodeInputs, decodeOutputsRequested);
        INDArray mtpLogits = mtpDecodeOutputs.get(MTP_LOGITS_NAME);
        INDArray mtpHidden = mtpDecodeOutputs.get(MTP_HIDDEN_STATES_NAME);
        INDArray mtpWarmupQsaKRaw = mtpQsaKRawName != null ? mtpDecodeOutputs.get(mtpQsaKRawName) : null;
        if (mtpLogits == null || mtpHidden == null) {
            throw new IllegalStateException("MTP scalar warmup did not return logits and hidden states: "
                    + mtpDecodeOutputs.keySet());
        }
        if (mtpWarmupQsaKRaw != null && prepared.qsaKeyCache != null) {
            prepared.qsaKeyCache.get(
                    NDArrayIndex.all(),
                    NDArrayIndex.interval(predictorTailRow, predictorTailRow + 1),
                    NDArrayIndex.all()).assign(mtpWarmupQsaKRaw);
        }

        // Reading one predictor logit is the natural host-visible completion boundary for all
        // prefill-cache copies consumed by this warmup; no manual stream/device synchronization.
        double warmupProbe = mtpLogits.getDouble(0);
        log.info("[MTP] Scalar warmup complete: prefill={} actual={} rows0..{}=row-r-consumes-(x_(r+1),h_r) "
                        + "warmupRewritesRow={} hidden={} kvHeads={} headDim={} probe={}",
                prefillSeqLen, actualPrefillLen, predictorTailRow, predictorTailRow,
                hidden, kvHeads, headDim, warmupProbe);

        prepared.executor = prepared.session.getDynamicShapePlanExecutor();
        prepared.planHandle = prepared.executor != null
                ? prepared.executor.getNativePlanHandle() : null;
        if (prepared.executor == null || prepared.planHandle == null || prepared.planHandle.isNull()) {
            throw new IllegalStateException("Native MTP DSP plan handle is unavailable after scalar warmup");
        }

        if ((reuseState == null || reuseState.mtpExecutor == null)
                && prepared.executor.getCurrentPlan() != null) {
            prepared.executor.setMaxKvCacheLength((int) maxKvLen);
            prepared.executor.configureMaxAllocationForKvCache(mtpDecodeOutputs);
            boolean forcedSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (!forcedSlotBySlot) prepared.executor.setShapesFrozen(true);
        }

        prepared.contextHandle = prepared.executor.getCachedOpContext();
        prepared.inputIdsExtIdx = resolveExtInputIdx(prepared.executor, MTP_INPUT_IDS_NAME);
        prepared.targetHiddenExtIdx = resolveExtInputIdx(prepared.executor, MTP_TARGET_HIDDEN_NAME);
        prepared.positionOffsetExtIdx = resolveExtInputIdx(prepared.executor, MTP_POSITION_OFFSET_NAME);
        prepared.cachePositionExtIdx = resolveExtInputIdx(prepared.executor, MTP_CACHE_POSITION_NAME);
        prepared.causalMaskExtIdx = resolveExtInputIdx(prepared.executor, MTP_CAUSAL_MASK_NAME);
        prepared.kvInputExtIndices = new int[]{
                resolveExtInputIdx(prepared.executor, MTP_KEY_CACHE_NAME),
                resolveExtInputIdx(prepared.executor, MTP_VALUE_CACHE_NAME)
        };
        prepared.logitsOutputIdx = resolveOutputIdx(prepared.executor, MTP_LOGITS_NAME);
        prepared.hiddenOutputIdx = resolveOutputIdx(prepared.executor, MTP_HIDDEN_STATES_NAME);
        if (mtpQsaKRawName != null && prepared.qsaKeyCache != null) {
            prepared.qsaKeyCacheExtIdx = resolveExtInputIdx(prepared.executor, MTP_QSA_KEY_CACHE_NAME);
            prepared.qsaKRawOutputIdx = resolveOutputIdx(prepared.executor, mtpQsaKRawName);
        } else {
            prepared.qsaKeyCacheExtIdx = -1;
            prepared.qsaKRawOutputIdx = -1;
        }
        prepared.numPlanExternalInputs = prepared.executor.getCurrentPlan() != null
                ? prepared.executor.getCurrentPlan().getExternalInputKeys().length : 0;
        prepared.numPlanOutputs = decodeOutputsRequested.size();

        final boolean enableMtpRepair = Boolean.parseBoolean(
                System.getProperty("nd4j.mtp.kvRepair", "true"));
        // Independent batch-mode selector: batching is an ABI option, not a
        // consequence of enabling KV-only repair. Setting nd4j.mtp.kvRepairBatch=false
        // keeps the scalar KV-only reference path selectable for qualification.
        final boolean enableMtpBatchRepair = enableMtpRepair && Boolean.parseBoolean(
                System.getProperty("nd4j.mtp.kvRepairBatch", "true"))
                && config.getMaxSpeculativeTokens() > 0;
        // Width is fixed by the configured maximum K regardless of mode so the
        // substrate geometry is stable across selector flips within a session.
        final int repairWidth = config.getMaxSpeculativeTokens();
        prepared.repairBatchWidth = repairWidth;
        if (enableMtpBatchRepair) {
        // The batched repair substrate is fixed at the configured maximum K. Its
        // arrays are independent from the scalar predictor arrays so native repair
        // can overwrite an active prefix without changing the scalar ABI or any
        // captured scalar-plan addresses.
        prepared.repairBatchInputIds = reuseState != null ? reuseState.mtpRepairBatchInputIds : null;
        if (prepared.repairBatchInputIds == null
                || !Arrays.equals(prepared.repairBatchInputIds.shape(), new long[]{1, repairWidth})) {
            if (prepared.repairBatchInputIds != null) prepared.repairBatchInputIds.close();
            prepared.repairBatchInputIds = Nd4j.zeros(DataType.INT64, 1, repairWidth);
        }
        prepared.repairBatchTargetHiddenStates = reuseState != null
                ? reuseState.mtpRepairBatchTargetHiddenStates : null;
        if (prepared.repairBatchTargetHiddenStates == null
                || !Arrays.equals(prepared.repairBatchTargetHiddenStates.shape(), new long[]{1, repairWidth, hidden})) {
            if (prepared.repairBatchTargetHiddenStates != null) prepared.repairBatchTargetHiddenStates.close();
            prepared.repairBatchTargetHiddenStates = Nd4j.zeros(mtpDtype, 1, repairWidth, hidden);
        }
        prepared.repairBatchPositionOffset = reuseState != null
                ? reuseState.mtpRepairBatchPositionOffset : null;
        if (prepared.repairBatchPositionOffset == null) {
            prepared.repairBatchPositionOffset = Nd4j.scalar(DataType.INT64, predictorPendingRow);
        } else {
            prepared.repairBatchPositionOffset.putScalar(new long[]{}, predictorPendingRow);
        }
        prepared.repairBatchCachePosition = reuseState != null
                ? reuseState.mtpRepairBatchCachePosition : null;
        if (prepared.repairBatchCachePosition == null) {
            prepared.repairBatchCachePosition = Nd4j.scalar(DataType.INT64, predictorPendingRow);
        } else {
            prepared.repairBatchCachePosition.putScalar(new long[]{}, predictorPendingRow);
        }
        INDArray freshRepairBatchMask = DecoderInputBuilder.buildInGraphWindowMask(
                DecoderInputBuilder.chainParents(1, repairWidth), predictorTailRow,
                1, repairWidth, maxKvLen, DataType.FLOAT);
        prepared.repairBatchCausalMask = reuseState != null
                ? reuseState.mtpRepairBatchCausalMask : null;
        if (prepared.repairBatchCausalMask == null
                || !Arrays.equals(prepared.repairBatchCausalMask.shape(), freshRepairBatchMask.shape())) {
            if (prepared.repairBatchCausalMask != null) prepared.repairBatchCausalMask.close();
            prepared.repairBatchCausalMask = freshRepairBatchMask;
        } else {
            prepared.repairBatchCausalMask.assign(freshRepairBatchMask);
            freshRepairBatchMask.close();
        }
        } else {
            // Batch disabled: never retain or publish batch arrays. The scalar
            // KV-only repair path owns predictor state in this mode.
            prepared.repairBatchInputIds = null;
            prepared.repairBatchTargetHiddenStates = null;
            prepared.repairBatchCausalMask = null;
            prepared.repairBatchPositionOffset = null;
            prepared.repairBatchCachePosition = null;
        }

        // P1A: build an independent K/V-only repair plan from the same graph and
        // immutable weights. Requesting only these outputs prunes the predictor
        // LM head, logits/argmax, final vocabulary path, and downstream carry.
        // The native controller will scatter these returned BSHD rows explicitly.
        if (!enableMtpRepair) {
            log.info("[MTP-REPAIR] KV-only repair disabled by nd4j.mtp.kvRepair=false; "
                    + "using the legacy predictor repair path");
        }
        if (enableMtpRepair) {
            boolean canReuseScalarRepair = reuseState != null
                    && reuseState.mtpRepairBinding != null
                    && reuseState.mtpRepairSession != null
                    && reuseState.mtpInputIds == prepared.inputIds
                    && reuseState.mtpTargetHiddenStates == prepared.targetHiddenStates
                    && reuseState.mtpCausalMask == prepared.causalMask
                    && reuseState.mtpPositionOffset == prepared.positionOffset
                    && reuseState.mtpCachePosition == prepared.cachePosition
                    && reuseState.mtpKvBuffers == prepared.kvBuffers
                    && reuseState.mtpQsaKeyCache == prepared.qsaKeyCache
                    && (mtpQsaKRawName == null || reuseState.mtpRepairQsaKRawOutputIdx >= 0);
            boolean repairSlotBySlot = decoder.getGraphExecutionMode() == GraphExecutionMode.SLOT_BY_SLOT
                    || Nd4j.getEnvironment().tritonSkipKernels();
            if (canReuseScalarRepair) {
                prepared.repairSession = reuseState.mtpRepairSession;
                prepared.repairBinding = reuseState.mtpRepairBinding;
                prepared.repairNumPlanExternalInputs = reuseState.mtpRepairNumPlanExternalInputs;
                prepared.repairNumPlanOutputs = reuseState.mtpRepairNumPlanOutputs;
                prepared.repairInputIdsExtIdx = reuseState.mtpRepairInputIdsExtIdx;
                prepared.repairTargetHiddenExtIdx = reuseState.mtpRepairTargetHiddenExtIdx;
                prepared.repairCausalMaskExtIdx = reuseState.mtpRepairCausalMaskExtIdx;
                prepared.repairPositionOffsetExtIdx = reuseState.mtpRepairPositionOffsetExtIdx;
                prepared.repairCachePositionExtIdx = reuseState.mtpRepairCachePositionExtIdx;
                prepared.repairKvInputExtIndices = reuseState.mtpRepairKvInputExtIndices;
                prepared.repairKeyOutputIdx = reuseState.mtpRepairKeyOutputIdx;
                prepared.repairValueOutputIdx = reuseState.mtpRepairValueOutputIdx;
                prepared.repairQsaKRawOutputIdx = reuseState.mtpRepairQsaKRawOutputIdx;
            } else {
            prepared.repairSession = reuseState != null && reuseState.mtpRepairSession != null
                    ? reuseState.mtpRepairSession : decoder.getInferenceFactory().create(decoder);
        List<String> repairOutputsRequested = mtpQsaKRawName != null
                ? Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME, mtpQsaKRawName)
                : Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME);
        Map<String, INDArray> repairOutputs = outputWithSession(
                prepared.repairSession, decodeInputs, repairOutputsRequested);
        INDArray repairKey = repairOutputs.get(MTP_KEY_STATES_NAME);
        INDArray repairValue = repairOutputs.get(MTP_VALUE_STATES_NAME);
        INDArray repairQsaKRaw = mtpQsaKRawName != null ? repairOutputs.get(mtpQsaKRawName) : null;
        if (repairKey == null || repairValue == null || repairKey.rank() != 4 || repairValue.rank() != 4) {
            throw new IllegalStateException("MTP K/V repair plan did not return rank-4 states: "
                    + repairOutputs.keySet());
        }
        DynamicShapePlanExecutor repairExecutor = prepared.repairSession
                .getDynamicShapePlanExecutor();
        if (repairExecutor == null || repairExecutor.getCurrentPlan() == null) {
            throw new IllegalStateException("MTP K/V repair executor is unavailable");
        }
        repairExecutor.setMaxKvCacheLength((int) maxKvLen);
        repairExecutor.configureMaxAllocationForKvCache(repairOutputs);
        if (!repairSlotBySlot) repairExecutor.setShapesFrozen(true);
        try {
            prepared.repairBinding = repairExecutor.captureNativeExecutionBinding();
        } catch (BindingCaptureException failure) {
            prepared.repairBinding = failure.getBinding();
            // Contract (DynamicShapePlanExecutor.BindingCaptureException): the first cleanup
            // attempt already failed; retry close() through the retained binding before
            // propagating so a transient/partial failure does not leak the native lease.
            try {
                failure.getBinding().close();
            } catch (RuntimeException | Error retryFailure) {
                failure.addSuppressed(retryFailure);
            }
            throw failure;
        }
        String[] repairKeys = prepared.repairBinding.getExternalInputKeysSnapshot();
        int repairInputs = prepared.repairBinding.getInputCount();
        int repairOutputsCount = prepared.repairBinding.getOutputCount();
        prepared.repairNumPlanExternalInputs = repairInputs;
        prepared.repairNumPlanOutputs = repairOutputsCount;
        // Disk-cached plans may expose normalized sd_var_* external keys even
        // though the graph compiler logged semantic names. Bind the mutable
        // inputs by their exact retained INDArray owners instead of relying on
        // those serialized names. Cache/mask/KV inputs are optional: K/V-only
        // projection pruning legitimately removes them from the dependency set.
        prepared.repairInputIdsExtIdx = findBoundInputIndex(
                prepared.repairBinding, prepared.inputIds);
        prepared.repairTargetHiddenExtIdx = findBoundInputIndex(
                prepared.repairBinding, prepared.targetHiddenStates);
        prepared.repairCausalMaskExtIdx = findBoundInputIndex(
                prepared.repairBinding, prepared.causalMask);
        prepared.repairPositionOffsetExtIdx = findBoundInputIndex(
                prepared.repairBinding, prepared.positionOffset);
        prepared.repairCachePositionExtIdx = findBoundInputIndex(
                prepared.repairBinding, prepared.cachePosition);
        prepared.repairKvInputExtIndices = new int[]{
                findBoundInputIndex(prepared.repairBinding, prepared.kvBuffers.get(MTP_KEY_CACHE_NAME)),
                findBoundInputIndex(prepared.repairBinding, prepared.kvBuffers.get(MTP_VALUE_CACHE_NAME))};
        prepared.repairKeyOutputIdx = repairOutputsRequested.indexOf(MTP_KEY_STATES_NAME);
        prepared.repairValueOutputIdx = repairOutputsRequested.indexOf(MTP_VALUE_STATES_NAME);
        prepared.repairQsaKRawOutputIdx = mtpQsaKRawName != null ? repairOutputsRequested.indexOf(mtpQsaKRawName) : -1;
        // Position offset is also optional for NoPE MTP predictors (e.g. NemoChonk) whose
        // K/V projections and pre-RoPE indexer keys do not depend on mtp_position_offset.
        if (prepared.repairInputIdsExtIdx < 0 || prepared.repairTargetHiddenExtIdx < 0
                || prepared.repairPositionOffsetExtIdx < -1
                || prepared.repairKeyOutputIdx < 0 || prepared.repairValueOutputIdx < 0) {
            throw new IllegalStateException("MTP K/V repair plan has unresolved input/output indices: "
                    + "ids=" + prepared.repairInputIdsExtIdx
                    + " targetHidden=" + prepared.repairTargetHiddenExtIdx
                    + " mask=" + prepared.repairCausalMaskExtIdx
                    + " position=" + prepared.repairPositionOffsetExtIdx
                    + " cachePosition=" + prepared.repairCachePositionExtIdx
                    + " keyInput=" + prepared.repairKvInputExtIndices[0]
                    + " valueInput=" + prepared.repairKvInputExtIndices[1]
                    + " keyOutput=" + prepared.repairKeyOutputIdx
                    + " valueOutput=" + prepared.repairValueOutputIdx
                    + " externalKeys=" + Arrays.toString(repairKeys));
        }
        log.info("[MTP-REPAIR] prepared KV-only plan inputs={} outputs={} keyOut={} valueOut={} "
                        + "keyInput={} valueInput={} scalarInputIds={} targetHidden={}",
                repairInputs, repairOutputsCount, prepared.repairKeyOutputIdx,
                prepared.repairValueOutputIdx, prepared.repairKvInputExtIndices[0],
                prepared.repairKvInputExtIndices[1], prepared.repairInputIdsExtIdx,
                prepared.repairTargetHiddenExtIdx);
            repairKey.close();
            repairValue.close();
            if (repairQsaKRaw != null) repairQsaKRaw.close();
            }

            if (enableMtpBatchRepair) {
            boolean canReuseBatchRepair = reuseState != null
                    && reuseState.mtpRepairBatchBinding != null
                    && reuseState.mtpRepairBatchSession != null
                    && reuseState.mtpRepairBatchWidth == repairWidth
                    && reuseState.mtpRepairBatchInputIds == prepared.repairBatchInputIds
                    && reuseState.mtpRepairBatchTargetHiddenStates == prepared.repairBatchTargetHiddenStates
                    && reuseState.mtpRepairBatchCausalMask == prepared.repairBatchCausalMask
                    && reuseState.mtpRepairBatchPositionOffset == prepared.repairBatchPositionOffset
                    && reuseState.mtpRepairBatchCachePosition == prepared.repairBatchCachePosition
                    && reuseState.mtpKvBuffers == prepared.kvBuffers
                    && reuseState.mtpQsaKeyCache == prepared.qsaKeyCache
                    && (mtpQsaKRawName == null || reuseState.mtpRepairBatchQsaKRawOutputIdx >= 0);
            if (canReuseBatchRepair) {
                prepared.repairBatchSession = reuseState.mtpRepairBatchSession;
                prepared.repairBatchBinding = reuseState.mtpRepairBatchBinding;
                prepared.repairBatchNumPlanExternalInputs = reuseState.mtpRepairBatchNumPlanExternalInputs;
                prepared.repairBatchNumPlanOutputs = reuseState.mtpRepairBatchNumPlanOutputs;
                prepared.repairBatchInputIdsExtIdx = reuseState.mtpRepairBatchInputIdsExtIdx;
                prepared.repairBatchTargetHiddenExtIdx = reuseState.mtpRepairBatchTargetHiddenExtIdx;
                prepared.repairBatchCausalMaskExtIdx = reuseState.mtpRepairBatchCausalMaskExtIdx;
                prepared.repairBatchPositionOffsetExtIdx = reuseState.mtpRepairBatchPositionOffsetExtIdx;
                prepared.repairBatchCachePositionExtIdx = reuseState.mtpRepairBatchCachePositionExtIdx;
                prepared.repairBatchKvInputExtIndices = reuseState.mtpRepairBatchKvInputExtIndices;
                prepared.repairBatchKeyOutputIdx = reuseState.mtpRepairBatchKeyOutputIdx;
                prepared.repairBatchValueOutputIdx = reuseState.mtpRepairBatchValueOutputIdx;
                prepared.repairBatchQsaKRawOutputIdx = reuseState.mtpRepairBatchQsaKRawOutputIdx;
            } else {
            // Capture a second, fixed-width K/V-only plan against the independent
            // B=1 repair arrays. The scalar plan above remains available whenever
            // the optional batch metadata is absent.
            prepared.repairBatchSession = reuseState != null && reuseState.mtpRepairBatchSession != null
                    ? reuseState.mtpRepairBatchSession : decoder.getInferenceFactory().create(decoder);
            // The capture forward is a real K/V write. Preserve the live
            // predictor rows it touches so plan capture cannot alter the
            // post-warmup state before native decoding begins.
            INDArray batchKeySnapshot;
            INDArray batchValueSnapshot;
            try (INDArray keySnapshotView = keyCache.get(
                         NDArrayIndex.all(),
                         NDArrayIndex.interval(predictorPendingRow, predictorPendingRow + repairWidth),
                         NDArrayIndex.all(), NDArrayIndex.all());
                 INDArray valueSnapshotView = valueCache.get(
                         NDArrayIndex.all(),
                         NDArrayIndex.interval(predictorPendingRow, predictorPendingRow + repairWidth),
                         NDArrayIndex.all(), NDArrayIndex.all())) {
                batchKeySnapshot = keySnapshotView.dup();
                batchValueSnapshot = valueSnapshotView.dup();
            }
            prepared.repairBatchInputIds.putScalar(new long[]{0, 0}, firstTokenId);
            try (INDArray firstRepairHidden = prepared.repairBatchTargetHiddenStates.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(0, 1), NDArrayIndex.all())) {
                firstRepairHidden.assign(prepared.targetHiddenStates);
            }
            Map<String, INDArray> batchRepairInputs = new LinkedHashMap<>();
            batchRepairInputs.put(MTP_INPUT_IDS_NAME, prepared.repairBatchInputIds);
            batchRepairInputs.put(MTP_TARGET_HIDDEN_NAME, prepared.repairBatchTargetHiddenStates);
            batchRepairInputs.put(MTP_POSITION_OFFSET_NAME, prepared.repairBatchPositionOffset);
            batchRepairInputs.put(MTP_CACHE_POSITION_NAME, prepared.repairBatchCachePosition);
            batchRepairInputs.put(MTP_CAUSAL_MASK_NAME, prepared.repairBatchCausalMask);
            batchRepairInputs.put(MTP_KEY_CACHE_NAME, keyCache);
            batchRepairInputs.put(MTP_VALUE_CACHE_NAME, valueCache);
            if (mtpQsaKRawName != null && prepared.qsaKeyCache != null) {
                batchRepairInputs.put(MTP_QSA_KEY_CACHE_NAME, prepared.qsaKeyCache);
            }
            List<String> batchRepairOutputsRequested = mtpQsaKRawName != null
                    ? Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME, mtpQsaKRawName)
                    : Arrays.asList(MTP_KEY_STATES_NAME, MTP_VALUE_STATES_NAME);
            Map<String, INDArray> batchRepairOutputs;
            try {
                batchRepairOutputs = outputWithSession(
                        prepared.repairBatchSession, batchRepairInputs, batchRepairOutputsRequested);
            } finally {
                try (INDArray keyRestoreView = keyCache.get(
                             NDArrayIndex.all(),
                             NDArrayIndex.interval(predictorPendingRow, predictorPendingRow + repairWidth),
                             NDArrayIndex.all(), NDArrayIndex.all());
                     INDArray valueRestoreView = valueCache.get(
                             NDArrayIndex.all(),
                             NDArrayIndex.interval(predictorPendingRow, predictorPendingRow + repairWidth),
                             NDArrayIndex.all(), NDArrayIndex.all())) {
                    keyRestoreView.assign(batchKeySnapshot);
                    valueRestoreView.assign(batchValueSnapshot);
                }
                batchKeySnapshot.close();
                batchValueSnapshot.close();
            }
            INDArray batchRepairKey = batchRepairOutputs.get(MTP_KEY_STATES_NAME);
            INDArray batchRepairValue = batchRepairOutputs.get(MTP_VALUE_STATES_NAME);
            if (batchRepairKey == null || batchRepairValue == null
                    || batchRepairKey.rank() != 4 || batchRepairValue.rank() != 4) {
                throw new IllegalStateException("Batched MTP K/V repair plan did not return rank-4 states: "
                        + batchRepairOutputs.keySet());
            }
            DynamicShapePlanExecutor batchRepairExecutor = prepared.repairBatchSession
                    .getDynamicShapePlanExecutor();
            if (batchRepairExecutor == null || batchRepairExecutor.getCurrentPlan() == null) {
                throw new IllegalStateException("Batched MTP K/V repair executor is unavailable");
            }
            batchRepairExecutor.setMaxKvCacheLength((int) maxKvLen);
            batchRepairExecutor.configureMaxAllocationForKvCache(batchRepairOutputs);
            if (!repairSlotBySlot) batchRepairExecutor.setShapesFrozen(true);
            try {
                prepared.repairBatchBinding = batchRepairExecutor.captureNativeExecutionBinding();
            } catch (BindingCaptureException failure) {
                prepared.repairBatchBinding = failure.getBinding();
                // Contract (DynamicShapePlanExecutor.BindingCaptureException): the first cleanup
                // attempt already failed; retry close() through the retained binding before
                // propagating so a transient/partial failure does not leak the native lease.
                try {
                    failure.getBinding().close();
                } catch (RuntimeException | Error retryFailure) {
                    failure.addSuppressed(retryFailure);
                }
                throw failure;
            }
            String[] batchRepairKeys = prepared.repairBatchBinding.getExternalInputKeysSnapshot();
            prepared.repairBatchNumPlanExternalInputs = prepared.repairBatchBinding.getInputCount();
            prepared.repairBatchNumPlanOutputs = prepared.repairBatchBinding.getOutputCount();
            prepared.repairBatchInputIdsExtIdx = findBoundInputIndex(
                    prepared.repairBatchBinding, prepared.repairBatchInputIds);
            prepared.repairBatchTargetHiddenExtIdx = findBoundInputIndex(
                    prepared.repairBatchBinding, prepared.repairBatchTargetHiddenStates);
            prepared.repairBatchCausalMaskExtIdx = findBoundInputIndex(
                    prepared.repairBatchBinding, prepared.repairBatchCausalMask);
            prepared.repairBatchPositionOffsetExtIdx = findBoundInputIndex(
                    prepared.repairBatchBinding, prepared.repairBatchPositionOffset);
            prepared.repairBatchCachePositionExtIdx = findBoundInputIndex(
                    prepared.repairBatchBinding, prepared.repairBatchCachePosition);
            prepared.repairBatchKvInputExtIndices = new int[]{
                    findBoundInputIndex(prepared.repairBatchBinding, keyCache),
                    findBoundInputIndex(prepared.repairBatchBinding, valueCache)};
            prepared.repairBatchKeyOutputIdx = batchRepairOutputsRequested.indexOf(MTP_KEY_STATES_NAME);
            prepared.repairBatchValueOutputIdx = batchRepairOutputsRequested.indexOf(MTP_VALUE_STATES_NAME);
            prepared.repairBatchQsaKRawOutputIdx = mtpQsaKRawName != null
                    ? batchRepairOutputsRequested.indexOf(mtpQsaKRawName) : -1;
            // Required: ids, target hidden, key/value outputs.
            // Optional (may be pruned from the K/V-only dependency set, incl. NoPE
            // predictors like NemoChonk): position offset, attention mask, cache
            // position, past-K/V graph inputs. -1 marks an absent binding; anything
            // below -1 fails.
            if (prepared.repairBatchInputIdsExtIdx < 0
                    || prepared.repairBatchTargetHiddenExtIdx < 0
                    || prepared.repairBatchPositionOffsetExtIdx < -1
                    || prepared.repairBatchKeyOutputIdx < 0
                    || prepared.repairBatchValueOutputIdx < 0
                    || prepared.repairBatchCausalMaskExtIdx < -1
                    || prepared.repairBatchCachePositionExtIdx < -1
                    || prepared.repairBatchKvInputExtIndices[0] < -1
                    || prepared.repairBatchKvInputExtIndices[1] < -1) {
                throw new IllegalStateException("Batched MTP K/V repair plan has unresolved input/output indices: "
                        + "ids=" + prepared.repairBatchInputIdsExtIdx
                        + " targetHidden=" + prepared.repairBatchTargetHiddenExtIdx
                        + " mask=" + prepared.repairBatchCausalMaskExtIdx
                        + " position=" + prepared.repairBatchPositionOffsetExtIdx
                        + " cachePosition=" + prepared.repairBatchCachePositionExtIdx
                        + " keyInput=" + prepared.repairBatchKvInputExtIndices[0]
                        + " valueInput=" + prepared.repairBatchKvInputExtIndices[1]
                        + " keyOutput=" + prepared.repairBatchKeyOutputIdx
                        + " valueOutput=" + prepared.repairBatchValueOutputIdx
                        + " externalKeys=" + Arrays.toString(batchRepairKeys));
            }
            log.info("[MTP-REPAIR] prepared fixed-width B=1 plan width={} inputs={} outputs={} "
                            + "keyOut={} valueOut={} keyInput={} valueInput={}",
                    repairWidth, prepared.repairBatchNumPlanExternalInputs,
                    prepared.repairBatchNumPlanOutputs, prepared.repairBatchKeyOutputIdx,
                    prepared.repairBatchValueOutputIdx, prepared.repairBatchKvInputExtIndices[0],
                    prepared.repairBatchKvInputExtIndices[1]);
            batchRepairKey.close();
            batchRepairValue.close();
            }
            } else {
                log.info("[MTP-REPAIR] batched repair disabled by nd4j.mtp.kvRepairBatch=false; "
                        + "using the scalar KV-only repair path");
            }

        }

        // Keep the retained batch substrate published at the pending predictor
        // row. Native repair rewrites this scalar start for every transaction.
        // Guarded on batch enablement: when disabled, the batch arrays were
        // never allocated and must not be touched.
        if (enableMtpBatchRepair) {
            prepared.repairBatchPositionOffset.putScalar(new long[]{}, predictorPendingRow);
            prepared.repairBatchCachePosition.putScalar(new long[]{}, predictorPendingRow);
            INDArray pendingRepairMask = DecoderInputBuilder.buildInGraphWindowMask(
                    DecoderInputBuilder.chainParents(1, repairWidth), predictorPendingRow,
                    1, repairWidth, maxKvLen, DataType.FLOAT);
            prepared.repairBatchCausalMask.assign(pendingRepairMask);
            pendingRepairMask.close();
        }

        // Packet 1, step 6: after the warmup rewrote tail row N-1, publish the
        // pending pair (y1, h_N) and set BOTH retained predictor scalars to
        // predictorPendingRow: rope = N, next write slot = N. This equals target
        // state.cachePosition - 1 (= N+1 - 1), per the reviewer's tuple contract.
        // The native helper's first predictor call converts its target position
        // argument P = N+1 to predictor row r = P - 1 = N and overwrites both
        // scalars itself; these retained values describe the pending pair so any
        // pre-loop consumer or diagnostic replay stays consistent. The pending
        // row is NOT unmasked here: publishing a pending token is not consuming
        // it - the native predictor execution unmasks its own write row.
        prepared.positionOffset.putScalar(new long[]{}, predictorPendingRow);
        prepared.cachePosition.putScalar(new long[]{}, predictorPendingRow);

        // Native drafting starts with the second target token and therefore needs h_P, produced by
        // the target warmup that consumed the first token at position P.
        prepared.targetHiddenStates.assign(
                targetWarmupHidden.get(
                        NDArrayIndex.all(),
                        NDArrayIndex.interval(0, 1),
                        NDArrayIndex.all()));
        prepared.inputIds.putScalar(new long[]{0, 0}, secondTokenId);

        targetPrefillHidden.close();
        mtpLogits.close();
        mtpHidden.close();
    }

    private static void closePrefillOutputs(Map<String, INDArray> outputs, String logitsName) {
        for (Map.Entry<String, INDArray> entry : outputs.entrySet()) {
            if (!entry.getKey().equals(logitsName) && entry.getValue() != null) {
                entry.getValue().close();
            }
        }
    }

    /**
     * Close the per-step GGUF K/V outputs requested solely to keep prefill and decode on one DSP plan.
     * Retained cache ownership belongs to the past_key_values input buffers, not these output arrays.
     */
    private static void closeGeneratedKvOutputs(
            Map<String, INDArray> outputs, ModelIOConfig.KVCacheNames kvInputNames) {
        if (outputs == null || kvInputNames == null) return;
        for (String keyInputName : kvInputNames.keyNames) {
            int layerIdx = extractLayerIndex(keyInputName);
            closeOutput(outputs.get("k_rope_" + layerIdx));
            closeOutput(outputs.get("v_heads_" + layerIdx));
        }
    }

    private static void closeOutput(INDArray array) {
        if (array != null && !array.wasClosed()) array.close();
    }

    private static void closeOutputs(INDArray[] arrays) {
        if (arrays == null) return;
        for (INDArray array : arrays) closeOutput(array);
    }

    private static void closeOutputs(Collection<INDArray> arrays) {
        if (arrays == null) return;
        for (INDArray array : arrays) closeOutput(array);
    }

    /** Close every array in {@code outputs} that {@code kept} does not also hold (by identity). */
    private static void closeOutputsExcept(Map<String, INDArray> outputs, Map<String, INDArray> kept) {
        closeOutputsExcept(outputs, kept != null ? kept.values() : Collections.emptyList());
    }

    /** Close every array in {@code outputs} not present in {@code kept} (by identity). */
    static void closeOutputsExcept(Map<String, INDArray> outputs, Collection<INDArray> kept) {
        if (outputs == null || outputs.isEmpty()) return;
        Set<INDArray> keep = Collections.newSetFromMap(new IdentityHashMap<>());
        if (kept != null) {
            for (INDArray item : kept) {
                if (item != null) keep.add(item);
            }
        }
        for (INDArray array : outputs.values()) {
            if (array != null && !keep.contains(array)) closeOutput(array);
        }
    }

    /**
     * Close the prefill inputs a native generation allocated for itself: the built input map
     * plus {@code owned}. The caller's arrays in {@code notOwned}, the static KV buffers (whose
     * release depends on the buffer mode), the retained fixed-buffer prefill map, and arrays
     * bound to graph VARIABLE/CONSTANT variables stay open.
     */
    private void closeGenerationPrefillInputs(Map<String, INDArray> prefillInputs,
                                              Map<String, INDArray> staticKvBuffers,
                                              Collection<INDArray> owned, Collection<INDArray> notOwned) {
        Set<INDArray> keep = Collections.newSetFromMap(new IdentityHashMap<>());
        keep.addAll(staticKvBuffers.values());
        for (INDArray array : notOwned) {
            if (array != null) keep.add(array);
        }
        if (cachedEmbeddingPrefillInputMap != null) {
            keep.addAll(cachedEmbeddingPrefillInputMap.values());
        }
        for (Map.Entry<String, INDArray> entry : prefillInputs.entrySet()) {
            // DecoderInputBuilder.associateInternalModelInputs hands these to the graph.
            SDVariable variable = decoder.hasVariable(entry.getKey()) ? decoder.getVariable(entry.getKey()) : null;
            if (entry.getValue() != null && variable != null
                    && (variable.getVariableType() == VariableType.VARIABLE
                    || variable.getVariableType() == VariableType.CONSTANT)) {
                keep.add(entry.getValue());
            }
        }
        for (INDArray array : prefillInputs.values()) {
            if (array != null && !keep.contains(array)) closeOutput(array);
        }
        for (INDArray array : owned) {
            if (array != null && !keep.contains(array)) closeOutput(array);
        }
    }

    /**
     * Sample a token from logits at a specific sequence position using the full sampling pipeline.
     *
     * <p>When {@code sampling.isGreedy()}, performs argmax. Otherwise runs the native sampling op
     * chain shared with the device decode paths: {@code sampling_penalties} (repetition /
     * frequency / presence penalties, min-p) → {@code typical_p_filter} → {@code xtc_filter} →
     * {@code token_sample} (temperature, top-k, softmax, top-p, seeded multinomial pick).</p>
     *
     * <p>When {@code masker} is non-null, constraint masking is applied first (after extracting the
     * vocab slice), before any other sampling transforms. The masker also receives the selected token
     * via {@link ConstraintMasker#tokenEmitted} so it can update its accumulated-text state.</p>
     *
     * @param logits         logits tensor of shape [1, seqLen, vocab]
     * @param seqPos         sequence position to sample from
     * @param sampling       sampling configuration
     * @param generatedSoFar previously generated token IDs (for repetition penalty)
     * @param rng            seeds the native sampling draws (ignored for greedy)
     * @param stops          the step's min-new-tokens stop floor ({@link #stopFloor})
     * @return sampled token ID
     */
    private int sampleToken(INDArray logits, long seqPos, SamplingConfig sampling,
                                   List<Integer> generatedSoFar, Random rng, StopTokenSuppression stops) {
        return sampleToken(logits, seqPos, sampling, generatedSoFar, rng, null, null, stops);
    }

    /**
     * The min-new-tokens stop floor of one step as the native stop-token suppression: while
     * {@code generatedSoFar < sampling.minNewTokens} every id of {@code stopTokenIds} in
     * {@code [0, V)} is masked to the dtype sentinel (-inf FLOAT/DOUBLE, the finite dtype minimum
     * HALF/BFLOAT16) on the device, inside the step's first native sampler launch (the decode-policy
     * Int-args tail) - no host copy of the logits row, no extra launch, the logits never written.
     */
    static StopTokenSuppression stopFloor(SamplingConfig sampling, int generatedSoFar,
                                          Set<Integer> stopTokenIds) {
        if (sampling.getMinNewTokens() <= 0 || generatedSoFar >= sampling.getMinNewTokens()
                || stopTokenIds == null || stopTokenIds.isEmpty()) {
            return StopTokenSuppression.none();
        }
        int[] ids = stopTokenIds.stream().filter(Objects::nonNull).mapToInt(Integer::intValue).toArray();
        return StopTokenSuppression.of(sampling.getMinNewTokens(), generatedSoFar, ids);
    }

    /**
     * Sample a token from logits at a specific sequence position using the full sampling pipeline,
     * optionally applying a {@link ConstraintMasker} for structured-output / constrained decoding.
     * The decision itself lives in {@link DecodeTokenSampler} (model-free, driven directly by
     * tests): the constrained path ranks the row on the device and applies the grammar's
     * allowed-token mask inside the native sampler launches - the logits row is never copied to
     * the host.
     *
     * @param logits         logits tensor of shape [1, seqLen, vocab]
     * @param seqPos         sequence position to sample from
     * @param sampling       sampling configuration
     * @param generatedSoFar previously generated token IDs (for repetition penalty)
     * @param rng            random number generator (ignored for greedy)
     * @param masker         optional constraint masker; null = unconstrained (identical behavior)
     * @param tokenizer      tokenizer, used to decode token pieces for the masker; may be null when masker is null
     * @param stops          the step's min-new-tokens stop floor ({@link #stopFloor})
     * @return sampled token ID
     */
    private int sampleToken(INDArray logits, long seqPos, SamplingConfig sampling,
                                   List<Integer> generatedSoFar, Random rng,
                                   ConstraintMasker masker, Tokenizer tokenizer, StopTokenSuppression stops) {
        return sampleToken(
                logits, seqPos, sampling, generatedSoFar, rng, masker, tokenizer, null, stops);
    }

    private int sampleToken(INDArray logits, long seqPos, SamplingConfig sampling,
                                   List<Integer> generatedSoFar, Random rng,
                                   ConstraintMasker masker, Tokenizer tokenizer,
                                   Set<Integer> stopTokenIds, StopTokenSuppression stops) {
        final INDArray rowView = logits.get(
                NDArrayIndex.point(0),
                NDArrayIndex.point(seqPos),
                NDArrayIndex.all());
        return tokenSampler.sample(
                rowView, sampling, generatedSoFar, rng, masker, tokenizer, stopTokenIds, stops);
    }

    /**
     * Compiled-plan context of a no-finite-logits failure ({@link DecodeTokenSampler.NonFiniteContext}):
     * the first output slot whose post-execution storage holds a NaN / infinity, its producer and
     * input lineage. Empty when the decoder runs no compiled plan.
     */
    private String dspNonFiniteContext() {
        StringBuilder dsp = new StringBuilder();
        try {
            DspHandle handle = decoder.dsp();
            if (handle.isCompiled()) {
                int observedNonFiniteSlot = firstObservedNonFiniteDspStorageSlot(handle);
                dsp.append(dspStorageObservation(observedNonFiniteSlot));
                if (observedNonFiniteSlot >= 0) {
                    DynamicShapePlanExecutor executor =
                            decoder.getOrCreateSession().getDynamicShapePlanExecutor();
                    DynamicShapePlan plan = executor == null ? null : executor.getCurrentPlan();
                    INDArray[] boundExternalInputs = executor == null
                            ? null : executor.getExternalInputsSnapshot();
                    DynamicShapeSlot producer = producerForOutputSlot(plan, observedNonFiniteSlot);
                    if (producer != null) {
                        dsp.append(", originalSlotProducerOp=").append(producer.getOpName())
                                .append(", originalSlotProducerInputs=")
                                .append(Arrays.toString(producer.getInputVarNames()))
                                .append(", originalSlotProducerOutputs=")
                                .append(Arrays.toString(producer.getOutputVarNames()));
                        appendDspSlotStats(
                                dsp, handle, observedNonFiniteSlot, "postExecutionStorage",
                                producer.getOpName());
                        appendDspInputLineage(
                                dsp, handle, decoder, plan, boundExternalInputs,
                                producer, 10, new HashSet<>());
                        saveDspNonFiniteFixtureIfRequested(
                                dsp, handle, decoder, boundExternalInputs, producer);
                    } else {
                        dsp.append(", originalSlotProducerOp=unknown-output-slot");
                    }
                }
            }
        } catch (RuntimeException diagnosticFailure) {
            dsp.append(", dspDiagnosticFailure=")
                    .append(diagnosticFailure.getClass().getSimpleName())
                    .append(':').append(diagnosticFailure.getMessage());
        }
        return dsp.toString();
    }

    static String dspStorageObservation(int observedSlot) {
        return ", dspObservation=post-execution-storage"
                + ", firstObservedNonFiniteStorageSlot=" + observedSlot
                + ", scanOrder=output-slot-index"
                + ", causalOp=unknown"
                + ", storageCaveat=buffer coloring may reuse storage; original producers and input lineage"
                + " describe plan wiring, not values at execution time";
    }

    /**
     * Locate the lowest-index output slot whose current storage contains a NaN or infinity.
     * This is a post-execution observation, not the first numerical failure in execution order.
     * Buffer coloring can reuse the storage for later outputs, so the original producer is
     * not necessarily responsible for the observed values (nor are its inputs preserved).
     *
     * <p>{@link DspHandle#firstNaNSlot()}
     * uses a reduction sum, which can overflow for large finite FP16 tensors and
     * therefore misidentify an early slot. This slower element-wise scan runs
     * only after generation has already failed with wholly non-finite logits.</p>
     */
    private static int firstObservedNonFiniteDspStorageSlot(DspHandle handle) {
        for (int slotIndex = 0; slotIndex < handle.totalSlots(); slotIndex++) {
            INDArray slot = handle.getSlotOutput(slotIndex);
            // Integer slots can never hold a non-finite value.
            if (slot == null || !slot.dataType().isFPType() || slot.isEmpty()) {
                continue;
            }
            // Element-wise device match counts (no overflowing sum, strided views read in
            // place): only the two scalar counts come back to the host.
            if (DecodeStepDiagnostics.countMatches(slot, Conditions.isNan()) > 0
                    || DecodeStepDiagnostics.countMatches(slot, Conditions.isInfinite()) > 0) {
                return slotIndex;
            }
        }
        return -1;
    }

    private static DynamicShapeSlot producerForOutputSlot(
            DynamicShapePlan plan, int outputSlotIndex) {
        if (plan == null || plan.getSlots() == null) {
            return null;
        }
        for (DynamicShapeSlot slot : plan.getSlots()) {
            for (int candidate : slot.getOutputSlotIndices()) {
                if (candidate == outputSlotIndex) {
                    return slot;
                }
            }
        }
        return null;
    }

    /**
     * Trace authoritative input output-slot indices rather than resolving by variable name.
     * SameDiff names may be rewritten after graph construction, while the compiled source
     * indices are the exact wiring consumed by DSP.
     */
    private static void appendDspInputLineage(
            StringBuilder diagnostic,
            DspHandle handle,
            SameDiff graph,
            DynamicShapePlan plan,
            INDArray[] boundExternalInputs,
            DynamicShapeSlot consumer,
            int remainingDepth,
            Set<Integer> visited) {
        if (remainingDepth <= 0 || consumer == null || plan == null || plan.getSlots() == null) {
            return;
        }
        int[] sources = consumer.getInputSourceIndices();
        byte[] sourceTypes = consumer.getInputSourceTypes();
        String[] inputNames = consumer.getInputVarNames();
        if (sources == null) {
            return;
        }
        for (int i = 0; i < sources.length; i++) {
            int sourceIndex = sources[i];
            String inputName = inputNames != null && i < inputNames.length && inputNames[i] != null
                    ? inputNames[i] : consumer.getOpName() + ".input" + i;
            boolean opOutput = sourceIndex >= 0
                    && (sourceTypes == null || i >= sourceTypes.length
                    || sourceTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT);
            if (!opOutput) {
                int externalIndex = sourceIndex < 0 ? -(sourceIndex + 1) : -1;
                INDArray externalValue = externalIndex >= 0
                        && boundExternalInputs != null
                        && externalIndex < boundExternalInputs.length
                        ? boundExternalInputs[externalIndex]
                        : null;
                if (externalValue == null && graph != null) {
                    externalValue = graph.getArrForVarName(inputName);
                }
                long deviceAddress = externalValue == null ? 0L : externalValue.getDeviceAddress();
                long hostAddress = externalValue == null ? 0L : externalValue.getHostAddress();
                appendDspArrayStats(
                        diagnostic, externalValue, inputName,
                        "externalIndex=" + externalIndex
                                + ", externalSource=" + (sourceTypes != null && i < sourceTypes.length
                                ? sourceTypes[i] : "unknown")
                                + ", deviceAddress=0x" + Long.toHexString(deviceAddress)
                                + ", hostAddress=0x" + Long.toHexString(hostAddress));
                continue;
            }
            if (!visited.add(sourceIndex)) {
                continue;
            }
            DynamicShapeSlot producer = producerForOutputSlot(plan, sourceIndex);
            appendDspSlotStats(diagnostic, handle, sourceIndex, inputName,
                    producer == null ? "unknown" : producer.getOpName());
            appendDspInputLineage(
                    diagnostic, handle, graph, plan, boundExternalInputs,
                    producer, remainingDepth - 1, visited);
        }
    }

    /**
     * Persist current storage for the original producer's plan-bound inputs and outputs when an
     * explicit diagnostic directory is configured. Reused buffers are not execution-time snapshots
     * and cannot establish which op first failed. This runs only after generation has already failed and
     * never changes normal execution or synchronization.
     */
    private static void saveDspNonFiniteFixtureIfRequested(
            StringBuilder diagnostic,
            DspHandle handle,
            SameDiff graph,
            INDArray[] boundExternalInputs,
            DynamicShapeSlot producer) {
        String configured = System.getProperty("nd4j.dsp.nonFiniteFixtureDir");
        if (configured == null || configured.isBlank()) {
            configured = System.getenv("ND4J_DSP_NONFINITE_FIXTURE_DIR");
        }
        if (configured == null || configured.isBlank() || producer == null) {
            return;
        }

        File directory = new File(configured).getAbsoluteFile();
        if (!directory.isDirectory() && !directory.mkdirs()) {
            diagnostic.append("\n  dspFixture={error=cannot-create-directory,path=")
                    .append(directory).append('}');
            return;
        }

        StringBuilder metadata = new StringBuilder();
        // Retain op for fixture readers, but qualify its meaning explicitly.
        metadata.append("observation=post-execution-storage\n")
                .append("causalOp=unknown\n")
                .append("storageMayBeReused=true\n")
                .append("opMeaning=original-slot-producer-not-causal-attribution\n")
                .append("op=").append(producer.getOpName()).append('\n');
        int[] sources = producer.getInputSourceIndices();
        byte[] sourceTypes = producer.getInputSourceTypes();
        String[] inputNames = producer.getInputVarNames();
        try {
            for (int i = 0; sources != null && i < sources.length; i++) {
                int sourceIndex = sources[i];
                String inputName = inputNames != null && i < inputNames.length
                        ? inputNames[i] : "input" + i;
                boolean opOutput = sourceIndex >= 0
                        && (sourceTypes == null || i >= sourceTypes.length
                        || sourceTypes[i] == DynamicShapeSlot.SOURCE_OP_OUTPUT);
                int externalIndex = !opOutput && sourceIndex < 0 ? -(sourceIndex + 1) : -1;
                INDArray value = opOutput
                        ? handle.getSlotOutput(sourceIndex)
                        : externalIndex >= 0 && boundExternalInputs != null
                        && externalIndex < boundExternalInputs.length
                        ? boundExternalInputs[externalIndex]
                        : graph == null ? null : graph.getArrForVarName(inputName);
                File outputFile = saveDspFixtureArray(
                        directory, String.format("input-%02d-%s.bin", i, inputName), value);
                metadata.append("input.").append(i).append(".name=").append(inputName).append('\n')
                        .append("input.").append(i).append(".sourceIndex=").append(sourceIndex).append('\n')
                        .append("input.").append(i).append(".sourceType=")
                        .append(sourceTypes != null && i < sourceTypes.length
                                ? sourceTypes[i] : "unknown").append('\n')
                        .append("input.").append(i).append(".externalIndex=").append(externalIndex).append('\n')
                        .append("input.").append(i).append(".file=")
                        .append(outputFile == null ? "" : outputFile.getName()).append('\n');
            }

            int[] outputSlots = producer.getOutputSlotIndices();
            String[] outputNames = producer.getOutputVarNames();
            for (int i = 0; outputSlots != null && i < outputSlots.length; i++) {
                int outputSlot = outputSlots[i];
                INDArray value = handle.getSlotOutput(outputSlot);
                String outputName = outputNames != null && i < outputNames.length
                        ? outputNames[i] : "output" + i;
                File outputFile = saveDspFixtureArray(
                        directory, String.format("output-%02d-%s.bin", i, outputName), value);
                metadata.append("output.").append(i).append(".name=").append(outputName).append('\n')
                        .append("output.").append(i).append(".slot=").append(outputSlot).append('\n')
                        .append("output.").append(i).append(".file=")
                        .append(outputFile == null ? "" : outputFile.getName()).append('\n');
            }

            Files.writeString(
                    new File(directory, "fixture.properties").toPath(), metadata.toString());
            diagnostic.append("\n  dspFixture={path=").append(directory).append('}');
        } catch (Exception fixtureFailure) {
            diagnostic.append("\n  dspFixture={error=")
                    .append(fixtureFailure.getClass().getSimpleName())
                    .append(':').append(fixtureFailure.getMessage()).append('}');
        }
    }

    private static File saveDspFixtureArray(
            File directory, String requestedName, INDArray value) throws IOException {
        if (value == null) {
            return null;
        }
        String safeName = requestedName.replaceAll("[^A-Za-z0-9._-]", "_");
        File outputFile = new File(directory, safeName);
        value.syncToHost();
        try (INDArray contiguous = value.dup('c')) {
            contiguous.syncToHost();
            Nd4j.saveBinary(contiguous, outputFile);
        }
        return outputFile;
    }

    private static void appendDspSlotStats(
            StringBuilder diagnostic,
            DspHandle handle,
            int outputSlot,
            String label) {
        appendDspSlotStats(diagnostic, handle, outputSlot, label, "unknown");
    }

    private static void appendDspSlotStats(
            StringBuilder diagnostic,
            DspHandle handle,
            int outputSlot,
            String label,
            String producerName) {
        try {
            INDArray value = handle.getSlotOutput(outputSlot);
            appendDspArrayStats(
                    diagnostic, value, label,
                    "slot=" + outputSlot + ", originalSlotProducer=" + producerName);
        } catch (RuntimeException diagnosticFailure) {
            diagnostic.append("\n  dspPostExecutionLineage[").append(label).append("]={slot=")
                    .append(outputSlot).append(", originalSlotProducer=").append(producerName)
                    .append(", unavailable=")
                    .append(diagnosticFailure.getClass().getSimpleName()).append('}');
        }
    }

    private static void appendDspArrayStats(
            StringBuilder diagnostic,
            INDArray value,
            String label,
            String provenance) {
        diagnostic.append("\n  dspPostExecutionLineage[").append(label).append("]={")
                .append(provenance);
        if (value == null) {
            diagnostic.append(", value=unavailable}");
            return;
        }
        if (!value.dataType().isNumerical()) {
            diagnostic.append(", dtype=").append(value.dataType())
                    .append(", shape=").append(Arrays.toString(value.shape()))
                    .append(", value=non-numerical}");
            return;
        }
        float min = Float.POSITIVE_INFINITY;
        float max = Float.NEGATIVE_INFINITY;
        int finite = 0;
        int nan = 0;
        int positiveInfinity = 0;
        int negativeInfinity = 0;
        for (float element : value.toFloatVector()) {
            if (Float.isNaN(element)) {
                nan++;
            } else if (element == Float.POSITIVE_INFINITY) {
                positiveInfinity++;
            } else if (element == Float.NEGATIVE_INFINITY) {
                negativeInfinity++;
            } else {
                finite++;
                min = Math.min(min, element);
                max = Math.max(max, element);
            }
        }
        diagnostic.append(", dtype=").append(value.dataType())
                .append(", shape=").append(Arrays.toString(value.shape()))
                .append(", finite=").append(finite)
                .append(", min=").append(min)
                .append(", max=").append(max)
                .append(", nan=").append(nan)
                .append(", +inf=").append(positiveInfinity)
                .append(", -inf=").append(negativeInfinity)
                .append('}');
    }

    private static List<String> decodeSpecialTokenPieces(
            Tokenizer tokenizer, Collection<Integer> tokenIds) {
        if (tokenizer == null || tokenIds == null || tokenIds.isEmpty()) {
            return List.of();
        }
        List<String> pieces = new ArrayList<>(tokenIds.size());
        for (Integer tokenId : tokenIds) {
            if (tokenId == null || tokenId < 0) {
                continue;
            }
            String piece = DecodeTokenSampler.tokenPiece(tokenizer, tokenId);
            if (piece != null && !piece.isEmpty() && !pieces.contains(piece)) {
                pieces.add(piece);
            }
        }
        return List.copyOf(pieces);
    }

    private GenerationResult buildResult(List<Integer> generatedTokens, int[] promptTokenIds,
                                          Set<Integer> stopTokenIds, long startTime, long firstTokenMs) {
        return buildResult(generatedTokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs, 0);
    }

    /**
     * Decode loop for merged-If decoders (optimum decoder_model_merged exports):
     * true-length dynamic KV — each step feeds the previous step's presents back as
     * pasts verbatim (the graph derives positions from shape(past), so lengths must
     * be REAL). Runs on the interpreted session; per-step map, no static buffers.
     *
     * <p>Takes ownership of {@code prefillOutputs}. output() returns copies that belong to
     * this loop: a present lives on as the next step's past until a newer present replaces
     * it, and every other output is closed once it has been read. {@code encoderOutputs}
     * stays with the caller.</p>
     */
    private GenerationResult dynamicMergedIfDecodeLoop(Map<String, INDArray> prefillOutputs,
            ModelIOConfig.KVCacheNames kvNames, String useCacheBranchName,
            SamplingConfig sampling, Random rng, Set<Integer> stopTokenIds,
            int maxNewTokens, int actualPrefillLen, INDArray encoderOutputs,
            int[] promptTokenIds, long startTime, List<String> allOutputNames) {

        // presents (this step) -> pasts (next step), true-length.
        Map<String, INDArray> pasts = new LinkedHashMap<>();
        Map<String, INDArray> stepOut = null;
        try {
        String logitsOut = ioConfig.getLogitsOutputName() != null
                && prefillOutputs.containsKey(ioConfig.getLogitsOutputName())
                ? ioConfig.getLogitsOutputName()
                : allOutputNames.get(0);
        INDArray logits = prefillOutputs.get(logitsOut);
        if (logits == null) {
            throw new IllegalStateException("Merged-If decode: prefill produced no logits ('"
                    + logitsOut + "'); outputs=" + prefillOutputs.keySet());
        }
        long firstTokenMs = System.currentTimeMillis() - startTime;

        List<Integer> tokens = new ArrayList<>();
        int samplePos = Math.min(actualPrefillLen - 1, (int) logits.shape()[1] - 1);
        int token = sampleToken(logits, samplePos, sampling, tokens, rng,
                stopFloor(sampling, 0, stopTokenIds));
        tokens.add(token);

        List<String> presentNames = new ArrayList<>(kvNames.keyNames);
        presentNames.addAll(kvNames.valueNames);
        for (String presentName : presentNames) {
            INDArray present = prefillOutputs.get(presentName);
            if (present == null) {
                throw new IllegalStateException("Merged-If decode: prefill missing present '" + presentName + "'");
            }
            pasts.put(ioConfig.presentToInputName(presentName), present);
        }
        if (log.isInfoEnabled()) {
            StringBuilder kvStats = new StringBuilder();
            int shown = 0;
            for (String presentName : presentNames) {
                if (shown++ >= 4) break;
                INDArray p = prefillOutputs.get(presentName);
                INDArray mean = p.amean();
                kvStats.append(' ').append(presentName).append("=amean:")
                        .append(String.format("%.4f", mean.getDouble(0)))
                        .append("/shape:").append(Arrays.toString(p.shape()));
                mean.close();
            }
            log.info("Merged-If prefill KV hand-off stats:{}", kvStats);
        }
        // The prefill logits and any other non-KV outputs have been read.
        closeOutputsExcept(prefillOutputs, pasts);

        String encName = ioConfig.getEncoderHiddenStatesName();
        // Experiment/diagnostic mode: recompute the WHOLE prefix through the no-past
        // branch each step instead of incremental with-past decode. Isolates
        // with-past-branch defects (that subgraph is otherwise only exercised here).
        boolean recomputeMode = Boolean.getBoolean("merged.decode.recompute");
        List<Long> prefixIds = null;
        if (recomputeMode) {
            prefixIds = new ArrayList<>();
            for (int pid : promptTokenIds) prefixIds.add((long) pid);
            prefixIds.add((long) token);
            log.info("Merged-If decode: RECOMPUTE mode (full prefix through no-past branch each step)");
        }
        while (tokens.size() < maxNewTokens && !stopTokenIds.contains(token)
                && !matchesConfiguredStopSequence(tokens)) {
            Map<String, INDArray> stepMap;
            INDArray stepIds;
            INDArray stepBranch;
            if (recomputeMode) {
                stepMap = new LinkedHashMap<>();
                long[] ids = prefixIds.stream().mapToLong(Long::longValue).toArray();
                stepIds = Nd4j.createFromArray(new long[][]{ids});
                stepBranch = Nd4j.scalar(false);
            } else {
                stepMap = new LinkedHashMap<>(pasts);
                stepIds = Nd4j.createFromArray(new long[][]{{token}});
                stepBranch = Nd4j.scalar(true);
            }
            stepMap.put(ioConfig.getInputIdsName(), stepIds);
            stepMap.put(useCacheBranchName, stepBranch);
            if (encoderOutputs != null && encName != null && decoder.hasVariable(encName)) {
                stepMap.put(encName, encoderOutputs);
            }

            putRecurrentCommitFlag(stepMap);
            try {
                stepOut = decoder.output(stepMap, allOutputNames.toArray(new String[0]));
            } finally {
                closeOutput(stepIds);
                closeOutput(stepBranch);
            }
            logits = stepOut.get(logitsOut);
            if (logits == null) {
                throw new IllegalStateException("Merged-If decode step " + tokens.size()
                        + ": no logits in outputs " + stepOut.keySet());
            }
            final StopTokenSuppression stepStops = stopFloor(sampling, tokens.size(), stopTokenIds);
            // Diagnostic top-5 (device top_k + 10-value readback): only under the explicit
            // decode-diagnostics switch, never on a normal step.
            if (DECODE_DIAGNOSTICS && tokens.size() <= 6) {
                logTopK(logits, logits.shape()[1] - 1, tokens.size(), stepStops);
            }
            token = sampleToken(logits, logits.shape()[1] - 1, sampling, tokens, rng, stepStops);
            tokens.add(token);

            if (matchesConfiguredStopSequence(tokens)) break;

            if (recomputeMode) {
                prefixIds.add((long) token);
                closeOutputs(stepOut.values());
                stepOut = null;
                continue;
            }
            Map<String, INDArray> nextPasts = new LinkedHashMap<>();
            for (String presentName : presentNames) {
                INDArray present = stepOut.get(presentName);
                String pastName = ioConfig.presentToInputName(presentName);
                // Optimum merged-decoder CONTRACT: the with-past branch emits EMPTY
                // constant dummies for presents it does not update (encoder/cross-attn
                // KV — proto: Constant() with [0,...] value). Empty present means
                // "unchanged": RETAIN the existing past; only real tensors replace.
                if (present == null || present.isEmpty() || present.length() == 0) {
                    INDArray retained = pasts.get(pastName);
                    if (retained == null) {
                        throw new IllegalStateException("Merged-If decode step " + tokens.size()
                                + ": present '" + presentName + "' empty and no prior past to retain");
                    }
                    nextPasts.put(pastName, retained);
                } else {
                    nextPasts.put(pastName, present);
                }
            }
            // Close the pasts a new present replaced, then the logits and every step output
            // nextPasts did not adopt.
            closeOutputsExcept(pasts, nextPasts);
            closeOutputsExcept(stepOut, nextPasts);
            stepOut = null;
            pasts = nextPasts;
        }

        log.info("Merged-If dynamic decode: {} tokens ({} max), stop={}",
                tokens.size(), maxNewTokens, stopTokenIds.contains(token));
        return buildResult(tokens, promptTokenIds, stopTokenIds, startTime, firstTokenMs);
        } finally {
            // Whatever is still open belongs to this loop: the live pasts, a step that ended the
            // loop, and on an early throw the prefill outputs themselves.
            if (stepOut != null) closeOutputs(stepOut.values());
            closeOutputs(pasts.values());
            closeOutputs(prefillOutputs.values());
        }
    }

    /**
     * Debug: top-5 token ids/logits at a position (after the step's stop floor, as the sampler
     * sees them) - distinguishes near-miss from broken conditioning. The ranking runs on the
     * device ({@code top_k}); only the five values and five ids are read back.
     */
    static String topKSummary(INDArray logits, long seqPos, StopTokenSuppression stops) {
        final INDArray rowView = logits.get(
                NDArrayIndex.point(0), NDArrayIndex.point(seqPos), NDArrayIndex.all());
        final INDArray row = stops != null && stops.suppresses(rowView.length())
                ? SamplerUtils.suppressStopTokensCopy(rowView, stops)
                : rowView;
        final INDArray[] top;
        try {
            top = Nd4j.exec(new TopK(row, Math.min(5L, row.length()), true));
        } finally {
            if (row != rowView) {
                row.close();
            }
        }
        try {
            final double[] values = top[0].toDoubleVector();
            final long[] ids = top[1].toLongVector();
            final StringBuilder sb = new StringBuilder();
            for (int k = 0; k < values.length; k++) {
                sb.append(String.format(" %d:%.2f", ids[k], values[k]));
            }
            return sb.toString();
        } finally {
            for (INDArray out : top) {
                out.close();
            }
        }
    }

    private static void logTopK(INDArray logits, long seqPos, int step, StopTokenSuppression stops) {
        log.info("Decode step {} top-5:{}", step, topKSummary(logits, seqPos, stops));
    }

    /**
     * Stop tokens remain in tokenIds for protocol-aware consumers, but plain generated
     * text excludes trailing terminal tokens at the token boundary. This avoids every
     * caller re-parsing model-specific marker strings.
     */
    static int contentTokenLength(int[] tokenIds, Set<Integer> stopTokenIds) {
        if (tokenIds == null) {
            return 0;
        }
        Set<Integer> stops = stopTokenIds == null
                ? Collections.emptySet() : stopTokenIds;
        int length = tokenIds.length;
        while (length > 0 && stops.contains(tokenIds[length - 1])) {
            length--;
        }
        return length;
    }

    private String decodeGeneratedText(int[] tokenIds, Set<Integer> stopTokenIds) {
        int contentLength = contentTokenLength(tokenIds, stopTokenIds);
        int[] contentIds = contentLength == tokenIds.length
                ? tokenIds : Arrays.copyOf(tokenIds, contentLength);
        return tokenizer.decode(contentIds, false);
    }

    private GenerationResult buildResult(List<Integer> generatedTokens, int[] promptTokenIds,
                                          Set<Integer> stopTokenIds, long startTime, long firstTokenMs,
                                          double steadyStateTokPerSec) {
        long endTime = System.currentTimeMillis();
        long timeMs = endTime - startTime;
        int[] tokenIds = generatedTokens.stream().mapToInt(Integer::intValue).toArray();
        String text = decodeGeneratedText(tokenIds, stopTokenIds);
        boolean hitEos = tokenIds.length > 0 && stopTokenIds.contains(tokenIds[tokenIds.length - 1]);
        boolean hitStopSequence = matchesConfiguredStopSequence(tokenIds);

        return GenerationResult.builder()
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(tokenIds.length)
                .promptTokenCount(promptTokenIds.length)
                .totalTokenCount(promptTokenIds.length + tokenIds.length)
                .finishReason(hitStopSequence ? GenerationResult.FinishReason.STOP_SEQUENCE
                        : hitEos ? GenerationResult.FinishReason.EOS
                        : GenerationResult.FinishReason.MAX_TOKENS)
                .generationTimeMs(timeMs)
                .firstTokenLatencyMs(firstTokenMs)
                .tokensPerSecond(timeMs > 0 ? (tokenIds.length * 1000.0 / timeMs) : 0)
                .steadyStateTokensPerSecond(steadyStateTokPerSec)
                .build();
    }

    private static void closeKvOutputs(Map<String, INDArray> outputs, ModelIOConfig.KVCacheNames kvNames,
                                        String logitsName) {
        for (String name : kvNames.keyNames) {
            INDArray arr = outputs.get(name);
            if (arr != null) arr.close();
        }
        for (String name : kvNames.valueNames) {
            INDArray arr = outputs.get(name);
            if (arr != null) arr.close();
        }
    }

    /**
     * Generate text from pre-built embeddings (for VLM or custom embedding pipelines).
     *
     * <p>This is the entry point for vision-language models where embeddings
     * are constructed by merging vision encoder output with text token embeddings
     * before calling the decoder.</p>
     *
     * @param prefillEmbeddings merged embeddings [1, seqLen, hiddenSize]
     * @param promptTokenIds the prompt token IDs (used for input_ids at step 0)
     * @return generation result
     */
    public GenerationResult generate(INDArray prefillEmbeddings, int[] promptTokenIds) {
        return generate(prefillEmbeddings, promptTokenIds, config.getMaxNewTokens());
    }

    /**
     * Generate text from pre-built embeddings with a specified max token count.
     *
     * <p>Runs the native {@code autoregressive_decode} C++ op.</p>
     *
     * @param prefillEmbeddings merged embeddings [1, seqLen, hiddenSize]
     * @param promptTokenIds the prompt token IDs (used for input_ids at step 0)
     * @param maxNewTokens maximum number of tokens to generate
     * @return generation result
     */
    public GenerationResult generate(INDArray prefillEmbeddings, int[] promptTokenIds, int maxNewTokens) {
        return generate(prefillEmbeddings, promptTokenIds, maxNewTokens, null);
    }

    /**
     * Generate text from pre-built embeddings with per-call decode options.
     *
     * <p>Runs the native {@code autoregressive_decode} C++ op. The {@link DecodeOptions}
     * parameter is accepted for API compatibility; per-call overrides that require
     * Java-side control are not supported by the native op.</p>
     *
     * @param prefillEmbeddings merged embeddings [1, seqLen, hiddenSize]
     * @param promptTokenIds the prompt token IDs (used for input_ids at step 0)
     * @param maxNewTokens maximum number of tokens to generate
     * @param options per-call decode options (nullable)
     * @return generation result
     */
    public GenerationResult generate(INDArray prefillEmbeddings, int[] promptTokenIds,
                                     int maxNewTokens, DecodeOptions options) {
        requirePrefillCapacity(config, promptTokenIds.length);
        requirePrefillCapacity(config, prefillEmbeddings.size(1));
        int restoreDevice = switchToDecoderDevice("embedding-generation");
        try {
            // Use the native AutoregressiveDecode C++ op for maximum performance.
            // The native path does: prefill → warmup → freeze → C++ decode loop with
            // zero JNI round-trips. Bugs that previously caused EOS-on-step-2 have been
            // fixed: causal mask pre-unmask, segment splitting for value-key ops,
            // mixed-type GEMV handling.
            return generateNative(prefillEmbeddings, promptTokenIds, maxNewTokens, options);
        } finally {
            restoreDevice(restoreDevice, "embedding-generation");
        }
    }

    private int switchToDecoderDevice(String reason) {
        int decoderDevice = resolveDecoderDeviceId();
        if (decoderDevice < 0) {
            return -1;
        }

        DeviceMemoryManager deviceMgr = DeviceMemoryManager.getInstance();
        int currentDevice = deviceMgr.getCurrentDeviceId();
        if (currentDevice != decoderDevice) {
            deviceMgr.switchDevice(decoderDevice, "GenerationPipeline", reason);
            return currentDevice;
        }
        return -1;
    }

    private void restoreDevice(int restoreDevice, String reason) {
        if (restoreDevice >= 0) {
            DeviceMemoryManager.getInstance().switchDevice(
                    restoreDevice, "GenerationPipeline", reason + "-restore");
        }
    }

    private int resolveDecoderDeviceId() {
        int device = firstArrayDevice(decoder.getVariablesArrays());
        if (device >= 0) {
            return device;
        }
        return firstArrayDevice(decoder.getConstantArrays());
    }

    private static int firstArrayDevice(ArrayHolder holder) {
        if (holder == null || holder.arrayNames() == null) {
            return -1;
        }

        for (String name : holder.arrayNames()) {
            try {
                INDArray array = holder.getArray(name);
                if (array != null && !array.wasClosed() && array.hasDeviceBuffer()) {
                    int device = array.getNativeDeviceId();
                    if (device >= 0) {
                        return device;
                    }
                }
            } catch (Exception e) {
                log.debug("Unable to resolve array device for '{}': {}", name, e.getMessage());
            }
        }
        return -1;
    }

    /**
     * Generate text using the native {@code AutoregressiveDecode} C++ op.
     *
     * <p>VLM generation with native decode loop. Steps:
     * <ol>
     *   <li>Execute a prefill step via decoder.output() to produce initial KV caches
     *       and trigger DSP compilation.</li>
     *   <li>Pad KV caches to static size, sample first token.</li>
     *   <li>Build decode-step arrays, execute a warmup decode step (compiles DSP
     *       plan for decode shapes), sample second token, scatter KV.</li>
     *   <li>Freeze shapes, resolve plan handle and ext input indices.</li>
     *   <li>Execute AutoregressiveDecode native op for all remaining tokens
     *       entirely in C++ with zero JNI round-trips.</li>
     * </ol>
     * </p>
     */
    private GenerationResult generateNative(INDArray prefillEmbeddings, int[] promptTokenIds, int maxNewTokens) {
        return generateNative(prefillEmbeddings, promptTokenIds, maxNewTokens, null);
    }

    private GenerationResult generateNative(INDArray prefillEmbeddings, int[] promptTokenIds,
                                            int maxNewTokens, DecodeOptions options) {
        long startTime = System.currentTimeMillis();

        int maxPrefill = config.getMaxPrefillLength();
        boolean fixedBuffers = maxPrefill > 0;
        // Track whether we're reusing a frozen plan from a previous call.
        // When true, ext input arrays are retrieved from the executor and reused
        // (new data written via assign()) instead of allocating fresh arrays.
        // This preserves device pointer stability for CUDA graph replay.
        boolean reusingFrozenPlan = false;
        INDArray[] frozenExtInputSnapshot = null;
        String[] frozenExtInputKeys = null;

        if (fixedBuffers) {
            // Fixed-size buffers: skip DSP reset — reuse the frozen plan.
            InferenceSession existingSession = decoder.getOrCreateSession();
            if (existingSession != null) {
                DynamicShapePlanExecutor existingExecutor = existingSession.getDynamicShapePlanExecutor();
                if (existingExecutor != null && existingExecutor.isShapesFrozen()) {
                    // Keep both the plan and its node-output buffers alive only when every retained
                    // external input is still usable. A strong INDArray reference can outlive its
                    // DataBuffer after a cross-model cache sweep or failed request cleanup.
                    frozenExtInputSnapshot = existingExecutor.getExternalInputsSnapshot();
                    DynamicShapePlan frozenPlan = existingExecutor.getCurrentPlan();
                    frozenExtInputKeys = frozenPlan != null ? frozenPlan.getExternalInputKeys() : null;
                    reusingFrozenPlan = DynamicShapePlanExecutor.areExternalInputsReusable(frozenExtInputSnapshot)
                            && frozenExtInputKeys != null
                            && frozenExtInputKeys.length == frozenExtInputSnapshot.length;
                    if (reusingFrozenPlan) {
                        log.info("[Lifecycle] Reusing frozen DSP plan with {} live ext input arrays " +
                                        "(fixedBuffers=true, maxPrefill={})",
                                frozenExtInputSnapshot.length, maxPrefill);
                    } else {
                        // A frozen graph captures these addresses, so substituting fresh arrays into
                        // selected slots is unsafe. Invalidate the whole borrower and let the normal
                        // first-call path allocate inputs and compile a coherent replacement plan.
                        log.warn("[Lifecycle] Frozen DSP plan has missing, mismatched, or closed ext " +
                                "inputs; invalidating it before native generation");
                        existingExecutor.resetForNextPage(false);
                        frozenExtInputSnapshot = null;
                        frozenExtInputKeys = null;
                    }
                }
            }
            if (!reusingFrozenPlan) {
                if (cachedEmbeddingDecodeState != null) {
                    cachedEmbeddingDecodeState.close();
                    cachedEmbeddingDecodeState = null;
                }
                if (cachedEmbeddingPrefillInputMap != null) {
                    Set<INDArray> released = Collections.newSetFromMap(new IdentityHashMap<>());
                    for (INDArray input : cachedEmbeddingPrefillInputMap.values()) {
                        if (input != null && released.add(input) && !input.wasClosed()) {
                            SameDiffMemoryUtils.safeClose(input);
                        }
                    }
                    cachedEmbeddingPrefillInputMap = null;
                }
            }
        } else {
            // If a previous generation left the DSP executor frozen, reset the decoder
            // session completely.  Reusing a frozen plan for a new generation causes
            // PLAN_CACHE_BUG (stale plan handle) and LIFECYCLE_VALIDATION_FAILED
            // (stale output buffer snapshots).  Plan phases are strictly linear and
            // cannot be unwound; the only correct reset path is session destruction.
            // We also clear the native plan cache because cached CUDA graphs capture
            // device pointers that become stale when the session's output buffers are
            // freed. Reusing a cached graph with stale pointers produces silent
            // divergence (wrong tokens) or crashes.
            //
            // Only reset when a session actually exists — unconditional reset would
            // destroy externally-compiled plans (e.g., benchmark compile phase).
            InferenceSession existingSession = decoder.getOrCreateSession();
            if (existingSession != null) {
                DynamicShapePlanExecutor existingExecutor = existingSession.getDynamicShapePlanExecutor();
                if (existingExecutor != null && existingExecutor.isShapesFrozen()) {
                    log.info("[Lifecycle] Resetting frozen DSP executor for new generation");
                    decoder.resetSession();
                    decoder.clearDynamicShapePlanCache();
                    // Do not carry deferred plan frees into the replacement generation.
                    SameDiffMemoryUtils.trimAllDevicePools();
                }
            }
        }

        // Resolve decode policy and sampling config. Greedy/sample use the current scalar native op;
        // speculative/contrastive/beam require the ADR 0106 masked multi-position native substrate.
        SamplingConfig sampling = activeDecodeSampling();

        int eosTokenId = resolveEosTokenId(sampling);
        Set<Integer> stopTokenIds = buildStopTokenIds(eosTokenId);

        DecodePolicy decodePolicy = activeDecodePolicy();
        requireNativeSubstrateAvailable(decodePolicy, sampling);
        Random rng = sampling.getSeed() != null ? new Random(sampling.getSeed()) : new Random();

        // SmolDocling's canonicalized ONNX MHA graph owns cache writes in-place. Its fixed
        // BHSD inputs are the authoritative KV set; unlike the legacy external-cache graph,
        // there are no present outputs to request, pad, or scatter.
        boolean planOwnedOnnxKv = ModelIOConfig.isOnnxMhaInPlaceKvCache(decoder);
        ModelIOConfig.KVCacheNames kvNames = planOwnedOnnxKv
                ? ModelIOConfig.findKVCacheInputNames(decoder) : ioConfig.getKvCacheNames();
        if (kvNames == null) {
            kvNames = ModelIOConfig.findKVCacheOutputNames(decoder);
        }
        int numKvPairs = kvNames.keyNames.size();

        // Build all output names: logits + present KV
        List<String> allOutputNames = new ArrayList<>();
        allOutputNames.add(ioConfig.getLogitsOutputName());
        if (!planOwnedOnnxKv) {
            allOutputNames.addAll(kvNames.keyNames);
            allOutputNames.addAll(kvNames.valueNames);
        }

        int actualPrefillLen = promptTokenIds.length;

        // When fixedBuffers is enabled, pad prompt to maxPrefillLength
        int prefillSeqLen;
        int[] effectiveTokenIds;
        INDArray effectiveEmbeddings;
        if (fixedBuffers) {
            prefillSeqLen = maxPrefill;
            if (actualPrefillLen < maxPrefill) {
                // Right-pad tokens and embeddings
                effectiveTokenIds = new int[maxPrefill];
                System.arraycopy(promptTokenIds, 0, effectiveTokenIds, 0, actualPrefillLen);
                // Pad embeddings with zeros
                long[] embShape = prefillEmbeddings.shape();
                effectiveEmbeddings = Nd4j.zeros(prefillEmbeddings.dataType(),
                        embShape[0], maxPrefill, embShape[2]);
                effectiveEmbeddings.get(NDArrayIndex.all(),
                        NDArrayIndex.interval(0, actualPrefillLen),
                        NDArrayIndex.all()).assign(prefillEmbeddings);
                log.info("[Native] Padded prompt from {} to {} tokens", actualPrefillLen, maxPrefill);
            } else {
                effectiveTokenIds = promptTokenIds;
                // The fixed prefill plan retains this array across calls. Always own a
                // distinct contiguous buffer rather than retaining caller storage.
                effectiveEmbeddings = prefillEmbeddings.dup();
            }
        } else {
            prefillSeqLen = actualPrefillLen;
            effectiveTokenIds = promptTokenIds;
            effectiveEmbeddings = prefillEmbeddings;
        }

        int kvCap = config.getMaxKvCacheLength();
        if (kvCap > 0 && prefillSeqLen >= kvCap) {
            throw new IllegalArgumentException(
                    "Prompt token count "
                            + prefillSeqLen
                            + " leaves no room for generation within "
                            + "maxKvCacheLength="
                            + kvCap
            );
        }

        // Padded prefill width is a physical replay shape, not semantic context usage.
        // Context capacity and decode position are based on the actual non-padding prompt.
        long requestedMaxKvLen = actualPrefillLen + maxNewTokens;
        // A fixed-buffer plan owns one capacity envelope. Reusing it with a smaller
        // per-call maxNewTokens must not shrink KV or mask shapes; only the active
        // decode length changes. Otherwise the frozen graph replays against arrays
        // compiled for a different maxKvLen and silently diverges on later requests.
        // The envelope is the shared fixed-buffer derivation (prompt-independent), so the frozen
        // plan's retained KV inputs keep their shape across prompts; this path's decode input is
        // one token wide (W = 1).
        long maxKvLen = fixedBuffers
                ? resolveFixedBufferMaxKvLen(config, maxNewTokens, 1)
                : requestedMaxKvLen;

        if (kvCap > 0 && requestedMaxKvLen > kvCap) {
            maxNewTokens = kvCap - actualPrefillLen;
            maxKvLen = kvCap;
        }
        boolean dspActive = decoder.isDspAutoCompileEnabled();
        List<String> decoderInputNames = decoder.inputs();
        Map<String, INDArray> reusableInputs = new HashMap<>();
        Map<String, INDArray> staticKvBuffers = new LinkedHashMap<>();
        if (planOwnedOnnxKv) {
            for (String keyName : kvNames.keyNames) {
                staticKvBuffers.put(keyName, acquireOnnxMhaKvBuffer(
                        keyName, maxKvLen, reusingFrozenPlan,
                        frozenExtInputKeys, frozenExtInputSnapshot));
            }
            for (String valueName : kvNames.valueNames) {
                staticKvBuffers.put(valueName, acquireOnnxMhaKvBuffer(
                        valueName, maxKvLen, reusingFrozenPlan,
                        frozenExtInputKeys, frozenExtInputSnapshot));
            }
        }

        // ══════════════════════════════════════════════════════════════════════
        // STEP 1: Prefill — run decoder with full prompt to get initial KV caches.
        // DSP stays enabled throughout — never disable it. The shape-keyed plan
        // cache handles prefill vs decode shape differences automatically.
        // ══════════════════════════════════════════════════════════════════════

        // Build the INT64 ids directly: castTo() would leave an INT32 intermediate nobody closes.
        INDArray currentInputIds = Nd4j.createFromArray(
                new long[][]{Arrays.stream(effectiveTokenIds).asLongStream().toArray()});

        // Encoder-decoder models (Whisper): the encoder output feeds the decoder's
        // cross-attention input. Supplied per-call via DecodeOptions; constant across
        // decode steps, so prefill-time binding persists through the frozen plan's
        // external-input table for the native decode loop.
        INDArray encoderOutputs = options != null ? options.getEncoderOutputs() : null;
        INDArray encoderAttentionMask = options != null ? options.getEncoderAttentionMask() : null;

        Map<String, INDArray> freshPrefillInputMap = DecoderInputBuilder.buildDecoderInputMap(
                ioConfig, decoderInputNames, decoder,
                effectiveEmbeddings, currentInputIds,
                0, prefillSeqLen,
                planOwnedOnnxKv ? staticKvBuffers : null, maxKvLen, 0,
                planOwnedOnnxKv, hiddenSize,
                reusableInputs, dspActive,
                encoderOutputs, encoderAttentionMask,
                actualPrefillLen, planOwnedOnnxKv);
        boolean elideOnnxMhaCausalMask = planOwnedOnnxKv
                && canElideMaterializedOnnxMhaCausalMask(decoder, ioConfig.getCausalMaskName(), config);
        if (elideOnnxMhaCausalMask) {
            int updated = enableNativeCausalMaskOnDecoder(decoder, ioConfig.getCausalMaskName());
            log.info("[ONNX-KV] Native OnnxMultiHeadAttention causal mask enabled ({} ops) — eliding materialized '{}' placeholder",
                    updated, ioConfig.getCausalMaskName());
        }
        if (planOwnedOnnxKv) {
            replaceWithOnnxMhaFixedPrefillMasks(
                    freshPrefillInputMap, prefillSeqLen, actualPrefillLen, maxKvLen, elideOnnxMhaCausalMask);
            if (reusingFrozenPlan && cachedEmbeddingPrefillInputMap != null) {
                // The frozen executor may replace mutable externals with staging arrays.
                // Keep prefill and decode bound to the exact same authoritative KV addresses.
                for (Map.Entry<String, INDArray> entry : staticKvBuffers.entrySet()) {
                    cachedEmbeddingPrefillInputMap.put(entry.getKey(), entry.getValue());
                }
            }
        }

        Map<String, INDArray> prefillInputMap = freshPrefillInputMap;
        if (fixedBuffers) {
            if (cachedEmbeddingPrefillInputMap == null) {
                // Retain the first call's map so the frozen prefill plan always sees the
                // same addresses. Encoder-decoder options remain caller-owned, so retain
                // owned copies for those entries before the first execution.
                cachedEmbeddingPrefillInputMap = new LinkedHashMap<>(freshPrefillInputMap);
                for (Map.Entry<String, INDArray> entry : cachedEmbeddingPrefillInputMap.entrySet()) {
                    INDArray value = entry.getValue();
                    if (value != null && (value == encoderOutputs || value == encoderAttentionMask)) {
                        entry.setValue(value.dup());
                    }
                }
                prefillInputMap = cachedEmbeddingPrefillInputMap;
                log.info("[Lifecycle] Retained {} stable prefill inputs for embedding generation",
                        prefillInputMap.size());
            } else {
                if (!cachedEmbeddingPrefillInputMap.keySet().equals(freshPrefillInputMap.keySet())) {
                    throw new IllegalStateException("Fixed embedding prefill input set changed while the "
                            + "DSP plan was frozen: retained=" + cachedEmbeddingPrefillInputMap.keySet()
                            + ", current=" + freshPrefillInputMap.keySet());
                }
                for (Map.Entry<String, INDArray> entry : freshPrefillInputMap.entrySet()) {
                    String name = entry.getKey();
                    INDArray fresh = entry.getValue();
                    INDArray retained = cachedEmbeddingPrefillInputMap.get(name);
                    if (fresh == null || retained == null) {
                        if (fresh != retained) {
                            throw new IllegalStateException("Fixed embedding prefill input '" + name
                                    + "' changed nullability while the DSP plan was frozen");
                        }
                        continue;
                    }
                    if (retained.wasClosed()) {
                        throw new IllegalStateException("Retained embedding prefill input '" + name
                                + "' was closed while the DSP plan was frozen");
                    }
                    if (retained.dataType() != fresh.dataType()
                            || !Arrays.equals(retained.shape(), fresh.shape())) {
                        throw new IllegalStateException("Fixed embedding prefill input '" + name
                                + "' changed dtype/shape while the DSP plan was frozen: retained="
                                + retained.dataType() + Arrays.toString(retained.shape()) + ", current="
                                + fresh.dataType() + Arrays.toString(fresh.shape()));
                    }
                    if (retained == fresh) {
                        continue;
                    }
                    if (!fresh.isEmpty()) {
                        retained.assign(fresh);
                    }
                }
                // assign() is asynchronous on CUDA. Complete every copy before releasing
                // the fresh donors, then make the retained buffers device-visible before replay.
                Nd4j.getExecutioner().commit();
                for (INDArray retained : cachedEmbeddingPrefillInputMap.values()) {
                    if (retained != null && !retained.wasClosed() && !retained.isEmpty()) {
                        retained.syncToDevice();
                    }
                }
                Set<INDArray> released = Collections.newSetFromMap(new IdentityHashMap<>());
                for (Map.Entry<String, INDArray> freshEntry : freshPrefillInputMap.entrySet()) {
                    INDArray fresh = freshEntry.getValue();
                    if (fresh == null || fresh == encoderOutputs || fresh == encoderAttentionMask
                            || cachedEmbeddingPrefillInputMap.get(freshEntry.getKey()) == fresh
                            || !released.add(fresh) || fresh.wasClosed()) {
                        continue;
                    }
                    fresh.close();
                }
                prefillInputMap = cachedEmbeddingPrefillInputMap;
                log.info("[Lifecycle] Refilled {} stable prefill inputs for embedding generation",
                        prefillInputMap.size());
            }
        }

        putRecurrentCommitFlag(prefillInputMap);
        String mergedUcbName = ioConfig.getUseCacheBranchName();
        boolean isMergedIfDecoder = mergedUcbName != null && decoder.hasVariable(mergedUcbName);
        String prefillLogitsName = ioConfig.getLogitsOutputName();
        DynamicShapePlanExecutor prefillDspExec = null;
        if (!isMergedIfDecoder && actualPrefillLen >= 1 && prefillLogitsName != null) {
            prefillDspExec = decoder.getOrCreateSession().getOrCreateDynamicShapePlanExecutor();
            prefillDspExec.setOutputAxis1SliceIndex(prefillLogitsName, actualPrefillLen - 1);
        }
        Map<String, INDArray> prefillOutputs;
        try {
            prefillOutputs = decoder.output(
                    prefillInputMap, allOutputNames.toArray(new String[0]));
        } finally {
            if (prefillDspExec != null) {
                prefillDspExec.clearOutputAxis1SliceIndices();
            }
        }

        // ── Merged-If decoders (use_cache_branch): dynamic-KV decode ────────────
        // The static-pad KV scheme below is semantically INCOMPATIBLE with these
        // graphs: their with-past branch derives the position from shape(past)[2],
        // so padding to maxKvLen indexes past the position-embedding table (empty
        // slice → garbage/crash). These graphs also run on the interpreted session
        // (If frames — no native plan), so static replay buys nothing. Decode with
        // TRUE-LENGTH pasts: feed each step's presents back verbatim.
        if (isMergedIfDecoder) {
            Random mergedRng = sampling.getSeed() != null ? new Random(sampling.getSeed()) : new Random();
            try {
                return dynamicMergedIfDecodeLoop(prefillOutputs, kvNames, mergedUcbName,
                        sampling, mergedRng, stopTokenIds, maxNewTokens, actualPrefillLen,
                        encoderOutputs, promptTokenIds, startTime, allOutputNames);
            } finally {
                if (!fixedBuffers) {
                    for (INDArray kv : staticKvBuffers.values()) {
                        kv.setCloseable(true);
                        kv.close();
                    }
                }
                closeGenerationPrefillInputs(freshPrefillInputMap, staticKvBuffers,
                        Arrays.asList(currentInputIds, effectiveEmbeddings),
                        Arrays.asList(prefillEmbeddings, encoderOutputs, encoderAttentionMask));
            }
        }

        // ══════════════════════════════════════════════════════════════════════
        // STEP 2: Pad KV caches to static size and prepare decode-step state
        // ══════════════════════════════════════════════════════════════════════
        // The prefill presents came from output(), so they are copies this method owns and
        // no plan slot references them. Each is closed once padded or assigned below has
        // copied it into the static KV buffer.
        if (!planOwnedOnnxKv) {
        for (String keyName : kvNames.keyNames) {
            INDArray presentKv = prefillOutputs.get(keyName);
            if (presentKv == null) {
                StringBuilder state = new StringBuilder();
                for (Map.Entry<String, INDArray> e : prefillOutputs.entrySet()) {
                    state.append(' ').append(e.getKey()).append('=')
                            .append(e.getValue() == null ? "NULL"
                                    : (e.getValue().isEmpty() ? "EMPTY" : Arrays.toString(e.getValue().shape())));
                }
                throw new IllegalStateException("Prefill produced NULL for present KV output '" + keyName
                        + "'. Full prefill output state:" + state);
            }
            String inputName = ioConfig.presentToInputName(keyName);
            INDArray padded;
            if (reusingFrozenPlan) {
                // The retained owner is authoritative. External-input keys may repeat for
                // distinct graph slots, so a first-by-name lookup can select a different
                // [same-shape] array and break a captured pointer contract.
                padded = cachedEmbeddingDecodeState != null
                        ? cachedEmbeddingDecodeState.kvBuffer(inputName) : null;
                int extIdx = -1;
                if (padded == null) {
                    extIdx = resolveExtInputIdx(frozenExtInputKeys, inputName);
                    padded = (extIdx >= 0 && extIdx < frozenExtInputSnapshot.length)
                            ? frozenExtInputSnapshot[extIdx] : null;
                }
                if (padded != null) {
                    // Zero the buffer, then copy prefill KV data into the reused array.
                    padded.assign(0);
                    long seqLen = presentKv.shape()[2];
                    padded.get(NDArrayIndex.all(), NDArrayIndex.all(),
                            NDArrayIndex.interval(0, seqLen), NDArrayIndex.all()).assign(presentKv);
                } else {
                    // Fallback: ext input not found — allocate fresh (breaks pointer stability)
                    log.warn("[Lifecycle] KV ext input '{}' not found in snapshot (extIdx={}), allocating fresh", inputName, extIdx);
                    padded = padKvToStaticSize(presentKv, maxKvLen);
                    padded.setCloseable(false);
                }
            } else {
                padded = padKvToStaticSize(presentKv, maxKvLen);
                padded.setCloseable(false);
            }
            staticKvBuffers.put(inputName, padded);
            presentKv.close();
        }
        for (String valName : kvNames.valueNames) {
            INDArray presentKv = prefillOutputs.get(valName);
            String inputName = ioConfig.presentToInputName(valName);
            INDArray padded;
            if (reusingFrozenPlan) {
                padded = cachedEmbeddingDecodeState != null
                        ? cachedEmbeddingDecodeState.kvBuffer(inputName) : null;
                int extIdx = -1;
                if (padded == null) {
                    extIdx = resolveExtInputIdx(frozenExtInputKeys, inputName);
                    padded = (extIdx >= 0 && extIdx < frozenExtInputSnapshot.length)
                            ? frozenExtInputSnapshot[extIdx] : null;
                }
                if (padded != null) {
                    padded.assign(0);
                    long seqLen = presentKv.shape()[2];
                    padded.get(NDArrayIndex.all(), NDArrayIndex.all(),
                            NDArrayIndex.interval(0, seqLen), NDArrayIndex.all()).assign(presentKv);
                } else {
                    log.warn("[Lifecycle] KV ext input '{}' not found in snapshot (extIdx={}), allocating fresh", inputName, extIdx);
                    padded = padKvToStaticSize(presentKv, maxKvLen);
                    padded.setCloseable(false);
                }
            } else {
                padded = padKvToStaticSize(presentKv, maxKvLen);
                padded.setCloseable(false);
            }
            staticKvBuffers.put(inputName, padded);
            presentKv.close();
        }
        }
        Nd4j.getExecutioner().commit();

        // Sample first token from prefill logits using the active SamplingConfig.
        // When fixedBuffers is active, sample from actualPrefillLen-1, not the end.
        INDArray prefillLogits = prefillOutputs.get(ioConfig.getLogitsOutputName());
        // Sample the LAST-token logits. The decoder may export full/padded logits
        // [1, N>=actualPrefillLen, vocab] (real last token at actualPrefillLen-1, before any
        // fixedBuffers padding) OR last-position-only [1, 1, vocab] (optimized use_cache ONNX
        // exports — the only valid index is 0). Clamp to the actual logits seq dim: without it,
        // point(actualPrefillLen-1) on a size-1 dim is an UNCHECKED OOB read (BaseNDArray.get
        // has no bounds check) → reads position-0-adjacent GPU memory → garbage first-token
        // logits → token 11126 "User", making the model ignore the image.
        int logitsSamplePos = Math.min(actualPrefillLen - 1, (int) prefillLogits.shape()[1] - 1);
        List<Integer> warmupGeneratedTokens = new ArrayList<>();

        // Build constraint masker if a ConstraintConfig was set on the SamplingConfig.
        // The masker enforces structural validity at each token selection step by masking
        // disallowed logits before the sampling pipeline runs. When active, all sampleToken
        // calls below (warmup + constrained Java loop) route through the masker-aware overload.
        // The native AutoregressiveDecode op is bypassed in favour of the Java decode loop when
        // the masker is non-null (the native loop cannot call back into Java per step).
        ConstraintMasker constraintMasker = null;
        if (sampling.hasConstraint()) {
            ConstraintConfig cc = sampling.getConstraintConfig();
            constraintMasker = new ConstraintMasker(cc.buildConstraint(), cc.getEvalTopK());
            log.info("[Constraint] Constrained decoding active: type={} evalTopK={}", cc.getType(), cc.getEvalTopK());
        }

        int firstTokenId = sampleToken(prefillLogits, logitsSamplePos, sampling, warmupGeneratedTokens, rng,
                constraintMasker, tokenizer,
                stopFloor(sampling, warmupGeneratedTokens.size(), stopTokenIds));
        warmupGeneratedTokens.add(firstTokenId);
        log.info("[Native] Prefill firstTokenId={} logitsShape={} samplePos={} (actualPrefillLen={})",
                firstTokenId, Arrays.toString(prefillLogits.shape()), logitsSamplePos, actualPrefillLen);
        prefillLogits.close();

        // ══════════════════════════════════════════════════════════════════════
        // STEP 3: Build decode-step arrays ONCE, then execute a warmup step.
        //
        // These arrays have the EXACT shapes the C++ native loop will use.
        // The warmup compiles the DSP plan for these shapes, and the native
        // loop reuses the same plan handle — no shape mismatch, no plan swap.
        // ══════════════════════════════════════════════════════════════════════
        // External-concat decoders append the current token and therefore use maxKvLen+1.
        // Plan-owned ONNX MHA writes at cache_position inside the fixed maxKvLen envelope.
        long totalSeqLen = planOwnedOnnxKv ? maxKvLen : maxKvLen + 1;

        INDArray decodeEmbeddings;
        INDArray decodeInputIds;
        INDArray decodeCausalMask;
        INDArray decodeAttentionMask;
        INDArray decodePosIds;
        INDArray decodeCachePosition = null;
        INDArray decodeUseCacheBranch = null;

        if (reusingFrozenPlan) {
            // ── Reuse existing ext input arrays for pointer stability ──────────
            // The frozen plan tracks device pointer addresses. Fresh allocations
            // give new pointers, breaking pointer stability and preventing CUDA
            // graph capture/replay. Retrieve the existing arrays and write new
            // values into them via assign()/putScalar().
            String embedsName = ioConfig.getInputEmbeddingsName();
            int embExtIdx = (embedsName != null && decoder.hasVariable(embedsName))
                    ? resolveExtInputIdx(frozenExtInputKeys, embedsName) : -1;
            int idsExtIdx = resolveExtInputIdx(frozenExtInputKeys, ioConfig.getInputIdsName());
            int causalExtIdx = ioConfig.getCausalMaskName() != null
                    ? resolveExtInputIdx(frozenExtInputKeys, ioConfig.getCausalMaskName()) : -1;
            int maskExtIdx = resolveExtInputIdx(frozenExtInputKeys, ioConfig.getAttentionMaskName());
            int posExtIdx = resolveExtInputIdx(frozenExtInputKeys, ioConfig.getPositionIdsName());
            int cachePosExtIdx = planOwnedOnnxKv
                    ? resolveExtInputIdx(frozenExtInputKeys, ioConfig.getCachePositionName()) : -1;

            // Embeddings: write first token embedding into reused array
            decodeEmbeddings = (embExtIdx >= 0 && embExtIdx < frozenExtInputSnapshot.length)
                    ? frozenExtInputSnapshot[embExtIdx] : null;
            if (decodeEmbeddings == null && cachedEmbeddingDecodeState != null)
                decodeEmbeddings = cachedEmbeddingDecodeState.decodeInput(0);
            if (decodeEmbeddings != null) {
                INDArray firstEmbed = embeddingTable.getRow(firstTokenId).reshape(1, 1, hiddenSize);
                decodeEmbeddings.assign(firstEmbed);
                firstEmbed.close();
            } else {
                decodeEmbeddings = embeddingTable.getRow(firstTokenId).reshape(1, 1, hiddenSize).dup();
            }

            // Input IDs
            decodeInputIds = (idsExtIdx >= 0 && idsExtIdx < frozenExtInputSnapshot.length)
                    ? frozenExtInputSnapshot[idsExtIdx] : null;
            if (decodeInputIds == null && cachedEmbeddingDecodeState != null)
                decodeInputIds = cachedEmbeddingDecodeState.decodeInput(1);
            if (decodeInputIds != null) {
                decodeInputIds.putScalar(new long[]{0, 0}, firstTokenId);
            } else {
                decodeInputIds = Nd4j.createFromArray(new int[]{firstTokenId})
                        .reshape(1, 1).castTo(DataType.INT64);
            }

            // Causal mask: reuse empty placeholder when elided, or rewrite values into existing array
            decodeCausalMask = (causalExtIdx >= 0 && causalExtIdx < frozenExtInputSnapshot.length)
                    ? frozenExtInputSnapshot[causalExtIdx] : null;
            if (decodeCausalMask == null && cachedEmbeddingDecodeState != null)
                decodeCausalMask = cachedEmbeddingDecodeState.decodeInput(2);
            if (elideOnnxMhaCausalMask) {
                if (decodeCausalMask == null || !decodeCausalMask.isEmpty()) {
                    DataType maskDtype = (ioConfig.getCausalMaskName() != null
                            && decoder.hasVariable(ioConfig.getCausalMaskName()))
                            ? decoder.getVariable(ioConfig.getCausalMaskName()).dataType()
                            : DataType.FLOAT;
                    decodeCausalMask = Nd4j.empty(maskDtype);
                }
            } else if (decodeCausalMask != null) {
                float maskFill = ModelIOConfig.MASK_FILL;
                for (int i = 0; i < (int) totalSeqLen; i++) {
                    decodeCausalMask.putScalar(new long[]{0, 0, 0, i},
                            (i <= actualPrefillLen) ? 0.0f : maskFill);
                }
            } else {
                float[] causalData = new float[(int) totalSeqLen];
                float maskFill = ModelIOConfig.MASK_FILL;
                for (int i = 0; i < (int) totalSeqLen; i++) {
                    causalData[i] = (i <= actualPrefillLen) ? 0.0f : maskFill;
                }
                decodeCausalMask = Nd4j.createFromArray(causalData).reshape(1, 1, 1, totalSeqLen);
            }

            // Attention mask: rewrite values into existing array
            decodeAttentionMask = (maskExtIdx >= 0 && maskExtIdx < frozenExtInputSnapshot.length)
                    ? frozenExtInputSnapshot[maskExtIdx] : null;
            if (decodeAttentionMask == null && cachedEmbeddingDecodeState != null)
                decodeAttentionMask = cachedEmbeddingDecodeState.decodeInput(3);
            if (decodeAttentionMask != null) {
                decodeAttentionMask.assign(0);
                for (int i = 0; i < actualPrefillLen; i++) {
                    decodeAttentionMask.putScalar(new long[]{0, i}, 1);
                }
                decodeAttentionMask.putScalar(new long[]{0,
                        planOwnedOnnxKv ? actualPrefillLen : totalSeqLen - 1}, 1);
            } else {
                long[] maskData = new long[(int) totalSeqLen];
                for (int i = 0; i < actualPrefillLen; i++) maskData[i] = 1;
                maskData[planOwnedOnnxKv ? actualPrefillLen : (int) (totalSeqLen - 1)] = 1;
                decodeAttentionMask = Nd4j.createFromArray(maskData).reshape(1, totalSeqLen);
            }

            // Position IDs
            decodePosIds = (posExtIdx >= 0 && posExtIdx < frozenExtInputSnapshot.length)
                    ? frozenExtInputSnapshot[posExtIdx] : null;
            if (decodePosIds == null && cachedEmbeddingDecodeState != null)
                decodePosIds = cachedEmbeddingDecodeState.decodeInput(4);
            if (decodePosIds != null) {
                decodePosIds.putScalar(new long[]{0, 0}, actualPrefillLen);
            } else {
                decodePosIds = Nd4j.createFromArray(new long[]{actualPrefillLen}).reshape(1, 1);
            }

            if (planOwnedOnnxKv) {
                decodeCachePosition = cachePosExtIdx >= 0 && cachePosExtIdx < frozenExtInputSnapshot.length
                        ? frozenExtInputSnapshot[cachePosExtIdx] : null;
                if (decodeCachePosition == null && cachedEmbeddingDecodeState != null)
                    decodeCachePosition = cachedEmbeddingDecodeState.decodeInput(6);
                if (decodeCachePosition != null) decodeCachePosition.assign(actualPrefillLen);
                else decodeCachePosition = Nd4j.scalar(DataType.INT64, actualPrefillLen);
            }

            log.info("[Lifecycle] Reused {} ext input arrays for pointer-stable decode step",
                    frozenExtInputSnapshot.length);
        } else {
            // ── First call: allocate fresh decode arrays ───────────────────────
            // dup() is MANDATORY: getRow().reshape() returns a VIEW into embeddingTable.
            // assign() at line below writes into this buffer — without dup(), that corrupts
            // the persistent weight matrix, making subsequent runs non-deterministic.
            decodeEmbeddings = embeddingTable.getRow(firstTokenId).reshape(1, 1, hiddenSize).dup();
            decodeInputIds = Nd4j.createFromArray(new int[]{firstTokenId})
                    .reshape(1, 1).castTo(DataType.INT64);

            // Causal mask: empty placeholder when native causal masking is active, or [1, 1, 1, totalSeqLen] FLOAT.
            if (elideOnnxMhaCausalMask) {
                DataType maskDtype = (ioConfig.getCausalMaskName() != null
                        && decoder.hasVariable(ioConfig.getCausalMaskName()))
                        ? decoder.getVariable(ioConfig.getCausalMaskName()).dataType()
                        : DataType.FLOAT;
                decodeCausalMask = Nd4j.empty(maskDtype);
            } else {
                float[] causalData = new float[(int) totalSeqLen];
                float maskFill = ModelIOConfig.MASK_FILL;
                for (int i = 0; i < (int) totalSeqLen; i++) {
                    causalData[i] = (i <= actualPrefillLen) ? 0.0f : maskFill;
                }
                decodeCausalMask = Nd4j.createFromArray(causalData).reshape(1, 1, 1, totalSeqLen);
            }

            // Attention mask: [1, totalSeqLen] LONG (0/1 values, updated per step by C++ kernel).
            long[] maskData = new long[(int) totalSeqLen];
            for (int i = 0; i < actualPrefillLen; i++) maskData[i] = 1;
            maskData[planOwnedOnnxKv ? actualPrefillLen : (int) (totalSeqLen - 1)] = 1;
            decodeAttentionMask = Nd4j.createFromArray(maskData).reshape(1, totalSeqLen);

            // Position IDs: [1, 1] INT64 — first decode position is after real tokens
            decodePosIds = Nd4j.createFromArray(new long[]{actualPrefillLen}).reshape(1, 1);
            if (planOwnedOnnxKv) {
                decodeCachePosition = Nd4j.scalar(DataType.INT64, actualPrefillLen);
            }

        }

        // ── attn_mask_reformat override ──────────────────────────────────────
        // The model's internal attn_mask_reformat subgraph is correct for single-
        // token decode (seqLen=1). No override needed. Matches reference benchmark
        // at 48 tok/s (commit 11005b4ae6, needsAttnOverride=false).
        String attnReformatNode = ioConfig.getAttnMaskReformatOutput();
        INDArray decodeAttnMaskReformat = null;
        boolean needsAttnOverride = false;

        // Build decode input map directly from these arrays — single source of truth.
        Map<String, INDArray> decodeInputMap = new HashMap<>();
        String embedsName = ioConfig.getInputEmbeddingsName();
        if (embedsName != null && decoder.hasVariable(embedsName)) decodeInputMap.put(embedsName, decodeEmbeddings);
        String idsName = ioConfig.getInputIdsName();
        if (idsName != null) decodeInputMap.put(idsName, decodeInputIds);
        String maskName = ioConfig.getAttentionMaskName();
        if (maskName != null && decoder.hasVariable(maskName))
            decodeInputMap.put(maskName, decodeAttentionMask);
        String causalName = ioConfig.getCausalMaskName();
        if (causalName != null && decoder.hasVariable(causalName))
            decodeInputMap.put(causalName, decodeCausalMask);
        String posName = ioConfig.getPositionIdsName();
        if (posName != null && decoder.hasVariable(posName))
            decodeInputMap.put(posName, decodePosIds);
        String cachePositionName = ioConfig.getCachePositionName();
        if (decodeCachePosition != null && cachePositionName != null && decoder.hasVariable(cachePositionName))
            decodeInputMap.put(cachePositionName, decodeCachePosition);
        if (decodeAttnMaskReformat != null && decoder.hasVariable(attnReformatNode)) {
            decodeInputMap.put(attnReformatNode, decodeAttnMaskReformat);
        }
        // Static KV buffers
        for (Map.Entry<String, INDArray> entry : staticKvBuffers.entrySet()) {
            if (decoder.hasVariable(entry.getKey())) {
                decodeInputMap.put(entry.getKey(), entry.getValue());
            }
        }
        // Encoder-decoder cross-attention input (Whisper): same constant tensor as
        // prefill — every decode step's cross-attention reads the full encoder output.
        String encName = ioConfig.getEncoderHiddenStatesName();
        if (encoderOutputs != null && encName != null && decoder.hasVariable(encName)) {
            decodeInputMap.put(encName, encoderOutputs);
        }
        String encMaskName = ioConfig.getEncoderAttentionMaskName();
        if (encoderAttentionMask != null && encMaskName != null && decoder.hasVariable(encMaskName)) {
            decodeInputMap.put(encMaskName, encoderAttentionMask);
        }
        // Merged-decoder branch selector: decode steps carry past KV — with-past branch.
        String useCacheBranchName = ioConfig.getUseCacheBranchName();
        if (useCacheBranchName != null && decoder.hasVariable(useCacheBranchName)) {
            int useCacheExtIdx = reusingFrozenPlan
                    ? resolveExtInputIdx(frozenExtInputKeys, useCacheBranchName) : -1;
            decodeUseCacheBranch = useCacheExtIdx >= 0 && useCacheExtIdx < frozenExtInputSnapshot.length
                    ? frozenExtInputSnapshot[useCacheExtIdx] : null;
            if (decodeUseCacheBranch == null && cachedEmbeddingDecodeState != null)
                decodeUseCacheBranch = cachedEmbeddingDecodeState.decodeInput(7);
            if (decodeUseCacheBranch != null) decodeUseCacheBranch.assign(1);
            else decodeUseCacheBranch = Nd4j.scalar(true);
            decodeInputMap.put(useCacheBranchName, decodeUseCacheBranch);
        }
        // Associate internal model inputs (non-placeholder variables)
        DecoderInputBuilder.associateInternalModelInputs(ioConfig,
                new ArrayList<>(decodeInputMap.keySet()), decoder, decodeInputMap);

        // ── Ensure all decode inputs are device-coherent (CUDA) ─────
        // Arrays constructed via Nd4j.createFromArray() are host-primary. The C++
        // executor handles H2D sync automatically for non-frozen paths. Commit any
        // pending CUDA ops from KV padding before proceeding.
        Nd4j.getExecutioner().commit();
        if (reusingFrozenPlan) {
            decodeEmbeddings.syncToDevice();
            decodeInputIds.syncToDevice();
            if (!decodeCausalMask.isEmpty()) decodeCausalMask.syncToDevice();
            decodeAttentionMask.syncToDevice();
            decodePosIds.syncToDevice();
            if (decodeCachePosition != null) decodeCachePosition.syncToDevice();
            if (decodeAttnMaskReformat != null) decodeAttnMaskReformat.syncToDevice();
            if (decodeUseCacheBranch != null) decodeUseCacheBranch.syncToDevice();
            for (INDArray kvBuffer : staticKvBuffers.values()) kvBuffer.syncToDevice();
        }

        // ── Warmup decode step: compiles the DSP plan for decode shapes ──────
        // The shape-keyed plan cache automatically creates a new plan when the
        // decode shapes (seqLen=1) differ from prefill shapes (seqLen=N).
        // Do NOT clear the plan cache here — clearNodeOutputsOnly() destroys
        // intermediate node outputs (including attn_mask_reformat) that the
        // session needs to recompute the graph correctly. The reference
        // (11005b4ae6, 48 tok/s) goes directly from associateInternalModelInputs
        // to decoder.output() with no plan clearing.
        putRecurrentCommitFlag(decodeInputMap);
        Map<String, INDArray> decodeOutputs = decoder.output(
                decodeInputMap, allOutputNames.toArray(new String[0]));

        // Sample second token using the active SamplingConfig.
        INDArray decodeLogits = decodeOutputs.get(ioConfig.getLogitsOutputName());
        int secondTokenId = sampleToken(decodeLogits, 0, sampling, warmupGeneratedTokens, rng,
                constraintMasker, tokenizer,
                stopFloor(sampling, warmupGeneratedTokens.size(), stopTokenIds));
        if (maxNewTokens >= 2 && !stopTokenIds.contains(firstTokenId)
                && !matchesConfiguredStopSequence(warmupGeneratedTokens)) {
            warmupGeneratedTokens.add(secondTokenId);
        }
        decodeLogits.close();

        // Legacy external-cache decoders publish one-step presents that must be scattered.
        // Plan-owned ONNX MHA already wrote this warmup token at cache_position.
        if (!planOwnedOnnxKv) {
        for (String keyName : kvNames.keyNames) {
            INDArray presentKv = decodeOutputs.get(keyName);
            INDArray staticBuf = staticKvBuffers.get(ioConfig.presentToInputName(keyName));
            if (presentKv != null && staticBuf != null) {
                scatterKvToStatic(presentKv, staticBuf, actualPrefillLen);
            }
        }
        for (String valName : kvNames.valueNames) {
            INDArray presentKv = decodeOutputs.get(valName);
            INDArray staticBuf = staticKvBuffers.get(ioConfig.presentToInputName(valName));
            if (presentKv != null && staticBuf != null) {
                scatterKvToStatic(presentKv, staticBuf, actualPrefillLen);
            }
        }
        }
        // The warmup presents are copies this method owns, and the scatter above has copied
        // what it needs into the static buffers. The logits were closed after sampling.
        closePrefillOutputs(decodeOutputs, ioConfig.getLogitsOutputName());

        // ══════════════════════════════════════════════════════════════════════
        // STEP 4: Get native plan handle and resolve external input indices
        // ══════════════════════════════════════════════════════════════════════
        InferenceSession session = decoder.getOrCreateSession();
        DynamicShapePlanExecutor executor = session != null ? session.getDynamicShapePlanExecutor() : null;
        if (executor != null) this.activeDecoderExecutor = executor;
        Pointer planHandle = executor != null ? executor.getNativePlanHandle() : null;

        // If plan not available, fall back to returning just the two tokens we already have
        if (planHandle == null || planHandle.isNull()) {
            log.warn("Native plan handle not available — returning partial result from warmup steps");
            if (fixedBuffers) {
                decoder.resetSession();
                decoder.clearDynamicShapePlanCache();
                if (cachedEmbeddingDecodeState != null) {
                    cachedEmbeddingDecodeState.close();
                    cachedEmbeddingDecodeState = null;
                }
                if (cachedEmbeddingPrefillInputMap != null) {
                    Set<INDArray> released = Collections.newSetFromMap(new IdentityHashMap<>());
                    for (INDArray input : cachedEmbeddingPrefillInputMap.values()) {
                        if (input != null && released.add(input) && !input.wasClosed()) {
                            SameDiffMemoryUtils.safeClose(input);
                        }
                    }
                    cachedEmbeddingPrefillInputMap = null;
                }
            } else {
                for (INDArray kv : staticKvBuffers.values()) {
                    kv.setCloseable(true);
                    kv.close();
                }
            }
            closeGenerationPrefillInputs(freshPrefillInputMap, staticKvBuffers,
                    Arrays.asList(currentInputIds, effectiveEmbeddings),
                    Arrays.asList(prefillEmbeddings, encoderOutputs, encoderAttentionMask));
            decodeEmbeddings.close();
            decodeInputIds.close();
            decodeCausalMask.close();
            decodeAttentionMask.close();
            decodePosIds.close();
            if (decodeCachePosition != null) decodeCachePosition.close();
            if (decodeAttnMaskReformat != null) decodeAttnMaskReformat.close();
            if (decodeUseCacheBranch != null) decodeUseCacheBranch.close();

            List<Integer> tokens = new ArrayList<>();
            tokens.add(firstTokenId);
            if (maxNewTokens >= 2 && !stopTokenIds.contains(firstTokenId)
                    && !matchesConfiguredStopSequence(tokens)) {
                tokens.add(secondTokenId);
            }

            int[] tokenIds = tokens.stream().mapToInt(Integer::intValue).toArray();
            String text = decodeGeneratedText(tokenIds, stopTokenIds);
            long endTime = System.currentTimeMillis();
            long timeMs = endTime - startTime;

            return GenerationResult.builder()
                    .text(text)
                    .tokenIds(tokenIds)
                    .generatedTokenCount(tokenIds.length)
                    .promptTokenCount(actualPrefillLen)
                    .totalTokenCount(actualPrefillLen + tokenIds.length)
                    .finishReason(matchesConfiguredStopSequence(tokenIds)
                            ? GenerationResult.FinishReason.STOP_SEQUENCE
                            : stopTokenIds.contains(tokenIds[tokenIds.length-1])
                            ? GenerationResult.FinishReason.EOS : GenerationResult.FinishReason.MAX_TOKENS)
                    .generationTimeMs(timeMs)
                    .tokensPerSecond(timeMs > 0 ? (tokenIds.length * 1000.0 / timeMs) : 0)
                    .steadyStateTokensPerSecond(0)
                    .build();
        }

        if (fixedBuffers) {
            if (cachedEmbeddingDecodeState == null) {
                cachedEmbeddingDecodeState = new EmbeddingDecodeState(staticKvBuffers,
                        decodeEmbeddings, decodeInputIds, decodeCausalMask,
                        decodeAttentionMask, decodePosIds, decodeAttnMaskReformat,
                        decodeCachePosition, decodeUseCacheBranch);
                log.info("[Lifecycle] Retained {} static KV buffers and fixed decode inputs for embedding generation",
                        staticKvBuffers.size());
            } else {
                if (!reusingFrozenPlan) {
                    String mismatch = cachedEmbeddingDecodeState.mismatch(staticKvBuffers,
                            decodeEmbeddings, decodeInputIds, decodeCausalMask,
                            decodeAttentionMask, decodePosIds, decodeAttnMaskReformat,
                            decodeCachePosition, decodeUseCacheBranch);
                    if (mismatch != null) {
                        throw new IllegalStateException("Frozen embedding decode inputs changed identity while "
                                + "the DSP plan was retained: " + mismatch);
                    }
                }
            }
        }

        // Freeze shapes after warmup decode — the plan has seen decode-shape data
        // flow through once and compiled for it. Freezing enables CUDA graph capture
        // and stable Triton cache keys.
        if (executor != null && executor.getCurrentPlan() != null) {
            executor.setShapesFrozen(true);
            log.info("[Perf] Shapes frozen after warmup decode (planPhase={} pointersStable={})",
                    executor.getPlanPhase(), executor.arePointersStable());
            if ("true".equalsIgnoreCase(System.getProperty(ND4JSystemProperties.VLM_BENCHMARK_OP_TIMING, "false"))
                    || "true".equalsIgnoreCase(System.getProperty(
                            ND4JSystemProperties.VLM_BENCHMARK_DSP_EXECUTION_TIMING, "false"))) {
                executor.setExecutionTimingEnabled(true);
                log.info("[Perf] Decoder execution timing enabled");
            }
        }

        // Resolve ext input indices by name
        int embeddingsExtIdx = decoder.hasVariable(ioConfig.getInputEmbeddingsName())
                ? resolveExtInputIdx(executor, ioConfig.getInputEmbeddingsName()) : -1;
        int maskExtIdx = resolveExtInputIdx(executor, ioConfig.getAttentionMaskName());
        int causalMaskExtIdx = (!elideOnnxMhaCausalMask && ioConfig.getCausalMaskName() != null)
                ? resolveExtInputIdx(executor, ioConfig.getCausalMaskName()) : -1;
        int posIdsExtIdx = resolveExtInputIdx(executor, ioConfig.getPositionIdsName());
        int inputIdsExtIdx = resolveExtInputIdx(executor, ioConfig.getInputIdsName());
        int attnMaskReformatExtIdx = (attnReformatNode != null && decoder.hasVariable(attnReformatNode))
                ? resolveExtInputIdx(executor, attnReformatNode) : -1;

        // Resolve logits output index
        int logitsOutputIdx = resolveOutputIdx(executor, ioConfig.getLogitsOutputName());

        // Resolve KV indices
        int[] kvInputExtIndices = new int[2 * numKvPairs];
        int[] kvOutputIndices = planOwnedOnnxKv ? new int[0] : new int[2 * numKvPairs];
        int ki = 0;
        for (String keyName : kvNames.keyNames) {
            String inputName = planOwnedOnnxKv ? keyName : ioConfig.presentToInputName(keyName);
            kvInputExtIndices[ki] = resolveExtInputIdx(executor, inputName);
            if (!planOwnedOnnxKv) kvOutputIndices[ki] = resolveOutputIdx(executor, keyName);
            ki++;
        }
        for (String valName : kvNames.valueNames) {
            String inputName = planOwnedOnnxKv ? valName : ioConfig.presentToInputName(valName);
            kvInputExtIndices[ki] = resolveExtInputIdx(executor, inputName);
            if (!planOwnedOnnxKv) kvOutputIndices[ki] = resolveOutputIdx(executor, valName);
            ki++;
        }

        // ══════════════════════════════════════════════════════════════════════
        // STEP 5: Execute the native AutoregressiveDecode op.
        //         Remaining tokens (maxNewTokens - 2 already generated) are
        //         generated entirely in C++ with zero JNI round-trips.
        //
        //         Reuse the decode-step arrays from STEP 3 — same shapes,
        //         same plan, no cache miss. Just update values for step 2.
        // ══════════════════════════════════════════════════════════════════════
        int remainingTokens = maxNewTokens - 2;  // 2 already generated (prefill + 1 decode step)

        // Update the decode arrays for the second token (values only, shapes unchanged).
        INDArray secondEmbed = embeddingTable.getRow(secondTokenId).reshape(1, 1, hiddenSize);
        decodeEmbeddings.assign(secondEmbed);
        secondEmbed.close();
        decodeInputIds.putScalar(new long[]{0, 0}, secondTokenId);
        // Attention mask: unmask the KV position written by the warmup step.
        decodeAttentionMask.putScalar(new long[]{0, actualPrefillLen}, 1);
        // Position IDs: advance to actualPrefillLen + 1
        decodePosIds.putScalar(new long[]{0, 0}, actualPrefillLen + 1);
        if (decodeCachePosition != null) {
            decodeCachePosition.assign(actualPrefillLen + 1L);
        }
        // Causal mask: unmask position written by the warmup step.
        if (!decodeCausalMask.isEmpty()) {
            decodeCausalMask.putScalar(new long[]{0, 0, 0, actualPrefillLen}, 0.0f);
        }
        // attn_mask_reformat: same
        if (decodeAttnMaskReformat != null) {
            decodeAttnMaskReformat.putScalar(new long[]{0, 0, 0, actualPrefillLen}, 0.0f);
        }

        // Force H2D sync so device buffers are current BEFORE the native decode op.
        // .assign() / .putScalar() write to the host side, leaving isPrimaryActual=true
        // and isSpecialActual=false. When the C++ plan captures a CUDA graph on its
        // first execution, syncToSpecial sees isSpecialActual=false and records an H2D
        // memcpy node into the graph. On every subsequent replay, that captured H2D
        // overwrites the decode loop's kernel updates (embed lookup, mask update, etc.)
        // with stale capture-time host data → degenerate output.
        // By syncing here, isSpecialActual becomes true, the capture skips the H2D
        // recording, and graph replay sees the decode loop's fresh device-side updates.
        Nd4j.getExecutioner().commit();
        decodeEmbeddings.syncToDevice();
        decodeInputIds.syncToDevice();
        decodeAttentionMask.syncToDevice();
        decodePosIds.syncToDevice();
        if (decodeCachePosition != null) decodeCachePosition.syncToDevice();
        if (!decodeCausalMask.isEmpty()) decodeCausalMask.syncToDevice();
        if (decodeAttnMaskReformat != null) {
            decodeAttnMaskReformat.syncToDevice();
        }
        for (INDArray kvBuf : staticKvBuffers.values()) {
            kvBuf.syncToDevice();
        }

        // Collect static KV buffers as array
        INDArray[] staticKvArray = new INDArray[2 * numKvPairs];
        int idx = 0;
        for (String keyName : kvNames.keyNames) {
            staticKvArray[idx++] = staticKvBuffers.get(
                    planOwnedOnnxKv ? keyName : ioConfig.presentToInputName(keyName));
        }
        for (String valName : kvNames.valueNames) {
            staticKvArray[idx++] = staticKvBuffers.get(
                    planOwnedOnnxKv ? valName : ioConfig.presentToInputName(valName));
        }

        // Get the persistent OpaqueContext that has all ext inputs registered.
        Pointer contextHandle = executor.getCachedOpContext();
        int numPlanExternalInputs = executor.getCurrentPlan() != null
                ? executor.getCurrentPlan().getExternalInputKeys().length : 0;
        int numPlanOutputs = allOutputNames.size();

        // Execute the native decode op
        long decodeLoopStart = System.currentTimeMillis();
        List<Integer> allTokens = new ArrayList<>();
        allTokens.add(firstTokenId);
        // Only add the second warmup token if maxNewTokens >= 2.
        // The warmup decode step runs unconditionally (needed for DSP plan compilation
        // with decode shapes), but when maxNewTokens==1 we must not include its token.
        if (maxNewTokens >= 2 && !stopTokenIds.contains(firstTokenId)
                && !matchesConfiguredStopSequence(allTokens)) {
            allTokens.add(secondTokenId);
        }
        boolean warmupStopSequence = matchesConfiguredStopSequence(allTokens);

        INDArray nativeTimingInfo = null;  // Hoisted for late-steady metric access after block
        boolean nativeRepetitionDetected = false;
        if (remainingTokens > 0 && !warmupStopSequence
                && !stopTokenIds.contains(firstTokenId) && !stopTokenIds.contains(secondTokenId)) {

            // ── Constrained Java decode loop (ADR 0111) ────────────────────────────
            // When a ConstraintMasker is active the native AutoregressiveDecode C++ loop
            // cannot be used — it has no Java callback mechanism for per-step masking.
            // Instead we run a Java step-by-step loop that mirrors the decode-step update
            // sequence used above for the warmup: update input arrays → decoder.output() →
            // sampleToken with masker → scatter KV. Performance is comparable to the
            // Java slot-by-slot path (~8 tok/s CPU) rather than CUDA-graph-replay; this is
            // the v1 trade-off documented in the ADR (native path masking = Phase 2).
            if (constraintMasker != null) {
                log.info("[Constraint] Entering constrained Java decode loop: remainingTokens={}", remainingTokens);
                int currentToken = secondTokenId;
                long currentCachePos = actualPrefillLen + 1; // warmup wrote at actualPrefillLen+0 and +1

                for (int step = 0; step < remainingTokens; step++) {
                    if (stopTokenIds.contains(currentToken)) break;
                    if (constraintMasker.isComplete()) {
                        // Constraint satisfied: allow the model to emit EOS naturally.
                        log.debug("[Constraint] Constraint satisfied at step {}, emitting final token(s)", step);
                    }

                    // Build decode input map for this step (reuse existing static arrays).
                    // Update input values (shapes stay the same — no plan reshaping).
                    INDArray stepEmbed = embeddingTable.getRow(currentToken).reshape(1, 1, hiddenSize);
                    decodeEmbeddings.assign(stepEmbed);
                    stepEmbed.close();
                    decodeInputIds.putScalar(new long[]{0, 0}, currentToken);
                    decodeAttentionMask.putScalar(new long[]{0, currentCachePos - 1}, 1);
                    decodePosIds.putScalar(new long[]{0, 0}, currentCachePos);
                    if (!decodeCausalMask.isEmpty()) {
                        decodeCausalMask.putScalar(new long[]{0, 0, 0, currentCachePos - 1}, 0.0f);
                    }
                    if (decodeAttnMaskReformat != null) {
                        decodeAttnMaskReformat.putScalar(new long[]{0, 0, 0, currentCachePos - 1}, 0.0f);
                    }

                    // cache_position if the model uses it (GGUF)
                    String cachePosNameJ = ioConfig.getCachePositionName();

                    Map<String, INDArray> stepInputMap = new LinkedHashMap<>();
                    String embedsNameJ = ioConfig.getInputEmbeddingsName();
                    if (embedsNameJ != null && decoder.hasVariable(embedsNameJ)) {
                        stepInputMap.put(embedsNameJ, decodeEmbeddings);
                    }
                    stepInputMap.put(ioConfig.getInputIdsName(), decodeInputIds);
                    stepInputMap.put(ioConfig.getAttentionMaskName(), decodeAttentionMask);
                    String posNameJ = ioConfig.getPositionIdsName();
                    if (posNameJ != null && decoder.hasVariable(posNameJ)) {
                        stepInputMap.put(posNameJ, decodePosIds);
                    }
                    String causalNameJ = ioConfig.getCausalMaskName();
                    if (causalNameJ != null && decoder.hasVariable(causalNameJ)) {
                        stepInputMap.put(causalNameJ, decodeCausalMask);
                    }
                    if (decodeAttnMaskReformat != null && attnReformatNode != null && decoder.hasVariable(attnReformatNode)) {
                        stepInputMap.put(attnReformatNode, decodeAttnMaskReformat);
                    }
                    if (cachePosNameJ != null && decoder.hasVariable(cachePosNameJ)) {
                        if (decodeCachePosition == null) {
                            decodeCachePosition = Nd4j.scalar(DataType.INT64, currentCachePos);
                        } else {
                            decodeCachePosition.assign(currentCachePos);
                        }
                        stepInputMap.put(cachePosNameJ, decodeCachePosition);
                    }
                    for (String kn : kvNames.keyNames) {
                        String inputName = planOwnedOnnxKv ? kn : ioConfig.presentToInputName(kn);
                        stepInputMap.put(inputName, staticKvBuffers.get(inputName));
                    }
                    for (String vn : kvNames.valueNames) {
                        String inputName = planOwnedOnnxKv ? vn : ioConfig.presentToInputName(vn);
                        stepInputMap.put(inputName, staticKvBuffers.get(inputName));
                    }

                    putRecurrentCommitFlag(stepInputMap);
                    Map<String, INDArray> stepOutputs = decoder.output(
                            stepInputMap, allOutputNames.toArray(new String[0]));

                    INDArray stepLogits = stepOutputs.get(ioConfig.getLogitsOutputName());
                    int nextToken = sampleToken(stepLogits, 0, sampling, allTokens, rng,
                            constraintMasker, tokenizer, stopTokenIds,
                            stopFloor(sampling, allTokens.size(), stopTokenIds));
                    stepLogits.close();

                    // External-cache graphs require scatter; in-place ONNX MHA has already committed.
                    if (!planOwnedOnnxKv) {
                    for (String kn : kvNames.keyNames) {
                        INDArray kv = stepOutputs.get(kn);
                        if (kv != null) scatterKvToStatic(kv, staticKvBuffers.get(ioConfig.presentToInputName(kn)), currentCachePos);
                    }
                    for (String vn : kvNames.valueNames) {
                        INDArray kv = stepOutputs.get(vn);
                        if (kv != null) scatterKvToStatic(kv, staticKvBuffers.get(ioConfig.presentToInputName(vn)), currentCachePos);
                    }
                    }
                    for (Map.Entry<String, INDArray> e : stepOutputs.entrySet()) {
                        if (!e.getKey().equals(ioConfig.getLogitsOutputName())) {
                            if (e.getValue() != null) e.getValue().close();
                        }
                    }

                    allTokens.add(nextToken);
                    currentToken = nextToken;
                    currentCachePos++;

                    if (stopTokenIds.contains(nextToken) || matchesConfiguredStopSequence(allTokens)) break;
                }
                log.info("[Constraint] Constrained Java decode loop complete: totalTokens={} emittedText={}",
                        allTokens.size(), constraintMasker.getEmittedText());
                // Skip the native op block below — jump to result building.
            } else {

            // Resolve cache_position ext idx if the model has it (GGUF models).
            // VLM/ONNX models typically don't, so this resolves to -1.
            String cachePosName = ioConfig.getCachePositionName();
            int cachePositionExtIdx = (cachePosName != null && decoder.hasVariable(cachePosName))
                    ? resolveExtInputIdx(executor, cachePosName) : -1;

            AutoregressiveDecode op = new AutoregressiveDecode(
                    decodeEmbeddings,
                    embeddingTable,
                    decodeInputIds,
                    decodeAttentionMask,
                    decodePosIds,
                    staticKvArray,
                    planHandle,
                    contextHandle,
                    numPlanExternalInputs,
                    numPlanOutputs,
                    embeddingsExtIdx,
                    maskExtIdx,
                    causalMaskExtIdx,
                    posIdsExtIdx,
                    inputIdsExtIdx,
                    logitsOutputIdx,
                    attnMaskReformatExtIdx,
                    cachePositionExtIdx,
                    kvInputExtIndices,
                    kvOutputIndices,
                    remainingTokens,
                    eosTokenId,
                    numKvPairs,
                    actualPrefillLen + 1,  // current position after 2 warmup steps
                    sampling.isGreedy() ? 0.0 : sampling.getTemperature(),
                    sampling.isGreedy() ? 0 : sampling.getTopK(),
                    sampling.isGreedy() ? 0.0 : sampling.getTopP(),
                    sampling.getRepetitionPenalty(),
                    stopTokenIds);
            applyNativePolicy(op, decodePolicy, sampling, allTokens.size());
            applyConfiguredStopSequences(op, allTokens);

            INDArray[] results = Nd4j.getExecutioner().exec(op);
            INDArray nativeTokenIds = results[0];
            INDArray nativeTokenCountArr = results[1];
            nativeTimingInfo = results[2];
            int nativeCount = nativeTokenCountArr.getInt(0);
            nativeRepetitionDetected = nativeTimingInfo.length() > 6
                    && nativeTimingInfo.getFloat(6) < 0.0f;

            // Collect tokens from native op output — use actual token count, not buffer length.
            // Token ID 0 is a valid vocabulary token; do NOT treat it as padding.
            for (int i = 0; i < nativeCount; i++) {
                int tid = nativeTokenIds.getInt(i);
                allTokens.add(tid);
                if (stopTokenIds.contains(tid)) break;
            }
            closeOutput(nativeTokenIds);
            closeOutput(nativeTokenCountArr);
            log.info("[Perf] Decoder after native loop: planPhase={} pointersStable={}",
                    executor.getPlanPhase(), executor.arePointersStable());
            logDspReplayState("after native loop");

            // INVARIANT: if planPhase=REPLAYING, at least one segment must have replayed.
            // A replayCount=0 across all segments means every step ran slot-by-slot at
            // ~8 tok/s instead of the ~65 tok/s CUDA-graph-replay target.  No exception is
            // thrown (the generation result is still valid) but the degradation is severe
            // enough that it must be surfaced as a hard ERROR even without any debug flags.
            try {
                DspDebugger.GraphReplayReport replayReport =
                        DspDebugger.attach(decoder).analyzeGraphReplay();
                if (replayReport.errorMessage == null) {
                    if (replayReport.planPhase == PlanPhase.REPLAYING) {
                        int totalReplays = 0;
                        for (DspDebugger.SegmentReplayInfo seg : replayReport.segments) {
                            totalReplays += seg.replayCount;
                        }
                        if (totalReplays == 0) {
                            log.error("[DSP INVARIANT VIOLATION] planPhase=REPLAYING but " +
                                    "totalReplayCount=0 across {} segment(s). " +
                                    "All execution steps ran slot-by-slot. " +
                                    "Performance is SEVERELY degraded. " +
                                    "Check logs for 'DSP ERROR' or 'DSP WARN' messages.",
                                    replayReport.numSegments);
                        }
                    } else if (replayReport.planPhase != null
                            && replayReport.planPhase != PlanPhase.REPLAYING
                            && decoder.getGraphExecutionMode() != GraphExecutionMode.SLOT_BY_SLOT
                            && !Nd4j.getEnvironment().tritonSkipKernels()) {
                        // Plan never reached REPLAYING — every step was slot-by-slot or shapes-only.
                        // A configuration that forces slot-by-slot execution ends here by design, and
                        // so does a decode too short to reach capture or one that recaptures every
                        // step; only a failed capture or a long decode that never captured is lost
                        // performance.
                        boolean captureFailed = replayReport.segments.stream().anyMatch(s -> s.captureFailed);
                        if (captureFailed
                                || replayReport.frozenExecutionCount >= FROZEN_EXECUTIONS_TO_REACH_CAPTURE) {
                            log.error("[DSP] planPhase={} after {} frozen executions — CUDA graphs were never "
                                            + "captured{}. All segments resolved to slot-by-slot. Performance "
                                            + "matches slot-by-slot baseline (~8 tok/s vs ~65 tok/s target).",
                                    replayReport.planPhase, replayReport.frozenExecutionCount,
                                    captureFailed ? " (capture failed)" : "");
                        } else {
                            log.debug("[DSP] planPhase={} after {} frozen executions: the decode ended before "
                                    + "capture", replayReport.planPhase, replayReport.frozenExecutionCount);
                        }
                    }
                }
            } catch (Throwable t) {
                log.warn("[DSP] Post-loop replay invariant check failed: {}", t.getMessage());
            }
            } // end else (native op path — skipped when constraintMasker != null)
        } // end if (remainingTokens > 0)

        long decodeLoopEnd = System.currentTimeMillis();
        long decodeLoopMs = decodeLoopEnd - decodeLoopStart;
        int decodeSteps = allTokens.size() - 1;  // exclude first token (from prefill)
        double tokPerSec = decodeSteps > 0 && decodeLoopMs > 0
                ? (decodeSteps * 1000.0 / decodeLoopMs) : 0;
        // No native call (the budget ended at the Java-sampled tokens) leaves the window empty.
        NativeDecodeTiming decodeTiming = nativeTimingInfo != null
                ? NativeDecodeTiming.of(nativeTimingInfo) : new NativeDecodeTiming();
        closeOutput(nativeTimingInfo);

        int[] tokenIds = allTokens.stream().mapToInt(Integer::intValue).toArray();
        String text = decodeGeneratedText(tokenIds, stopTokenIds);
        long endTime = System.currentTimeMillis();
        long timeMs = endTime - startTime;

        boolean hitEos = tokenIds.length > 0 && stopTokenIds.contains(tokenIds[tokenIds.length - 1]);
        boolean hitStopSequence = matchesConfiguredStopSequence(tokenIds);

        log.info("[Perf] Native decode: {} tokens in {} ms ({} tok/s, wall clock incl. warmup); {}",
                decodeSteps, decodeLoopMs, String.format("%.1f", tokPerSec), decodeTiming);

        // Cleanup — fixed-buffer prefill/decode inputs belong to the frozen executor plan.
        // Closing any of them destroys device memory tracked by the native plan and
        // drops the live plan before callers can validate or reuse it on the next page.
        if (!fixedBuffers) {
            decodeEmbeddings.close();
            decodeInputIds.close();
            decodeCausalMask.close();
            decodeAttentionMask.close();
            decodePosIds.close();
            if (decodeCachePosition != null) decodeCachePosition.close();
            if (decodeAttnMaskReformat != null) decodeAttnMaskReformat.close();
            if (decodeUseCacheBranch != null) decodeUseCacheBranch.close();

            for (INDArray kv : staticKvBuffers.values()) {
                kv.setCloseable(true);  // Unpin before closing
                kv.close();
            }
        }
        // The retained fixed-buffer prefill map is skipped; what this call built for itself is not.
        closeGenerationPrefillInputs(freshPrefillInputMap, staticKvBuffers,
                Arrays.asList(currentInputIds, effectiveEmbeddings),
                Arrays.asList(prefillEmbeddings, encoderOutputs, encoderAttentionMask));

        return decodeTiming.applyTo(GenerationResult.builder())
                .text(text)
                .tokenIds(tokenIds)
                .generatedTokenCount(tokenIds.length)
                .promptTokenCount(actualPrefillLen)
                .totalTokenCount(actualPrefillLen + tokenIds.length)
                .finishReason(hitStopSequence ? GenerationResult.FinishReason.STOP_SEQUENCE
                        : hitEos ? GenerationResult.FinishReason.EOS
                        : nativeRepetitionDetected ? GenerationResult.FinishReason.REPETITION
                        : GenerationResult.FinishReason.MAX_TOKENS)
                .generationTimeMs(timeMs)
                .tokensPerSecond(timeMs > 0 ? (tokenIds.length * 1000.0 / timeMs) : 0)
                .steadyStateTokensPerSecond(tokPerSec)
                .build();
    }

    /** Acquire the stable, contiguous BHSD cache input used by canonicalized ONNX MHA. */
    private INDArray acquireOnnxMhaKvBuffer(String inputName, long maxKvLen,
                                            boolean reusingFrozenPlan,
                                            String[] frozenExtInputKeys,
                                            INDArray[] frozenExtInputSnapshot) {
        INDArray buffer = null;
        if (reusingFrozenPlan && frozenExtInputKeys != null && frozenExtInputSnapshot != null) {
            int extIdx = resolveExtInputIdx(frozenExtInputKeys, inputName);
            buffer = extIdx >= 0 && extIdx < frozenExtInputSnapshot.length
                    ? frozenExtInputSnapshot[extIdx] : null;
        }
        if (buffer == null && cachedEmbeddingDecodeState != null)
            buffer = cachedEmbeddingDecodeState.kvBuffer(inputName);

        SDVariable placeholder = decoder.getVariable(inputName);
        if (placeholder == null || placeholder.dataType() == null) {
            throw new IllegalStateException("Missing ONNX MHA KV placeholder: " + inputName);
        }
        long[] declared = placeholder.getShape();
        if (declared == null || declared.length != 4 || declared[1] <= 0 || declared[3] <= 0) {
            throw new IllegalStateException("ONNX MHA KV placeholder must declare BHSD heads/dim: "
                    + inputName + " shape=" + Arrays.toString(declared));
        }
        long batch = declared[0] > 0 ? declared[0] : 1;
        long[] expected = new long[]{batch, declared[1], maxKvLen, declared[3]};
        if (buffer == null) {
            buffer = Nd4j.zeros(placeholder.dataType(), expected);
            buffer.setCloseable(false);
        } else {
            if (buffer.dataType() != placeholder.dataType()
                    || !Arrays.equals(buffer.shape(), expected)) {
                throw new IllegalStateException("Frozen ONNX MHA KV buffer changed dtype/shape for "
                        + inputName + ": retained=" + buffer.dataType() + Arrays.toString(buffer.shape())
                        + ", expected=" + placeholder.dataType() + Arrays.toString(expected));
            }
            buffer.assign(0);
        }
        return buffer;
    }

    /** Replace external-concat mask widths with the fixed plan-owned KV capacity. */
    private void replaceWithOnnxMhaFixedPrefillMasks(Map<String, INDArray> inputs,
                                                      int prefillSeqLen,
                                                      int actualPrefillLen,
                                                      long maxKvLen,
                                                      boolean elideCausalMask) {
        DataType biasType = DataType.FLOAT;
        String causalName = ioConfig.getCausalMaskName();
        if (causalName != null && decoder.hasVariable(causalName)) {
            biasType = decoder.getVariable(causalName).dataType();
            replaceOwnedInput(inputs, causalName,
                    elideCausalMask
                            ? Nd4j.empty(biasType)
                            : buildPaddedPrefillCausalMask(
                                    actualPrefillLen, prefillSeqLen, maxKvLen, biasType));
        }

    }

    private static void replaceOwnedInput(Map<String, INDArray> inputs, String name, INDArray replacement) {
        INDArray previous = inputs.put(name, replacement);
        if (previous != null && previous != replacement && !previous.wasClosed()) {
            previous.close();
        }
    }

    /**
     * Scatter a present KV [batch, heads, 1, dim] into a static buffer at cachePos.
     */
    private static void scatterKvToStatic(INDArray presentKv, INDArray staticBuf, long cachePos) {
        // presentKv shape: [batch, heads, seqLen, dim] — take last position
        long seqLen = presentKv.shape()[2];
        INDArray slice = presentKv.get(
                NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.point(seqLen - 1), NDArrayIndex.all());
        staticBuf.get(NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.point(cachePos), NDArrayIndex.all()).assign(slice);
    }

    private void logDspReplayState(String phase) {
        if (!Boolean.getBoolean("vlm.benchmark.dspState")) {
            return;
        }
        try {
            DspDebugger.GraphReplayReport replay = DspDebugger.attach(decoder).analyzeGraphReplay();
            if (replay.errorMessage != null) {
                log.info("[DSP] {} replay unavailable: {}", phase, replay.errorMessage);
                return;
            }
            log.info("[DSP] {} planPhase={} pointersStable={} fullyReplaying={} frozenExec={} segments={} replaying={} captureFailures={} stuck={}",
                    phase,
                    replay.planPhase,
                    replay.pointersStable,
                    replay.isFullyReplaying(),
                    replay.frozenExecutionCount,
                    replay.numSegments,
                    replay.getReplayingSegments().size(),
                    replay.getCaptureFailures().size(),
                    replay.getStuckSegments().size());
            for (DspDebugger.SegmentReplayInfo segment : replay.segments) {
                log.info("[DSP] {} {}", phase, segment);
            }
        } catch (Throwable t) {
            log.warn("[DSP] {} replay state unavailable: {}", phase, t.getMessage());
        }
    }

    /**
     * Resolve an external input index by name from a captured plan key order.
     */
    private static int resolveExtInputIdx(String[] externalInputKeys, String name) {
        if (name == null || externalInputKeys == null) return -1;
        for (int i = 0; i < externalInputKeys.length; i++) {
            if (name.equals(externalInputKeys[i])) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Resolve an external input index by name from the plan executor.
     */
    private static int resolveExtInputIdx(DynamicShapePlanExecutor executor, String name) {
        if (name == null || executor == null) return -1;
        return executor.findExternalInputIndex(name);
    }

    /**
     * Resolve an output index by name from the plan executor.
     */
    private static int resolveOutputIdx(DynamicShapePlanExecutor executor, String name) {
        if (name == null || executor == null) return -1;
        return executor.findOutputIndex(name);
    }

    /**
     * Resolve the ORDINARY recurrent feedback index pairs (GDN and conv) against
     * the prepared target plan. Checkpoint outputs are excluded upstream by
     * findRecurrentStatePairs; this helper maps only the state handoff. An
     * unrecognized kind is an error (never silently classified as conv), and a
     * missing input/output index fails with the pair name. Runs regardless of
     * prefix mode: OFF mode still needs per-step recurrent feedback.
     */
    static void resolveRecurrentFeedbackIndices(
            DynamicShapePlanExecutor executor,
            List<ModelIOConfig.RecurrentStatePair> recurrentStates,
            List<Integer> gdnExtList, List<Integer> gdnOutList,
            List<Integer> convExtList, List<Integer> convOutList) {
        resolveRecurrentFeedbackIndices(null, executor, recurrentStates,
                gdnExtList, gdnOutList, convExtList, convOutList);
    }

    static void resolveRecurrentFeedbackIndices(
            SameDiff decoder,
            DynamicShapePlanExecutor executor,
            List<ModelIOConfig.RecurrentStatePair> recurrentStates,
            List<Integer> gdnExtList, List<Integer> gdnOutList,
            List<Integer> convExtList, List<Integer> convOutList) {
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            int extIdx = resolveExtInputIdx(executor, pair.inputName);
            boolean inPlaceQsa = isInPlaceQsaKeyCache(decoder, pair);
            int outIdx = inPlaceQsa ? IN_PLACE_STATE_NO_COPY : resolveOutputIdx(executor, pair.outputName);
            if (extIdx < 0) {
                throw new IllegalStateException(
                        "Missing recurrent input index for " + pair.inputName
                        + " against the prepared target plan");
            }
            if (!inPlaceQsa && outIdx < 0) {
                throw new IllegalStateException(
                        "Missing recurrent state output index for " + pair.outputName
                        + " against the prepared target plan");
            }
            if (pair.isGdn()) {
                gdnExtList.add(extIdx);
                gdnOutList.add(outIdx);
            } else if (pair.isConv() || inPlaceQsa) {
                convExtList.add(extIdx);
                convOutList.add(outIdx);
            } else {
                throw new IllegalStateException(
                        "Unrecognized recurrent state kind for pair " + pair
                        + ": neither GDN nor conv against the prepared target plan");
            }
        }
    }

    /**
     * Parse the accepted-prefix selection mode from the {@code nd4j.mtp.prefixSelect}
     * system property. Unknown values are a preparation error - never guessed and
     * never silently resolved to OFF (a silently-OFF SELECT request is not a
     * fail-closed success). The default {@code auto} parses as SELECT; see
     * {@link #effectivePrefixSelectMode}.
     */
    static InGraphKvState.PrefixSelectMode requestedPrefixSelectMode() {
        String mode = prefixSelectFlag();
        if ("off".equals(mode)) return InGraphKvState.PrefixSelectMode.OFF;
        if ("shadow".equals(mode)) return InGraphKvState.PrefixSelectMode.SHADOW;
        if ("select".equals(mode) || "auto".equals(mode)) return InGraphKvState.PrefixSelectMode.SELECT;
        throw new IllegalStateException(
                "Unknown nd4j.mtp.prefixSelect='" + System.getProperty("nd4j.mtp.prefixSelect")
                + "': expected auto|off|shadow|select");
    }

    private static String prefixSelectFlag() {
        String flag = System.getProperty("nd4j.mtp.prefixSelect");
        return flag == null || flag.isBlank() ? "auto" : flag.trim().toLowerCase(Locale.ROOT);
    }

    /**
     * The prefix-selection mode for this decoder. The default ({@code auto}) selects
     * accepted-prefix checkpoints whenever the model has recurrent layers and the
     * graph exports a checkpoint for every one of them, and is OFF otherwise (no
     * recurrent state, or a graph built without checkpoint outputs). An explicit
     * {@code select}/{@code shadow} request is returned unchanged, so an incomplete
     * binding stays a preparation error.
     */
    static InGraphKvState.PrefixSelectMode effectivePrefixSelectMode(
            SameDiff decoder, List<ModelIOConfig.RecurrentStatePair> recurrentStates) {
        InGraphKvState.PrefixSelectMode requested = requestedPrefixSelectMode();
        if (!"auto".equals(prefixSelectFlag())) return requested;
        if (decoder == null || recurrentStates == null || recurrentStates.isEmpty()) {
            return InGraphKvState.PrefixSelectMode.OFF;
        }
        int nonQsaCount = 0;
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (pair.isQsaKeyCache()) {
                // QSA key caches are append-only with causal masking and never need prefix rollback.
                continue;
            }
            nonQsaCount++;
            String prefixName = pair.hasPrefixCapture() ? pair.prefixOutputName() : null;
            if (prefixName == null || !decoder.hasVariable(prefixName)) {
                return InGraphKvState.PrefixSelectMode.OFF;
            }
        }
        return nonQsaCount > 0 ? InGraphKvState.PrefixSelectMode.SELECT : InGraphKvState.PrefixSelectMode.OFF;
    }

    /**
     * Resolve the accepted-prefix state-selection mode and the deterministic
     * checkpoint-output binding for the prepared target plan.
     *
     * <p>For every ordinary recurrent pair, the triple (state input index,
     * ordinary final-state output index, prefix checkpoint output index) is
     * resolved against the ACTUAL prepared plan. Prefix indices are stored
     * grouped GDN-first then conv, in the SAME order as the ordinary state
     * arrays - never map iteration order and never placeholder-owned arrays.</p>
     *
     * <p>off: no requirement for prefix outputs. Explicit shadow/select: unknown
     * mode, an incomplete pair set, a missing requested output or a stale plan
     * identity is a PREPARATION ERROR - a silently resolved OFF is not a
     * fail-closed success.</p>
     */
    static InGraphKvState.PrefixSelectMode attachPrefixSelect(
            InGraphKvState state, SameDiff decoder,
            List<ModelIOConfig.RecurrentStatePair> recurrentStates,
            DynamicShapePlanExecutor executor) {
        InGraphKvState.PrefixSelectMode resolved = effectivePrefixSelectMode(decoder, recurrentStates);
        if (resolved == InGraphKvState.PrefixSelectMode.OFF) {
            return InGraphKvState.PrefixSelectMode.OFF;
        }
        // Packet 08: shadow means a COMPARISON transaction, not a capture-only mode
        // value. The comparison transaction is not implemented, so an explicit
        // shadow request fails at admission rather than running capture-only while
        // claiming validation. select is the supported fast path.
        if (resolved == InGraphKvState.PrefixSelectMode.SHADOW) {
            throw new IllegalStateException(
                    "nd4j.mtp.prefixSelect=shadow is not supported: the checkpoint-vs-reference "
                    + "comparison transaction is not implemented. Use off or select.");
        }
        String mode = resolved.name().toLowerCase(Locale.ROOT);
        // The default (auto) uses selection only when the prepared plan can serve
        // it; an explicit request with an incomplete binding is a preparation error.
        final boolean explicitRequest = !"auto".equals(prefixSelectFlag());

        if (decoder == null || executor == null
                || recurrentStates == null || recurrentStates.isEmpty()) {
            throw new IllegalStateException(
                    "nd4j.mtp.prefixSelect=" + mode + " requires a prepared recurrent target plan");
        }
        // Build the triples in the SAME order as the ordinary state arrays
        // (gdnStateOutputIndices / convStateOutputIndices), which the caller
        // populated from the same recurrentStates iteration.
        List<Integer> gdnPrefix = new ArrayList<>();
        List<Integer> convPrefix = new ArrayList<>();
        List<Integer> convPrefixExtList = new ArrayList<>();
        List<Integer> convPrefixStateOutList = new ArrayList<>();
        int qsaKeyCacheCount = 0;
        for (ModelIOConfig.RecurrentStatePair pair : recurrentStates) {
            if (pair.isQsaKeyCache()) {
                // QSA indexer key caches are strictly causally masked by qPos and never need
                // prefix rollback; commitRecurrentState commits them directly from planOutputs.
                qsaKeyCacheCount++;
                continue;
            }
            if (!pair.hasPrefixCapture()) {
                if (!explicitRequest) return InGraphKvState.PrefixSelectMode.OFF;
                throw new IllegalStateException(
                        "nd4j.mtp.prefixSelect=" + mode + " requires a checkpoint output for "
                        + pair + ", but the consuming op has no prefix capture");
            }
            String prefixName = pair.prefixOutputName();
            if (prefixName == null || !decoder.hasVariable(prefixName)) {
                if (!explicitRequest) return InGraphKvState.PrefixSelectMode.OFF;
                throw new IllegalStateException(
                        "nd4j.mtp.prefixSelect=" + mode + " requires the checkpoint output "
                        + prefixName + " for pair " + pair + ", but the graph does not export it");
            }
            int prefixIdx = resolveOutputIdx(executor, prefixName);
            if (prefixIdx < 0) {
                if (!explicitRequest) return InGraphKvState.PrefixSelectMode.OFF;
                throw new IllegalStateException(
                        "nd4j.mtp.prefixSelect=" + mode + " cannot resolve checkpoint output "
                        + prefixName + " in the prepared target plan for pair " + pair);
            }
            if (pair.isGdn()) {
                gdnPrefix.add(prefixIdx);
            } else if (pair.isConv()) {
                convPrefix.add(prefixIdx);
                convPrefixExtList.add(resolveExtInputIdx(executor, pair.inputName));
                convPrefixStateOutList.add(resolveOutputIdx(executor, pair.outputName));
            } else {
                throw new IllegalStateException(
                        "nd4j.mtp.prefixSelect=" + mode + " unrecognized recurrent kind for " + pair);
            }
        }
        // Cross-check the pairing against the ordinary feedback arrays the caller
        // just built: same layer counts, same order, and the state-input indices
        // resolve against the same plan identity.
        int expectedPrefixConvCount = state.convStateOutputIndices == null
                ? -1 : (state.convStateOutputIndices.length - qsaKeyCacheCount);
        if (state.gdnStateOutputIndices == null || state.convStateOutputIndices == null
                || gdnPrefix.size() != state.gdnStateOutputIndices.length
                || convPrefix.size() != expectedPrefixConvCount) {
            throw new IllegalStateException(
                    "nd4j.mtp.prefixSelect=" + mode + " ordinary/prefix layer counts disagree: "
                    + "gdn ordinary=" + (state.gdnStateOutputIndices == null ? -1 : state.gdnStateOutputIndices.length)
                    + " gdn prefix=" + gdnPrefix.size()
                    + " conv ordinary=" + (state.convStateOutputIndices == null ? -1 : state.convStateOutputIndices.length)
                    + " qsa=" + qsaKeyCacheCount
                    + " conv prefix=" + convPrefix.size());
        }
        state.gdnPrefixOutputIndices = gdnPrefix.stream().mapToInt(Integer::intValue).toArray();
        state.convPrefixOutputIndices = convPrefix.stream().mapToInt(Integer::intValue).toArray();
        state.convPrefixInputExtIndices = convPrefixExtList.stream().mapToInt(Integer::intValue).toArray();
        state.convPrefixStateOutputIndices = convPrefixStateOutList.stream().mapToInt(Integer::intValue).toArray();
        log.info("[MTP-PREFIX] mode={} gdnLayers={} convLayers={}", resolved,
                state.gdnPrefixOutputIndices.length, state.convPrefixOutputIndices.length);
        return resolved;
    }

    /**
     * Pad a KV cache tensor from [batch, heads, seqLen, dim] to [batch, heads, maxKvLen, dim].
     */
    /**
     * Replace an entry in a quantized-buffer map. When an existing buffer occupies the slot,
     * close it first to release native memory, then insert the new array.
     * Used in the QUANTIZED KV path (STEP 2) to update the INT8 / scale archives.
     */
    private static void replaceQuantizedBuffer(Map<String, INDArray> map, String key, INDArray newBuf) {
        INDArray old = map.put(key, newBuf);
        if (old != null && !old.wasClosed()) {
            try { old.close(); } catch (Exception e) { /* best-effort close */ }
        }
    }

    private static INDArray padKvToStaticSize(INDArray presentKv, long maxKvLen) {
        long[] shape = presentKv.shape();
        long batch = shape[0], heads = shape[1], seqLen = shape[2], dim = shape[3];
        if (seqLen >= maxKvLen) {
            return presentKv.dup();
        }
        // Allocate the full static buffer as zeros, then copy prefill data into it.
        // This avoids Nd4j.concat which allocates a temp padding array + a concat result.
        INDArray result = Nd4j.zeros(presentKv.dataType(), batch, heads, maxKvLen, dim);
        result.get(NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, seqLen), NDArrayIndex.all()).assign(presentKv);
        return result;
    }

    // ==================== Streaming ====================

    /**
     * Generate text with streaming token-by-token callback.
     *
     * <p>Each token is decoded and passed to the callback as it is generated.
     * The callback receives the decoded text for each individual token.
     * Pipeline defaults are used for decode options.</p>
     *
     * @param prompt the input text prompt
     * @param tokenCallback called with each generated token's decoded text
     */
    public void generateStream(String prompt, Consumer<String> tokenCallback) {
        generateStream(prompt, config.getMaxNewTokens(), tokenCallback, null);
    }

    /**
     * Generate text with streaming and a specified max token count.
     *
     * <p>Pipeline defaults are used for decode options.</p>
     *
     * @param prompt the input text prompt
     * @param maxNewTokens maximum number of tokens to generate
     * @param tokenCallback called with each generated token's decoded text
     */
    public void generateStream(String prompt, int maxNewTokens, Consumer<String> tokenCallback) {
        generateStream(prompt, maxNewTokens, tokenCallback, null);
    }

    /**
     * Generate text with streaming, a specified max token count, and per-call decode options.
     *
     * <p>Each token is decoded and passed to the callback as it is generated.
     * The {@link DecodeOptions} parameter is accepted for API compatibility.
     * Pass {@code null} to use pipeline defaults.</p>
     *
     * <p>Runs the full native {@code autoregressive_decode} C++ op, then streams the
     * result token by token via the callback. This post-hoc streaming is sufficient
     * for most use cases.</p>
     *
     * @param prompt the input text prompt
     * @param maxNewTokens maximum number of tokens to generate
     * @param tokenCallback called with each generated token's decoded text
     * @param options per-call decode options (nullable)
     */
    public void generateStream(String prompt, int maxNewTokens, Consumer<String> tokenCallback,
                               DecodeOptions options) {
        pipelineCancelRequested.set(false);
        int[] promptTokenIds = encodePromptToIds(prompt);
        boolean canUseIncrementalSession = options == null
                && embedTokens == null
                && ModelIOConfig.isInGraphKvCache(decoder)
                && config.getKvContinuationMode() != KvContinuationMode.GROWABLE
                && activeSession.get() == null;
        try {
            if (canUseIncrementalSession) {
                generateIncrementalInSession(promptTokenIds, maxNewTokens, tokenCallback, null);
                return;
            }
            INDArray embeddings = embedTokens(promptTokenIds);
            GenerationResult result = generate(embeddings, promptTokenIds, maxNewTokens, options);
            if (result.getTokenIds() != null && tokenCallback != null) {
                String previous = "";
                List<Integer> emitted = new ArrayList<>(result.getTokenIds().length);
                for (int tokenId : result.getTokenIds()) {
                    if (pipelineCancelRequested.get() || Thread.currentThread().isInterrupted()) {
                        break;
                    }
                    emitted.add(tokenId);
                    int[] prefix = emitted.stream().mapToInt(Integer::intValue).toArray();
                    String cumulative = tokenizer.decode(prefix, false);
                    if (cumulative != null && cumulative.length() > previous.length()
                            && cumulative.startsWith(previous)) {
                        tokenCallback.accept(cumulative.substring(previous.length()));
                        previous = cumulative;
                    }
                }
            }
        } finally {
            pipelineCancelRequested.set(false);
        }
    }

    // ==================== Lifecycle ====================

    /**
     * Suspend the pipeline on Android device-lost / pause events.
     *
     * <p>This is the Java-side hook for the Android {@code onPause()} / device-lost
     * lifecycle. It clears the DSP plan cache so that stale compiled plans
     * (which may hold native device pointers that become invalid after a device
     * loss) are not replayed after the device is recovered.</p>
     *
     * <p>Callers should invoke this method before the Android surface is destroyed
     * and before calling {@link #close()} (if a full teardown follows). On resume,
     * the pipeline will recompile plans lazily on the next generation call.</p>
     *
     * <p>This method is a no-op if the decoder is null or has already been closed.</p>
     */
    public void suspend() {
        if (pendingFailedBindingCleanup != null) {
            pendingFailedBindingCleanup.closeExecutionLeases();
            pendingFailedBindingCleanup = null;
        }
        if (cachedFixedBufferState != null) {
            cachedFixedBufferState.close();
            cachedFixedBufferState = null;
        }
        // Close any open continuation session — it holds KV buffers and a plan handle
        // into native memory that may be invalidated by a device-lost event.
        GenerationSession openSession = activeSession.getAndSet(null);
        if (openSession != null) {
            try {
                openSession.state.close();
            } catch (Exception e) {
                log.warn("[lifecycle] Error closing active GenerationSession during suspend: {}", e.getMessage());
            }
        }
        // Clear DSP plan cache — plans bake device addresses that become stale after
        // a Vulkan device-lost event.  New plans will be compiled lazily on next use.
        if (decoder != null) {
            try {
                decoder.clearDynamicShapePlanCache();
                log.info("[lifecycle] DSP plan cache cleared on suspend");
            } catch (Exception e) {
                log.warn("[lifecycle] Error clearing DSP plan cache on suspend: {}", e.getMessage());
            }
        }
    }

    /**
     * Release all resources held by this pipeline.
     *
     * <p>Closes models that were loaded from paths (owned by the pipeline).
     * Pre-loaded models passed via the config are NOT closed -- the caller
     * retains ownership.</p>
     */
    @Override
    public void close() {
        // Every retained generation state below owns arrays whose addresses are
        // borrowed by the decoder's InferenceSession/native DSP plan. Retire
        // that borrower before closing any state, including when the decoder
        // itself was supplied by the caller. Clearing a plan here is a legal
        // generation-boundary teardown, never a mid-inference workaround.
        boolean decoderBorrowersRetired = decoder == null;
        if (decoder != null) {
            try {
                decoder.resetSession();
                decoder.clearDynamicShapePlanCache();
                decoderBorrowersRetired = true;
            } catch (Exception e) {
                log.error("Unable to retire decoder borrower during pipeline close; "
                        + "retaining all borrowed generation buffers for a safe retry: {}",
                        e.getMessage());
            }
        }
        if (!decoderBorrowersRetired) {
            return;
        }
        if (pendingFailedBindingCleanup != null) {
            pendingFailedBindingCleanup.closeExecutionLeases();
            pendingFailedBindingCleanup = null;
        }
        synchronized (prefillCausalMaskDirtyCols) {
            prefillCausalMaskDirtyCols.clear();
        }

        // Close any open continuation session first — it holds retained KV buffers and a plan handle
        // into the decoder's native plan; freeing the decoder first would leave those dangling. Free the
        // retained state directly (bypassing the session's thread-affinity check) since close() may run on
        // a shutdown thread.
        GenerationSession openSession = activeSession.getAndSet(null);
        if (openSession != null) {
            try {
                flushDeferredPrefixCacheStore(openSession.state, openSession.state.kvInputNames);
            } catch (Exception e) {
                log.warn("[KvPrefixBlockPool] deferred store on pipeline close (active session) failed: {}", e.getMessage());
            }
            try {
                openSession.state.close();
            } catch (Exception e) {
                log.warn("Error closing active GenerationSession state: {}", e.getMessage());
            }
        }
        // Free any retained one-shot fixed-buffer decode state (the forward-fix cache).
        InGraphKvState cachedOneShot = cachedFixedBufferState;
        cachedFixedBufferState = null;
        if (cachedOneShot != null) {
            try {
                flushDeferredPrefixCacheStore(cachedOneShot, cachedOneShot.kvInputNames);
            } catch (Exception e) {
                log.warn("[KvPrefixBlockPool] deferred store on pipeline close (cached state) failed: {}", e.getMessage());
            }
            try {
                cachedOneShot.close();
            } catch (Exception e) {
                log.warn("Error closing cached fixed-buffer state: {}", e.getMessage());
            }
        }
        EmbeddingDecodeState cachedEmbeddingDecode = cachedEmbeddingDecodeState;
        cachedEmbeddingDecodeState = null;
        Map<String, INDArray> cachedEmbeddingPrefill = cachedEmbeddingPrefillInputMap;
        cachedEmbeddingPrefillInputMap = null;
        boolean hasEmbeddingState = cachedEmbeddingDecode != null || cachedEmbeddingPrefill != null;
        boolean embeddingBorrowerRetired = true;
        if (embeddingBorrowerRetired && cachedEmbeddingDecode != null) {
            cachedEmbeddingDecode.close();
        }
        if (embeddingBorrowerRetired && cachedEmbeddingPrefill != null) {
            Set<INDArray> closed = Collections.newSetFromMap(new IdentityHashMap<>());
            for (INDArray input : cachedEmbeddingPrefill.values()) {
                if (input == null || !closed.add(input) || input.wasClosed()) continue;
                try {
                    SameDiffMemoryUtils.safeClose(input);
                } catch (Exception e) {
                    log.warn("Error closing cached embedding prefill input: {}", e.getMessage());
                }
            }
        }
        if (hasEmbeddingState && embeddingBorrowerRetired) {
            SameDiffMemoryUtils.trimAllDevicePools();
        } else if (hasEmbeddingState) {
            // close() is idempotent; retaining references makes a later successful retirement safe.
            cachedEmbeddingDecodeState = cachedEmbeddingDecode;
            cachedEmbeddingPrefillInputMap = cachedEmbeddingPrefill;
        }
        // The attention ops carry this pipeline's native KV quantization format (INT8 or FP8); a later pipeline on
        // the same decoder starts from INT8 again. This runs before the placeholder restore below because
        // applyKvQuantFormat selects the ops whose key cache is INT8-stored.
        if (kvQuantFormatApplied && decoder != null) {
            try {
                applyKvQuantFormat(decoder, KVCacheQuantize.FORMAT_INT8);
            } catch (Exception e) {
                log.warn("Error restoring the KV quantization format on close: {}", e.getMessage());
            }
            kvQuantFormatApplied = false;
        }
        // ADR 0107 V2: restore the KV placeholders' original dtype/shape (mutated to INT8
        // row-inline for quantised decode). The decoder SameDiff may be shared with later
        // pipelines using a non-quantised strategy — without the restore they would allocate
        // INT8 KV buffers and take the quantised attention path with a float-sized cache.
        if (kvPlaceholderOriginalDtypes != null && decoder != null) {
            try {
                Map<String, DataType> restore = new LinkedHashMap<>();
                for (Map.Entry<String, DataType> e : kvPlaceholderOriginalDtypes.entrySet()) {
                    if (decoder.hasVariable(e.getKey())
                            && decoder.getVariable(e.getKey()).dataType() != e.getValue()) {
                        restore.put(e.getKey(), e.getValue());
                    }
                }
                if (!restore.isEmpty()) decoder.convertDataTypes(restore);
                for (Map.Entry<String, long[]> e : kvPlaceholderOriginalShapes.entrySet()) {
                    if (e.getValue() != null && decoder.hasVariable(e.getKey())) {
                        decoder.getVariable(e.getKey()).setShape(e.getValue());
                    }
                }
                log.info("[GGUF-KV] Restored {} KV cache placeholders to original dtype/shape on close",
                        kvPlaceholderOriginalDtypes.size());
            } catch (Exception e) {
                log.warn("Error restoring KV placeholder dtypes on close: {}", e.getMessage());
            }
            kvPlaceholderOriginalDtypes = null;
            kvPlaceholderOriginalShapes = null;
        }
        // DSP cache ownership follows decoder ownership. SameDiff.close() tears down
        // live sessions before deleting native cache entries for an owned decoder. A
        // pre-loaded decoder is shared state and must remain untouched for its owner.
        // Order matters: close() first, THEN freeModelArrays(). The native DSP plan
        // teardown inside close() (releaseGpuIntermediates) walks slot NDArrays that
        // reference the model's DataBuffers — freeing those buffers first leaves the
        // teardown reading freed heap (SIGSEGV in the slot-release loops).
        // freeModelArrays() after close() is idempotent: already-closed buffers are
        // skipped via wasClosed().
        if (ownsDecoder && decoder != null) {
            try {
                decoder.close();
                SameDiffMemoryUtils.freeModelArrays(decoder);
            } catch (Exception e) {
                log.warn("Error closing decoder: {}", e.getMessage());
            }
        }
        if (ownsEmbedTokens && embedTokens != null) {
            try {
                embedTokens.close();
                SameDiffMemoryUtils.freeModelArrays(embedTokens);
            } catch (Exception e) {
                log.warn("Error closing embedTokens: {}", e.getMessage());
            }
        }
        if (ownsDraftDecoder && draftDecoder != null) {
            try {
                draftDecoder.close();
                SameDiffMemoryUtils.freeModelArrays(draftDecoder);
            } catch (Exception e) {
                log.warn("Error closing draftDecoder: {}", e.getMessage());
            }
        }
        // Free the cross-request KV prefix block pool (device buffers).
        if (prefixBlockPool != null) {
            try {
                prefixBlockPool.close();
            } catch (Exception e) {
                log.warn("Error closing prefix block pool: {}", e.getMessage());
            }
        }
        // The FLOAT copy of a reduced-precision embedding table belongs to this pipeline; the
        // decode loops that read it ended with the sessions and borrowers retired above.
        if (ownsEmbeddingTable && embeddingTable != null && !embeddingTable.wasClosed()) {
            try {
                embeddingTable.close();
            } catch (Exception e) {
                log.warn("Error closing embedding table copy: {}", e.getMessage());
            }
        }
        NativeExpertStreamStore store = this.expertStreamStore;
        if (store != null) {
            try {
                log.info("[SSD-MoE] Closing pipeline with expert store telemetry: {}", store.getStats());
                if (config != null && config.isCloseExpertStreamStoreOnClose()) {
                    store.close();
                }
            } catch (Exception e) {
                log.warn("Error closing NativeExpertStreamStore: {}", e.getMessage());
            }
        }
        // Return reserved-but-unused CUDA pool blocks after every buffer above is closed.
        // Pool reservations are process-global and survive pipeline close: without this trim,
        // a second pipeline in the same JVM starts inside the previous one's peak reservation,
        // pinning device counters at their ceilings and failing every migrate to the
        // secondary device (observed: full-suite reruns failing wholesale on "DataBuffer::
        // migrate: requested target exceeds device limits" while single-lifecycle runs pass).
        SameDiffMemoryUtils.trimAllDevicePools();
    }

    private void applyConfiguredStopSequences(AutoregressiveDecode op, List<Integer> generatedHistory) {
        if (op == null || config == null) return;
        int[] history = generatedHistory == null ? new int[0]
                : generatedHistory.stream().mapToInt(Integer::intValue).toArray();
        op.withStopSequences(config.getAdditionalStopTokenSequences(), history);
    }

    private boolean matchesConfiguredStopSequence(int[] tokenIds) {
        if (tokenIds == null || !configuredStopSequencesActive(tokenIds.length)) {
            return false;
        }
        return StopSequenceMatcher.endsWithAny(tokenIds, config.getAdditionalStopTokenSequences());
    }

    /** Stop sequences are configured and the min-new-tokens floor is behind {@code generated}. */
    private boolean configuredStopSequencesActive(int generated) {
        if (config == null || config.getAdditionalStopTokenSequences() == null) {
            return false;
        }
        SamplingConfig configuredSampling = config.getSamplingConfig();
        return configuredSampling == null || configuredSampling.getMinNewTokens() <= 0
                || generated >= configuredSampling.getMinNewTokens();
    }

    /** True when close() had to retain decoder-borrowed embedding inputs for a safe retry. */
    public boolean hasRetainedEmbeddingInputs() {
        return cachedEmbeddingDecodeState != null || cachedEmbeddingPrefillInputMap != null;
    }

    private boolean matchesConfiguredStopSequence(List<Integer> tokenIds) {
        if (tokenIds == null || !configuredStopSequencesActive(tokenIds.size())) {
            return false;
        }
        // Matched in place: no per-step copy of the generated history.
        return StopSequenceMatcher.endsWithAny(tokenIds, config.getAdditionalStopTokenSequences());
    }

    private static List<Integer> combinedGeneratedHistory(List<Integer> retained, List<Integer> current) {
        List<Integer> combined = new ArrayList<>();
        if (retained != null) combined.addAll(retained);
        if (current != null) combined.addAll(current);
        return combined;
    }

    // ==================== Internal Helpers ====================

    /**
     * Embed token IDs into embeddings using the extracted embedding table or the embed_tokens model.
     *
     * <p>Uses direct table lookup when an embedding table was extracted at pipeline creation,
     * falling back to a full SameDiff.output() call otherwise.</p>
     *
     * @param tokenIds token IDs to embed
     * @return embeddings [1, seqLen, hiddenSize]
     */
    public INDArray embedTokens(int[] tokenIds) {
        if (embeddingTable != null) {
            // Direct table lookup via pullRows — single native op instead of per-token
            // row copies in a loop. embeddingTable is [vocabSize, hiddenSize]; pullRows
            // with sourceDimension=1 gathers entire rows (tensors along dim 1) into
            // [seqLen, hiddenSize].
            INDArray gathered = Nd4j.pullRows(embeddingTable, 1, tokenIds);
            INDArray emb = gathered.reshape(1, tokenIds.length, hiddenSize);
            // Ensure FLOAT output (embedding table may be FLOAT already but be safe)
            if (emb.dataType() != DataType.FLOAT) {
                INDArray cast = emb.castTo(DataType.FLOAT);
                emb.close();
                emb = cast;
            }
            return emb;
        }

        // Fallback: run embed_tokens model via SameDiff
        if (embedTokens == null) {
            throw new IllegalStateException(
                    "No embedding table found and no embedTokens model provided. "
                    + "Single-model mode requires a discoverable embedding table in the decoder.");
        }
        INDArray inputIdsTensor = Nd4j.createFromArray(tokenIds)
                .reshape(1, tokenIds.length).castTo(DataType.LONG);
        try {
            Map<String, INDArray> embedOutputs = embedTokens.output(
                    Map.of(embedInputName, inputIdsTensor), embedOutputNames);

            // output() returns copies that belong to this method: hand the last one to the
            // caller and close the others.
            INDArray result = null;
            for (INDArray output : embedOutputs.values()) {
                closeOutput(result);
                result = output;
            }
            if (result == null) {
                throw new IllegalStateException("embed_tokens model produced no output");
            }
            return result;
        } finally {
            SameDiffMemoryUtils.safeClose(inputIdsTensor);
        }
    }

    // The draft-model drafter is prepared by DraftModelState (see prefillWarmupAndFreeze): the draft embeds the
    // tokens it consumes through its own graph (no embedding table, no zero-embedding stand-in) and its
    // vocabulary is compared with the target's once at preparation; a mismatch throws.

    // ==================== Static Helpers ====================

    /**
     * Load a SameDiff model from a file path.
     *
     * <p>Uses {@link SameDiff#load(File, boolean)} for native SDZ/SDNB formats. For other
     * formats (ONNX, etc.), a custom {@link ModelLoader} must be provided via the config.
     * This avoids coupling samediff-llm to format-specific import modules.</p>
     *
     * @param modelPath path to the model file
     * @param modelLoader optional custom loader for non-native formats (may be null)
     * @return the loaded SameDiff model
     * @throws IOException if loading fails
     */
    static SameDiff loadModel(String modelPath, ModelLoader modelLoader) throws IOException {
        File modelFile = new File(modelPath);
        if (!modelFile.exists()) {
            throw new IOException("Model file not found: " + modelPath);
        }

        // Device admission BEFORE materializing any arrays: auto-pick the GPU with the
        // most free memory that can hold the file (pool-aware DeviceMemoryManager) and
        // bind the loading thread to it. Without this, SameDiff.load() materializes on
        // whatever device the caller context happens to point at — observed as an
        // entire multi-GB decoder landing on a small GPU while the large one sat idle.
        int admissionDevice = admitModelToDevice(modelFile);
        try {
        String name = modelFile.getName().toLowerCase();

        // Native SameDiff formats (SDZ, SDNB, flatbuffers)
        if (name.endsWith(".sdz") || name.endsWith(".sdnb") || name.endsWith(".fb")) {
            log.info("Loading SameDiff model: {}", modelFile.getName());
            long start = System.currentTimeMillis();
            SameDiff sd = SameDiff.load(modelFile, false);
            log.info("Loaded model in {}ms: {}", System.currentTimeMillis() - start, modelFile.getName());
            return sd;
        }

        // Custom loader for other formats (ONNX, etc.)
        if (modelLoader != null) {
            log.info("Loading model via custom loader: {}", modelFile.getName());
            long start = System.currentTimeMillis();
            SameDiff sd = modelLoader.load(modelPath);
            log.info("Custom loader completed in {}ms: {}", System.currentTimeMillis() - start, modelFile.getName());
            return sd;
        }

        throw new IOException("No loader available for model format: " + modelPath
                + ". Provide a modelLoader in GenerationPipelineConfig for non-SDZ formats.");
        } finally {
            if (admissionDevice >= 0) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(admissionDevice);
            }
        }
    }

    /**
     * Admission decision for a model file: auto-pick the GPU with the most free memory
     * that can hold the file bytes (pool-aware, capacity-checked) and bind the current
     * thread to it for the duration of the load. Returns the previous device id for
     * restoration, or -1 when no GPU admission applies (CPU backend). Fails closed when
     * no GPU can hold the file — never silently spill a model onto an undersized device.
     */
    private static int admitModelToDevice(File modelFile) throws IOException {
        if (!Nd4j.getBackendDeviceType().isGpu()) {
            return -1;
        }
        DeviceMemoryManager memoryManager = DeviceMemoryManager.getInstance();
        long requiredBytes = modelFile.length();
        List<Integer> candidates = Nd4j.getAffinityManager().getAvailableDeviceIds();
        int selected = memoryManager.selectBestGpuForAllocation(requiredBytes, candidates);
        if (selected == DeviceMemoryManager.NO_DEVICE_AVAILABLE) {
            StringBuilder available = new StringBuilder();
            for (int candidate : candidates) {
                if (available.length() > 0) available.append(", ");
                available.append("cuda:").append(candidate).append('=')
                        .append(memoryManager.getPoolAwareFreeMemory(candidate) / (1024 * 1024))
                        .append(" MB free");
            }
            throw new IOException("No eligible GPU can admit model '" + modelFile.getName()
                    + "' (file bytes " + requiredBytes + "); available: " + available);
        }
        int previous = memoryManager.getCurrentDeviceId();
        if (selected != previous) {
            memoryManager.switchDevice(selected, "GenerationPipeline", "model-load-admission");
            log.info("Model-load admission selected cuda:{} for '{}' ({} MB file)",
                    selected, modelFile.getName(), requiredBytes / (1024 * 1024));
        }
        return previous;
    }

    /**
     * Pluggable model loader for non-native formats (e.g., ONNX).
     *
     * <p>Implementations live in the module that has the import dependency
     * (e.g., samediff-import-onnx), keeping samediff-llm decoupled.</p>
     */
    @FunctionalInterface
    public interface ModelLoader {
        SameDiff load(String path) throws IOException;

        /**
         * Return metadata retained while loading {@code path}. Loaders that import
         * container formats should override this instead of discarding protocol
         * metadata when returning the SameDiff graph.
         */
        default ModelMetadata getModelMetadata(String path) throws IOException {
            return ModelMetadata.empty();
        }
    }

    /**
     * Model-owned generation metadata preserved across an import boundary.
     */
    public static final class ModelMetadata {
        private static final ModelMetadata EMPTY = new ModelMetadata(
                -1, -1, -1, null, null, Collections.emptySet(), Collections.emptySet(),
                0, 0, 0, 0L, 0, 0, 0L, 0, 0L, 0);

        private final int bosTokenId;
        private final int eosTokenId;
        private final int padTokenId;
        /**
         * Declared {@code add_bos_token} tokenizer flag, three-state: {@code Boolean.TRUE}/
         * {@code Boolean.FALSE} when the model declares it, or {@code null} when absent so
         * callers can fall back to tokenizer-config/post-processor inspection instead of
         * assuming a default.
         */
        private final Boolean addBosToken;
        private final String chatTemplate;
        private final Set<Integer> stopTokenIds;
        private final Set<Integer> specialTokenIds;
        private final int contextLength;
        private final int numLayers;
        private final int attentionLayers;
        private final long hiddenSize;
        private final int numKvHeads;
        private final int headDim;
        private final long modelBytes;
        private final int kvElementBytes;
        /** Exact sum of {@code kvHeads * headDim} across all attention layers (0 = use uniform product). */
        private final long totalKvChannels;
        /** Optional pure-AUTO maxKvCacheLength cap (0 = uncapped up to declared context). */
        private final int autoMaxKvCap;

        private ModelMetadata(
                int bosTokenId,
                int eosTokenId,
                int padTokenId,
                Boolean addBosToken,
                String chatTemplate,
                Set<Integer> stopTokenIds,
                Set<Integer> specialTokenIds,
                int contextLength,
                int numLayers,
                int attentionLayers,
                long hiddenSize,
                int numKvHeads,
                int headDim,
                long modelBytes,
                int kvElementBytes,
                long totalKvChannels,
                int autoMaxKvCap) {
            this.bosTokenId = bosTokenId;
            this.eosTokenId = eosTokenId;
            this.padTokenId = padTokenId;
            this.addBosToken = addBosToken;
            this.chatTemplate = chatTemplate;
            this.stopTokenIds = immutableTokenIds(stopTokenIds);
            this.specialTokenIds = immutableTokenIds(specialTokenIds);
            this.contextLength = Math.max(0, contextLength);
            this.numLayers = Math.max(0, numLayers);
            this.attentionLayers = Math.max(0, attentionLayers);
            this.hiddenSize = Math.max(0L, hiddenSize);
            this.numKvHeads = Math.max(0, numKvHeads);
            this.headDim = Math.max(0, headDim);
            this.modelBytes = Math.max(0L, modelBytes);
            this.kvElementBytes = Math.max(0, kvElementBytes);
            this.totalKvChannels = Math.max(0L, totalKvChannels);
            this.autoMaxKvCap = Math.max(0, autoMaxKvCap);
        }

        public static ModelMetadata empty() {
            return EMPTY;
        }

        public static ModelMetadata of(
                int bosTokenId,
                int eosTokenId,
                int padTokenId,
                String chatTemplate,
                Set<Integer> stopTokenIds,
                Set<Integer> specialTokenIds) {
            return of(bosTokenId, eosTokenId, padTokenId, null,
                    chatTemplate, stopTokenIds, specialTokenIds);
        }

        /**
         * Overload carrying the declared {@code add_bos_token} tri-state flag alongside the
         * rest of the model-owned metadata. Prefer this overload when the source format (e.g.
         * GGUF) can distinguish "declared false" from "not declared".
         */
        public static ModelMetadata of(
                int bosTokenId,
                int eosTokenId,
                int padTokenId,
                Boolean addBosToken,
                String chatTemplate,
                Set<Integer> stopTokenIds,
                Set<Integer> specialTokenIds) {
            return new ModelMetadata(bosTokenId, eosTokenId, padTokenId, addBosToken,
                    chatTemplate, stopTokenIds, specialTokenIds,
                    0, 0, 0, 0L, 0, 0, 0L, 0, 0L, 0);
        }

        /**
         * Return a copy carrying model geometry (context length, layer/KV dimensions, weight size)
         * for hardware- and model-aware runtime envelope sizing.
         */
        public ModelMetadata withGeometry(
                int contextLength,
                int numLayers,
                int attentionLayers,
                long hiddenSize,
                int numKvHeads,
                int headDim,
                long modelBytes,
                int kvElementBytes) {
            return new ModelMetadata(
                    bosTokenId, eosTokenId, padTokenId, addBosToken,
                    chatTemplate, stopTokenIds, specialTokenIds,
                    contextLength, numLayers, attentionLayers,
                    hiddenSize, numKvHeads, headDim, modelBytes, kvElementBytes,
                    totalKvChannels, autoMaxKvCap);
        }

        /**
         * Return a copy carrying the exact sum of {@code kvHeads * headDim} across all attention
         * layers, overriding the uniform {@code attentionLayers * numKvHeads * headDim} fallback
         * for heterogeneous-KV models (e.g., hybrid SWA + global architectures like Gemma-4).
         */
        public ModelMetadata withTotalKvChannels(long totalKvChannels) {
            return new ModelMetadata(
                    bosTokenId, eosTokenId, padTokenId, addBosToken,
                    chatTemplate, stopTokenIds, specialTokenIds,
                    contextLength, numLayers, attentionLayers,
                    hiddenSize, numKvHeads, headDim, modelBytes, kvElementBytes,
                    totalKvChannels, autoMaxKvCap);
        }

        /**
         * Return a copy carrying an optional pure-AUTO {@code maxKvCacheLength} cap (0 = uncapped).
         * Explicit caller overrides ({@code --max-kv-cache} / {@code --max-prefill}) bypass this cap.
         */
        public ModelMetadata withAutoMaxKvCap(int autoMaxKvCap) {
            return new ModelMetadata(
                    bosTokenId, eosTokenId, padTokenId, addBosToken,
                    chatTemplate, stopTokenIds, specialTokenIds,
                    contextLength, numLayers, attentionLayers,
                    hiddenSize, numKvHeads, headDim, modelBytes, kvElementBytes,
                    totalKvChannels, autoMaxKvCap);
        }

        /** Convenience overload defaulting {@code kvElementBytes} to 0 (inferred from graph / FP16). */
        public ModelMetadata withGeometry(
                int contextLength,
                int numLayers,
                int attentionLayers,
                long hiddenSize,
                int numKvHeads,
                int headDim,
                long modelBytes) {
            return withGeometry(contextLength, numLayers, attentionLayers,
                    hiddenSize, numKvHeads, headDim, modelBytes, kvElementBytes);
        }

        private static Set<Integer> immutableTokenIds(Set<Integer> tokenIds) {
            if (tokenIds == null || tokenIds.isEmpty()) {
                return Collections.emptySet();
            }
            Set<Integer> valid = new LinkedHashSet<>();
            for (Integer tokenId : tokenIds) {
                if (tokenId != null && tokenId >= 0) {
                    valid.add(tokenId);
                }
            }
            return Collections.unmodifiableSet(valid);
        }

        public int getBosTokenId() {
            return bosTokenId;
        }

        public int getEosTokenId() {
            return eosTokenId;
        }

        public int getPadTokenId() {
            return padTokenId;
        }

        /**
         * Declared {@code add_bos_token} flag, or {@code null} when the source metadata does
         * not declare it.
         */
        public Boolean getAddBosToken() {
            return addBosToken;
        }

        public String getChatTemplate() {
            return chatTemplate;
        }

        public Set<Integer> getStopTokenIds() {
            return stopTokenIds;
        }

        public Set<Integer> getSpecialTokenIds() {
            return specialTokenIds;
        }

        public int getContextLength() {
            return contextLength;
        }

        public int getNumLayers() {
            return numLayers;
        }

        public int getAttentionLayers() {
            return attentionLayers;
        }

        public long getHiddenSize() {
            return hiddenSize;
        }

        public int getNumKvHeads() {
            return numKvHeads;
        }

        public int getHeadDim() {
            return headDim;
        }

        public long getModelBytes() {
            return modelBytes;
        }

        public int getKvElementBytes() {
            return kvElementBytes;
        }

        /** Exact sum of {@code kvHeads * headDim} across attention layers, or 0 when uniform. */
        public long getTotalKvChannels() {
            return totalKvChannels;
        }

        /** Optional pure-AUTO maxKvCacheLength cap (0 = uncapped). */
        public int getAutoMaxKvCap() {
            return autoMaxKvCap;
        }
    }

    /**
     * Extract the embedding weight table from a SameDiff model.
     *
     * <p>Prefers the declared token embedding identity. The legacy largest-matrix
     * heuristic is used only for graphs without an explicit token table; auxiliary
     * per-layer embeddings must never replace a declared [vocabSize, hiddenSize] table.</p>
     *
     * <p>Returns the model's own array, in the model's dtype, never a copy: callers must not close
     * it. {@link #decodeEmbeddingTable} converts it for the decode op.</p>
     *
     * @param model the SameDiff model (typically embed_tokens or a decoder with shared weights)
     * @return the embedding table, or null if not found
     */
    static INDArray extractEmbeddingTable(SameDiff model) {
        INDArray embeddingTable = null;
        for (String name : new String[]{"model.embed_tokens.weight", "token_embd.weight"}) {
            SDVariable declared = model.getVariable(name);
            if (declared == null) continue;
            INDArray array = declared.getArr();
            if ((declared.getVariableType() != VariableType.CONSTANT
                    && declared.getVariableType() != VariableType.VARIABLE)
                    || array == null || array.rank() != 2 || !array.dataType().isFPType()) {
                throw new IllegalArgumentException("Declared token embedding table is not a dense floating matrix: " + name);
            }
            embeddingTable = array;
            break;
        }
        boolean declaredTableFound = embeddingTable != null;
        for (SDVariable var : model.variables()) {
            if (declaredTableFound) break;
            if (var.getVariableType() == VariableType.CONSTANT || var.getVariableType() == VariableType.VARIABLE) {
                INDArray arr = var.getArr();
                if (arr != null && arr.rank() == 2) {
                    if (embeddingTable == null || arr.length() > embeddingTable.length()) {
                        embeddingTable = arr;
                    }
                }
            }
        }
        if (embeddingTable != null) {
            log.info("Extracted embedding table: shape={} dtype={}",
                    Arrays.toString(embeddingTable.shape()), embeddingTable.dataType());
        } else {
            log.warn("Could not extract embedding table from model");
        }
        return embeddingTable;
    }

    /**
     * The embedding table in FLOAT, which the autoregressive_decode op copies rows from into the
     * decoder's FLOAT embeddings. A table the optimizer stored in HALF or BFLOAT16 is copied, and
     * the caller owns that copy (it differs from {@code modelTable}); a FLOAT table is returned
     * as is.
     */
    static INDArray decodeEmbeddingTable(INDArray modelTable) {
        if (modelTable == null
                || (modelTable.dataType() != DataType.HALF && modelTable.dataType() != DataType.BFLOAT16)) {
            return modelTable;
        }
        log.info("Embedding table is {} — copying to FLOAT for the decode op", modelTable.dataType());
        return modelTable.castTo(DataType.FLOAT);
    }

    /**
     * Detect the hidden size from a model's embedding table or variable shapes.
     *
     * @param model the SameDiff model
     * @return detected hidden size, or 0 if unable to detect
     */
    private static long detectHiddenSize(SameDiff model) {
        INDArray embedTable = extractEmbeddingTable(model);
        return detectHiddenSize(model, embedTable);
    }

    /**
     * Detect the hidden size from a pre-extracted embedding table.
     */
    private static long detectHiddenSize(SameDiff model, INDArray embedTable) {
        if (embedTable != null && embedTable.rank() == 2) {
            // Embedding table shape: [vocabSize, hiddenSize]
            return embedTable.shape()[1];
        }

        // Fallback: search for output variables with 3D shape [batch, seq, hidden]
        for (String outputName : model.outputs()) {
            SDVariable var = model.getVariable(outputName);
            if (var != null && var.getShape() != null && var.getShape().length == 3) {
                long candidate = var.getShape()[2];
                if (candidate > 0) {
                    log.info("Detected hidden size {} from output variable '{}'", candidate, outputName);
                    return candidate;
                }
            }
        }

        log.warn("Could not auto-detect hidden size from model");
        return 0;
    }
}
