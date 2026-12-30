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

package org.nd4j.autodiff.samediff.optimize;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.debug.OptimizationDebugger;
import org.nd4j.autodiff.samediff.optimize.optimizations.*;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Merge;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Switch;

import java.util.*;
import java.util.stream.Collectors;

/**
 * Graph optimizer for SameDiff graphs.
 * Applies a series of optimization passes to reduce graph complexity and improve performance.
 *
 * @author Alex Black
 */
@Slf4j
public class GraphOptimizer {

    /**
     * Schema version for graph-optimizer rewrites that change the optimized graph structure.
     * Included in {@code SameDiffOptimizationCache}'s fingerprint so cached {@code .opt.sdz}
     * artifacts are regenerated whenever new Java-only optimization passes land.
     */
    // Non-compile-time-constant (String.valueOf) so downstream modules like samediff-vlm
    // read the live value from nd4j-api instead of inlining a stale literal at compile time.
    public static final String SCHEMA_VERSION = String.valueOf("graph-optimizer-v17-onnx-quant-native-inplace-topo-norm-const64m-pad-deconv-var-bias-layernorm-cast-elim-tanh-gelu-adain-packed-gdn-attn-norm");

    /**
     * Maximum number of optimization iterations. Can be overridden via system property.
     */
    private static final int MAX_ITERATIONS = Integer.getInteger(ND4JSystemProperties.OPTIMIZER_MAX_ITERATIONS, 3);

    /**
     * Whether to log each applied optimization. Can be disabled for performance.
     */
    private static final boolean LOG_APPLIED_OPTS = Boolean.getBoolean(ND4JSystemProperties.OPTIMIZER_LOG_APPLIED);

    /**
     * Comma-separated list of optimizer class simple names to skip.
     * E.g. -Dnd4j.optimizer.skip=NormalizationFusionOptimizations,QuantizationOptimizations
     */
    private static final Set<String> SKIP_OPTIMIZERS;
    static {
        String skipProp = System.getProperty(ND4JSystemProperties.OPTIMIZER_SKIP, "");
        SKIP_OPTIMIZERS = skipProp.isEmpty() ? new HashSet<>() :
                Arrays.stream(skipProp.split(",")).map(String::trim).collect(Collectors.toCollection(HashSet::new));
    }

    public static List<OptimizerSet> defaultOptimizations() {
        List<OptimizerSet> all = Arrays.<OptimizerSet>asList(
                new UnusedFunctionOptimizations(),
                new ConstantFunctionOptimizations(),
                new BroadcastEliminationOptimizations(), // Remove redundant broadcasts, double negation, canonicalize commutative ops
                new ReorderingOptimizations(),       // Reassociate constants, eliminate double transpose
                new AlgebraicOptimizations(),        // x+0->x, x*1->x, x*0->0, etc.
                new PeepholeOptimizations(),         // Idempotent ops, inverse pairs, negation propagation
                new ArithmeticChainOptimizations(),   // Fold chains: add(add(x,c1),c2)->add(x,c1+c2), same for mul
                new StrengthReductionOptimizations(), // pow(x,2)->square, div(x,c)->mul(x,1/c)
                new IdentityFunctionOptimizations(),
                new ConcatSplitOptimizations(),       // Flatten nested concat, eliminate concat-split pairs
                new SelectWhereOptimizations(),       // Simplify select/where with constant conditions
                new RedundancyEliminationOptimizations(), // Single-input concat, full-extent slice, identity gather
                new PadConvFusionOptimizations(),     // Fold symmetric constant-zero pad into conv1d/conv2d padding
                new ShapeFunctionOptimizations(),
                new CommonSubexpressionElimination(), // Deduplicate identical ops (same opName+inputs+args)
                new AttentionFusionOptimizations(),  // Fuse attention patterns (must run before horizontal fusion — HF replaces Q/K/V matmuls with fused+slice, breaking attention pattern matching)
                new HorizontalFusionOptimizations(), // Fuse parallel matmuls sharing same input
                new MatMulChainOptimizations(),      // Fold constant matmul chains, absorb transposes into matmul flags
                new ActivationFusionOptimizations(), // sigmoid(x)*x -> swish, SwiGLU detection (must run before rematerialization)
                new NormalizationFusionOptimizations(), // RMSNorm detection (must run before rematerialization)

                new RematerializationOptimizations(), // Duplicate cheap ops to shorten live ranges (runs after fusion to avoid breaking patterns)
                new LinearFusionOptimizations(),
                new QuantizationOptimizations(),     // Remove redundant casts, FP16 quantization
                new SerialMatmulLayoutOptimizations(), // CUDA: store SERIAL_FMA constant weights [K,N] (bit-identical)
                new UnusedFunctionOptimizations(),
                new CuDNNFunctionOptimizations()
        );
        if (SKIP_OPTIMIZERS.isEmpty()) {
            return all;
        }
        return all.stream()
                .peek(opt -> {
                    if (SKIP_OPTIMIZERS.contains(opt.getClass().getSimpleName())) {
                        log.info("Skipping optimizer: {}", opt.getClass().getSimpleName());
                    }
                })
                .filter(opt -> !SKIP_OPTIMIZERS.contains(opt.getClass().getSimpleName()))
                .collect(Collectors.toList());
    }

    /**
     * Default optimizations excluding precision-changing passes (FP16/BF16 quantization).
     * Use this in tests that compare original vs optimized output for numerical correctness,
     * since precision changes are expected to alter values.
     */
    public static List<OptimizerSet> defaultCorrectnessOptimizations() {
        List<OptimizerSet> all = defaultOptimizations();
        List<OptimizerSet> filtered = new ArrayList<>();
        for (OptimizerSet opt : all) {
            if (opt instanceof QuantizationOptimizations) {
                filtered.add(QuantizationOptimizations.precisionPreservingOptimizations());
            } else {
                filtered.add(opt);
            }
        }
        return filtered;
    }

    public static SameDiff optimize(SameDiff graph, String... requiredOutputs){
        return optimize(graph, Arrays.asList(requiredOutputs));
    }

    public static SameDiff optimize(SameDiff graph, List<String> requiredOutputs){
        return optimize(graph, requiredOutputs, defaultOptimizations());
    }

    public static SameDiff optimize(SameDiff graph, List<String> requiredOutputs, List<OptimizerSet> optimizations) {
        return optimize(graph, requiredOutputs, optimizations, null);
    }

    public static SameDiff optimize(SameDiff graph, List<String> requiredOutputs, List<OptimizerSet> optimizations, OptimizationDebugger debugger){
        return optimizeInternal(graph, requiredOutputs, optimizations, debugger, false);
    }

    /**
     * Optimize {@code graph} in place without cloning its weight buffers via {@link SameDiff#dup()}.
     *
     * <p>Use this when the caller owns {@code graph} exclusively and will discard the pre-optimization
     * structure immediately (e.g. model staging conversion or inference pipeline load). Avoiding
     * {@code dup()} keeps peak native memory near 1x model size instead of 2x, which is required
     * for large dense models (e.g. 30B+ BF16) on unified-memory / host-limited machines.</p>
     *
     * <p>Applies the exact same passes, guards, validation, and output preservation as
     * {@link #optimize(SameDiff, List, List, OptimizationDebugger)} and returns {@code graph}.</p>
     */
    public static SameDiff optimizeInPlace(SameDiff graph, String... requiredOutputs) {
        return optimizeInPlace(graph, Arrays.asList(requiredOutputs));
    }

    public static SameDiff optimizeInPlace(SameDiff graph, List<String> requiredOutputs) {
        return optimizeInPlace(graph, requiredOutputs, defaultOptimizations());
    }

    public static SameDiff optimizeInPlace(SameDiff graph, List<String> requiredOutputs, List<OptimizerSet> optimizations) {
        return optimizeInPlace(graph, requiredOutputs, optimizations, null);
    }

    public static SameDiff optimizeInPlace(SameDiff graph, List<String> requiredOutputs, List<OptimizerSet> optimizations, OptimizationDebugger debugger) {
        return optimizeInternal(graph, requiredOutputs, optimizations, debugger, true);
    }

    private static SameDiff optimizeInternal(SameDiff graph, List<String> requiredOutputs, List<OptimizerSet> optimizations, OptimizationDebugger debugger, boolean inPlace) {
        long startTime = System.currentTimeMillis();

        // Control-flow graphs (ifCond/loop Switch/Merge frames, e.g. ONNX If-merged
        // decoders) are OUTSIDE the optimizer passes' supported domain: rewrite and
        // flattening passes remove frame-internal variables (Concat *_flatN artifacts)
        // that Switch ops still reference, producing a graph that fails validation
        // with dozens of missing-variable errors. Until the passes are frame-aware,
        // be honest about the contract: return the graph unoptimized.
        for (SameDiffOp op : graph.getOps().values()) {
            if (op.getOp() instanceof Switch || op.getOp() instanceof Merge) {
                log.warn("Graph contains control-flow frames (op '{}' is {}): optimizer passes are "
                                + "not control-flow-aware and would corrupt Switch/Merge wiring — "
                                + "returning the graph UNOPTIMIZED.",
                        op.getName(), op.getOp().getClass().getSimpleName());
                return graph;
            }
        }

        // Runtime-quantized (packed ggml_qmatmul / mlx_affine_linear / modelopt_*_linear)
        // graphs must not go through matmul-rewriting passes or full-graph dup() (which
        // doubles peak RAM on 30B+ checkpoints and can rewrite matmul wiring around packed
        // weights). When optimizing in place, run packed-safe elementwise activation fusions
        // (ActivationFusionOptimizations: FuseGeGLUPattern, FuseSwiGLUPattern, etc.) which
        // never inspect or mutate packed linear ops or weight tensors, and skip DCE.
        // Parity testing can bypass this guard with -Dnd4j.optimizer.allowPackedGraphs=true.
        boolean allowPacked = Boolean.getBoolean("nd4j.optimizer.allowPackedGraphs");
        boolean hasPacked = false;
        String firstPackedOpName = null;
        String firstPackedOpType = null;
        if (!allowPacked) {
            for (SameDiffOp op : graph.getOps().values()) {
                if (op.getOp() != null && isRuntimeQuantizedPackedOp(graph, op)) {
                    hasPacked = true;
                    firstPackedOpName = op.getName();
                    firstPackedOpType = op.getOp().opName();
                    break;
                }
            }
        }
        if (hasPacked) {
            List<OptimizerSet> packedSafe = new ArrayList<>();
            if (inPlace && optimizations != null) {
                for (OptimizerSet set : optimizations) {
                    if (set instanceof ActivationFusionOptimizations
                            || set instanceof CommonSubexpressionElimination) {
                        packedSafe.add(set);
                    } else if (set instanceof AttentionFusionOptimizations
                            || set instanceof NormalizationFusionOptimizations
                            || set instanceof HorizontalFusionOptimizations
                            || set instanceof SerialMatmulLayoutOptimizations) {
                        OptimizerSet filtered = filterPackedSafeOptimizers(set);
                        if (filtered != null) {
                            packedSafe.add(filtered);
                        }
                    }
                }
            }
            if (packedSafe.isEmpty()) {
                log.warn("Graph contains runtime-quantized ops (op '{}' is {}): "
                                + "optimizer passes do not understand packed quantized weights and "
                                + "would corrupt matmul wiring — returning the graph UNOPTIMIZED.",
                        firstPackedOpName, firstPackedOpType);
                return graph;
            }
            log.info("Graph contains runtime-quantized ops (op '{}' is {}): "
                            + "running packed-safe in-place passes only ({}) without touching packed weights.",
                    firstPackedOpName, firstPackedOpType,
                    packedSafe.stream()
                            .map(s -> s instanceof PackedSafeOptimizerSet
                                    ? ((PackedSafeOptimizerSet) s).describe()
                                    : s.getClass().getSimpleName())
                            .collect(Collectors.joining(",")));
            optimizations = packedSafe;
        }

        // Snapshot pre-optimization counts and outputs before any in-place mutation.
        int totalVarsBefore = graph.getVariables().size();
        int opsBefore = graph.getOps().size();
        int constBefore = 0;
        int varBefore = 0;
        int arrBefore = 0;
        for (SDVariable v : graph.variables()) {
            switch (v.getVariableType()) {
                case VARIABLE: varBefore++; break;
                case CONSTANT: constBefore++; break;
                case ARRAY: arrBefore++; break;
                case PLACEHOLDER: break;
            }
        }
        List<String> originalOutputs = graph.outputs() != null ? new ArrayList<>(graph.outputs()) : Collections.emptyList();

        // Non-in-place callers keep their input graph intact via full dup() (shallowClone shares
        // DifferentialFunction objects which corrupts the original). In-place callers own the graph
        // exclusively and mutate it directly so peak native weight memory stays near 1x model size.
        SameDiff sd = inPlace ? graph : graph.dup();
        if (inPlace) {
            normalizeGraphTopologyInPlace(sd);
        }

        // dup() via SDNB round-trip may not preserve graph-level outputs.
        // Restore them so fusion optimizers can detect which variables are outputs.
        if (!inPlace && (sd.outputs() == null || sd.outputs().isEmpty()) && !originalOutputs.isEmpty()) {
            List<String> validOutputs = originalOutputs.stream()
                    .filter(sd::hasVariable)
                    .collect(Collectors.toList());
            if (!validOutputs.isEmpty()) {
                sd.setOutputs(validOutputs);
            }
        }

        // Register the caller's requiredOutputs as graph outputs. The removal guards
        // (OptimizationUtils.removeOp/removeVariable) and the passes' output-redirect
        // logic all key off sd.outputs() — without this, passes running on ad-hoc
        // graphs (where outputs() was never set) can eliminate the very variables the
        // caller asked to keep addressable.
        if (requiredOutputs != null && !requiredOutputs.isEmpty()) {
            List<String> merged = new ArrayList<>(sd.outputs());
            for (String r : requiredOutputs) {
                if (sd.hasVariable(r) && !merged.contains(r)) {
                    merged.add(r);
                }
            }
            sd.setOutputs(merged);
        }
        // Passes redirect outputs() entries in place (list.set(i, replacement)), so index
        // i of this snapshot records which surviving variable replaced each seeded output.
        List<String> outputSeedSnapshot = new ArrayList<>(sd.outputs());

        ArrayHolder cArr = sd.getConstantArrays();
        ArrayHolder vArr = sd.getVariablesArrays();

        OptimizationHelper h = new OptimizationHelper(sd, new OptimizationConfig(), inPlace);
        // Initialize fast HashMap caches for O(1) lookups instead of PatriciaTrie O(k)
        h.initializeCaches(sd);

        // Pre-collect all optimizers once to avoid repeated reflection calls
        List<Optimizer> allOptimizers = optimizations.stream()
                .flatMap(s -> s.getOptimizers().stream())
                .collect(Collectors.toList());

        // Pre-compute op type filters for each optimizer
        Map<Optimizer, Set<Class<? extends DifferentialFunction>>> optimizerFilters = new HashMap<>();
        allOptimizers.forEach(o -> {
            Set<Class<? extends DifferentialFunction>> applicableTypes = o.getApplicableOpTypes();
            if (applicableTypes != null && !applicableTypes.isEmpty()) {
                optimizerFilters.put(o, applicableTypes);
            }
        });

        log.debug("Running {} optimizers over {} ops ({} with type filters)",
                allOptimizers.size(), sd.getOps().size(), optimizerFilters.size());

        // Graph-level DCE: backward reachability sweep from required outputs.
        // Removes ops (and their ARRAY output variables) that cannot reach any output.
        // Placeholders, constants, and variables are never removed — only ARRAY vars
        // produced by unreachable ops.
        int dceRemoved = 0;
        if (!hasPacked && requiredOutputs != null && !requiredOutputs.isEmpty()) {
            Set<String> reachableOps = new HashSet<>();
            Set<String> reachableVars = new HashSet<>();
            // Seed BFS with union of requiredOutputs and sd.outputs() so that
            // KV cache outputs declared via sd.outputs() are never pruned even
            // when they are not explicitly listed in requiredOutputs.
            Set<String> allSeeds = new LinkedHashSet<>(requiredOutputs);
            if (sd.outputs() != null) allSeeds.addAll(sd.outputs());
            Deque<String> varQueue = new ArrayDeque<>(allSeeds);

            // Walk backward from outputs
            while (!varQueue.isEmpty()) {
                String varName = varQueue.poll();
                if (!reachableVars.add(varName)) continue;

                Variable v = sd.getVariables().get(varName);
                if (v == null) continue;

                String producerOp = v.getOutputOfOp();
                if (producerOp == null) continue; // placeholder/constant/variable — leaf
                if (!reachableOps.add(producerOp)) continue;

                SameDiffOp op = sd.getOps().get(producerOp);
                if (op == null) continue;

                // Enqueue all inputs of this op
                if (op.getInputsToOp() != null) {
                    varQueue.addAll(op.getInputsToOp());
                }
                // Also follow op-level control dependencies
                if (op.getControlDeps() != null) {
                    varQueue.addAll(op.getControlDeps());
                }
                // Also follow variable-level control dependencies
                if (op.getVarControlDeps() != null) {
                    varQueue.addAll(op.getVarControlDeps());
                }
            }

            // Collect unreachable ops
            List<String> opsToRemove = sd.getOps().keySet().stream()
                    .filter(opName -> !reachableOps.contains(opName))
                    .collect(Collectors.toList());

            // Remove unreachable ops and their ARRAY output variables
            for (String opName : opsToRemove) {
                SameDiffOp op = sd.getOps().get(opName);
                if (op == null) continue;

                // Remove output variables that are ARRAY type (produced by this op)
                if (op.getOutputsOfOp() != null) {
                    for (String outVar : op.getOutputsOfOp()) {
                        Variable v = sd.getVariables().get(outVar);
                        if (v != null && v.getVariable() != null
                                && v.getVariable().getVariableType() == VariableType.ARRAY) {
                            OptimizationUtils.removeVariable(sd, h, outVar);
                        }
                    }
                }
                OptimizationUtils.removeOp(sd, h, opName);
                dceRemoved++;
            }

            if (dceRemoved > 0) {
                log.info("DCE: removed {} unreachable ops (from {} total)", dceRemoved, dceRemoved + sd.getOps().size());
            }
        }

        int totalApplied = dceRemoved;
        int totalSkipped = 0;

        // Run multiple iterations - some optimizations enable others
        for (int iteration = 0; iteration < MAX_ITERATIONS; iteration++) {
            int appliedThisIteration = 0;

            for (Optimizer o : allOptimizers) {
                if (o instanceof UnusedFunctionOptimizations.RemoveUnusedConstants) {
                    // Graph-wide sweep: calling once per op is O(ops * vars) (~674M iterations on Kokoro).
                    boolean applied = o.checkAndApply(sd, h, null, cArr, vArr);
                    if (applied) {
                        appliedThisIteration++;
                        if (LOG_APPLIED_OPTS) {
                            log.info("Applied {} (graph-wide)", o.getClass().getSimpleName());
                        }
                    }
                    continue;
                }
                Set<Class<? extends DifferentialFunction>> filter = optimizerFilters.get(o);

                // Get current ops snapshot once per optimizer
                String[] opNames = sd.getOps().keySet().toArray(new String[0]);

                for (String opName : opNames) {
                    // Check if op still exists (may have been removed by previous optimization)
                    SameDiffOp op = sd.getOps().get(opName);
                    if (op == null)
                        continue;

                    // Fast path: skip ops that don't match the optimizer's type filter
                    if (filter != null) {
                        DifferentialFunction opFunc = op.getOp();
                        if (opFunc != null) {
                            boolean matches = false;
                            Class<?> opClass = opFunc.getClass();
                            for (Class<? extends DifferentialFunction> filterClass : filter) {
                                if (filterClass.isAssignableFrom(opClass)) {
                                    matches = true;
                                    break;
                                }
                            }
                            if (!matches) {
                                totalSkipped++;
                                continue;
                            }
                        }
                    }

                    if (debugger != null)
                        debugger.beforeOptimizationCheck(sd, op, o);

                    boolean applied = o.checkAndApply(sd, h, op, cArr, vArr);
                    if (applied) {
                        appliedThisIteration++;
                        if (LOG_APPLIED_OPTS) {
                            log.info("Applied {} to op {}", o.getClass().getSimpleName(), opName);
                        }
                    }

                    if (debugger != null)
                        debugger.afterOptimizationsCheck(sd, op, o, applied);
                }
            }

            totalApplied += appliedThisIteration;

            // Early exit if no optimizations were applied this iteration
            if (appliedThisIteration == 0) {
                log.debug("No optimizations applied in iteration {}, stopping early", iteration);
                break;
            }
        }

        log.debug("Skipped {} op checks due to type filtering", totalSkipped);

        // A pass may have replaced a required output with another variable (redirecting
        // the outputs() entry in place and removing the original). The caller's contract
        // is that requiredOutputs stay addressable by name — restore those names now.
        restoreRequiredOutputNames(sd, requiredOutputs, outputSeedSnapshot);

        long elapsed = System.currentTimeMillis() - startTime;

        // Count variable types for logging (before counts were snapshotted prior to mutation)
        int constAfter = 0;
        int varAfter = 0;
        int arrAfter = 0;

        for (SDVariable v : sd.variables()) {
            switch (v.getVariableType()) {
                case VARIABLE: varAfter++; break;
                case CONSTANT: constAfter++; break;
                case ARRAY: arrAfter++; break;
                case PLACEHOLDER: break;
            }
        }

        log.info("Optimization completed in {}ms, {} optimizations applied", elapsed, totalApplied);
        log.info("Total variables: {} before, {} after", totalVarsBefore, sd.getVariables().size());
        log.info("Constant variables: {} before, {} after", constBefore, constAfter);
        log.info("Array type variables: {} before, {} after", arrBefore, arrAfter);
        log.info("Variable type variables: {} before, {} after", varBefore, varAfter);
        log.info("Ops: {} before, {} after", opsBefore, sd.getOps().size());

        // Validate the optimized graph: every op's inputs must reference existing variables
        List<String> validationErrors = validateGraph(sd);
        if (!validationErrors.isEmpty()) {
            StringBuilder sb = new StringBuilder("Graph optimization produced " + validationErrors.size() + " validation errors:\n");
            for (String err : validationErrors) {
                log.error("  Validation error: {}", err);
                sb.append("  ").append(err).append("\n");
            }
            throw new IllegalStateException(sb.toString());
        }

        // Preserve outputs: fusion optimizers may have redirected output names
        // (e.g. lm_logits -> rms_norm_linear). Prefer sd.outputs() which reflects
        // those redirections, then validate against surviving variables.
        List<String> currentOutputs = sd.outputs();
        if (currentOutputs != null && !currentOutputs.isEmpty()) {
            // sd.outputs() was set during optimization — trust redirections from fusion ops
            List<String> surviving = filterSurvivingOutputs(sd, currentOutputs);
            if (!surviving.isEmpty()) {
                sd.setOutputs(surviving);
            }
        } else if (requiredOutputs != null && !requiredOutputs.isEmpty()) {
            List<String> surviving = filterSurvivingOutputs(sd, requiredOutputs);
            if (!surviving.isEmpty()) {
                sd.setOutputs(surviving);
            }
        } else if (!originalOutputs.isEmpty()) {
            List<String> surviving = filterSurvivingOutputs(sd, originalOutputs);
            if (!surviving.isEmpty()) {
                sd.setOutputs(surviving);
            }
        }

        // In-place mutation rewrote ops/variables on sd; invalidate any pre-existing sessions
        // or compiled plans bound to the pre-optimization topology.
        if (inPlace && (totalApplied > 0 || dceRemoved > 0)) {
            sd.clearDynamicShapePlanCache();
        }

        return sd;
    }

    /**
     * Normalize variable consumer/producer links and {@link DifferentialFunction#getOwnName()}
     * in-place so {@link #optimizeInPlace} sees the exact same clean graph topology that
     * {@link SameDiff#dup()} reconstructs during FlatBuffers deserialization — without cloning
     * any weight buffers.
     */
    private static void normalizeGraphTopologyInPlace(SameDiff sd) {
        Map<String, Variable> variables = sd.getVariables();
        Map<String, SameDiffOp> ops = sd.getOps();
        if (variables == null || ops == null) {
            return;
        }
        // Reset inputsForOp / controlDepsForOp and rebuild cleanly from live sd.ops entries.
        for (Variable v : variables.values()) {
            if (v == null) continue;
            if (v.getInputsForOp() != null && !v.getInputsForOp().isEmpty()) {
                v.setInputsForOp(new ArrayList<>());
            }
            if (v.getControlDepsForOp() != null && !v.getControlDepsForOp().isEmpty()) {
                v.setControlDepsForOp(new ArrayList<>());
            }
        }
        for (Map.Entry<String, SameDiffOp> entry : ops.entrySet()) {
            String opName = entry.getKey();
            SameDiffOp sdo = entry.getValue();
            if (opName == null || sdo == null) continue;
            if (!opName.equals(sdo.getName())) {
                sdo.setName(opName);
            }
            DifferentialFunction df = sdo.getOp();
            if (df != null && !opName.equals(df.getOwnName())) {
                df.setOwnName(opName);
            }
            List<String> inputs = sdo.getInputsToOp();
            if (inputs != null) {
                for (String inName : inputs) {
                    Variable inMeta = variables.get(inName);
                    if (inMeta != null) {
                        List<String> consumers = inMeta.getInputsForOp();
                        if (consumers == null) {
                            consumers = new ArrayList<>();
                            inMeta.setInputsForOp(consumers);
                        }
                        if (!consumers.contains(opName)) {
                            consumers.add(opName);
                        }
                    }
                }
            }
            List<String> controlDeps = sdo.getControlDeps();
            if (controlDeps != null) {
                for (String cdName : controlDeps) {
                    Variable cdMeta = variables.get(cdName);
                    if (cdMeta != null) {
                        List<String> cdConsumers = cdMeta.getControlDepsForOp();
                        if (cdConsumers == null) {
                            cdConsumers = new ArrayList<>();
                            cdMeta.setControlDepsForOp(cdConsumers);
                        }
                        if (!cdConsumers.contains(opName)) {
                            cdConsumers.add(opName);
                        }
                    }
                }
            }
            List<String> outputs = sdo.getOutputsOfOp();
            if (outputs != null) {
                for (String outName : outputs) {
                    Variable outMeta = variables.get(outName);
                    if (outMeta != null && outMeta.getOutputOfOp() == null) {
                        outMeta.setOutputOfOp(opName);
                    }
                }
            }
        }
    }

    /**
     * Restore required output names that optimization passes replaced with other variables.
     *
     * <p>Passes that fold an op away (e.g. {@code add(x, 0) -> x}) redirect the matching
     * {@code outputs()} entry in place and remove the original variable. This walks those
     * positional redirections and, for every required output that no longer exists, either
     * renames the replacement back to the requested name (internal ARRAY variables that were
     * not themselves outputs) or inserts an identity op (placeholders, constants, trainable
     * variables, or replacements that must keep their own name).</p>
     */
    private static void restoreRequiredOutputNames(SameDiff sd, List<String> requiredOutputs, List<String> seedSnapshot) {
        if (requiredOutputs == null || requiredOutputs.isEmpty()) {
            return;
        }
        List<String> current = sd.outputs();
        Set<String> required = new LinkedHashSet<>(requiredOutputs);
        for (String name : required) {
            if (sd.hasVariable(name)) {
                continue; // survived intact
            }
            int idx = seedSnapshot.indexOf(name);
            if (idx < 0) {
                continue; // never existed in the input graph — let the caller's request fail naturally
            }
            String replacement = null;
            if (current != null && current.size() == seedSnapshot.size() && idx < current.size()) {
                String cand = current.get(idx);
                if (!name.equals(cand) && sd.hasVariable(cand)) {
                    replacement = cand;
                }
            }
            if (replacement == null) {
                throw new IllegalStateException("Graph optimization eliminated required output '" + name
                        + "' without a traceable replacement — outputs before: " + seedSnapshot
                        + ", after: " + current);
            }
            SDVariable rv = sd.getVariable(replacement);
            if (rv.getVariableType() == VariableType.ARRAY && !seedSnapshot.contains(replacement)) {
                // Private intermediate: reclaim the requested name outright.
                sd.renameVariable(replacement, name);
                // renameVariable does not touch outputs(); update every entry that pointed
                // at the replacement so no output name dangles after the physical rename.
                for (int i = 0; i < current.size(); i++) {
                    if (current.get(i).equals(replacement)) {
                        current.set(i, name);
                    }
                }
            } else {
                // Replacement must keep its own name (placeholder/constant/variable, or it
                // is itself an output) — preserve the requested name via an identity view.
                sd.identity(name, rv);
                for (int i = 0; i < current.size(); i++) {
                    if (current.get(i).equals(replacement) && name.equals(seedSnapshot.get(i))) {
                        current.set(i, name);
                    }
                }
            }
            log.info("Restored required output '{}' eliminated during optimization (redirected to '{}')",
                    name, replacement);
        }
    }

    /**
     * Validate the optimized graph for structural integrity.
     * Checks that every op's input variables exist in the variables map.
     *
     * @return list of validation error messages (empty if valid)
     */
    private static List<String> validateGraph(SameDiff sd) {
        List<String> errors = new ArrayList<>();
        Map<String, Variable> vars = sd.getVariables();
        for (Map.Entry<String, SameDiffOp> entry : sd.getOps().entrySet()) {
            String opName = entry.getKey();
            SameDiffOp op = entry.getValue();
            List<String> inputs = op.getInputsToOp();
            if (inputs == null) continue;
            for (int i = 0; i < inputs.size(); i++) {
                String inputVar = inputs.get(i);
                if (!vars.containsKey(inputVar)) {
                    errors.add("Op '" + opName + "' input[" + i + "] references missing variable '" + inputVar + "'");
                }
            }
        }
        return errors;
    }

    /**
     * Filter a list of output variable names to only those that still exist in the graph.
     * Logs a debug message for each dropped output.
     */
    private static List<String> filterSurvivingOutputs(SameDiff sd, List<String> outputs) {
        return outputs.stream()
                .peek(name -> {
                    if (!sd.hasVariable(name)) {
                        log.debug("Output variable '{}' removed by optimization — dropping from output list", name);
                    }
                })
                .filter(sd::hasVariable)
                .collect(Collectors.toList());
    }

    /**
     * Creates a shallow clone of a SameDiff graph suitable for optimization.
     * This clones the graph structure (ops, variables, their connections) but SHARES
     * the underlying array data, which is the expensive part.
     *
     * This is much faster than SameDiff.dup() which serializes/deserializes
     * everything through FlatBuffers.
     *
     * @param original The original SameDiff graph
     * @return A shallow clone suitable for optimization
     */
    private static SameDiff shallowCloneForOptimization(SameDiff original) {
        long start = System.currentTimeMillis();

        SameDiff clone = SameDiff.create();

        // Share the array holders - these contain the actual heavy data
        // The arrays themselves are not modified during optimization, only the graph structure
        clone.setConstantArrays(original.getConstantArrays());
        clone.setVariablesArrays(original.getVariablesArrays());
        clone.setEagerArrays(original.getEagerArrays());

        // Clone variables map - need new Variable instances with copied lists
        // but the SDVariable references can be updated to point to the new SameDiff
        Map<String, Variable> originalVars = original.getVariables();
        for (Map.Entry<String, Variable> entry : originalVars.entrySet()) {
            Variable origVar = entry.getValue();

            // Create new SDVariable pointing to the clone
            SDVariable origSDVar = origVar.getVariable();
            SDVariable clonedSDVar = new SDVariable(
                    origSDVar.name(),
                    origSDVar.getVariableType(),
                    clone,
                    origSDVar.getShape(),
                    origSDVar.dataType()
            );

            // Create new Variable with copied lists
            Variable clonedVar = Variable.builder()
                    .name(origVar.getName())
                    .variable(clonedSDVar)
                    .inputsForOp(origVar.getInputsForOp() != null ? new ArrayList<>(origVar.getInputsForOp()) : null)
                    .controlDepsForOp(origVar.getControlDepsForOp() != null ? new ArrayList<>(origVar.getControlDepsForOp()) : null)
                    .controlDepsForVar(origVar.getControlDepsForVar() != null ? new ArrayList<>(origVar.getControlDepsForVar()) : null)
                    .outputOfOp(origVar.getOutputOfOp())
                    .controlDeps(origVar.getControlDeps() != null ? new ArrayList<>(origVar.getControlDeps()) : null)
                    .build();

            clone.getVariables().put(entry.getKey(), clonedVar);
        }

        // Clone ops map - need new SameDiffOp instances with copied lists
        Map<String, SameDiffOp> originalOps = original.getOps();
        for (Map.Entry<String, SameDiffOp> entry : originalOps.entrySet()) {
            SameDiffOp origOp = entry.getValue();

            // Clone the DifferentialFunction and set the new SameDiff reference
            // The op itself is lightweight - it's just metadata about the operation
            SameDiffOp clonedOp = SameDiffOp.builder()
                    .name(origOp.getName())
                    .op(origOp.getOp())  // Share the op - it contains no arrays
                    .inputsToOp(origOp.getInputsToOp() != null ? new ArrayList<>(origOp.getInputsToOp()) : null)
                    .outputsOfOp(origOp.getOutputsOfOp() != null ? new ArrayList<>(origOp.getOutputsOfOp()) : null)
                    .controlDeps(origOp.getControlDeps() != null ? new ArrayList<>(origOp.getControlDeps()) : null)
                    .varControlDeps(origOp.getVarControlDeps() != null ? new ArrayList<>(origOp.getVarControlDeps()) : null)
                    .controlDepFor(origOp.getControlDepFor() != null ? new ArrayList<>(origOp.getControlDepFor()) : null)
                    .build();

            // Update the op's SameDiff reference
            if (clonedOp.getOp() != null) {
                clonedOp.getOp().setSameDiff(clone);
            }

            clone.getOps().put(entry.getKey(), clonedOp);
        }

        // Copy loss variables
        for (String lossVar : original.getLossVariables()) {
            clone.addLossVariable(lossVar);
        }

        // Copy outputs if set
        if (original.outputs() != null) {
            clone.setOutputs(new ArrayList<>(original.outputs()));
        }

        long elapsed = System.currentTimeMillis() - start;
        log.debug("Shallow clone created in {}ms ({} vars, {} ops)",
                elapsed, clone.getVariables().size(), clone.getOps().size());

        return clone;
    }

    private static boolean isRuntimeQuantizedPackedOp(SameDiff graph, SameDiffOp op) {
        String opName = op.getOp().opName();
        if ("ggml_qmatmul".equals(opName)
                || "mlx_affine_linear".equals(opName)
                || "modelopt_nvfp4_linear".equals(opName)
                || "modelopt_fp8_linear".equals(opName)) {
            return true;
        }
        if ("moe_indexed_ffn".equals(opName)) {
            List<String> inputs = op.getInputsToOp();
            if (inputs != null) {
                for (int i = 1; i <= 2 && i < inputs.size(); i++) {
                    String inName = inputs.get(i);
                    SDVariable v = graph.getVariable(inName);
                    if (v != null && v.dataType() == DataType.UINT8) {
                        return true;
                    }
                    INDArray arr = graph.getArrForVarName(inName);
                    if (arr != null && arr.dataType() == DataType.UINT8) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /**
     * Pure non-matmul fusion optimizers that never inspect, rewrite, or touch packed
     * quantized linear ops or weight tensors, making them safe to run in place on
     * runtime-quantized (GGUF / ModelOpt NVFP4+FP8 / MLX) graphs.
     */
    private static boolean isPackedSafeOptimizer(Optimizer opt) {
        return opt instanceof AttentionFusionOptimizations.FuseGatedDeltaRuleGates
                || opt instanceof AttentionFusionOptimizations.FuseGatedDeltaRuleQkNorm
                || opt instanceof AttentionFusionOptimizations.FuseCausalConv1dOutputCast
                || opt instanceof AttentionFusionOptimizations.FuseAttentionOutputGate
                || opt instanceof NormalizationFusionOptimizations.FuseDuplicateSkipAdd
                || opt instanceof NormalizationFusionOptimizations.FuseAddRmsNorm
                || opt instanceof NormalizationFusionOptimizations.FuseRmsNormGated
                || opt instanceof HorizontalFusionOptimizations.FuseParallelMatmuls
                || opt instanceof SerialMatmulLayoutOptimizations.TransposedConstantWeightToKn;
    }

    private static OptimizerSet filterPackedSafeOptimizers(OptimizerSet set) {
        List<Optimizer> allowed = new ArrayList<>();
        for (Optimizer opt : set.getOptimizers()) {
            if (isPackedSafeOptimizer(opt)) {
                allowed.add(opt);
            }
        }
        if (allowed.isEmpty()) {
            return null;
        }
        return new PackedSafeOptimizerSet(set.getClass().getSimpleName(), allowed);
    }

    private static final class PackedSafeOptimizerSet implements OptimizerSet {
        private final String sourceName;
        private final List<Optimizer> optimizers;

        private PackedSafeOptimizerSet(String sourceName, List<Optimizer> optimizers) {
            this.sourceName = sourceName;
            this.optimizers = Collections.unmodifiableList(optimizers);
        }

        @Override
        public List<Optimizer> getOptimizers() {
            return optimizers;
        }

        private String describe() {
            return sourceName + "[" + optimizers.stream()
                    .map(o -> o.getClass().getSimpleName())
                    .collect(Collectors.joining("+")) + "]";
        }
    }

}
