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

package org.nd4j.linalg.api.ops.contract;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.BaseOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.shade.jackson.databind.JsonNode;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Data-driven SameDiff subgraph pattern-rewrite and fusion engine (JSON schemaVersion 2 {@code rewrites[]}).
 *
 * <p>Allows post-release packs to fuse unfused op chains (for example {@code x * sigmoid(x) -> silu},
 * {@code mul -> add -> fused_fma}, or {@code conv1d -> leakyrelu -> custom_fused_op}) directly in the
 * SameDiff DAG before DSP compilation — without modifying model importers, {@code SameDiff}, or native code.
 *
 * <p>Safety invariants:
 * <ul>
 *   <li>Internal matched nodes (non-root) must have zero consumers outside the matched subgraph and must
 *       not be in the caller's {@code protectedOutputs} set.</li>
 *   <li>Repeated external placeholders (e.g. {@code "$x"} used twice in {@code x * sigmoid(x)}) require
 *       exact variable-identity equality.</li>
 *   <li>The replacement {@link DynamicCustomOp} preserves the exact output variable name of the matched
 *       root node, so downstream consumers and caller output maps continue working transparently.</li>
 *   <li>O(1) volatile check {@link #hasActiveRewrites()} ensures zero overhead when no rewrite packs are loaded.</li>
 * </ul>
 */
@Slf4j
public final class KernelSpecGraphRewriter {

    private static final int MAX_FIXPOINT_PASSES = 8;

    private static final Object LOCK = new Object();
    private static final List<RewriteRule> RULES = new ArrayList<>();
    private static volatile boolean HAS_ACTIVE_REWRITES = false;

    /** One node inside a subgraph match pattern. */
    @Getter
    public static final class PatternNode {
        private final String varName;
        private final List<String> ops;
        private final List<String> inputs;

        public PatternNode(String varName, List<String> ops, List<String> inputs) {
            this.varName = varName;
            this.ops = Collections.unmodifiableList(new ArrayList<>(ops));
            this.inputs = Collections.unmodifiableList(new ArrayList<>(inputs));
        }

        boolean matchesOpName(String actualOpName) {
            if (actualOpName == null) {
                return false;
            }
            String lower = actualOpName.toLowerCase(Locale.ROOT);
            for (String candidate : ops) {
                if ("*".equals(candidate) || candidate.equals(lower)) {
                    return true;
                }
            }
            return false;
        }
    }

    /** Optional arg expression: either a literal value or extracted from a matched pattern node. */
    @Getter
    public static final class ArgSpec {
        private final boolean fromNode;
        private final String nodeVar;
        private final int argIndex;
        private final double doubleDefault;
        private final long longDefault;
        private final boolean boolDefault;

        public static ArgSpec literalDouble(double v) {
            return new ArgSpec(false, "", -1, v, 0L, false);
        }

        public static ArgSpec literalLong(long v) {
            return new ArgSpec(false, "", -1, 0.0, v, false);
        }

        public static ArgSpec literalBool(boolean v) {
            return new ArgSpec(false, "", -1, 0.0, 0L, v);
        }

        public static ArgSpec captureFromNode(String nodeVar, int argIndex,
                                              double dDef, long lDef, boolean bDef) {
            return new ArgSpec(true, nodeVar, argIndex, dDef, lDef, bDef);
        }

        private ArgSpec(boolean fromNode, String nodeVar, int argIndex,
                        double doubleDefault, long longDefault, boolean boolDefault) {
            this.fromNode = fromNode;
            this.nodeVar = nodeVar;
            this.argIndex = argIndex;
            this.doubleDefault = doubleDefault;
            this.longDefault = longDefault;
            this.boolDefault = boolDefault;
        }
    }

    /** Validated subgraph rewrite rule belonging to a side-loaded bundle. */
    @Getter
    public static final class RewriteRule {
        private final String id;
        private final String bundleId;
        private final int priority;
        private final String backend;
        private final Set<String> dtypes;
        private final Map<String, PatternNode> nodes;
        private final String rootVar;
        private final String replaceOp;
        private final List<String> replaceInputs;
        private final List<ArgSpec> replaceTArgs;
        private final List<ArgSpec> replaceIArgs;
        private final List<ArgSpec> replaceBArgs;

        public RewriteRule(String id, String bundleId, int priority, String backend, Set<String> dtypes,
                           Map<String, PatternNode> nodes, String rootVar, String replaceOp,
                           List<String> replaceInputs, List<ArgSpec> replaceTArgs,
                           List<ArgSpec> replaceIArgs, List<ArgSpec> replaceBArgs) {
            this.id = id;
            this.bundleId = bundleId;
            this.priority = priority;
            this.backend = backend == null || backend.isEmpty() ? "*" : backend.toLowerCase(Locale.ROOT);
            this.dtypes = Collections.unmodifiableSet(new LinkedHashSet<>(dtypes));
            this.nodes = Collections.unmodifiableMap(new LinkedHashMap<>(nodes));
            this.rootVar = rootVar;
            this.replaceOp = replaceOp;
            this.replaceInputs = Collections.unmodifiableList(new ArrayList<>(replaceInputs));
            this.replaceTArgs = Collections.unmodifiableList(new ArrayList<>(replaceTArgs));
            this.replaceIArgs = Collections.unmodifiableList(new ArrayList<>(replaceIArgs));
            this.replaceBArgs = Collections.unmodifiableList(new ArrayList<>(replaceBArgs));
        }
    }

    /** Audit summary returned by {@link #apply(SameDiff, Collection)}. */
    @Getter
    public static final class RewriteReport {
        private final int appliedCount;
        private final List<String> appliedRuleIds;
        private final List<String> fusedOpNames;

        public RewriteReport(int appliedCount, List<String> appliedRuleIds, List<String> fusedOpNames) {
            this.appliedCount = appliedCount;
            this.appliedRuleIds = Collections.unmodifiableList(new ArrayList<>(appliedRuleIds));
            this.fusedOpNames = Collections.unmodifiableList(new ArrayList<>(fusedOpNames));
        }
    }

    private KernelSpecGraphRewriter() {
    }

    /** Lock-free O(1) check used on SameDiff inference hot paths. */
    public static boolean hasActiveRewrites() {
        return HAS_ACTIVE_REWRITES;
    }

    /** Parses and validates a JSON {@code "rewrites"} array for {@code bundleId}. */
    public static List<RewriteRule> parseRules(JsonNode rewritesNode, String bundleId) {
        if (rewritesNode == null || rewritesNode.isNull()) {
            return Collections.emptyList();
        }
        if (!rewritesNode.isArray()) {
            throw new IllegalArgumentException("bundle '" + bundleId + "' field 'rewrites' must be an array");
        }
        List<RewriteRule> parsed = new ArrayList<>(rewritesNode.size());
        for (int i = 0; i < rewritesNode.size(); i++) {
            parsed.add(parseSingleRule(rewritesNode.get(i), bundleId, i));
        }
        return parsed;
    }

    /** Atomically registers all rewrite rules belonging to {@code bundleId}. */
    public static void registerBundle(String bundleId, List<RewriteRule> rules) {
        if (rules == null || rules.isEmpty()) {
            return;
        }
        synchronized (LOCK) {
            RULES.removeIf(r -> r.getBundleId().equals(bundleId));
            RULES.addAll(rules);
            RULES.sort(Comparator.comparingInt(RewriteRule::getPriority).reversed()
                    .thenComparing(RewriteRule::getId));
            HAS_ACTIVE_REWRITES = !RULES.isEmpty();
        }
    }

    /** Unregisters all rewrite rules belonging to {@code bundleId}. */
    public static boolean unregisterBundle(String bundleId) {
        synchronized (LOCK) {
            boolean removed = RULES.removeIf(r -> r.getBundleId().equals(bundleId));
            HAS_ACTIVE_REWRITES = !RULES.isEmpty();
            return removed;
        }
    }

    /** Clears all registered rewrite rules. */
    public static void reset() {
        synchronized (LOCK) {
            RULES.clear();
            HAS_ACTIVE_REWRITES = false;
        }
    }

    /** Human-readable diagnostic summary of active rewrite rules. */
    public static String describe() {
        synchronized (LOCK) {
            if (RULES.isEmpty()) {
                return "rewrites=0";
            }
            StringBuilder sb = new StringBuilder();
            sb.append("rewrites=").append(RULES.size()).append(" [");
            for (int i = 0; i < RULES.size(); i++) {
                if (i > 0) {
                    sb.append("; ");
                }
                RewriteRule r = RULES.get(i);
                sb.append(r.getId()).append("(bundle=").append(r.getBundleId())
                        .append(", replace=").append(r.getReplaceOp()).append(")");
            }
            sb.append("]");
            return sb.toString();
        }
    }

    /** Applies all active compatible rewrite rules to {@code sd}. */
    public static RewriteReport apply(SameDiff sd) {
        return apply(sd, Collections.emptySet());
    }

    /**
     * Applies all active compatible rewrite rules to {@code sd} in-place until fixpoint,
     * never eliding any variable listed in {@code protectedOutputs}.
     */
    public static RewriteReport apply(SameDiff sd, Collection<String> protectedOutputs) {
        if (sd == null || !HAS_ACTIVE_REWRITES) {
            return new RewriteReport(0, Collections.emptyList(), Collections.emptyList());
        }
        List<RewriteRule> snapshot;
        synchronized (LOCK) {
            if (RULES.isEmpty()) {
                return new RewriteReport(0, Collections.emptyList(), Collections.emptyList());
            }
            snapshot = new ArrayList<>(RULES);
        }

        String activeBackend = KernelSpecSideLoader.detectCanonicalBackend();
        Set<String> protectedSet = protectedOutputs == null
                ? Collections.emptySet()
                : new HashSet<>(protectedOutputs);

        List<String> appliedIds = new ArrayList<>();
        List<String> fusedNames = new ArrayList<>();
        int totalApplied = 0;

        for (int pass = 0; pass < MAX_FIXPOINT_PASSES; pass++) {
            boolean changedThisPass = false;
            for (RewriteRule rule : snapshot) {
                if (!backendMatches(rule.getBackend(), activeBackend)) {
                    continue;
                }
                while (true) {
                    MatchBinding binding = findNextMatch(sd, rule, protectedSet);
                    if (binding == null) {
                        break;
                    }
                    String fusedName = commitRewrite(sd, rule, binding);
                    appliedIds.add(rule.getId());
                    fusedNames.add(fusedName);
                    totalApplied++;
                    changedThisPass = true;
                }
            }
            if (!changedThisPass) {
                break;
            }
        }

        if (totalApplied > 0) {
            sd.invalidateAllPlanCaches();
            log.debug("KernelSpecGraphRewriter applied {} rewrite(s): {}", totalApplied, appliedIds);
        }
        return new RewriteReport(totalApplied, appliedIds, fusedNames);
    }

    private static final class MatchBinding {
        final Map<String, SameDiffOp> patternOps = new LinkedHashMap<>();
        final Map<String, String> patternOutVars = new LinkedHashMap<>();
        final Map<String, String> externalVars = new LinkedHashMap<>();
    }

    private static MatchBinding findNextMatch(SameDiff sd, RewriteRule rule, Set<String> protectedOutputs) {
        PatternNode rootPattern = rule.getNodes().get(rule.getRootVar());
        if (rootPattern == null) {
            return null;
        }
        Map<String, SameDiffOp> ops = sd.getOps();
        // Iterate snapshot of op names in deterministic order
        List<String> opNames = new ArrayList<>(ops.keySet());
        for (String opName : opNames) {
            SameDiffOp candidateRoot = ops.get(opName);
            if (candidateRoot == null || candidateRoot.getOp() == null) {
                continue;
            }
            if (!rootPattern.matchesOpName(candidateRoot.getOp().opName())) {
                continue;
            }
            if (candidateRoot.getOutputsOfOp() == null || candidateRoot.getOutputsOfOp().size() != 1) {
                continue;
            }
            if (hasControlDeps(candidateRoot)) {
                continue;
            }
            MatchBinding binding = new MatchBinding();
            if (!matchNodeRecursive(sd, rule, rule.getRootVar(), candidateRoot, binding)) {
                continue;
            }
            if (!validateMatchSafety(sd, rule, binding, protectedOutputs)) {
                continue;
            }
            return binding;
        }
        return null;
    }

    private static boolean matchNodeRecursive(SameDiff sd,
                                              RewriteRule rule,
                                              String patVar,
                                              SameDiffOp actualOp,
                                              MatchBinding binding) {
        PatternNode pNode = rule.getNodes().get(patVar);
        if (pNode == null || actualOp == null || actualOp.getOp() == null) {
            return false;
        }
        if (!pNode.matchesOpName(actualOp.getOp().opName())) {
            return false;
        }
        if (hasControlDeps(actualOp)) {
            return false;
        }
        List<String> outs = actualOp.getOutputsOfOp();
        if (outs == null || outs.size() != 1) {
            return false;
        }
        List<String> ins = actualOp.getInputsToOp();
        if (ins == null || ins.size() != pNode.getInputs().size()) {
            return false;
        }

        // Check consistency if this pattern node was already bound via another DAG edge
        SameDiffOp existing = binding.patternOps.get(patVar);
        if (existing != null) {
            return existing == actualOp;
        }
        binding.patternOps.put(patVar, actualOp);
        binding.patternOutVars.put(patVar, outs.get(0));

        for (int i = 0; i < pNode.getInputs().size(); i++) {
            String patIn = pNode.getInputs().get(i);
            String actualInVar = ins.get(i);
            if (actualInVar == null || !sd.getVariables().containsKey(actualInVar)) {
                return false;
            }
            if (patIn.startsWith("$")) {
                String prev = binding.externalVars.get(patIn);
                if (prev != null) {
                    if (!prev.equals(actualInVar)) {
                        return false;
                    }
                } else {
                    binding.externalVars.put(patIn, actualInVar);
                }
            } else {
                Variable vMeta = sd.getVariables().get(actualInVar);
                if (vMeta == null || vMeta.getOutputOfOp() == null) {
                    return false;
                }
                SameDiffOp producer = sd.getOps().get(vMeta.getOutputOfOp());
                if (producer == null) {
                    return false;
                }
                if (!matchNodeRecursive(sd, rule, patIn, producer, binding)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean validateMatchSafety(SameDiff sd,
                                               RewriteRule rule,
                                               MatchBinding binding,
                                               Set<String> protectedOutputs) {
        // Ensure distinct pattern nodes matched distinct actual ops
        Set<String> matchedOpNames = new HashSet<>();
        for (SameDiffOp op : binding.patternOps.values()) {
            if (!matchedOpNames.add(op.getName())) {
                return false;
            }
        }

        // Check dtype filter on root output and bound external inputs
        if (!rule.getDtypes().isEmpty()) {
            String rootOut = binding.patternOutVars.get(rule.getRootVar());
            Variable rootVar = sd.getVariables().get(rootOut);
            DataType dt = rootVar != null && rootVar.getVariable() != null ? rootVar.getVariable().dataType() : null;
            if (dt == null || !rule.getDtypes().contains(canonicalDtype(dt.name()))) {
                return false;
            }
        }

        // Every internal (non-root) matched node's output variable must have zero consumers outside the matched subgraph
        // and must not be in protectedOutputs.
        for (Map.Entry<String, String> entry : binding.patternOutVars.entrySet()) {
            String patVar = entry.getKey();
            if (patVar.equals(rule.getRootVar())) {
                continue;
            }
            String varName = entry.getValue();
            if (protectedOutputs.contains(varName)) {
                return false;
            }
            Variable vMeta = sd.getVariables().get(varName);
            if (vMeta == null) {
                return false;
            }
            if (vMeta.getControlDeps() != null && !vMeta.getControlDeps().isEmpty()) {
                return false;
            }
            if (vMeta.getControlDepsForOp() != null && !vMeta.getControlDepsForOp().isEmpty()) {
                return false;
            }
            if (vMeta.getControlDepsForVar() != null && !vMeta.getControlDepsForVar().isEmpty()) {
                return false;
            }
            List<String> consumers = vMeta.getInputsForOp();
            if (consumers != null) {
                for (String consumerOp : consumers) {
                    if (!matchedOpNames.contains(consumerOp)) {
                        return false;
                    }
                }
            }
        }

        // Verify all replacement inputs are bound
        for (String reqIn : rule.getReplaceInputs()) {
            if (!binding.externalVars.containsKey(reqIn)) {
                return false;
            }
        }
        return true;
    }

    private static String commitRewrite(SameDiff sd, RewriteRule rule, MatchBinding binding) {
        String rootOutVarName = binding.patternOutVars.get(rule.getRootVar());
        Variable rootVarMeta = sd.getVariables().get(rootOutVarName);

        SDVariable[] repInputs = new SDVariable[rule.getReplaceInputs().size()];
        for (int i = 0; i < rule.getReplaceInputs().size(); i++) {
            String varName = binding.externalVars.get(rule.getReplaceInputs().get(i));
            repInputs[i] = sd.getVariables().get(varName).getVariable();
        }

        double[] tArgs = resolveDoubleArgs(rule.getReplaceTArgs(), binding);
        long[] iArgs = resolveLongArgs(rule.getReplaceIArgs(), binding);
        boolean[] bArgs = resolveBoolArgs(rule.getReplaceBArgs(), binding);

        // Construct DynamicCustomOp directly attached to SameDiff; this registers it in sd.getOps()
        // and updates inputsForOp on every replacement input variable.
        DynamicCustomOp repOp = new DynamicCustomOp(rule.getReplaceOp(), sd, repInputs);
        if (tArgs.length > 0) {
            repOp.addTArgument(tArgs);
        }
        if (iArgs.length > 0) {
            repOp.addIArgument(iArgs);
        }
        if (bArgs.length > 0) {
            repOp.addBArgument(bArgs);
        }
        String newOpName = repOp.getOwnName();
        SameDiffOp newSdOp = sd.getOps().get(newOpName);
        newSdOp.setOutputsOfOp(new ArrayList<>(Collections.singletonList(rootOutVarName)));
        rootVarMeta.setOutputOfOp(newOpName);

        // Detach and remove every replaced op (root + internal) from sd.getOps()
        Set<String> removedOpNames = new HashSet<>();
        for (SameDiffOp oldOp : binding.patternOps.values()) {
            removedOpNames.add(oldOp.getName());
        }
        for (SameDiffOp oldOp : binding.patternOps.values()) {
            List<String> oldIns = oldOp.getInputsToOp();
            if (oldIns != null) {
                for (String inVar : oldIns) {
                    Variable v = sd.getVariables().get(inVar);
                    if (v != null && v.getInputsForOp() != null) {
                        v.getInputsForOp().remove(oldOp.getName());
                    }
                }
            }
            sd.getOps().remove(oldOp.getName());
        }

        // Remove dead internal intermediate variables
        for (Map.Entry<String, String> entry : binding.patternOutVars.entrySet()) {
            if (entry.getKey().equals(rule.getRootVar())) {
                continue;
            }
            String deadVar = entry.getValue();
            Variable v = sd.getVariables().get(deadVar);
            if (v != null && (v.getInputsForOp() == null || v.getInputsForOp().isEmpty())) {
                sd.getVariables().remove(deadVar);
            }
        }
        return newOpName;
    }

    private static double[] resolveDoubleArgs(List<ArgSpec> specs, MatchBinding binding) {
        if (specs.isEmpty()) {
            return new double[0];
        }
        double[] out = new double[specs.size()];
        for (int i = 0; i < specs.size(); i++) {
            ArgSpec s = specs.get(i);
            if (!s.isFromNode()) {
                out[i] = s.getDoubleDefault();
            } else {
                out[i] = extractDoubleArg(binding.patternOps.get(s.getNodeVar()), s.getArgIndex(), s.getDoubleDefault());
            }
        }
        return out;
    }

    private static long[] resolveLongArgs(List<ArgSpec> specs, MatchBinding binding) {
        if (specs.isEmpty()) {
            return new long[0];
        }
        long[] out = new long[specs.size()];
        for (int i = 0; i < specs.size(); i++) {
            ArgSpec s = specs.get(i);
            if (!s.isFromNode()) {
                out[i] = s.getLongDefault();
            } else {
                out[i] = extractLongArg(binding.patternOps.get(s.getNodeVar()), s.getArgIndex(), s.getLongDefault());
            }
        }
        return out;
    }

    private static boolean[] resolveBoolArgs(List<ArgSpec> specs, MatchBinding binding) {
        if (specs.isEmpty()) {
            return new boolean[0];
        }
        boolean[] out = new boolean[specs.size()];
        for (int i = 0; i < specs.size(); i++) {
            ArgSpec s = specs.get(i);
            if (!s.isFromNode()) {
                out[i] = s.isBoolDefault();
            } else {
                out[i] = extractBoolArg(binding.patternOps.get(s.getNodeVar()), s.getArgIndex(), s.isBoolDefault());
            }
        }
        return out;
    }

    private static double extractDoubleArg(SameDiffOp op, int idx, double defVal) {
        if (op == null || op.getOp() == null || idx < 0) {
            return defVal;
        }
        DifferentialFunction df = op.getOp();
        if (df instanceof DynamicCustomOp) {
            double[] t = ((DynamicCustomOp) df).tArgs();
            if (t != null && idx < t.length) {
                return t[idx];
            }
        }
        if (df instanceof BaseOp) {
            Object[] extras = ((BaseOp) df).extraArgs();
            if (extras != null && idx < extras.length && extras[idx] instanceof Number) {
                return ((Number) extras[idx]).doubleValue();
            }
        }
        return defVal;
    }

    private static long extractLongArg(SameDiffOp op, int idx, long defVal) {
        if (op == null || op.getOp() == null || idx < 0) {
            return defVal;
        }
        DifferentialFunction df = op.getOp();
        if (df instanceof DynamicCustomOp) {
            long[] ia = ((DynamicCustomOp) df).iArgs();
            if (ia != null && idx < ia.length) {
                return ia[idx];
            }
        }
        return defVal;
    }

    private static boolean extractBoolArg(SameDiffOp op, int idx, boolean defVal) {
        if (op == null || op.getOp() == null || idx < 0) {
            return defVal;
        }
        DifferentialFunction df = op.getOp();
        if (df instanceof DynamicCustomOp) {
            boolean[] ba = ((DynamicCustomOp) df).bArgs();
            if (ba != null && idx < ba.length) {
                return ba[idx];
            }
        }
        return defVal;
    }

    private static boolean hasControlDeps(SameDiffOp op) {
        return (op.getControlDeps() != null && !op.getControlDeps().isEmpty())
                || (op.getVarControlDeps() != null && !op.getVarControlDeps().isEmpty())
                || (op.getControlDepFor() != null && !op.getControlDepFor().isEmpty());
    }

    private static boolean backendMatches(String ruleBackend, String activeBackend) {
        if (ruleBackend == null || ruleBackend.isEmpty() || "*".equals(ruleBackend) || "any".equals(ruleBackend)) {
            return true;
        }
        if (activeBackend == null || activeBackend.isEmpty()) {
            return true;
        }
        return ruleBackend.equalsIgnoreCase(activeBackend);
    }

    private static RewriteRule parseSingleRule(JsonNode node, String bundleId, int idx) {
        String ctx = "rewrites[" + idx + "]";
        if (node == null || !node.isObject()) {
            throw new IllegalArgumentException(ctx + " must be a JSON object");
        }
        String id = node.hasNonNull("id") ? node.get("id").asText().trim() : "";
        if (id.isEmpty()) {
            id = bundleId + ":rewrite[" + idx + "]";
        }
        int priority = node.hasNonNull("priority") ? node.get("priority").asInt() : 0;

        JsonNode matchNode = node.get("match");
        if (matchNode == null || !matchNode.isObject()) {
            throw new IllegalArgumentException(ctx + " ('" + id + "'): missing 'match' object");
        }
        String backend = matchNode.hasNonNull("backend") ? matchNode.get("backend").asText() : "*";
        Set<String> dtypes = new LinkedHashSet<>();
        if (matchNode.has("dtypes") && matchNode.get("dtypes").isArray()) {
            for (JsonNode d : matchNode.get("dtypes")) {
                dtypes.add(canonicalDtype(d.asText()));
            }
        }
        if (matchNode.hasNonNull("dtype") && matchNode.get("dtype").isTextual()) {
            dtypes.add(canonicalDtype(matchNode.get("dtype").asText()));
        }

        JsonNode nodesArr = matchNode.get("nodes");
        if (nodesArr == null || !nodesArr.isArray() || nodesArr.size() == 0) {
            throw new IllegalArgumentException(ctx + " ('" + id + "'): match.nodes must be a non-empty array");
        }
        Map<String, PatternNode> patternNodes = new LinkedHashMap<>();
        for (int ni = 0; ni < nodesArr.size(); ni++) {
            JsonNode pn = nodesArr.get(ni);
            if (!pn.isObject()) {
                throw new IllegalArgumentException(ctx + ".match.nodes[" + ni + "] must be an object");
            }
            String varName = pn.hasNonNull("var") ? pn.get("var").asText().trim() : "";
            if (varName.isEmpty() || varName.startsWith("$")) {
                throw new IllegalArgumentException(ctx + ".match.nodes[" + ni + "]: invalid 'var' name '" + varName + "'");
            }
            List<String> opAliases = new ArrayList<>();
            if (pn.hasNonNull("op") && pn.get("op").isTextual()) {
                opAliases.add(pn.get("op").asText().toLowerCase(Locale.ROOT));
            }
            if (pn.has("ops") && pn.get("ops").isArray()) {
                for (JsonNode o : pn.get("ops")) {
                    opAliases.add(o.asText().toLowerCase(Locale.ROOT));
                }
            }
            if (opAliases.isEmpty()) {
                throw new IllegalArgumentException(ctx + ".match.nodes[" + ni + "]: requires 'op' or 'ops'");
            }
            List<String> inputs = new ArrayList<>();
            if (pn.has("inputs") && pn.get("inputs").isArray()) {
                for (JsonNode in : pn.get("inputs")) {
                    inputs.add(in.asText());
                }
            }
            if (patternNodes.containsKey(varName)) {
                throw new IllegalArgumentException(ctx + ": duplicate pattern node var '" + varName + "'");
            }
            patternNodes.put(varName, new PatternNode(varName, opAliases, inputs));
        }

        String rootVar = matchNode.hasNonNull("root") ? matchNode.get("root").asText().trim() : "";
        if (rootVar.isEmpty() || !patternNodes.containsKey(rootVar)) {
            throw new IllegalArgumentException(ctx + " ('" + id + "'): match.root '" + rootVar + "' not found in match.nodes");
        }

        // Validate every internal input reference exists and pattern is acyclic
        Set<String> externalPlaceholders = new HashSet<>();
        for (PatternNode pn : patternNodes.values()) {
            for (String inRef : pn.getInputs()) {
                if (inRef.startsWith("$")) {
                    externalPlaceholders.add(inRef);
                } else if (!patternNodes.containsKey(inRef)) {
                    throw new IllegalArgumentException(ctx + " ('" + id + "'): unknown node reference '" + inRef + "'");
                }
            }
        }
        validateAcyclic(patternNodes, rootVar, new HashSet<>(), new HashSet<>(), ctx + " ('" + id + "')");

        JsonNode repNode = node.get("replace");
        if (repNode == null || !repNode.isObject()) {
            throw new IllegalArgumentException(ctx + " ('" + id + "'): missing 'replace' object");
        }
        String replaceOp = repNode.hasNonNull("op") ? repNode.get("op").asText().trim() : "";
        if (replaceOp.isEmpty()) {
            throw new IllegalArgumentException(ctx + " ('" + id + "'): replace.op must be non-empty");
        }
        List<String> replaceInputs = new ArrayList<>();
        if (repNode.has("inputs") && repNode.get("inputs").isArray()) {
            for (JsonNode ri : repNode.get("inputs")) {
                String tok = ri.asText();
                if (!externalPlaceholders.contains(tok)) {
                    throw new IllegalArgumentException(ctx + " ('" + id + "'): replace input '" + tok
                            + "' is not bound by any pattern node");
                }
                replaceInputs.add(tok);
            }
        }

        List<ArgSpec> tArgs = parseArgList(repNode.get("tArgs"), patternNodes, "tArg", ctx);
        List<ArgSpec> iArgs = parseArgList(repNode.get("iArgs"), patternNodes, "iArg", ctx);
        List<ArgSpec> bArgs = parseArgList(repNode.get("bArgs"), patternNodes, "bArg", ctx);

        return new RewriteRule(id, bundleId, priority, backend, dtypes, patternNodes, rootVar,
                replaceOp, replaceInputs, tArgs, iArgs, bArgs);
    }

    private static void validateAcyclic(Map<String, PatternNode> nodes,
                                        String cur,
                                        Set<String> visiting,
                                        Set<String> visited,
                                        String ctx) {
        if (visited.contains(cur)) {
            return;
        }
        if (!visiting.add(cur)) {
            throw new IllegalArgumentException(ctx + ": cyclic pattern graph at node '" + cur + "'");
        }
        PatternNode pn = nodes.get(cur);
        if (pn != null) {
            for (String inRef : pn.getInputs()) {
                if (!inRef.startsWith("$")) {
                    validateAcyclic(nodes, inRef, visiting, visited, ctx);
                }
            }
        }
        visiting.remove(cur);
        visited.add(cur);
    }

    private static List<ArgSpec> parseArgList(JsonNode arr,
                                              Map<String, PatternNode> patternNodes,
                                              String kind,
                                              String ctx) {
        if (arr == null || !arr.isArray()) {
            return Collections.emptyList();
        }
        List<ArgSpec> out = new ArrayList<>(arr.size());
        for (JsonNode elem : arr) {
            if (elem.isObject() && elem.hasNonNull("fromNode")) {
                String nv = elem.get("fromNode").asText();
                if (!patternNodes.containsKey(nv)) {
                    throw new IllegalArgumentException(ctx + ": " + kind + " fromNode '" + nv + "' not in match.nodes");
                }
                int idx = elem.hasNonNull(kind) ? elem.get(kind).asInt() : 0;
                double dDef = elem.hasNonNull("default") && elem.get("default").isNumber() ? elem.get("default").asDouble() : 0.0;
                long lDef = elem.hasNonNull("default") && elem.get("default").isNumber() ? elem.get("default").asLong() : 0L;
                boolean bDef = elem.hasNonNull("default") && elem.get("default").isBoolean() && elem.get("default").asBoolean();
                out.add(ArgSpec.captureFromNode(nv, idx, dDef, lDef, bDef));
            } else if ("tArg".equals(kind)) {
                out.add(ArgSpec.literalDouble(elem.asDouble()));
            } else if ("iArg".equals(kind)) {
                out.add(ArgSpec.literalLong(elem.asLong()));
            } else {
                out.add(ArgSpec.literalBool(elem.asBoolean()));
            }
        }
        return out;
    }

    private static String canonicalDtype(String raw) {
        String l = raw == null ? "" : raw.trim().toLowerCase(Locale.ROOT);
        switch (l) {
            case "f32":
            case "float":
            case "float32":
                return "f32";
            case "f64":
            case "double":
            case "float64":
                return "f64";
            case "f16":
            case "half":
            case "float16":
                return "f16";
            case "bf16":
            case "bfloat16":
                return "bf16";
            case "i32":
            case "int":
            case "int32":
                return "i32";
            case "i64":
            case "long":
            case "int64":
                return "i64";
            case "bool":
            case "boolean":
                return "bool";
            default:
                return l;
        }
    }
}
