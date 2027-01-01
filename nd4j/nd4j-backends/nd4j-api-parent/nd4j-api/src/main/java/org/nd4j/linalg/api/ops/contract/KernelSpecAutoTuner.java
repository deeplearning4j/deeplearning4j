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
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecBenchmarkReport.BenchmarkEntry;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.SerializationFeature;
import org.nd4j.shade.jackson.databind.node.ArrayNode;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Closed-loop verify-first auto-tuner and starter-pack exporter for post-release KernelSpec
 * tuning packs (JSON schemaVersion 2).
 *
 * <p>Workflow:
 * <ol>
 *   <li>{@link #exportStarterPack}: captures golden outputs and exact shapes/dtypes for one or
 *       more bottleneck ops into a JSON v2 starter pack.</li>
 *   <li>{@link #autoTune}: sweeps candidate per-backend tuning rules strictly through
 *       {@link KernelSpecTester#benchmarkAndVerify} — any candidate that fails accuracy parity on
 *       eager, SameDiff DSP, lowering lanes, F-order, or strided views is rejected immediately.</li>
 *   <li>Emits a self-contained, verified JSON v2 tuning pack ready to drop into
 *       {@code ~/.nd4j/kernelspecs/} or package as a {@link KernelSpecPackProvider} SPI JAR.</li>
 * </ol>
 */
public final class KernelSpecAutoTuner {

    private static final ObjectMapper MAPPER = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);

    /** One op workload sample used to build a starter pack with recorded golden outputs. */
    @Getter
    public static final class OpSample {
        private final String opName;
        private final String caseName;
        private final INDArray[] inputs;
        private final double[] tArgs;
        private final long[] iArgs;
        private final boolean[] bArgs;
        private final double atol;
        private final double rtol;

        public OpSample(String opName, String caseName, INDArray[] inputs,
                        double[] tArgs, long[] iArgs, boolean[] bArgs,
                        double atol, double rtol) {
            this.opName = opName;
            this.caseName = caseName == null || caseName.isEmpty() ? opName + "_sample" : caseName;
            this.inputs = inputs == null ? new INDArray[0] : inputs;
            this.tArgs = tArgs == null ? new double[0] : tArgs;
            this.iArgs = iArgs == null ? new long[0] : iArgs;
            this.bArgs = bArgs == null ? new boolean[0] : bArgs;
            this.atol = atol;
            this.rtol = rtol;
        }
    }

    /** One candidate tuning rule evaluated during {@link #autoTune}. */
    @Getter
    public static final class CandidateConfig {
        private final String id;
        private final Map<String, Object> rule;

        public CandidateConfig(String id, Map<String, Object> rule) {
            this.id = id;
            this.rule = Collections.unmodifiableMap(new LinkedHashMap<>(rule));
        }
    }

    /** Outcome of evaluating one candidate configuration. */
    @Getter
    public static final class CandidateResult {
        private final String candidateId;
        private final boolean verified;
        private final double baselineMedianMs;
        private final double tunedMedianMs;
        private final double speedup;
        private final double maxAbsDiff;
        private final double maxRelDiff;
        private final String detail;
        private final Map<String, Object> rule;

        public CandidateResult(String candidateId, boolean verified, double baselineMedianMs,
                               double tunedMedianMs, double maxAbsDiff, double maxRelDiff,
                               String detail, Map<String, Object> rule) {
            this.candidateId = candidateId;
            this.verified = verified;
            this.baselineMedianMs = baselineMedianMs;
            this.tunedMedianMs = tunedMedianMs;
            this.speedup = (verified && tunedMedianMs > 0.0 && Double.isFinite(baselineMedianMs))
                    ? (baselineMedianMs / tunedMedianMs)
                    : 0.0;
            this.maxAbsDiff = maxAbsDiff;
            this.maxRelDiff = maxRelDiff;
            this.detail = detail == null ? "" : detail;
            this.rule = Collections.unmodifiableMap(new LinkedHashMap<>(rule));
        }

        @Override
        public String toString() {
            if (!verified) {
                return String.format("[REJECTED] %s (%s)", candidateId, detail);
            }
            return String.format("[VERIFIED] %s baseline=%.3f ms tuned=%.3f ms speedup=%.2fx maxAbs=%.2e",
                    candidateId, baselineMedianMs, tunedMedianMs, speedup, maxAbsDiff);
        }
    }

    /** Complete result of an auto-tuning sweep, including the winning JSON v2 tuning pack. */
    @Getter
    public static final class AutoTuneReport {
        private final String bundleId;
        private final String backend;
        private final List<CandidateResult> candidates;
        private final CandidateResult bestCandidate;
        private final String bestPackJson;
        private final String bestPackSha256;

        public AutoTuneReport(String bundleId, String backend, List<CandidateResult> candidates,
                              CandidateResult bestCandidate, String bestPackJson, String bestPackSha256) {
            this.bundleId = bundleId;
            this.backend = backend;
            this.candidates = Collections.unmodifiableList(new ArrayList<>(candidates));
            this.bestCandidate = bestCandidate;
            this.bestPackJson = bestPackJson == null ? "" : bestPackJson;
            this.bestPackSha256 = bestPackSha256 == null ? "" : bestPackSha256;
        }

        public boolean hasVerifiedWinner() {
            return bestCandidate != null && bestCandidate.isVerified() && !bestPackJson.isEmpty();
        }

        public String format() {
            StringBuilder sb = new StringBuilder();
            sb.append("KernelSpecAutoTuner report [bundle=").append(bundleId)
                    .append(", backend=").append(backend)
                    .append(", tried=").append(candidates.size())
                    .append(", winner=").append(bestCandidate == null ? "NONE" : bestCandidate.getCandidateId())
                    .append("]\n");
            for (CandidateResult cr : candidates) {
                sb.append("  ").append(cr).append('\n');
            }
            if (hasVerifiedWinner()) {
                sb.append("  bestPackSha256=").append(bestPackSha256).append('\n');
            }
            return sb.toString();
        }
    }

    private KernelSpecAutoTuner() {
    }

    /**
     * Captures golden outputs for a single op on the current backend and exports a JSON v2 starter pack.
     */
    public static String exportStarterPack(String bundleId, String opName, String caseName,
                                           INDArray[] inputs, double[] tArgs, long[] iArgs, boolean[] bArgs,
                                           double atol, double rtol) {
        return exportStarterPack(bundleId, Collections.singletonList(
                new OpSample(opName, caseName, inputs, tArgs, iArgs, bArgs, atol, rtol)));
    }

    /**
     * Captures golden outputs for a list of op samples on the current backend and exports a
     * ready-to-tune JSON v2 starter pack with embedded {@code tests[]} and {@code compatibility}.
     */
    public static String exportStarterPack(String bundleId, List<OpSample> samples) {
        if (samples == null || samples.isEmpty()) {
            throw new IllegalArgumentException("At least one OpSample is required to export a starter pack");
        }
        String activeBackend = KernelSpecSideLoader.detectCanonicalBackend();
        ObjectNode root = MAPPER.createObjectNode();
        root.put("schemaVersion", 2);
        root.put("bundleId", bundleId == null || bundleId.isEmpty() ? "starter-pack" : bundleId);

        ObjectNode compat = root.putObject("compatibility");
        compat.put("minDl4jVersion", KernelSpecSideLoader.CURRENT_DL4J_VERSION);
        if (!activeBackend.isEmpty()) {
            compat.putArray("backends").add(activeBackend);
        }

        root.putArray("tunings");
        ArrayNode tests = root.putArray("tests");

        for (OpSample sample : samples) {
            INDArray[] goldenOutputs = execOpGolden(sample);
            ObjectNode tc = tests.addObject();
            tc.put("op", sample.getOpName());
            tc.put("name", sample.getCaseName());
            DataType primaryDt = sample.getInputs().length > 0
                    ? sample.getInputs()[0].dataType()
                    : (goldenOutputs.length > 0 ? goldenOutputs[0].dataType() : DataType.FLOAT);
            tc.put("dtype", shortDtypeToken(primaryDt));

            ArrayNode inArr = tc.putArray("inputs");
            for (INDArray in : sample.getInputs()) {
                inArr.add(serializeTensor(in));
            }
            ArrayNode outArr = tc.putArray("expectedOutputs");
            for (INDArray out : goldenOutputs) {
                outArr.add(serializeTensor(out));
            }
            if (sample.getTArgs().length > 0) {
                ArrayNode ta = tc.putArray("tArgs");
                for (double v : sample.getTArgs()) {
                    ta.add(v);
                }
            }
            if (sample.getIArgs().length > 0) {
                ArrayNode ia = tc.putArray("iArgs");
                for (long v : sample.getIArgs()) {
                    ia.add(v);
                }
            }
            if (sample.getBArgs().length > 0) {
                ArrayNode ba = tc.putArray("bArgs");
                for (boolean v : sample.getBArgs()) {
                    ba.add(v);
                }
            }
            tc.put("atol", sample.getAtol());
            tc.put("rtol", sample.getRtol());
        }

        try {
            return MAPPER.writeValueAsString(root);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to serialize starter pack JSON", e);
        }
    }

    /**
     * Generates a compact, backend-appropriate default search space of valid tuning candidates.
     */
    public static List<CandidateConfig> defaultSearchSpace(String backend, String opName, boolean exhaustive) {
        String b = backend == null || backend.isEmpty()
                ? KernelSpecSideLoader.detectCanonicalBackend()
                : backend.trim().toLowerCase(Locale.ROOT);
        List<CandidateConfig> out = new ArrayList<>();
        String opMatch = opName == null ? "" : opName;

        if ("vulkan".equals(b)) {
            int[] wgs = exhaustive ? new int[] {64, 128, 256} : new int[] {64, 128, 256};
            int[] fusedOps = exhaustive ? new int[] {2, 4, 8} : new int[] {4};
            for (int wg : wgs) {
                for (int fo : fusedOps) {
                    Map<String, Object> vulkanCfg = new LinkedHashMap<>();
                    vulkanCfg.put("preferredWorkgroupSize", wg);
                    vulkanCfg.put("maxFusedOps", fo);
                    if ("matmul".equalsIgnoreCase(opMatch) || "xw_plus_b".equalsIgnoreCase(opMatch)) {
                        vulkanCfg.put("tiledGemmMinTiles", wg <= 64 ? 0 : 96);
                    }
                    out.add(buildCandidate("vulkan-wg" + wg + "-fuse" + fo, "vulkan", opMatch, "vulkan", vulkanCfg));
                }
            }
            if (exhaustive && ("conv1d".equalsIgnoreCase(opMatch) || "deconv2d".equalsIgnoreCase(opMatch))) {
                for (boolean wpack : new boolean[] {true, false}) {
                    Map<String, Object> vulkanCfg = new LinkedHashMap<>();
                    vulkanCfg.put("convWPack", wpack);
                    out.add(buildCandidate("vulkan-wpack-" + wpack, "vulkan", opMatch, "vulkan", vulkanCfg));
                }
            }
        } else if ("cuda".equals(b) || "triton".equals(b)) {
            int[] ppps = exhaustive ? new int[] {256, 512, 1024} : new int[] {256, 512};
            int[] warps = exhaustive ? new int[] {2, 4, 8} : new int[] {4};
            for (int ppp : ppps) {
                for (int nw : warps) {
                    Map<String, Object> tritonCfg = new LinkedHashMap<>();
                    tritonCfg.put("positionsPerProgram", ppp);
                    tritonCfg.put("numWarps", nw);
                    tritonCfg.put("numStages", 2);
                    out.add(buildCandidate("triton-ppp" + ppp + "-w" + nw, "triton", opMatch, "triton", tritonCfg));
                }
            }
        } else {
            int[] threads = exhaustive ? new int[] {64, 128, 256} : new int[] {64, 128};
            for (int t : threads) {
                Map<String, Object> sched = new LinkedHashMap<>();
                sched.put("reduceThreads", t);
                sched.put("scanThreads", t);
                out.add(buildCandidate("cpu-t" + t, "cpu", opMatch, "schedule", sched));
            }
        }
        return out;
    }

    /**
     * Runs a verify-first auto-tuning sweep over {@code candidates} using the test cases in
     * {@code starterPackJson}, returning the fastest verified candidate and a ready-to-load
     * JSON v2 tuning pack.
     */
    public static AutoTuneReport autoTune(String starterPackJson,
                                          List<CandidateConfig> candidates,
                                          int warmupIters,
                                          int measureIters) {
        if (starterPackJson == null || starterPackJson.trim().isEmpty()) {
            throw new IllegalArgumentException("starterPackJson must not be null or empty");
        }
        JsonNode starterRoot;
        try {
            starterRoot = MAPPER.readTree(starterPackJson);
        } catch (IOException e) {
            throw new IllegalArgumentException("Invalid starterPackJson: " + e.getMessage(), e);
        }
        String baseBundleId = starterRoot.hasNonNull("bundleId")
                ? starterRoot.get("bundleId").asText()
                : "autotuned-pack";
        String activeBackend = KernelSpecSideLoader.detectCanonicalBackend();

        String firstOp = "";
        JsonNode testsNode = starterRoot.get("tests");
        if (testsNode != null && testsNode.isArray() && testsNode.size() > 0 && testsNode.get(0).hasNonNull("op")) {
            firstOp = testsNode.get(0).get("op").asText();
        }
        List<CandidateConfig> searchList = (candidates != null && !candidates.isEmpty())
                ? candidates
                : defaultSearchSpace(activeBackend, firstOp, false);

        List<CandidateResult> results = new ArrayList<>();
        CandidateResult best = null;

        for (CandidateConfig cand : searchList) {
            try {
                ObjectNode trialRoot = starterRoot.deepCopy();
                trialRoot.put("schemaVersion", 2);
                trialRoot.put("bundleId", baseBundleId + "-trial-" + cand.getId());
                ArrayNode tuningsArr = trialRoot.putArray("tunings");
                tuningsArr.add(MAPPER.valueToTree(cand.getRule()));

                String trialJson = MAPPER.writeValueAsString(trialRoot);
                KernelSpecBenchmarkReport bench = KernelSpecTester.benchmarkAndVerify(
                        trialJson, warmupIters, measureIters);
                if (!bench.isPassed() || bench.getEntries().isEmpty()) {
                    results.add(new CandidateResult(cand.getId(), false, Double.NaN, Double.NaN,
                            Double.NaN, Double.NaN, "failed verification", cand.getRule()));
                    continue;
                }
                double sumBase = 0.0;
                double sumTuned = 0.0;
                double maxAbs = 0.0;
                double maxRel = 0.0;
                for (BenchmarkEntry e : bench.getEntries()) {
                    sumBase += e.getBaselineMedianMs();
                    sumTuned += e.getTunedMedianMs();
                    if (Double.isFinite(e.getMaxAbsError())) {
                        maxAbs = Math.max(maxAbs, e.getMaxAbsError());
                    }
                    if (Double.isFinite(e.getMaxRelError())) {
                        maxRel = Math.max(maxRel, e.getMaxRelError());
                    }
                }
                CandidateResult cr = new CandidateResult(cand.getId(), true, sumBase, sumTuned,
                        maxAbs, maxRel, "", cand.getRule());
                results.add(cr);
                if (best == null || cr.getTunedMedianMs() < best.getTunedMedianMs()) {
                    best = cr;
                }
            } catch (Exception e) {
                results.add(new CandidateResult(cand.getId(), false, Double.NaN, Double.NaN,
                        Double.NaN, Double.NaN, e.getMessage(), cand.getRule()));
            }
        }

        String bestPackJson = "";
        String bestPackSha = "";
        if (best != null) {
            ObjectNode winRoot = MAPPER.createObjectNode();
            winRoot.put("schemaVersion", 2);
            winRoot.put("bundleId", baseBundleId + "-tuned");
            ObjectNode compat = winRoot.putObject("compatibility");
            compat.put("minDl4jVersion", KernelSpecSideLoader.CURRENT_DL4J_VERSION);
            if (!activeBackend.isEmpty()) {
                compat.putArray("backends").add(activeBackend);
            }
            winRoot.putArray("tunings").add(MAPPER.valueToTree(best.getRule()));
            try {
                bestPackJson = MAPPER.writeValueAsString(winRoot);
                bestPackSha = KernelSpecSideLoader.computeSha256Hex(bestPackJson);
            } catch (IOException e) {
                throw new IllegalStateException("Failed to serialize winning tuning pack", e);
            }
        }

        return new AutoTuneReport(baseBundleId, activeBackend, results, best, bestPackJson, bestPackSha);
    }

    /**
     * CLI entry point:
     * {@code --starter <in.json> --out <best-pack.json> [--backend vulkan|cuda|cpu] [--warmup 3] [--iters 10] [--exhaustive]}
     */
    public static void main(String[] args) throws Exception {
        String starterPath = null;
        String outPath = null;
        String backend = "";
        int warmup = 3;
        int iters = 10;
        boolean exhaustive = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--starter":
                    if (i + 1 < args.length) {
                        starterPath = args[++i];
                    }
                    break;
                case "--out":
                    if (i + 1 < args.length) {
                        outPath = args[++i];
                    }
                    break;
                case "--backend":
                    if (i + 1 < args.length) {
                        backend = args[++i];
                    }
                    break;
                case "--warmup":
                    if (i + 1 < args.length) {
                        warmup = Integer.parseInt(args[++i]);
                    }
                    break;
                case "--iters":
                    if (i + 1 < args.length) {
                        iters = Integer.parseInt(args[++i]);
                    }
                    break;
                case "--exhaustive":
                    exhaustive = true;
                    break;
                default:
                    break;
            }
        }

        if (starterPath == null) {
            System.err.println("Usage: KernelSpecAutoTuner --starter <starter.json> [--out <best-pack.json>] "
                    + "[--backend vulkan|cuda|cpu] [--warmup 3] [--iters 10] [--exhaustive]");
            System.exit(2);
            return;
        }
        String starterJson = new String(Files.readAllBytes(Paths.get(starterPath)), StandardCharsets.UTF_8);
        List<CandidateConfig> space = defaultSearchSpace(backend, "", exhaustive);
        AutoTuneReport report = autoTune(starterJson, space, warmup, iters);
        System.out.println(report.format());
        if (!report.hasVerifiedWinner()) {
            System.exit(1);
            return;
        }
        if (outPath != null && !outPath.isEmpty()) {
            Path target = Paths.get(outPath);
            if (target.getParent() != null) {
                Files.createDirectories(target.getParent());
            }
            Files.write(target, report.getBestPackJson().getBytes(StandardCharsets.UTF_8));
            System.out.println("Wrote winning tuning pack to " + target.toAbsolutePath()
                    + " (sha256=" + report.getBestPackSha256() + ")");
        }
    }

    private static CandidateConfig buildCandidate(String id, String backend, String opName,
                                                  String sectionKey, Map<String, Object> sectionCfg) {
        Map<String, Object> rule = new LinkedHashMap<>();
        rule.put("id", id);
        Map<String, Object> match = new LinkedHashMap<>();
        match.put("backend", backend);
        if (opName != null && !opName.isEmpty()) {
            match.put("op", opName);
        }
        rule.put("match", match);
        rule.put(sectionKey, sectionCfg);
        return new CandidateConfig(id, rule);
    }

    private static INDArray[] execOpGolden(OpSample sample) {
        DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder(sample.getOpName());
        if (sample.getInputs().length > 0) {
            b.addInputs(sample.getInputs());
        }
        if (sample.getTArgs().length > 0) {
            List<Double> boxed = new ArrayList<>(sample.getTArgs().length);
            for (double v : sample.getTArgs()) {
                boxed.add(v);
            }
            b.addFloatingPointArguments(boxed);
        }
        if (sample.getIArgs().length > 0) {
            b.addIntegerArguments(sample.getIArgs());
        }
        if (sample.getBArgs().length > 0) {
            b.addBooleanArguments(sample.getBArgs());
        }
        return Nd4j.exec(b.build());
    }

    private static ObjectNode serializeTensor(INDArray arr) {
        ObjectNode node = MAPPER.createObjectNode();
        ArrayNode shape = node.putArray("shape");
        for (long d : arr.shape()) {
            shape.add(d);
        }
        node.put("dtype", shortDtypeToken(arr.dataType()));
        ArrayNode data = node.putArray("data");
        INDArray flat = arr.reshape(arr.length());
        if (arr.dataType().isIntType()) {
            long[] vals = flat.toLongVector();
            for (long v : vals) {
                data.add(v);
            }
        } else if (arr.dataType() == DataType.BOOL) {
            long[] vals = flat.castTo(DataType.INT64).toLongVector();
            for (long v : vals) {
                data.add(v != 0L);
            }
        } else {
            double[] vals = flat.castTo(DataType.DOUBLE).toDoubleVector();
            for (double v : vals) {
                data.add(v);
            }
        }
        return node;
    }

    private static String shortDtypeToken(DataType dt) {
        switch (dt) {
            case FLOAT:
                return "F32";
            case DOUBLE:
                return "F64";
            case HALF:
                return "F16";
            case BFLOAT16:
                return "BF16";
            case BYTE:
                return "I8";
            case UBYTE:
                return "U8";
            case SHORT:
                return "I16";
            case UINT16:
                return "U16";
            case INT:
                return "I32";
            case UINT32:
                return "U32";
            case LONG:
                return "I64";
            case UINT64:
                return "U64";
            case BOOL:
                return "BOOL";
            default:
                return dt.name();
        }
    }
}
