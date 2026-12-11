/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The lowering-lane artifact identity contract (export side and device side).
 *
 * <p>The host exports a fused segment's kernel with a {@code .meta} identity record; a device that
 * runs precompiled kernels (HexagonGraphBackend::compileSegment) re-runs the central range
 * admission (laneSegmentAdmission), recomputes every identity key from it
 * (kernelspec::admittedArtifactIdentity) and imports the artifact only when the record equals it,
 * failing closed with both sides otherwise. These tests pin the artifact naming, the identity
 * keys and ABI values, the summary JSON a real plan exports, and the round trip from those
 * exported ranges through plan/finalize/verify to the recorded identity.
 */
class HexagonAotIdentityContractTest {
    private static final String HEXAGON_TU = "libnd4j/include/graph/hexagon/HexagonGraphBackend.cpp";
    private static final String IDENTITY_H = "libnd4j/include/graph/kernelspec/ArtifactIdentity.h";
    private static final String IDENTITY_CPP = "libnd4j/include/graph/kernelspec/impl/ArtifactIdentity.cpp";
    private static final String DEVICE_PROFILE_H = "libnd4j/include/graph/kernelspec/DeviceProfile.h";
    private static final String DEVICE_PROFILE_CPP = "libnd4j/include/graph/kernelspec/impl/DeviceProfile.cpp";
    private static final String HEXAGON = "hexagon";
    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final String EXPORT_DEVICE = "hexagon:v73";
    /** A lowering contract an admission reports (64 lower-case hex digits, LoweringContractIdentity.h). */
    private static final String LOWERING_CONTRACT = "fedcba9876543210".repeat(4);

    @TempDir
    Path temporary;

    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    // ── Naming contract ──────────────────────────────────────────────────────

    @Test
    void artifactNameIsTheExportersName() throws Exception {
        String device = source(HEXAGON_TU);
        String identity = source(IDENTITY_CPP);
        assertTrue(device.contains(
                        "name << \"hexagon_\" << startSlot << '_' << endSlot << '_' << kernelspec::shapeKeyHex(shapeKey) << \".bin\""),
                "device artifact name changed: hexagon_<start>_<end>_<shapeKeyHex>.bin");
        assertTrue(identity.contains("std::hex << std::setw(16) << std::setfill('0') << static_cast<uint64_t>(shapeKey)"),
                "shapeKeyHex must be the zero-padded 16-digit unsigned hex shape key");
        assertTrue(device.contains("kernelspec::artifactRecordPath(artifactPath)"),
                "the device must read the identity record artifactRecordPath names");
        assertTrue(identity.contains("+ \".meta\""), "the identity record is <artifact>.meta");

        long[][] cases = {{2, 3, -1L}, {0, 0, 7L}, {9, 10, 0x0123456789abcdefL}};
        for (long[] c : cases) {
            Path request = plan(segment(c[0], c[1], c[2], rowsFor(c[0], c[1]), "profile"), "case" + c[0]);
            JsonObject entry = requestSegments(request).get(0).getAsJsonObject();
            String base = String.format("hexagon_%d_%d_%016x", c[0], c[1], c[2]);
            assertEquals(base + ".bin", entry.get("artifact").getAsString());
            assertEquals(base + ".meta", entry.get("metadata").getAsString());
        }
    }

    @Test
    void identityRecordCarriesEveryDeviceKeyWithTheDeviceAbi() throws Exception {
        List<String> deviceKeys = identityKeys(source(IDENTITY_H));
        assertEquals(List.of("cacheAbi", "adapterAbi", "engine", "profileKey", "startSlot", "endSlot",
                "shapeKey", "rows", "loweringContract"), deviceKeys,
                "the device identity key set changed; update the exporter too");
        String device = source(HEXAGON_TU);

        String profileKey = capabilityProfileKey() + "engine=hexagon;device=hexagon:v73;accel=test;";
        List<String> rows = List.of("add", "tanh");
        Path request = plan(segment(2, 3, -1L, rows, profileKey), "single");
        Path kernels = temporary.resolve("kernels-single");
        Files.createDirectories(kernels);
        Files.write(kernels.resolve("hexagon_2_3_ffffffffffffffff.bin"), "kernel".getBytes(StandardCharsets.UTF_8));
        HexagonAot.finalizeArtifacts(request, kernels);

        Map<String, String> record = readRecord(kernels.resolve("hexagon_2_3_ffffffffffffffff.meta"));
        for (String key : deviceKeys)
            assertTrue(record.containsKey(key), "the .meta record lacks device identity key " + key + ": " + record);
        assertEquals(cString(device, "kHexagonAotCacheAbi"), record.get("cacheAbi"));
        assertEquals(cString(device, "kHexagonAotAdapterAbi"), record.get("adapterAbi"));
        assertEquals(HEXAGON, record.get("engine"));
        assertEquals(profileKey, record.get("profileKey"));
        assertEquals(String.join(",", rows), record.get("rows"));
        assertEquals(LOWERING_CONTRACT, record.get("loweringContract"));
        assertEquals("2", record.get("startSlot"));
        assertEquals("3", record.get("endSlot"));
        assertEquals("ffffffffffffffff", record.get("shapeKey"));
        assertEquals("6", record.get("byteSize"), "the device checks byteSize against the artifact");
    }

    // ── Export identity from a real plan ─────────────────────────────────────

    /**
     * A segment a KernelSpec lane admitted reports that admission (engine, profileKey, one row per
     * member) in getPlanSegmentsSummaryJson; a fresh plan of the same graph reports the identical
     * identity; and the Hexagon exporter records it only for ranges the Hexagon lane admitted.
     */
    @Test
    void exportedLaneRangesReportTheirAdmissionIdentity() throws Exception {
        List<JsonObject> exported = laneSegments(summaryOnLane(MLIR_CPU));
        List<JsonObject> readmitted = laneSegments(summaryOnLane(MLIR_CPU));
        assertFalse(exported.isEmpty(), "no segment reported a lane admission identity");
        for (JsonObject segment : exported) {
            assertEquals("cpu_mlir", segment.get("engine").getAsString(), segment.toString());
            assertTrue(segment.has("profileKey")
                            && segment.get("profileKey").getAsString().startsWith(capabilityProfileKey() + "engine=cpu_mlir;"),
                    segment.toString());
            int members = segment.get("endSlot").getAsInt() - segment.get("startSlot").getAsInt() + 1;
            assertEquals(members, segment.getAsJsonArray("rows").size(), "one row per member: " + segment);
        }
        assertEquals(identities(exported), identities(readmitted),
                "admission is a function of the graph and the device profile");

        Path segmentsJson = temporary.resolve("cpu-lane-segments.json");
        Files.writeString(segmentsJson, array(exported).toString(), StandardCharsets.UTF_8);
        Path request = temporary.resolve("cpu-lane-request.json");
        HexagonAot.plan(segmentsJson, "SM8650", "cpu-lane", request, true, true, true);
        String json = Files.readString(request, StandardCharsets.UTF_8);
        assertEquals(0, requestSegments(request).size(), "a range another lane admitted has no Hexagon artifact: " + json);
        assertTrue(json.contains("\"lane-cpu_mlir\""), json);
    }

    /**
     * The host AOT export (any backend; runs on nd4j-native): the Hexagon lane's central admission
     * of each plan range on the canonical hexagon:v73 profile (getPlanSegmentsSummaryJson
     * exportTargets) goes through plan/finalize/verify; every .meta records exactly that identity
     * with the device's ABI, and a fresh plan of the same graph admits exactly the same ranges.
     */
    @Test
    void hexagonExportRoundTripsToTheRecordedIdentity() throws Exception {
        assumeTrue(Nd4j.getEnvironment().isCPU(),
                "Hexagon AOT host export lanes are compiled only into CPU builds (HexagonLaneTables.cpp)");
        String summary = summaryOnLane(null);
        JsonArray summarySegments = new JsonParser().parse(summary).getAsJsonArray();
        List<JsonObject> exported = exportIdentities(summary, EXPORT_DEVICE);
        assertFalse(exported.isEmpty(), "the Hexagon lane admitted no range on " + EXPORT_DEVICE + ": " + summary);
        for (JsonObject segment : exported)
            assertTrue(segment.get("profileKey").getAsString().contains("device=" + EXPORT_DEVICE + ";"),
                    "the export admission ran on the canonical profile: " + segment);

        Path segmentsJson = temporary.resolve("exported-segments.json");
        Files.writeString(segmentsJson, summarySegments.toString(), StandardCharsets.UTF_8);
        Path request = temporary.resolve("exported-request.json");
        HexagonAot.plan(segmentsJson, "SM8650", "identity-round-trip", request, true, true, false, EXPORT_DEVICE);
        assertEquals(exported.size(), requestSegments(request).size(),
                "every admitted range with a shape key is exported, and nothing else: " + summary);
        Path kernels = temporary.resolve("kernels-exported");
        Files.createDirectories(kernels);
        for (JsonElement element : requestSegments(request))
            Files.write(kernels.resolve(element.getAsJsonObject().get("artifact").getAsString()),
                    "kernel".getBytes(StandardCharsets.UTF_8));
        HexagonAot.finalizeArtifacts(request, kernels);
        assertEquals(requestSegments(request).size(), HexagonAot.verify(request, kernels));

        String device = source(HEXAGON_TU);
        Map<String, Map<String, String>> recorded = new TreeMap<>();
        for (JsonElement element : requestSegments(request)) {
            Map<String, String> record = readRecord(kernels.resolve(element.getAsJsonObject().get("metadata").getAsString()));
            recorded.put(rangeKey(record.get("startSlot"), record.get("endSlot"), record.get("shapeKey")), record);
        }
        for (Map<String, String> admitted : identities(exported)) {
            admitted.put("cacheAbi", cString(device, "kHexagonAotCacheAbi"));
            admitted.put("adapterAbi", cString(device, "kHexagonAotAdapterAbi"));
            Map<String, String> record = recorded.get(rangeKey(admitted.get("startSlot"), admitted.get("endSlot"),
                    admitted.get("shapeKey")));
            assertTrue(record != null, "no record for exported range " + admitted);
            for (Map.Entry<String, String> key : admitted.entrySet())
                assertEquals(key.getValue(), record.get(key.getKey()),
                        key.getKey() + " differs: record " + record + ", admitted " + admitted);
        }
        assertEquals(identities(exported), identities(exportIdentities(summaryOnLane(null), EXPORT_DEVICE)),
                "a fresh plan of the same graph admits exactly the exported ranges");
    }

    // ── Lowering-content identity ────────────────────────────────────────────

    /**
     * The identity carries what the admitted rows lower to ("loweringContract", LoweringContractIdentity.h), not only
     * their names. Two plans whose ranges hold the same rows at the same shape key but lower differently -- a reshape
     * of a permuted (non-viewable) operand traversed in C versus F order (LayoutContract copyOrder, the RESHAPE
     * region's copy_order) -- must never share an artifact identity, and a fresh plan of the same graph must reproduce
     * its fingerprint exactly (a nondeterministic one would make every artifact miss). Pure identity, no device: the
     * host summary reports every lane admission of every range (the segment's own lane and each export target).
     */
    @Test
    void loweringContractSeparatesRangesThatDifferOnlyInTheirLowering() {
        assumeTrue(Nd4j.getEnvironment().isCPU(),
                "Host lowering-contract export target admission requires the CPU build");
        Map<String, String> cOrder = reshapeRangeContracts('c');
        Map<String, String> cOrderAgain = reshapeRangeContracts('c');
        Map<String, String> fOrder = reshapeRangeContracts('f');
        assertSeparated("reshape", "traversal order C", cOrder, cOrderAgain, "traversal order F", fOrder);
    }

    /**
     * The family's own per-call derived programs are part of the lowering contract (LoweringContractIdentity.cpp's
     * appendFamilyDerivedGraphs). A GEMM's epilogue graph is composed from the call's alpha (matmulGemmProgram: an
     * alpha other than 1 adds the scaling node), so two dispatches of the same row at the same shapes that differ only
     * in that epilogue must not share an identity. matmul_bp is the staged case: its two forward-GEMM parts carry the
     * alpha epilogue while the parent's own region states only that the pair has no one-region projection, so only
     * the walk into the staged parts separates them.
     */
    @Test
    void loweringContractSeparatesDispatchesThatDifferOnlyInTheirMatmulEpilogue() {
        assumeTrue(Nd4j.getEnvironment().isCPU(),
                "Host lowering-contract export target admission requires the CPU build");
        Map<String, INDArray> forwardInputs = new TreeMap<>();
        forwardInputs.put("x", Nd4j.linspace(-1.0, 1.0, 12, DataType.FLOAT).reshape(3, 4));
        forwardInputs.put("w", Nd4j.linspace(-0.5, 0.5, 20, DataType.FLOAT).reshape(4, 5));
        for (int pass = 0; pass < 2; pass++) {
            final boolean backward = pass == 1;
            Map<String, INDArray> inputs = new TreeMap<>(forwardInputs);
            if (backward) inputs.put("eps", Nd4j.linspace(-0.25, 0.25, 15, DataType.FLOAT).reshape(3, 5));
            String op = backward ? "matmul_bp" : "matmul";
            Map<String, String> unscaled = rangeContracts(op, inputs, matmulGraph(backward, 1.0));
            Map<String, String> unscaledAgain = rangeContracts(op, inputs, matmulGraph(backward, 1.0));
            Map<String, String> scaled = rangeContracts(op, inputs, matmulGraph(backward, 2.0));
            assertSeparated(op, "alpha 1", unscaled, unscaledAgain, "alpha 2", scaled);
        }
    }

    /** {@code x @ w} scaled by alpha, or matmul_bp's (dLdx, dLdy) of it against {@code eps}, each through tanh(v + 1). */
    private static Function<SameDiff, String[]> matmulGraph(boolean backward, double alpha) {
        return sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable w = sd.placeHolder("w", DataType.FLOAT, 4, 5);
            if (!backward) {
                SDVariable product = new Mmul(sd, x, w, alpha, 0.0, false, false).outputVariable();
                sd.math().tanh("out", product.add(1.0));
                return new String[] {"out"};
            }
            SDVariable eps = sd.placeHolder("eps", DataType.FLOAT, 3, 5);
            SDVariable[] gradients = new MmulBp(sd, x, w, eps, MMulTranspose.allFalse(), alpha).outputVariables();
            sd.math().tanh("outX", gradients[0].add(1.0));
            sd.math().tanh("outW", gradients[1].add(1.0));
            return new String[] {"outX", "outW"};
        };
    }

    /**
     * {@code first} and {@code second} hold the same op at the same rows and shape key but lower differently:
     * some lane admits the op's range under both, and every such admission carries a different lowering contract,
     * while a fresh plan of the first graph ({@code firstAgain}) reproduces its contracts exactly.
     */
    private static void assertSeparated(String op, String firstName, Map<String, String> first,
            Map<String, String> firstAgain, String secondName, Map<String, String> second) {
        assertFalse(first.isEmpty(), "no lane admitted a range holding " + op + ", so no artifact could cache it");
        assertEquals(first, firstAgain, "the lowering contract is a function of the graph and the device profile ("
                + op + ", " + firstName + ")");
        int compared = 0;
        for (Map.Entry<String, String> admitted : first.entrySet()) {
            String other = second.get(admitted.getKey());
            if (other == null) continue;
            compared++;
            assertNotEquals(admitted.getValue(), other, "same lane, range, shape key and rows, " + firstName + " vs "
                    + secondName + ": " + admitted.getKey());
        }
        assertTrue(compared > 0, "no lane admitted the " + op + " range with the same rows and shape key under both "
                + firstName + " and " + secondName + "; " + first.keySet() + " vs " + second.keySet());
    }

    /**
     * Every lane admission of a range holding the reshape of {@code x * 2} permuted to [4, 2, 3] (neither traversal
     * of that operand is a view), keyed by lane, range, shape key and rows, valued by its lowering contract.
     */
    private static Map<String, String> reshapeRangeContracts(char order) {
        Map<String, INDArray> inputs = Collections.singletonMap("x",
                Nd4j.linspace(-1.0, 1.0, 24, DataType.FLOAT).reshape(2, 3, 4));
        return rangeContracts("reshape", inputs, sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
            SDVariable permuted = x.mul(2.0).permute(2, 0, 1);
            SDVariable reshaped = new Reshape(sd, permuted, new long[] {4, 6}, order).outputVariable();
            sd.math().tanh("out", reshaped.add(1.0));
            return new String[] {"out"};
        });
    }

    /**
     * Builds a graph ({@code build} returns its output names), runs it under DSP until its plan compiles, and returns
     * every lane admission of every range holding {@code op}, keyed by lane, range, shape key and rows, valued by its
     * lowering contract.
     */
    private static Map<String, String> rangeContracts(String op, Map<String, INDArray> inputs,
            Function<SameDiff, String[]> build) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            String[] outputs = build.apply(sd);
            sd.setOutputs(outputs);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, outputs);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "lowering-contract warm-up, " + op);
            String summary = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(handle.getNativePlanHandle());
            Map<String, String> contracts = new TreeMap<>();
            for (JsonElement element : new JsonParser().parse(summary).getAsJsonArray()) {
                JsonObject segment = element.getAsJsonObject();
                if (!segment.has("ops") || !segment.getAsJsonObject("ops").has(op)) continue;
                String range = segment.get("startSlot").getAsInt() + "-" + segment.get("endSlot").getAsInt();
                if (segment.has("engine") && !segment.has("admission"))
                    putContract(contracts, segment.get("engine").getAsString() + "@own", range, segment);
                if (segment.has("exportTargets")) {
                    for (JsonElement target : segment.getAsJsonArray("exportTargets")) {
                        JsonObject entry = target.getAsJsonObject();
                        if (!entry.has("admission"))
                            putContract(contracts, entry.get("engine").getAsString() + "@"
                                    + entry.get("deviceId").getAsString(), range, entry);
                    }
                }
            }
            return contracts;
        }
    }

    private static void putContract(Map<String, String> contracts, String lane, String range, JsonObject admitted) {
        assertTrue(admitted.has("loweringContract"), "an admitted identity reports its lowering contract: " + admitted);
        String contract = admitted.get("loweringContract").getAsString();
        assertTrue(contract.matches("[0-9a-f]{64}"), "the lowering contract is a SHA-256 hex digest: " + admitted);
        contracts.put(lane + " " + range + " " + admitted.getAsJsonArray("rows"), contract);
    }

    /**
     * On the Hexagon device the ranges its own lane admits carry the identity a host export
     * computes for that device: the device's admission (the segment's own engine/profileKey/rows)
     * equals the exportTargets entry for its deviceId. Needs the Hexagon backend (an Android
     * device with a Hexagon NPU): no platform-tests host profile provides one.
     */
    @Test
    void deviceAdmissionEqualsTheExportAdmission() throws Exception {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT).contains(HEXAGON),
                "the device admission needs the Hexagon backend, not " + DspPlanCompilation.backendName());
        String summary = summaryOnLane(null);
        List<JsonObject> deviceRanges = new ArrayList<>();
        for (JsonObject segment : laneSegments(summary))
            if (HEXAGON.equals(segment.get("engine").getAsString())) deviceRanges.add(segment);
        assertFalse(deviceRanges.isEmpty(), "the Hexagon backend admitted no range on the Hexagon lane: " + summary);
        String deviceId = deviceIdOf(deviceRanges.get(0).get("profileKey").getAsString());
        assertEquals(identities(deviceRanges), identities(exportIdentities(summary, deviceId)),
                "the device admits exactly what a host export for " + deviceId + " admits");
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    /** Each summary segment the Hexagon lane admitted on {@code deviceId} (exportTargets), as one
     *  object with the segment's range and shape key and the target's engine/profileKey/rows. */
    private static List<JsonObject> exportIdentities(String summary, String deviceId) {
        List<JsonObject> result = new ArrayList<>();
        for (JsonElement element : new JsonParser().parse(summary).getAsJsonArray()) {
            JsonObject segment = element.getAsJsonObject();
            assertTrue(segment.has("exportTargets"), "a host summary reports its export targets: " + segment);
            for (JsonElement target : segment.getAsJsonArray("exportTargets")) {
                JsonObject entry = target.getAsJsonObject();
                if (!HEXAGON.equals(entry.get("engine").getAsString())
                        || !deviceId.equals(entry.get("deviceId").getAsString()) || entry.has("admission")
                        || segment.get("shapeKey").getAsLong() == 0) continue;
                JsonObject merged = new JsonObject();
                merged.add("engine", entry.get("engine"));
                merged.add("profileKey", entry.get("profileKey"));
                merged.add("rows", entry.get("rows"));
                merged.add("loweringContract", entry.get("loweringContract"));
                merged.add("startSlot", segment.get("startSlot"));
                merged.add("endSlot", segment.get("endSlot"));
                merged.add("shapeKey", segment.get("shapeKey"));
                result.add(merged);
            }
        }
        return result;
    }

    private static String deviceIdOf(String profileKey) {
        Matcher m = Pattern.compile("(?:^|;)device=([^;]+);").matcher(profileKey);
        assertTrue(m.find(), "profile key names no device: " + profileKey);
        return m.group(1);
    }

    private static SameDiff graph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 8);
        SDVariable y = sd.math().tanh(x.mul(2.0).add(1.0));
        sd.nn().sigmoid("out", y.sub(0.5));
        sd.setOutputs("out");
        return sd;
    }

    /** The plan summary of {@link #graph()} once its segment 0 compiled on {@code lane} (null: the default). */
    private static String summaryOnLane(String lane) {
        Map<String, INDArray> inputs = Collections.singletonMap("x",
                Nd4j.linspace(-1.0, 1.0, 32, DataType.FLOAT).reshape(4, 8));
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph()) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(inputs, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "identity export warm-up");
            if (lane != null) {
                DspPlanCompilation.requireSegmentBackend(handle, lane);
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, lane);
                handle.invalidateSegmentCache(0);
            }
            DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(inputs, "out").get("out"),
                    "identity export on " + (lane == null ? "the default lane" : lane));
            return Nd4j.getNativeOps().getPlanSegmentsSummaryJson(handle.getNativePlanHandle());
        }
    }

    /** Segments that report a lane admission identity (engine + profileKey + rows, no rejection). */
    private static List<JsonObject> laneSegments(String summary) {
        List<JsonObject> result = new ArrayList<>();
        for (JsonElement element : new JsonParser().parse(summary).getAsJsonArray()) {
            JsonObject segment = element.getAsJsonObject();
            assertTrue(segment.has("engine") || segment.has("admission"),
                    "every segment names its lane identity or why it has none: " + segment);
            if (segment.has("engine") && !segment.has("admission")) result.add(segment);
        }
        return result;
    }

    /** The identity keys the device recomputes, except the lane's ABI values. */
    private static List<Map<String, String>> identities(List<JsonObject> segments) {
        List<Map<String, String>> result = new ArrayList<>();
        for (JsonObject segment : segments) {
            List<String> rows = new ArrayList<>();
            for (JsonElement row : segment.getAsJsonArray("rows")) rows.add(row.getAsString());
            Map<String, String> identity = new LinkedHashMap<>();
            identity.put("engine", segment.get("engine").getAsString());
            identity.put("profileKey", segment.get("profileKey").getAsString());
            identity.put("startSlot", Integer.toString(segment.get("startSlot").getAsInt()));
            identity.put("endSlot", Integer.toString(segment.get("endSlot").getAsInt()));
            identity.put("shapeKey", String.format("%016x", segment.get("shapeKey").getAsLong()));
            identity.put("rows", String.join(",", rows));
            identity.put("loweringContract", segment.get("loweringContract").getAsString());
            result.add(identity);
        }
        return result;
    }

    private static JsonArray array(List<JsonObject> segments) {
        JsonArray array = new JsonArray();
        segments.forEach(array::add);
        return array;
    }

    private static String rangeKey(String start, String end, String shapeKey) {
        return start + ":" + end + ":" + shapeKey;
    }

    private static List<String> rowsFor(long start, long end) {
        List<String> rows = new ArrayList<>();
        for (long s = start; s <= end; s++) rows.add("row" + s);
        return rows;
    }

    private static JsonObject segment(long start, long end, long shapeKey, List<String> rows, String profileKey) {
        JsonObject segment = new JsonObject();
        segment.addProperty("index", 0);
        segment.addProperty("startSlot", start);
        segment.addProperty("endSlot", end);
        segment.addProperty("numOps", end - start + 1);
        segment.addProperty("isCapturable", true);
        segment.addProperty("compilationFailed", false);
        segment.addProperty("shapeKey", shapeKey);
        segment.addProperty("shapeKeyStatus", "STABLE");
        segment.addProperty("engine", HEXAGON);
        segment.addProperty("profileKey", profileKey);
        JsonArray members = new JsonArray();
        rows.forEach(members::add);
        segment.add("rows", members);
        segment.addProperty("loweringContract", LOWERING_CONTRACT);
        segment.add("ops", new JsonObject());
        return segment;
    }

    private Path plan(JsonObject segment, String name) throws IOException {
        JsonArray segments = new JsonArray();
        segments.add(segment);
        Path segmentsJson = temporary.resolve(name + "-segments.json");
        Files.writeString(segmentsJson, segments.toString(), StandardCharsets.UTF_8);
        Path request = temporary.resolve(name + "-request.json");
        HexagonAot.plan(segmentsJson, "SM8650", "identity-contract", request, true, false, false);
        return request;
    }

    private static JsonArray requestSegments(Path request) throws IOException {
        return new JsonParser().parse(Files.readString(request, StandardCharsets.UTF_8))
                .getAsJsonObject().getAsJsonArray("segments");
    }

    private static Map<String, String> readRecord(Path meta) throws IOException {
        Map<String, String> record = new LinkedHashMap<>();
        for (String line : Files.readAllLines(meta, StandardCharsets.UTF_8)) {
            if (line.isEmpty()) continue;
            int eq = line.indexOf('=');
            assertTrue(eq > 0, "malformed record line '" + line + "' in " + meta);
            assertFalse(record.containsKey(line.substring(0, eq)), "duplicate key in " + meta + ": " + line);
            record.put(line.substring(0, eq), line.substring(eq + 1));
        }
        return record;
    }

    private static List<String> identityKeys(String header) {
        Matcher m = Pattern.compile("kArtifactIdentityKeys\\[\\]\\s*=\\s*\\{([^}]*)\\}").matcher(header);
        assertTrue(m.find(), "kArtifactIdentityKeys not found in " + IDENTITY_H);
        List<String> keys = new ArrayList<>();
        Matcher key = Pattern.compile("\"([^\"]+)\"").matcher(m.group(1));
        while (key.find()) keys.add(key.group(1));
        return keys;
    }

    /** The serialized capability ABI boundary profileKey() emits before its members:
     *  the kCapabilityAbi constant DeviceProfile.cpp writes first, read from the source.
     *  A consumer pinning a profile key shape must follow this constant, not a copy. */
    private static String capabilityProfileKey() {
        try {
            String authority = source(DEVICE_PROFILE_CPP);
            Matcher m = Pattern.compile("kCapabilityAbi << \";engine=\"").matcher(authority);
            assertTrue(m.find(), "profileKey() must emit kCapabilityAbi first (" + DEVICE_PROFILE_CPP + "); "
                    + "check " + DEVICE_PROFILE_H + " for the boundary contract");
            Matcher constant = Pattern.compile("kCapabilityAbi\\s*=\\s*\"([^\"]*)\"")
                    .matcher(source(DEVICE_PROFILE_H));
            assertTrue(constant.find(), "kCapabilityAbi not found in " + DEVICE_PROFILE_H);
            return constant.group(1) + ";";
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    private static String cString(String device, String constant) {
        Matcher m = Pattern.compile(Pattern.quote(constant) + "\\s*=\\s*\"([^\"]*)\"").matcher(device);
        assertTrue(m.find(), constant + " not found in " + HEXAGON_TU);
        return m.group(1);
    }

    private static String source(String relative) throws IOException {
        Path dir = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        for (Path p = dir; p != null; p = p.getParent()) {
            Path candidate = p.resolve(relative);
            if (Files.isRegularFile(candidate)) return Files.readString(candidate, StandardCharsets.UTF_8);
        }
        throw new AssertionError(relative + " not found above " + dir);
    }
}
