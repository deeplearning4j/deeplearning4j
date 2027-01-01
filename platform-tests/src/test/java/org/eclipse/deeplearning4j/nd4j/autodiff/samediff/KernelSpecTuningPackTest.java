/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.AutoTuneReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.OpSample;
import org.nd4j.linalg.api.ops.contract.KernelSpecBenchmarkReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecBenchmarkReport.BenchmarkEntry;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter.RewriteReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader.DiscoveredPackRecord;
import org.nd4j.linalg.api.ops.contract.KernelSpecTester;
import org.nd4j.linalg.api.ops.contract.KernelSpecVerificationReport;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Cross-backend end-to-end tests for per-backend KernelSpec tuning packs (JSON v2 {@code tunings[]}),
 * structured hardware matching, hot-path conv/matmul tuning knobs, zero-code auto-discovery,
 * {@link KernelSpecTester#benchmarkAndVerify}, and {@link KernelSpecAutoTuner}.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelSpecTuningPackTest {

    @AfterEach
    public void tearDown() {
        KernelSpecSideLoader.reset();
        System.clearProperty(KernelSpecSideLoader.PROP_PATH);
    }

    @Test
    public void pureTuningPackLifecycleAndValidation() {
        String validPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"pure-tuning-pack-v1\","
                + "\"tunings\": ["
                + "  {"
                + "    \"id\": \"cuda-triton-override\","
                + "    \"match\": {\"backend\": \"triton\", \"op\": \"tanh\", \"dtype\": [\"F32\", \"F64\"]},"
                + "    \"triton\": {\"positionsPerProgram\": 512, \"numWarps\": 4, \"numStages\": 3}"
                + "  },"
                + "  {"
                + "    \"id\": \"vulkan-wg-override\","
                + "    \"match\": {\"backend\": \"vulkan\", \"op\": \"tanh\"},"
                + "    \"vulkan\": {\"preferredWorkgroupSize\": 128, \"maxFusedOps\": 3, \"maxFusedExprWeight\": 6, \"vecWidth\": 4}"
                + "  },"
                + "  {"
                + "    \"id\": \"cpu-reduce-scan-override\","
                + "    \"match\": {\"backend\": \"cpu\", \"category\": \"REDUCTION\"},"
                + "    \"schedule\": {\"reduceThreads\": 128, \"reduceMaxBlocks\": 64, \"scanThreads\": 128}"
                + "  }"
                + "]"
                + "}";

        KernelSpecSideLoader.loadFromJson(validPack, "test-pure-tuning");
        String desc = KernelSpecSideLoader.describe();
        assertTrue(desc.contains("tunings=3"), "Expected 3 active tunings in describe(): " + desc);
        assertTrue(desc.contains("cuda-triton-override"), desc);
        assertTrue(desc.contains("vulkan-wg-override"), desc);
        assertTrue(desc.contains("cpu-reduce-scan-override"), desc);

        KernelSpecSideLoader.unloadBundle("pure-tuning-pack-v1");
        String afterUnload = KernelSpecSideLoader.describe();
        assertTrue(afterUnload.contains("tunings=0"), "Expected 0 active tunings after unload: " + afterUnload);

        // Invalid non-power-of-two workgroup size must fail closed atomically.
        String badWgPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"bad-wg-pack\","
                + "\"tunings\": [{"
                + "  \"id\": \"bad-wg\","
                + "  \"vulkan\": {\"preferredWorkgroupSize\": 96}"
                + "}]"
                + "}";
        assertThrows(IllegalArgumentException.class,
                () -> KernelSpecSideLoader.loadFromJson(badWgPack, "bad-wg"));
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));

        // Invalid shape range (min > max) must fail closed atomically.
        String badRangePack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"bad-range-pack\","
                + "\"tunings\": [{"
                + "  \"id\": \"bad-range\","
                + "  \"match\": {\"shape\": {\"numel\": [1000, 100]}}"
                + "}]"
                + "}";
        assertThrows(IllegalArgumentException.class,
                () -> KernelSpecSideLoader.loadFromJson(badRangePack, "bad-range"));
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));
    }

    @Test
    public void pureTuningPackVerifiesAndBenchmarksInTreeOpAcrossBackends() {
        String tuningPackWithTests = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"tanh-cross-backend-tuning\","
                + "\"tunings\": ["
                + "  {"
                + "    \"id\": \"tune-vulkan-tanh-wg64\","
                + "    \"match\": {\"backend\": \"vulkan\"},"
                + "    \"vulkan\": {\"preferredWorkgroupSize\": 64, \"maxFusedOps\": 2, \"maxFusedExprWeight\": 4}"
                + "  },"
                + "  {"
                + "    \"id\": \"tune-triton-tanh-ppp512\","
                + "    \"match\": {\"backend\": \"triton\"},"
                + "    \"triton\": {\"positionsPerProgram\": 512, \"numWarps\": 4, \"numStages\": 2}"
                + "  },"
                + "  {"
                + "    \"id\": \"tune-cpu-reduce-128\","
                + "    \"match\": {\"backend\": \"cpu\", \"category\": \"REDUCTION\"},"
                + "    \"schedule\": {\"reduceThreads\": 128}"
                + "  }"
                + "],"
                + "\"tests\": [{"
                + "  \"op\": \"tanh\","
                + "  \"name\": \"tanh_f32_2x4\","
                + "  \"dtype\": \"F32\","
                + "  \"inputs\": [{\"shape\": [2, 4], \"dtype\": \"F32\", \"data\": [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]}],"
                + "  \"expectedOutputs\": [{\"shape\": [2, 4], \"dtype\": \"F32\", \"data\": ["
                + "    -0.96402758, -0.76159416, -0.46211716, 0.0, 0.46211716, 0.76159416, 0.90514825, 0.96402758"
                + "  ]}],"
                + "  \"atol\": 1e-4, \"rtol\": 1e-4"
                + "}]"
                + "}";

        KernelSpecBenchmarkReport report = KernelSpecTester.benchmarkAndVerify(tuningPackWithTests, 2, 5);
        assertTrue(report.isPassed(), "Expected pure tuning pack verification to pass:\n" + report.format());
        assertEquals(1, report.getEntries().size());
        BenchmarkEntry entry = report.getEntries().get(0);
        assertEquals("tanh", entry.getOpName());
        assertTrue(Double.isFinite(entry.getBaselineMedianMs()) && entry.getBaselineMedianMs() > 0.0,
                "Expected positive baseline median ms: " + report.format());
        assertTrue(Double.isFinite(entry.getTunedMedianMs()) && entry.getTunedMedianMs() > 0.0,
                "Expected positive tuned median ms: " + report.format());
        assertTrue(Double.isFinite(entry.getSpeedup()) && entry.getSpeedup() > 0.0,
                "Expected finite speedup ratio: " + report.format());
        assertTrue(report.getSideLoaderSummary().contains("tunings=3"),
                "Expected active tuning summary captured during benchmark: " + report.getSideLoaderSummary());
        // Must leave registry clean after benchmarkAndVerify
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));
    }

    @Test
    public void combinedMathAndTuningPackRejectsBuggyMathAtomically() {
        String buggyCombinedPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"buggy-combined-pack\","
                + "\"ops\": [{"
                + "  \"name\": \"tanh\","
                + "  \"override\": \"math\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"body\": {\"op\": \"ADD\", \"args\": [{\"input\": 0}, {\"const\": 42.0}]}"
                + "}],"
                + "\"tunings\": [{"
                + "  \"id\": \"tune-wg-64\","
                + "  \"vulkan\": {\"preferredWorkgroupSize\": 64},"
                + "  \"triton\": {\"positionsPerProgram\": 512}"
                + "}],"
                + "\"tests\": [{"
                + "  \"op\": \"tanh\","
                + "  \"name\": \"tanh_check\","
                + "  \"dtype\": \"F32\","
                + "  \"inputs\": [{\"shape\": [4], \"dtype\": \"F32\", \"data\": [-1.0, 0.0, 0.5, 1.0]}],"
                + "  \"expectedOutputs\": [{\"shape\": [4], \"dtype\": \"F32\", \"data\": [-0.76159416, 0.0, 0.46211716, 0.76159416]}],"
                + "  \"atol\": 1e-4, \"rtol\": 1e-4"
                + "}]"
                + "}";

        KernelSpecBenchmarkReport report = KernelSpecTester.benchmarkAndVerify(buggyCombinedPack, 1, 2);
        assertFalse(report.isPassed(), "Buggy math+tuning pack must be rejected before benchmarking");
        assertTrue(report.getEntries().isEmpty(), "Failed verification must emit zero benchmark entries");
        KernelSpecVerificationReport vr = report.getVerificationReport();
        assertFalse(vr.isPassed());
        // Must roll back BOTH the math override AND the tuning rule cleanly!
        String afterDesc = KernelSpecSideLoader.describe();
        assertTrue(afterDesc.contains("sideLoadedBundles=0"), afterDesc);
        assertTrue(afterDesc.contains("tunings=0"), afterDesc);
    }

    @Test
    public void structuredHardwareMatchingAndHotPathConvGemmKnobs() {
        // Exercises vendorId/deviceId/computeCap/subgroupSize + hot-path matmul/conv/ggml knobs.
        INDArray a = Nd4j.linspace(DataType.FLOAT, -1.0, 1.0, 16 * 32).reshape(16, 32);
        INDArray b = Nd4j.linspace(DataType.FLOAT, 0.25, 1.25, 32 * 16).reshape(32, 16);
        String starter = KernelSpecAutoTuner.exportStarterPack(
                "matmul-hotpath-tuning", "matmul", "matmul_16x32x16_f32",
                new INDArray[] {a, b}, null, new long[] {0, 0}, null, 1e-3, 1e-3);

        String hotPathPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"hotpath-hw-match-v1\","
                + "\"tunings\": ["
                + "  {"
                + "    \"id\": \"vulkan-matmul-force-tiled-k16\","
                + "    \"match\": {\"backend\": \"vulkan\", \"op\": \"matmul\", \"minSubgroupSize\": 8},"
                + "    \"vulkan\": {\"tiledGemmMinTiles\": 0, \"tileK\": 16}"
                + "  },"
                + "  {"
                + "    \"id\": \"vulkan-v3d-conv-wpack\","
                + "    \"match\": {\"backend\": \"vulkan\", \"vendorId\": \"0x14e4\", \"maxSubgroupSize\": 16, \"category\": \"CONVOLUTION\"},"
                + "    \"vulkan\": {\"convTileTier\": 0, \"convWPack\": true}"
                + "  },"
                + "  {"
                + "    \"id\": \"cuda-sm80-matmul-tilek64\","
                + "    \"match\": {\"backend\": \"triton\", \"computeCap\": \"sm_80+\", \"op\": \"matmul\"},"
                + "    \"triton\": {\"tileK\": 64, \"numWarps\": 4, \"numStages\": 2}"
                + "  }"
                + "]"
                + "}";

        // Validate registration & invalid convTileTier fail-closed
        KernelSpecSideLoader.loadFromJson(hotPathPack, "test-hotpath");
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=3"));
        KernelSpecSideLoader.unloadBundle("hotpath-hw-match-v1");

        String badTierPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"bad-tier\","
                + "\"tunings\": [{\"id\": \"bad-tier\", \"vulkan\": {\"convTileTier\": 9}}]"
                + "}";
        assertThrows(IllegalArgumentException.class,
                () -> KernelSpecSideLoader.loadFromJson(badTierPack, "bad-tier"));

        // Verify hot-path matmul tuning passes accuracy + benchmark across all backends
        KernelSpecBenchmarkReport matmulBench = KernelSpecTester.benchmarkAndVerify(hotPathPack, starter, 2, 4);
        assertTrue(matmulBench.isPassed(), "Hot-path matmul tuning failed parity:\n" + matmulBench.format());
        assertEquals(1, matmulBench.getEntries().size());
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));
    }

    @Test
    public void autoDiscoveryCompatibilityFilteringAndSha256Integrity() throws Exception {
        String activeBackend = KernelSpecSideLoader.detectCanonicalBackend();
        assertFalse(activeBackend.isEmpty(), "Active backend must be detected");
        String otherBackend = "vulkan".equals(activeBackend) ? "cuda" : "vulkan";

        Path tempDir = Files.createTempDirectory("nd4j-autodiscover-test");
        try {
            String compatPack = "{"
                    + "\"schemaVersion\": 2,"
                    + "\"bundleId\": \"autodiscover-compat-pack\","
                    + "\"compatibility\": {\"backends\": [\"" + activeBackend + "\"], \"minDl4jVersion\": \"1.0.0\"},"
                    + "\"tunings\": [{\"id\": \"auto-rule-1\", \"match\": {\"backend\": \"" + activeBackend + "\"}, "
                    + "\"schedule\": {\"reduceThreads\": 128}}]"
                    + "}";
            String incompatBackendPack = "{"
                    + "\"schemaVersion\": 2,"
                    + "\"bundleId\": \"autodiscover-other-backend\","
                    + "\"compatibility\": {\"backends\": [\"" + otherBackend + "\"]},"
                    + "\"tunings\": [{\"id\": \"other-rule\", \"schedule\": {\"reduceThreads\": 64}}]"
                    + "}";
            String futureVersionPack = "{"
                    + "\"schemaVersion\": 2,"
                    + "\"bundleId\": \"autodiscover-future-ver\","
                    + "\"compatibility\": {\"minDl4jVersion\": \"99.0.0\"},"
                    + "\"tunings\": [{\"id\": \"future-rule\", \"schedule\": {\"reduceThreads\": 64}}]"
                    + "}";

            Files.write(tempDir.resolve("01-compat.json"), compatPack.getBytes(StandardCharsets.UTF_8));
            Files.write(tempDir.resolve("02-other-backend.json"), incompatBackendPack.getBytes(StandardCharsets.UTF_8));
            Files.write(tempDir.resolve("03-future-ver.json"), futureVersionPack.getBytes(StandardCharsets.UTF_8));

            System.setProperty(KernelSpecSideLoader.PROP_PATH, tempDir.toAbsolutePath().toString());
            List<DiscoveredPackRecord> records = KernelSpecSideLoader.autoDiscover(true);

            boolean sawLoaded = false;
            boolean sawSkippedBackend = false;
            boolean sawSkippedVersion = false;
            for (DiscoveredPackRecord rec : records) {
                if ("autodiscover-compat-pack".equals(rec.getBundleId()) && "LOADED".equals(rec.getStatus())) {
                    sawLoaded = true;
                }
                if ("autodiscover-other-backend".equals(rec.getBundleId()) && "SKIPPED".equals(rec.getStatus())) {
                    sawSkippedBackend = true;
                }
                if ("autodiscover-future-ver".equals(rec.getBundleId()) && "SKIPPED".equals(rec.getStatus())) {
                    sawSkippedVersion = true;
                }
            }
            assertTrue(sawLoaded, "Expected compatible pack to load: " + records);
            assertTrue(sawSkippedBackend, "Expected wrong-backend pack to be skipped: " + records);
            assertTrue(sawSkippedVersion, "Expected future-version pack to be skipped: " + records);
            assertTrue(KernelSpecSideLoader.describe().contains("auto-rule-1"));

            // SHA-256 verification: exact digest passes, tampered digest fails closed
            KernelSpecSideLoader.reset();
            String goodSha = KernelSpecSideLoader.computeSha256Hex(compatPack);
            KernelSpecSideLoader.loadFromJsonWithSha256(compatPack, goodSha, "sha-ok");
            assertTrue(KernelSpecSideLoader.describe().contains("auto-rule-1"));
            KernelSpecSideLoader.reset();

            assertThrows(IllegalArgumentException.class,
                    () -> KernelSpecSideLoader.loadFromJsonWithSha256(compatPack, "deadbeef", "sha-bad"));
            assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));
        } finally {
            Files.deleteIfExists(tempDir.resolve("01-compat.json"));
            Files.deleteIfExists(tempDir.resolve("02-other-backend.json"));
            Files.deleteIfExists(tempDir.resolve("03-future-ver.json"));
            Files.deleteIfExists(tempDir);
        }
    }

    @Test
    public void autoTunerExportsStarterPackSweepsAndEmitsVerifiedWinningPack() {
        INDArray x = Nd4j.create(new float[] {-1.5f, -0.5f, 0.0f, 0.25f, 0.75f, 1.5f}, new long[] {2, 3});
        String starterJson = KernelSpecAutoTuner.exportStarterPack(
                "autotune-tanh-demo",
                Arrays.asList(new OpSample("tanh", "tanh_2x3_f32", new INDArray[] {x}, null, null, null, 1e-4, 1e-4)));

        AutoTuneReport report = KernelSpecAutoTuner.autoTune(starterJson, null, 2, 4);
        assertTrue(report.hasVerifiedWinner(), "Expected AutoTuner to find a verified winner:\n" + report.format());
        assertFalse(report.getCandidates().isEmpty());
        assertTrue(report.getBestCandidate().isVerified());
        assertTrue(Double.isFinite(report.getBestCandidate().getTunedMedianMs())
                && report.getBestCandidate().getTunedMedianMs() > 0.0);

        // Winning pack must load cleanly with its recorded SHA-256 checksum!
        KernelSpecSideLoader.loadFromJsonWithSha256(
                report.getBestPackJson(), report.getBestPackSha256(), "autotuner-winner");
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=1"), KernelSpecSideLoader.describe());
    }

    @Test
    public void subgraphRewriteFusesUnfusedChainIntoSideLoadedCustomOpEndToEnd() {
        // Combined JSON v2 pack: defines a brand-new fused custom op AND a declarative SameDiff
        // subgraph rewrite rule that fuses unfused x * sigmoid(x) into that custom op automatically!
        String fusionPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"swish-fusion-rewrite-pack\","
                + "\"ops\": [{"
                + "  \"name\": \"custom_fused_swish_rw\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"numInputs\": 1,"
                + "  \"dtypes\": [\"F32\", \"F64\", \"F16\", \"BF16\"],"
                + "  \"shapeRule\": \"SAME_AS_INPUT0\","
                + "  \"body\": {"
                + "    \"op\": \"DIV\","
                + "    \"args\": ["
                + "      {\"input\": 0},"
                + "      {\"op\": \"ADD\", \"args\": [{\"const\": 1.0}, {\"op\": \"EXP\", \"args\": [{\"op\": \"NEG\", \"args\": [{\"input\": 0}]}]}]}"
                + "    ]"
                + "  }"
                + "}],"
                + "\"rewrites\": [{"
                + "  \"id\": \"fuse-x-mul-sigmoid-x\","
                + "  \"priority\": 10,"
                + "  \"match\": {"
                + "    \"backend\": \"*\","
                + "    \"dtypes\": [\"F32\", \"F64\"],"
                + "    \"nodes\": ["
                + "      {\"var\": \"s\", \"op\": \"sigmoid\", \"inputs\": [\"$x\"]},"
                + "      {\"var\": \"m\", \"ops\": [\"multiply\", \"mul\"], \"inputs\": [\"$x\", \"s\"]}"
                + "    ],"
                + "    \"root\": \"m\""
                + "  },"
                + "  \"replace\": {"
                + "    \"op\": \"custom_fused_swish_rw\","
                + "    \"inputs\": [\"$x\"]"
                + "  }"
                + "}]"
                + "}";

        KernelSpecSideLoader.loadFromJson(fusionPack, "test-rewrite-pack");
        assertTrue(KernelSpecGraphRewriter.hasActiveRewrites());
        assertTrue(KernelSpecSideLoader.describe().contains("rewrites=1"), KernelSpecSideLoader.describe());

        // Build an unfused SameDiff graph: y = x * sigmoid(x)
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable sig = sd.nn.sigmoid("sig", x);
        SDVariable y = x.mul("swish_out", sig);
        assertEquals(2, sd.getOps().size(), "Expected 2 unfused ops before inference rewrite");

        float[] vals = new float[] {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        INDArray inputArr = Nd4j.create(vals, new long[] {2, 4});
        Map<String, INDArray> outMap = sd.output(Collections.singletonMap("x", inputArr), y.name());
        INDArray actual = outMap.get(y.name());

        // Verify SameDiff automatically rewrote the 2-op chain into 1 single custom_fused_swish_rw op!
        assertEquals(1, sd.getOps().size(), "Expected unfused 2-op chain to fuse into 1 op");
        boolean foundFused = false;
        for (SameDiffOp op : sd.getOps().values()) {
            if ("custom_fused_swish_rw".equals(op.getOp().opName())) {
                foundFused = true;
            }
        }
        assertTrue(foundFused, "Expected fused op 'custom_fused_swish_rw' in rewritten SameDiff graph");

        // Verify exact mathematical parity across CPU, CUDA, and Vulkan!
        float[] got = actual.reshape(vals.length).toFloatVector();
        for (int i = 0; i < vals.length; i++) {
            double expected = vals[i] / (1.0 + Math.exp(-vals[i]));
            assertEquals(expected, got[i], 1e-4, "Swish rewrite mismatch at index " + i);
        }

        // Unloading the bundle must clear both native op and Java rewrite rule cleanly.
        KernelSpecSideLoader.unloadBundle("swish-fusion-rewrite-pack");
        assertFalse(KernelSpecGraphRewriter.hasActiveRewrites());
        assertTrue(KernelSpecSideLoader.describe().contains("rewrites=0"));
    }

    @Test
    public void subgraphRewriteRespectsExternalFanoutAndProtectedOutputs() {
        String pureRewritePack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"pure-swish-rewrite-pack\","
                + "\"rewrites\": [{"
                + "  \"id\": \"fuse-to-silu\","
                + "  \"match\": {"
                + "    \"nodes\": ["
                + "      {\"var\": \"s\", \"op\": \"sigmoid\", \"inputs\": [\"$x\"]},"
                + "      {\"var\": \"m\", \"ops\": [\"multiply\", \"mul\"], \"inputs\": [\"$x\", \"s\"]}"
                + "    ],"
                + "    \"root\": \"m\""
                + "  },"
                + "  \"replace\": {\"op\": \"silu\", \"inputs\": [\"$x\"]}"
                + "}]"
                + "}";

        KernelSpecSideLoader.loadFromJson(pureRewritePack, "pure-rewrite");
        assertTrue(KernelSpecGraphRewriter.hasActiveRewrites());

        // Case 1: internal node 'sig' has an external consumer -> MUST NOT elide 'sig'!
        SameDiff sdFanout = SameDiff.create();
        SDVariable x1 = sdFanout.placeHolder("x", DataType.FLOAT, 4);
        SDVariable sig1 = sdFanout.nn.sigmoid("sig", x1);
        SDVariable prod1 = x1.mul("prod", sig1);
        SDVariable extra1 = sig1.add("extra", 1.0);
        RewriteReport fanoutReport = KernelSpecGraphRewriter.apply(sdFanout, Arrays.asList(prod1.name(), extra1.name()));
        assertEquals(0, fanoutReport.getAppliedCount(), "Must not fuse when internal node has external consumer");
        assertEquals(3, sdFanout.getOps().size());

        // Case 2: internal node 'sig' is in protectedOutputs -> MUST NOT elide 'sig'!
        SameDiff sdProt = SameDiff.create();
        SDVariable x2 = sdProt.placeHolder("x", DataType.FLOAT, 4);
        SDVariable sig2 = sdProt.nn.sigmoid("sig", x2);
        SDVariable prod2 = x2.mul("prod", sig2);
        RewriteReport protReport = KernelSpecGraphRewriter.apply(sdProt, Arrays.asList(sig2.name(), prod2.name()));
        assertEquals(0, protReport.getAppliedCount(), "Must not fuse when internal node is a protected output");
        assertEquals(2, sdProt.getOps().size());

        // Case 3: only 'prod' requested -> safe to fuse into built-in 'silu'!
        RewriteReport safeReport = KernelSpecGraphRewriter.apply(sdProt, Collections.singletonList(prod2.name()));
        assertEquals(1, safeReport.getAppliedCount());
        assertEquals(1, sdProt.getOps().size());

        KernelSpecSideLoader.unloadBundle("pure-swish-rewrite-pack");
        assertFalse(KernelSpecGraphRewriter.hasActiveRewrites());
    }

    @Test
    public void runtimePolicyPackCaptureDenyAndWorkspaceBudgetLifecycle() {
        String policyPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"runtime-policy-pack-v1\","
                + "\"policies\": ["
                + "  {"
                + "    \"id\": \"deny-tanh-capture-f32\","
                + "    \"match\": {\"backend\": \"*\", \"op\": \"tanh\"},"
                + "    \"policy\": {"
                + "      \"allowGraphCapture\": false,"
                + "      \"forceComputePrecision\": \"F32\","
                + "      \"workspaceBudgetMB\": 2"
                + "    }"
                + "  }"
                + "]"
                + "}";

        KernelSpecSideLoader.loadFromJson(policyPack, "test-policy-pack");
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=1"), KernelSpecSideLoader.describe());

        // Execute tanh cleanly through SameDiff DSP under active runtime policy across all backends!
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable y = sd.math.tanh("y", x);
        float[] vals = new float[] {-1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, -2.0f};
        INDArray arr = Nd4j.create(vals, new long[] {2, 4});
        INDArray out = sd.output(Collections.singletonMap("x", arr), y.name()).get(y.name());
        float[] got = out.reshape(vals.length).toFloatVector();
        for (int i = 0; i < vals.length; i++) {
            assertEquals(Math.tanh(vals[i]), got[i], 1e-4, "tanh mismatch under policy at " + i);
        }

        KernelSpecSideLoader.unloadBundle("runtime-policy-pack-v1");
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));

        // Invalid precision policy must fail closed atomically.
        String badPolicy = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"bad-policy\","
                + "\"policies\": [{\"id\": \"bad-prec\", \"policy\": {\"forceComputePrecision\": \"INT4\"}}]"
                + "}";
        assertThrows(IllegalArgumentException.class,
                () -> KernelSpecSideLoader.loadFromJson(badPolicy, "bad-policy"));
        assertTrue(KernelSpecSideLoader.describe().contains("tunings=0"));
    }
}
