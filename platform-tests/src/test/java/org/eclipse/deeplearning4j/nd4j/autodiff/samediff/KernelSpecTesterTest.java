/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.api.ops.contract.KernelSpecTester;
import org.nd4j.linalg.api.ops.contract.KernelSpecTester.TestCase;
import org.nd4j.linalg.api.ops.contract.KernelSpecVerificationReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecVerificationReport.CaseResult;
import org.nd4j.linalg.api.ops.contract.KernelSpecVerificationReport.CheckMode;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end tests for {@link KernelSpecTester}:
 * verifies NumPy-generated golden test bundles across eager, SameDiff DSP, F-order, and
 * non-contiguous strided views; proves deliberately buggy kernels are caught and rolled back
 * by {@link KernelSpecSideLoader#loadVerified}; and proves override dry-runs verify clean
 * in-tree baseline restoration.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelSpecTesterTest {

    @AfterEach
    public void tearDown() {
        KernelSpecSideLoader.reset();
    }

    @Test
    public void verifyPythonNumpyDslBundleEndToEnd() throws Exception {
        KernelSpecVerificationReport report = KernelSpecTester.verifyBundleResource("kernelspec/numpy_dsl_bundle.json");
        assertTrue(report.isPassed(), "Expected all golden checks to pass:\n" + report.format());
        // 20 golden test cases x (EAGER + SAMEDIFF_DSP + layout checks) -> well over 40 total checks
        assertTrue(report.totalChecks() >= 40, "Expected rich multi-mode checks, got " + report.totalChecks());
        assertEquals(0, report.failureCount());

        boolean sawEager = false;
        boolean sawSameDiff = false;
        boolean sawFOrder = false;
        boolean sawStrided = false;
        for (CaseResult r : report.getResults()) {
            if (r.getMode() == CheckMode.EAGER) sawEager = true;
            if (r.getMode() == CheckMode.SAMEDIFF_DSP) sawSameDiff = true;
            if (r.getMode() == CheckMode.LAYOUT_F_ORDER) sawFOrder = true;
            if (r.getMode() == CheckMode.LAYOUT_STRIDED_VIEW) sawStrided = true;
        }
        assertTrue(sawEager && sawSameDiff && sawFOrder && sawStrided,
                "Verifier must exercise EAGER, SAMEDIFF_DSP, LAYOUT_F_ORDER, and LAYOUT_STRIDED_VIEW");

        // Dry-run verification must cleanly unload the bundle afterward
        assertNull(KernelSpecContract.contract("dsl_np_mish_v1"),
                "verifyBundleResource must leave registry clean after dry run");
    }

    @Test
    public void verifyTypeScriptDslBundleEndToEnd() throws Exception {
        KernelSpecVerificationReport report = KernelSpecTester.verifyBundleResource("kernelspec/ts_dsl_bundle.json");
        assertTrue(report.isPassed(), "Expected all TypeScript DSL golden checks to pass:\n" + report.format());
        assertTrue(report.totalChecks() >= 40, "Expected rich multi-mode checks, got " + report.totalChecks());
        assertEquals(0, report.failureCount());

        boolean sawEager = false;
        boolean sawSameDiff = false;
        boolean sawFOrder = false;
        boolean sawStrided = false;
        for (CaseResult r : report.getResults()) {
            if (r.getMode() == CheckMode.EAGER) sawEager = true;
            if (r.getMode() == CheckMode.SAMEDIFF_DSP) sawSameDiff = true;
            if (r.getMode() == CheckMode.LAYOUT_F_ORDER) sawFOrder = true;
            if (r.getMode() == CheckMode.LAYOUT_STRIDED_VIEW) sawStrided = true;
        }
        assertTrue(sawEager && sawSameDiff && sawFOrder && sawStrided,
                "Verifier must exercise EAGER, SAMEDIFF_DSP, LAYOUT_F_ORDER, and LAYOUT_STRIDED_VIEW");

        // Dry-run verification must cleanly unload the bundle afterward
        assertNull(KernelSpecContract.contract("dsl_ts_mish_v1"),
                "verifyBundleResource must leave registry clean after dry run");
    }

    @Test
    public void loadVerifiedCommitsPassingBundleAndRejectsBuggyKernelAtomically() {
        String goodBundle = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"verified-good-sq\","
                + "\"ops\": [{"
                + "  \"name\": \"tester_good_sq_v1\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 1,"
                + "  \"body\": {\"op\": \"ADD\", \"args\": [{\"op\": \"MUL\", \"args\": [{\"input\": 0}, {\"input\": 0}]}, {\"const\": 1.0}]}"
                + "}],"
                + "\"tests\": [{"
                + "  \"op\": \"tester_good_sq_v1\","
                + "  \"name\": \"sq_plus_1_f32\","
                + "  \"dtype\": \"F32\","
                + "  \"inputs\": [{\"shape\": [2, 2], \"dtype\": \"F32\", \"data\": [-2.0, 0.0, 1.5, \"NaN\"]}],"
                + "  \"expectedOutputs\": [{\"shape\": [2, 2], \"dtype\": \"F32\", \"data\": [5.0, 1.0, 3.25, \"NaN\"]}],"
                + "  \"atol\": 1e-4, \"rtol\": 1e-4"
                + "}]}";

        KernelSpecVerificationReport ok = KernelSpecSideLoader.loadVerified(goodBundle);
        assertTrue(ok.isPassed(), ok.format());
        assertNotNull(KernelSpecContract.contract("tester_good_sq_v1"),
                "passing loadVerified must keep bundle loaded");

        INDArray probe = Nd4j.create(new float[]{3.0f});
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("tester_good_sq_v1").addInputs(probe).build());
        assertEquals(10.0, out[0].getDouble(0), 1e-4);

        // Now submit a deliberately buggy kernel whose body adds +2.0 instead of +1.0
        String buggyBundle = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"verified-buggy-sq\","
                + "\"ops\": [{"
                + "  \"name\": \"tester_buggy_sq_v1\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 1,"
                + "  \"body\": {\"op\": \"ADD\", \"args\": [{\"op\": \"MUL\", \"args\": [{\"input\": 0}, {\"input\": 0}]}, {\"const\": 2.0}]}"
                + "}],"
                + "\"tests\": [{"
                + "  \"op\": \"tester_buggy_sq_v1\","
                + "  \"name\": \"sq_plus_1_expected\","
                + "  \"dtype\": \"F32\","
                + "  \"inputs\": [{\"shape\": [3], \"dtype\": \"F32\", \"data\": [-2.0, 0.0, 3.0]}],"
                + "  \"expectedOutputs\": [{\"shape\": [3], \"dtype\": \"F32\", \"data\": [5.0, 1.0, 10.0]}],"
                + "  \"atol\": 1e-4, \"rtol\": 1e-4"
                + "}]}";

        // Dry-run must report failure without throwing
        KernelSpecVerificationReport badReport = KernelSpecTester.verifyBundleJson(buggyBundle);
        assertFalse(badReport.isPassed(), "Buggy kernel MUST fail verification");
        assertTrue(badReport.failureCount() >= 1);
        assertTrue(badReport.format().contains("mismatch"), badReport.format());

        // Transactional loadVerified must throw AND roll back registration
        assertThrows(IllegalStateException.class, () -> KernelSpecSideLoader.loadVerified(buggyBundle));
        assertNull(KernelSpecContract.contract("tester_buggy_sq_v1"),
                "failed loadVerified must automatically unload the buggy bundle");
    }

    @Test
    public void verifyOverrideChecksNewMathAndCleanInTreeRestore() {
        String overrideBundle = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"tester-override-elu\","
                + "\"ops\": [{"
                + "  \"name\": \"elu\","
                + "  \"override\": \"math\","
                + "  \"body\": {"
                + "    \"op\": \"SELECT\","
                + "    \"args\": ["
                + "      {\"op\": \"CMP_GT\", \"args\": [{\"input\": 0}, {\"const\": 0.0}]},"
                + "      {\"input\": 0},"
                + "      {\"op\": \"MUL\", \"args\": [{\"const\": 0.25}, {\"input\": 0}]}"
                + "    ]"
                + "  }"
                + "}],"
                + "\"tests\": [{"
                + "  \"op\": \"elu\","
                + "  \"name\": \"leaky_025_f32\","
                + "  \"dtype\": \"F32\","
                + "  \"inputs\": [{\"shape\": [2, 2], \"dtype\": \"F32\", \"data\": [-4.0, -2.0, 0.0, 3.0]}],"
                + "  \"expectedOutputs\": [{\"shape\": [2, 2], \"dtype\": \"F32\", \"data\": [-1.0, -0.5, 0.0, 3.0]}],"
                + "  \"atol\": 1e-4, \"rtol\": 1e-4"
                + "}]}";

        KernelSpecVerificationReport report = KernelSpecTester.verifyBundleJson(overrideBundle);
        assertTrue(report.isPassed(), report.format());
        boolean sawRestore = false;
        for (CaseResult r : report.getResults()) {
            if (r.getMode() == CheckMode.OVERRIDE_RESTORE && r.isPassed()) {
                sawRestore = true;
            }
        }
        assertTrue(sawRestore, "Override dry-run must verify OVERRIDE_RESTORE back to in-tree baseline");
    }

    @Test
    public void verifyLoadedOpProgrammaticApi() {
        String bundle = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"prog-blend\","
                + "\"ops\": [{"
                + "  \"name\": \"tester_blend_v1\","
                + "  \"category\": \"BINARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 2,"
                + "  \"shapeRule\": \"BROADCAST_INPUTS\","
                + "  \"body\": {"
                + "    \"op\": \"ADD\","
                + "    \"args\": ["
                + "      {\"op\": \"MUL\", \"args\": [{\"const\": 0.75}, {\"input\": 0}]},"
                + "      {\"op\": \"MUL\", \"args\": [{\"const\": 0.25}, {\"input\": 1}]}"
                + "    ]"
                + "  }"
                + "}]}";
        KernelSpecSideLoader.loadFromJson(bundle);

        INDArray a = Nd4j.create(new float[][]{{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
        INDArray b = Nd4j.create(new float[][]{{10.0f, 20.0f, 30.0f}});
        INDArray expected = a.mul(0.75f).add(b.mul(0.25f));

        KernelSpecVerificationReport report = KernelSpecTester.verifyLoadedOp(
                "tester_blend_v1",
                TestCase.of("broadcast_2d_1x3", new INDArray[]{a, b}, expected, 1e-4)
        );
        assertTrue(report.isPassed(), report.format());
        assertEquals(4, report.totalChecks(), "Expected EAGER, SAMEDIFF_DSP, LAYOUT_F_ORDER, LAYOUT_STRIDED_VIEW");
    }
}
