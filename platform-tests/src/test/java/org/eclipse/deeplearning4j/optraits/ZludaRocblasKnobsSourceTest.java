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
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source identities only; this is not backend execution/parity evidence (the source-contract tier).
 *
 * <p>The ZLUDA determinism-knob census (u35-zluda-knobs, U34's F-A half already pinned the
 * math-mode flag): ZLUDA is a pinned upstream binary release (libnd4j/cmake/Dependencies.cmake
 * downloads vosen/ZLUDA v7-preview.8 by SHA256), so its knobs are reachable only through what the
 * artifact itself exposes. What it exposes, and what this test holds the tree to:
 * <ol>
 *   <li>the rocBLAS atomics default is pulled through the documented per-process route,
 *       ROCBLAS_DEFAULT_ATOMICS_MODE=0 (rocBLAS env-variables page: read at rocblas_create_handle),
 *       set before both cublasCreate_v2 sites and never clobbering a carried value;</li>
 *   <li>the PEDANTIC math mode is declared unreachable on ZLUDA (supportsCublasPedanticMathMode)
 *       and every PEDANTIC site states the refusal in its DSP diagnostics instead of silently
 *       pretending;</li>
 *   <li>zluda_amd's contraction order is VENDOR (rocBLAS chooses it, ContractionUlpBounds.h), so a
 *       comparison holds it to the envelope — never an assumed-deterministic figure.</li>
 * </ol>
 */
@Tag(TagNames.BACKEND_FREE)
class ZludaRocblasKnobsSourceTest {
    private static final Pattern SET_ATOMICS_ENV =
            Pattern.compile("setenv\\(\"ROCBLAS_DEFAULT_ATOMICS_MODE\", \"0\", 1\\)");

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    private static String source(String relative) throws IOException {
        return Files.readString(root().resolve(relative));
    }

    /** The declaration of every ZLUDA knob state, with its evidence. */
    @Test
    void theKnobCensusIsDeclaredInZludaRuntime() throws IOException {
        final String zludaRuntime = source("libnd4j/include/execution/ZludaRuntime.h");
        assertTrue(zludaRuntime.contains("ROCBLAS_DEFAULT_ATOMICS_MODE"),
                "ZludaRuntime.h must state the env-var route");
        assertTrue(
                SET_ATOMICS_ENV.matcher(zludaRuntime).find(),
                "ZludaRuntime.h must set ROCBLAS_DEFAULT_ATOMICS_MODE to 0 with overwrite-once semantics");
        assertTrue(zludaRuntime.contains("getenv(\"ROCBLAS_DEFAULT_ATOMICS_MODE\")"),
                "a process value the caller already carried is never clobbered");
        assertTrue(zludaRuntime.contains("supportsCublasPedanticMathMode()"),
                "the PEDANTIC refusal gate must be declared next to the other capability gates");
        // The doc must carry the evidence, not a bare claim: the two FromCuda arms and the stub
        assertTrue(zludaRuntime.contains("rocblas_xf32_xdl_math_op"),
                "the PEDANTIC refusal cites ZLUDA's own FromCuda arms");
        assertTrue(zludaRuntime.contains("rocblas_create_handle"),
                "the env-var route cites where ZLUDA creates the internal rocblas_handle");
    }

    /** Both cublasCreate sites set the env var before their create, and both carry the census line. */
    @Test
    void bothCublasCreateSitesPullTheEnvVarFirst() throws IOException {
        final String cublasHelper = source("libnd4j/include/helpers/cuda/cublasHelper.cu");
        // Exactly two creates (grep-verified tree-wide), each preceded by the configure call in its function
        final Pattern create = Pattern.compile("cublasCreate_v2\\(");
        final Matcher matcher = create.matcher(cublasHelper);
        int creates = 0;
        while (matcher.find()) creates++;
        assertEquals(2, creates, "a new cublasCreate site must also pull the env var first");
        final Pattern configure = Pattern.compile("zluda::configureRocblasAtomicsDefault\\(\\)");
        int configureCalls = 0;
        final Matcher configureMatcher = configure.matcher(cublasHelper);
        while (configureMatcher.find()) configureCalls++;
        assertEquals(2, configureCalls,
                "each cublasCreate function calls configureRocblasAtomicsDefault before its create");
        assertTrue(cublasHelper.contains("CUBLAS_HANDLE_MODE: ZLUDA rocBLAS atomics default"),
                "the creation site's census line names the env-var state");
    }

    /** Every PEDANTIC site states the ZLUDA refusal in its DSP diagnostics. */
    @Test
    void everyPedanticSiteStatesTheZludaRefusal() throws IOException {
        final List<String> files = List.of(
                "libnd4j/include/helpers/cuda/cublasHelper.cu",
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_cublas.cu",
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_cuda.cu");
        int pedanticSites = 0;
        for (String file : files) {
            final String text = source(file);
            int inFile = 0;
            // Every PEDANTIC set goes through zluda::cublasHandleMathMode, the plain and the ternary form alike.
            final Matcher matcher = Pattern.compile("cublasHandleMathMode\\([^;]*CUBLAS_PEDANTIC_MATH").matcher(text);
            while (matcher.find()) inFile++;
            pedanticSites += inFile;
            if (inFile > 0) {
                assertTrue(text.contains("ZLUDA declines"),
                        file + " has a PEDANTIC set but no ZLUDA refusal census line");
                assertTrue(text.contains("supportsCublasPedanticMathMode()"),
                        file + " must gate the census on the declared capability, not on a bare HAVE_ZLUDA");
            }
        }
        assertTrue(pedanticSites >= 4,
                "the four deterministic-window PEDANTIC sites must exist for this census to cover them: "
                        + pedanticSites);
    }

    /**
     * Native's contraction order on the CUDA family (ContractTemplates.cpp nativeContractionOrder, which ZLUDA's
     * rocBLAS-backed cuBLAS runs under) carries the knob census in its comment and stays VENDOR-ordered.
     */
    @Test
    void theNativeContractionOrderCarriesTheKnobCensus() throws IOException {
        final Path path = root().resolve("libnd4j/include/graph/kernelspec/impl/ContractTemplates.cpp");
        final String text = Files.readString(path);
        assertTrue(text.contains("ContractionOrder nativeContractionOrder("), path + " defines nativeContractionOrder");
        assertTrue(text.contains("NOT_SUPPORTED stub") && text.contains("#1459")
                        && text.contains("ROCBLAS_DEFAULT_ATOMICS_MODE"),
                path + " names the knob state with its evidence");
        assertTrue(text.contains("if (graph::dspIsCudaBuild()) return ContractionOrder::VENDOR;"),
                path + " keeps the CUDA-family GEMM (ZLUDA's rocBLAS included) VENDOR-ordered -- never an "
                        + "assumed-deterministic order");
    }
}
