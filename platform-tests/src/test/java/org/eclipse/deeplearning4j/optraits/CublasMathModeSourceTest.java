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
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source identities only; this is not backend execution/parity evidence (the platform-tests convention for
 * the source-contract tier).
 *
 * <p>Every {@code cublasSetMathMode} call in libnd4j routes its mode argument through
 * {@code zluda::cublasHandleMathMode} (ZludaRuntime.h): the ONE place CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
 * is OR'd into a handle's math mode (ADR-0184 §5's narrower-intermediate rule — without the flag cuBLAS may reduce
 * split-K partials in the OUTPUT type when it is narrower than the compute type, HALF or BF16 under
 * CUBLAS_COMPUTE_32F). Tensor cores stay allowed; TF32 remains only on the ND4J_CUBLAS_TF32 opt-in, which the
 * helper never changes (it only ORs the flag onto whatever base mode the site already chose). On ZLUDA the helper
 * keeps the plain base mode (rocBLAS does not expose the flag).
 */
@Tag(TagNames.BACKEND_FREE)
class CublasMathModeSourceTest {
    private static final Pattern CUBLAS_SET_MATH_MODE = Pattern.compile("cublasSetMathMode\\(");

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    /** Every call site of {@code cublasSetMathMode(} under libnd4j/include, with its full argument text. */
    private static List<String> callSites(String source) {
        final List<String> calls = new ArrayList<>();
        final Matcher matcher = CUBLAS_SET_MATH_MODE.matcher(source);
        while (matcher.find()) {
            // Scan to the matching close paren so multi-line ternary arguments are read whole
            int depth = 1;
            int end = matcher.end();
            while (end < source.length() && depth > 0) {
                final char c = source.charAt(end);
                if (c == '(') depth++;
                else if (c == ')') depth--;
                end++;
            }
            calls.add(source.substring(matcher.start(), end));
        }
        return calls;
    }

    /**
     * Every {@code cublasSetMathMode} call routes its mode through the central helper; the helper itself is
     * defined once, and every file that calls it includes ZludaRuntime.h.
     */
    @Test
    void everyMathModeSiteRoutesThroughTheCentralHelper() throws IOException {
        final Path includeRoot = root().resolve("libnd4j/include");
        final List<Path> callers = new ArrayList<>();
        try (Stream<Path> paths = Files.walk(includeRoot)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                final String name = path.toString();
                if (!(name.endsWith(".cu") || name.endsWith(".cpp") || name.endsWith(".h"))) continue;
                final String text = Files.readString(path);
                if (CUBLAS_SET_MATH_MODE.matcher(text).find()) callers.add(path);
            }
        }
        assertFalse(callers.isEmpty(), "no cublasSetMathMode call site found — the sweep is broken");
        for (Path caller : callers) {
            final String text = Files.readString(caller);
            final List<String> calls = callSites(text);
            assertFalse(calls.isEmpty(), caller + " matched the sweep but parses to no call");
            for (String call : calls) {
                assertTrue(call.contains("zluda::cublasHandleMathMode("),
                        caller + ": cublasSetMathMode does not route its mode through the central helper —"
                                + " without it the handle can reduce split-K partials in a 16-bit output type"
                                + " under CUBLAS_COMPUTE_32F: " + call);
            }
            assertTrue(text.contains("#include <execution/ZludaRuntime.h>"),
                    caller + " calls cublasSetMathMode without including ZludaRuntime.h");
        }
        // The helper is defined exactly once, in the capability header
        final String zludaRuntime = Files.readString(includeRoot.resolve("execution/ZludaRuntime.h"));
        assertEquals(1, callSites(zludaRuntime).size(),
                "ZludaRuntime.h itself must define exactly one cublasSetMathMode-free site; the helper's"
                        + " definition lives there once");
        assertTrue(zludaRuntime.contains("inline cublasMath_t cublasHandleMathMode(cublasMath_t base)"),
                "ZludaRuntime.h must define the central math-mode helper");
        assertTrue(zludaRuntime.contains("supportsCublasReducedPrecisionReductionFlag()"),
                "ZludaRuntime.h must declare the ZLUDA capability gate the helper reads");
        // The doc sites (this test's own text included) name the flag nowhere as a bare set — a bare mode
        // constant would compile but skip the flag
        for (Path caller : callers) {
            final String text = Files.readString(caller);
            for (String line : text.split("\n")) {
                final String trimmed = line.trim();
                if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")) continue;
                assertFalse(CUBLAS_SET_MATH_MODE.matcher(trimmed).find() && !trimmed.contains("cublasHandleMathMode("),
                        caller + ": a code line calls cublasSetMathMode without the helper: " + trimmed);
            }
        }
    }
}
