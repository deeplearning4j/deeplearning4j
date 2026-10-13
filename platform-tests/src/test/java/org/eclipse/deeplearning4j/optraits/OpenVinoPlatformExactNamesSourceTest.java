/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership. Unless required by applicable law or agreed
 * to in writing, software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
 * or implied. See the License for the specific language governing permissions
 * and limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/** Source-contract regressions; these do not substitute for native/backend execution parity. */
class OpenVinoPlatformExactNamesSourceTest {
    private static final Pattern QUOTED = Pattern.compile("\"([^\"]+)\"");
    private static final Pattern DECLARATION = Pattern.compile(
            "(?:DECLARE_[A-Z_]+|REGISTER_H)\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_]*)");
    private static final Pattern LEGACY_NAME = Pattern.compile(
            "String\\s+opName\\s*\\(\\s*\\)\\s*\\{\\s*return\\s+\"([^\"]+)\"\\s*;");

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run this source-contract test from the DL4J checkout/platform-tests");
    }

    private static String source(String relative) throws IOException {
        return Files.readString(root().resolve(relative));
    }

    private static String platform(String relative) throws IOException {
        return source("libnd4j/include/ops/declarable/platform/" + relative);
    }

    private static Set<String> matches(Pattern pattern, String text) {
        Set<String> names = new HashSet<>();
        Matcher matcher = pattern.matcher(text);
        while (matcher.find()) names.add(matcher.group(1));
        return names;
    }

    private static void collect(Path directory, String suffix, Pattern pattern, Set<String> names)
            throws IOException {
        try (Stream<Path> files = Files.walk(directory)) {
            for (Path path : (Iterable<Path>) files.filter(p -> p.toString().endsWith(suffix))::iterator) {
                names.addAll(matches(pattern, Files.readString(path)));
            }
        }
    }

    private static Set<String> declaredNames() throws IOException {
        Set<String> names = new HashSet<>();
        Path ops = root().resolve("libnd4j/include/ops/declarable");
        collect(ops.resolve("headers"), ".h", DECLARATION, names);
        // DECLARE_SYN lives with the native implementation, not in public headers.
        collect(ops.resolve("generic"), ".cpp", DECLARATION, names);
        return names;
    }

    private static Set<String> publicOpNames() throws IOException {
        Set<String> names = declaredNames();
        // Legacy ops use a typed family/opNum identity; their exact public name is opName(),
        // not a fabricated named custom-op alias. Reading source needs no installed backend.
        collect(root().resolve("nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java"),
                ".java", LEGACY_NAME, names);
        return names;
    }

    @Test
    void openVinoAdmitsOnlyExactNativeNamesAndDeclaredAliases() throws IOException {
        String cpp = source("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp");
        Matcher table = Pattern.compile("mappable = \\{([\\s\\S]*?)\\n  \\};").matcher(cpp);
        assertTrue(table.find(), "Missing OpenVINO admission table");
        Set<String> admitted = matches(QUOTED, table.group(1));
        Set<String> unknown = new HashSet<>(admitted);
        unknown.removeAll(publicOpNames());
        assertTrue(unknown.isEmpty(), "OpenVINO fabricated/non-native names: " + unknown);
        for (String exact : List.of("pow", "Pow", "conv3dnew", "lrelu", "Where", "where_np",
                "multi_head_dot_product_attention", "Sub", "Mul", "RDiv", "mMul", "get_rows", "Pack")) {
            assertTrue(admitted.contains(exact), "Lost exact native identity/declared alias: " + exact);
        }
        for (String invented : List.of("Add", "MatMul", "Conv3d", "conv3d", "LeakyRelu", "WhereNp",
                "multi_head_attention", "one_hot", "subtract_scalar", "multiply_scalar", "divide_scalar")) {
            assertFalse(admitted.contains(invented), "Fabricated alias admitted: " + invented);
        }
    }

    @Test
    void scalarPowAndBinaryPowHaveDifferentLoweringContracts() throws IOException {
        String cpp = source("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp");
        assertTrue(cpp.contains("slot.legacy.legacyOpType == LEGACY_SCALAR"));
        assertTrue(cpp.contains("slot.legacy.legacyOpNum == 31"));
        assertTrue(cpp.contains("slot.wiring.numInputs == 1"));
        assertTrue(cpp.contains("slot.args.tArgs != nullptr"));
        assertTrue(cpp.contains("slots[s].args.tArgs[0]"));
        assertTrue(cpp.contains("else if (opName == \"pow\")"));
        assertTrue(cpp.contains("else if (opName == \"Pow\")"));
        assertFalse(cpp.contains("opName == \"pow\" || opName == \"Pow\""));
        assertTrue(cpp.contains("if (!isOvPowerContract(slots[i])) return false;"));
    }

    @Test
    void namedPowerHelpersRegisterTheActualBinaryDeclaration() throws IOException {
        assertTrue(declaredNames().contains("Pow"));
        assertFalse(declaredNames().contains("pow"), "Legacy scalar pow must not become a custom declaration");
        // MLIR binary helpers are stamped by SD_MLIR_BINARY(Op, kernel, dtypes...), which expands to
        // DECLARE_PLATFORM/PLATFORM_IMPL/PLATFORM_CHECK(Op, ENGINE_MLIR).
        String mlirBinary = platform("mlir/elementwise/binary_ops.cpp");
        assertTrue(mlirBinary.contains("PLATFORM_IMPL(OP, ENGINE_MLIR)"));
        assertTrue(mlirBinary.contains("SD_MLIR_BINARY(Pow, \"Pow\","));
        assertFalse(Pattern.compile("SD_MLIR_BINARY\\(\\s*pow\\s*,").matcher(mlirBinary).find());
        for (String path : List.of("armcompute/pow.cpp", "accelerate/transcendental.cpp", "mkldnn/pow.cpp")) {
            String cpp = platform(path);
            assertTrue(cpp.contains("PLATFORM_IMPL(Pow,"), path);
            assertTrue(cpp.contains("PLATFORM_CHECK(Pow,"), path);
            assertFalse(Pattern.compile("PLATFORM_(?:IMPL|CHECK)\\(\\s*pow\\s*,").matcher(cpp).find(), path);
        }
        for (String path : List.of("armcompute/armcomputeUtils.h", "accelerate/accelerateUtils.h",
                "mkldnn/mkldnnUtils.h")) {
            assertTrue(platform(path).contains("DECLARE_PLATFORM(Pow,"), path);
        }
        // The MPS Pow helper was a host powf loop behind a Metal engine tag (no device work, so it
        // could not beat native); it is gone, with its declaration.
        assertFalse(platformExists("mps/mps_elementwise.mm"));
        assertFalse(platform("mps/mpsUtils.h").contains("DECLARE_PLATFORM(Pow,"));
    }

    private static boolean platformExists(String relative) {
        return Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/" + relative));
    }

    @Test
    void correctedHelpersAndMlirDispatchKeepExactContracts() throws IOException {
        Set<String> declared = declaredNames();
        for (String name : List.of("clipbyvalue", "thresholdedrelu", "lrelu", "hardsigmoid", "silu", "silu_bp",
                "onehot", "maxpool3dnew", "avgpool3dnew")) assertTrue(declared.contains(name), name);
        for (String path : List.of("armcompute/clip_by_value.cpp", "accelerate/comparison.cpp")) {
            String cpp = platform(path);
            assertTrue(cpp.contains("PLATFORM_IMPL(clipbyvalue,"), path);
            assertTrue(cpp.contains("PLATFORM_CHECK(clipbyvalue,"), path);
            assertTrue(cpp.contains("block.width() != 1 || block.numT() < 2"), path);
        }
        assertTrue(platform("armcompute/thresholded_relu.cpp").contains("float theta = 0.0f;"));
        // MPS clipbyvalue/hardsigmoid were host loops and lrelu a 1-D MPSImage (width = length, past the
        // Metal texture limit) with a per-call copy and wait: none could beat native, so all are gone.
        for (String gone : List.of("mps/mps_math.mm", "mps/mps_activations.mm", "mps/mps_activations_ext.mm"))
            assertFalse(platformExists(gone), gone);
        String mpsHeader = platform("mps/mpsUtils.h");
        for (String name : List.of("clipbyvalue", "lrelu", "hardsigmoid"))
            assertFalse(mpsHeader.contains("DECLARE_PLATFORM(" + name + ","), name);
        assertTrue(platform("accelerate/elementwise.cpp").contains("PLATFORM_IMPL(silu,"));
        assertTrue(platform("accelerate/gradients.cpp").contains("PLATFORM_IMPL(silu_bp,"));
        assertTrue(platform("cudnn/transform.cu").contains("PLATFORM_IMPL(silu,"));
        String mlirBinary = platform("mlir/elementwise/binary_ops.cpp");
        assertTrue(mlirBinary.contains("executeMlir(kernel, block, inputs, outputs)"));
        assertTrue(mlirBinary.contains("SD_MLIR_BINARY(Pow, \"Pow\","));
        String accelerateWhere = platform("accelerate/select.cpp");
        assertTrue(accelerateWhere.contains("PLATFORM_IMPL(Where,"));
        assertTrue(accelerateWhere.contains("if (block.width() != 3) return false;"));
        assertTrue(accelerateWhere.contains("condition->dataType() != x->dataType()"));
        String where = platform("mlir/elementwise/comparison_ops.cpp");
        assertTrue(where.contains("executeMlir(\"Where\""));
        assertTrue(where.contains("if (block.width() != 3) return false;"));
        // The MLIR params-overload helpers (onehot zero-filled, the 3D pools never compiled, conv/
        // reduce/shape/... misread or ignored their args) are gone; nothing may forward declarable
        // iArgs to the engine's params overload again.
        for (String family : List.of("reduce", "nn", "blas", "loss", "image", "embedding", "shape", "rnn")) {
            assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/mlir").resolve(family)), family);
        }
        assertFalse(platform("mlir/mlirUtils.h").contains("inline Status executeMlirEx("));
    }

    @Test
    void whereAndAssignAreNotMiswiredAsEquivalentAliases() throws IOException {
        String cpp = source("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp");
        assertTrue(cpp.contains("ov::op::v3::NonZero"), "Unary Where must produce coordinates");
        assertTrue(cpp.contains("ov::op::v1::Transpose>(coordinates, order)"));
        assertTrue(cpp.contains("where_np coordinate output count does not match rank"));
        assertTrue(cpp.contains("where_np masked vector/TAD consumption is not a Select contract"));
        assertTrue(cpp.contains("ov::op::v1::Select>(condition, scalarY, inputs[1])"));
        assertTrue(cpp.contains("opName == \"assign\" && inputs.size() == 2"));
        assertTrue(cpp.contains("ov::op::v3::Broadcast>(inputs[1], target"), "Assign/set/copy must copy Y, not X");
    }
}
