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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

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
@Tag(TagNames.BACKEND_FREE)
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
    void openVinoAdmissionHasNoIdentityCatalog() throws IOException {
        String cpp = source("libnd4j/include/graph/cpu/OpenVinoGraphBackend.cpp")
                .replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", "");
        assertFalse(cpp.contains("StructuralKind.h"));
        assertFalse(cpp.contains("StructuralOpKind"));
        assertFalse(cpp.contains("ovDispatchName"));
        assertFalse(Pattern.compile("(?:opName|ident\\.opName)\\s*==\\s*\"").matcher(cpp).find());
        // describeLayoutContract/describeMatmulContract/describeConvolutionContract are no longer
        // called from this file directly: RowDispatchSelect.cpp's shared selectProgram() (run once,
        // centrally, for every lane) now resolves all three contracts before this backend ever sees
        // a slot, and hands it the already-decoded RowDispatch/WindowRegion instead. The call this
        // backend makes into that one shared admission/dispatch entry point is what proves it holds
        // no identity catalog of its own.
        assertTrue(cpp.contains("kernelspec::dispatchSlot("));
    }

    /**
     * ADR-0184 section 5: the translation configures every numeric knob the vendor exposes. For OpenVINO that is one
     * option map ({@code openVinoCompileOptions}), read by the one {@code compile_model} call, by the core's
     * default and by the compile fingerprint that keys the cache, so no compile runs outside it and no knob is in
     * the contract without being in the key. A source contract: the runtime half, that each knob prints in a real
     * compile's fingerprint, is OpenVinoCompileConfigCacheKeyTest#numericContractKeysTheCompiledModel.
     */
    @Test
    void everyOpenVinoCompileRunsUnderTheOneCentralNumericContract() throws IOException {
        final String lanePath = "libnd4j/include/graph/cpu/";
        final Pattern compileCall = Pattern.compile("compile_model\\s*\\(");
        String backend = source(lanePath + "OpenVinoGraphBackend.cpp").replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", "");
        // One compile site, and it passes the one option map: a second compile_model call anywhere in the OpenVINO
        // sources would run outside the numeric contract and outside the fingerprint.
        Matcher compiles = compileCall.matcher(backend);
        assertTrue(compiles.find(), "the backend compiles through ov::Core::compile_model");
        assertFalse(compiles.find(), "exactly one compile_model call site in OpenVinoGraphBackend.cpp");
        assertTrue(backend.contains("ov::AnyMap options = openVinoCompileOptions(config);"));
        assertTrue(backend.contains("core_.compile_model(model, \"CPU\", options)"));
        for (String file : List.of("OpenVinoKernelExprLane.cpp", "OpenVinoKernelExprLane.h", "OpenVinoGraphBackend.h")) {
            String text = source(lanePath + file).replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", "");
            assertFalse(compileCall.matcher(text).find(), file + " compiles no model of its own");
        }
        // The core's own default is the same map (the constructor's one set_property), not a second list, and the
        // fingerprint that is stamped on the model and mixed into the lane's emission key is printed from it.
        assertTrue(backend.contains(
                "core_.set_property(\"CPU\", openVinoCompileOptions(openVinoCompileConfig(ov::element::f32)))"));
        assertTrue(backend.contains("for (const auto& [name, value] : openVinoCompileOptions(config))"));
        // The map holds every numeric knob the vendored plugin exposes (properties.hpp, intel_cpu/properties.hpp).
        int start = backend.indexOf("static ov::AnyMap openVinoCompileOptions(");
        assertTrue(start >= 0, "openVinoCompileOptions");
        String options = backend.substring(start, backend.indexOf("\n}\n", start));
        for (String property : List.of(
                "ov::hint::inference_precision(config.precision)",
                "ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)",
                "ov::hint::dynamic_quantization_group_size(uint64_t{0})",
                "ov::hint::kv_cache_precision(ov::element::f32)",
                "ov::intel_cpu::denormals_optimization(false)")) {
            assertTrue(options.contains(property), "the numeric contract names " + property);
        }
        assertFalse(backend.contains("ExecutionMode::PERFORMANCE"), "no compile runs in PERFORMANCE mode");
        assertFalse(backend.contains("denormals_optimization(true)"), "no compile flushes denormals");
    }

    @Test
    void vendorMathUsesSharedBodiesAndOrderedFusionInvariant() throws IOException {
        for (String lane : List.of("OpenVino", "OneDnnGraph")) {
            String cpp = source("libnd4j/include/graph/cpu/" + lane + "KernelExprLane.cpp")
                    .replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", "");
            // metaLaneLowerableRow no longer exists: every lane now declares its covered ExprOps
            // through the shared kernelspec::ExprLaneTable<...> (map/supply/reject), never a private
            // per-row lowerability catalog -- the generic table type name is the current proof.
            assertTrue(cpp.contains("kernelspec::ExprLaneTable<"), lane);
            assertFalse(cpp.contains("perElementOnly"), lane);
        }
        String cpp = source("libnd4j/include/graph/cpu/OneDnnGraphBackend.cpp");
        assertTrue(cpp.contains("outputProducer.find(slots[s].wiring.inputSourceIndices[input])"));
        assertFalse(cpp.contains("const int producerSlot = slots[s].wiring.inputSourceIndices[input]"));
        assertTrue(cpp.contains("THROW_EXCEPTION(\"oneDNN ordered operand names an input the slot's wiring does not hold\")"));
        // oneDnnWindowContract/describeConvolutionContract moved out of this file: window/convolution
        // geometry is decoded once, centrally, by kernelspec::decodeWindowRegion (ConvolutionContract.cpp's
        // describeConvolutionContract, through WindowInvocation.h) -- OneDnnGraphKernelExprLane.cpp calls
        // it the same way OpenVinoKernelExprLane.cpp and the cuDNN/oneDNN platform helpers do, never
        // re-deriving the geometry locally.
        String lane = source("libnd4j/include/graph/cpu/OneDnnGraphKernelExprLane.cpp");
        assertTrue(lane.contains("kernelspec::decodeWindowRegion("));
    }

    @Test
    void namedPowerHelpersRegisterTheActualBinaryDeclaration() throws IOException {
        assertTrue(declaredNames().contains("Pow"));
        assertFalse(declaredNames().contains("pow"), "Legacy scalar pow must not become a custom declaration");
        // MLIR eager helpers are derived from the central rows and register under the row's
        // registered op name and descriptor hash (Pow's row names the binary declaration), never
        // a hand-written spelling.
        String mlirBridge = platform("mlir/mlirUtils.cpp");
        assertTrue(mlirBridge.contains("PlatformHelper(row.opName.c_str(), samediff::ENGINE_MLIR)"));
        assertTrue(mlirBridge.contains("_hash = row.opHash;"));
        assertFalse(Pattern.compile("\"[Pp]ow\"").matcher(mlirBridge).find());
        // ACL's and oneDNN's hand-written Pow pairs are gone too (their pow.cpp files with them): every
        // vendor reaches the binary Pow declaration through a central ELEMENTWISE_BINARY/1 row.
        for (String path : List.of("armcompute/pow.cpp", "mkldnn/pow.cpp"))
            assertFalse(platformExists(path), path);
        // Accelerate's Pow moved to the central ELEMENTWISE_BINARY/1 table (ADR-0159 Section 3a):
        // accelerateOps.cpp's addBinaryMathRows registers "vforce_pow_{f32,f64}" through
        // AccelerateBinaryMathPrimitive instead of a per-op PLATFORM_IMPL/PLATFORM_CHECK(Pow,...) pair.
        // The old pair's file, transcendental.cpp, is deleted (vendorRows1); there is no
        // "accelerate/pow.cpp" to assert against here.
        assertFalse(Files.exists(root().resolve(
                "libnd4j/include/ops/declarable/platform/accelerate/transcendental.cpp")));
        // With no PLATFORM_IMPL(Pow, ...) left, a DECLARE_PLATFORM(Pow, ...) would be an orphan class.
        for (String path : List.of("armcompute/armcomputeUtils.h", "accelerate/accelerateUtils.h",
                "mkldnn/mkldnnUtils.h")) {
            assertFalse(Pattern.compile("DECLARE_PLATFORM\\(\\s*[Pp]ow\\s*,").matcher(platform(path)).find(), path);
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
        // Accelerate's clipbyvalue is the ELEMENTWISE/1 ACTIVATION CLAMP row (one vDSP_vclip call over the two
        // operand bounds, accelerateOps.cpp's addActivationRows), so its hand pair is gone from comparison.cpp
        // and from accelerateUtils.h. ACL's clip and thresholdedrelu pairs became central rows too (aclOps.cpp),
        // so their files are gone.
        String accelerateClip = platform("accelerate/comparison.cpp");
        assertFalse(accelerateClip.contains("PLATFORM_IMPL(clipbyvalue,"));
        assertFalse(accelerateClip.contains("PLATFORM_CHECK(clipbyvalue,"));
        assertFalse(platform("accelerate/accelerateUtils.h").contains("DECLARE_PLATFORM(clipbyvalue,"));
        assertTrue(platform("accelerate/accelerateOps.cpp").contains("addActivationRows"));
        for (String gone : List.of("armcompute/clip_by_value.cpp", "armcompute/thresholded_relu.cpp"))
            assertFalse(platformExists(gone), gone);
        // MPS clipbyvalue/hardsigmoid were host loops and lrelu a 1-D MPSImage (width = length, past the
        // Metal texture limit) with a per-call copy and wait: none could beat native, so all are gone.
        for (String gone : List.of("mps/mps_math.mm", "mps/mps_activations.mm", "mps/mps_activations_ext.mm"))
            assertFalse(platformExists(gone), gone);
        String mpsHeader = platform("mps/mpsUtils.h");
        for (String name : List.of("clipbyvalue", "lrelu", "hardsigmoid"))
            assertFalse(mpsHeader.contains("DECLARE_PLATFORM(" + name + ","), name);
        // silu is a central ELEMENTWISE/1 activation row on cuDNN (CUDNN_ACTIVATION_SWISH is one vendor function);
        // Accelerate has no silu row (no single vDSP/vForce function computes x * sigmoid(x), so it would be
        // several vendor calls feeding one output, ADR-0184) and no silu_bp helper. Accelerate's elementwise.cpp
        // (every pair became a central activation row; only the single-vendor-function rows relu, relu6/clamp
        // and tanh remain), its gradients.cpp (softmax_bp and the *_bp activations composed several vendor
        // calls, so they run natively) and cuDNN's transform.cu are gone.
        assertFalse(platformExists("accelerate/elementwise.cpp"));
        assertFalse(platformExists("accelerate/gradients.cpp"));
        assertFalse(platform("accelerate/accelerateUtils.h").contains("DECLARE_PLATFORM(softmax_bp,"));
        assertFalse(platformExists("cudnn/transform.cu"));
        String mlirBridge = platform("mlir/mlirUtils.cpp");
        assertTrue(mlirBridge.contains("executeMlirHelper(_identity, block, outputs)"));
        // Accelerate has no Where helper (ADR-0159 G18: the former PLATFORM_IMPL(Where) was a plain C loop).
        assertFalse(platform("accelerate/select.cpp").contains("PLATFORM_IMPL(Where,"));
        // MLIR Where (like every MLIR eager helper) has no hand-written arity gate: the central row
        // and the lane's per-call admission decide it.
        assertFalse(Files.exists(root().resolve(
                "libnd4j/include/ops/declarable/platform/mlir/elementwise/comparison_ops.cpp")));
        assertFalse(mlirBridge.contains("Where"));
        // The MLIR params-overload helpers (onehot zero-filled, the 3D pools never compiled, conv/
        // reduce/shape/... misread or ignored their args) are gone; nothing may forward declarable
        // iArgs to the engine's params overload again.
        for (String family : List.of("reduce", "nn", "blas", "loss", "image", "embedding", "shape", "rnn")) {
            assertFalse(Files.exists(root().resolve("libnd4j/include/ops/declarable/platform/mlir").resolve(family)), family);
        }
        assertFalse(platform("mlir/mlirUtils.h").contains("inline Status executeMlirEx("));
    }

    /** The registration that starts at {@code start}, up to its registerSpec call. */
    private static String registration(String table, String start) {
        int from = table.indexOf(start);
        assertTrue(from >= 0, "the op table has no registration starting " + start);
        int to = table.indexOf(".registerSpec(", from);
        assertTrue(to > from, "the registration starting " + start + " is never registered");
        return table.substring(from, to);
    }

    /**
     * OpenVinoGraphBackend.cpp names no op ({@link #openVinoAdmissionHasNoIdentityCatalog}), so the Where and assign
     * contracts are held where they now live: the central rows, the central coordinate contract and the lane's vendor
     * translation of them (ADR-0184).
     */
    @Test
    void whereAndAssignAreNotMiswiredAsEquivalentAliases() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/OpenVinoKernelExprLane.cpp");
        String table = source("libnd4j/include/graph/kernelspec/impl/KernelSpecOpTable.cpp");
        // The one-input Where produces coordinates, never a Select: NonZero's [rank, count] matrix is where_np's
        // output per axis (a Gather row each) and Where's [count, rank] matrix once transposed.
        assertTrue(lane.contains("std::make_shared<ov::op::v3::NonZero>(truthOf(condition), ov::element::i64)"),
                "Unary Where must produce coordinates");
        assertTrue(lane.contains("std::make_shared<ov::op::v1::Transpose>(matrix, order->output(0))"));
        assertTrue(lane.contains("std::make_shared<ov::op::v8::Gather>(matrix, row->output(0), axis0->output(0))"));
        assertTrue(lane.contains("more coordinate outputs than condition axes"));
        assertTrue(source("libnd4j/include/graph/kernelspec/impl/CoordinateCompactionContract.cpp")
                .contains("coordinate output count does not match rank"));
        // The three-input Where is the central select(truthy(condition), x, y), which the lane maps onto v1::Select.
        String where = registration(table, "KernelSpecBuilder where(\"Where\");");
        assertTrue(where.contains("CompactionKind::WHERE_COORDINATES"), "the one-input Where is the coordinate form");
        assertTrue(where.contains("select(truthy(g.input(0)), g.input(1), g.input(2))"));
        assertTrue(lane.contains(".map(ExprOp::SELECT, kexprSelect, nullptr, \"ov::op::v1::Select\")"));
        // assign(x, y) and the pairwise/broadcast CopyPws and Copy2 copy Y; only the one-input transform Assign copies X.
        String assign = registration(table, "KernelSpecBuilder(\"assign\")");
        assertTrue(assign.contains("g.input(1)") && !assign.contains("g.input(0)"), "Assign/set/copy must copy Y, not X");
        assertTrue(table.contains("legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::CopyPws, \"assign\")"));
        assertTrue(table.contains("legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Copy2, \"assign\")"));
        assertTrue(table.contains("legacyAlias(graph::LEGACY_BROADCAST, broadcast::CopyPws, \"assign\")"));
        assertTrue(table.contains("legacyAlias(graph::LEGACY_TRANSFORM_ANY, transform::Assign, \"identity\")"));
    }
}
