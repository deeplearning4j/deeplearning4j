/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * ADR-0184 decision 5, as source identities: a translation configures every numeric knob its vendor library exposes,
 * in ONE place per vendor, and every vendor compile site goes through that place.
 *
 * <ul>
 *   <li><b>oneDNN</b> ({@code graph/kernelspec/OneDnnNumerics.*}): every {@code primitive_attr}, every primitive
 *   descriptor and every {@code dnnl::graph::graph} comes from {@code oneDnnStrictAttr()} /
 *   {@code oneDnnStrictGraph()}. A default attr or a one-argument graph takes the process-global fpmath default
 *   ({@code ONEDNN_DEFAULT_FPMATH_MODE}, which can be bf16), so one bypass makes a result depend on the environment.</li>
 *   <li><b>cuDNN</b> ({@code platform/cudnn/cudnnNumerics.h}): the math type, the legacy convolution algorithm
 *   candidates and the backend-API engine configs are admitted only by the policy functions
 *   ({@code cudnnStrictMathType}, {@code cudnnConvAlgoAcceptable}, {@code cudnnEngineConfigNumericsAcceptable}).</li>
 *   <li><b>MIOpen</b> ({@code platform/miopen/miopenBridge.cpp}): every convolution descriptor takes the
 *   deterministic, pedantic-math and no-alternative-fp16 attributes in the one function that creates it.</li>
 * </ul>
 *
 * <p>The scan reads every {@code libnd4j/include} source that names a vendor library, with comments and literals
 * blanked first, so a new file is covered without being listed here. This is not execution evidence: the numerics
 * the configuration produces are exercised by {@code OneDnnNumericsDeterminismTest} (oneDNN, CPU backend) and
 * {@code CudnnConvolutionDeterminismTest} (cuDNN, CUDA backend).
 */
@Tag(TagNames.BACKEND_FREE)
class OneDnnVendorNumericsSourceTest {

    private static final String ONEDNN_NUMERICS_CPP = "graph/kernelspec/impl/OneDnnNumerics.cpp";
    private static final String ONEDNN_NUMERICS_H = "graph/kernelspec/OneDnnNumerics.h";
    private static final String GRAPH_BACKEND_CPP = "graph/cpu/OneDnnGraphBackend.cpp";
    private static final String GRAPH_LANE_CPP = "graph/cpu/OneDnnGraphKernelExprLane.cpp";
    private static final String CUDNN_DIR = "ops/declarable/platform/cudnn/";
    private static final String CUDNN_NUMERICS_H = CUDNN_DIR + "cudnnNumerics.h";
    private static final String CUDNN_UTILS_H = CUDNN_DIR + "cudnnUtils.h";
    private static final String CUDNN_UTILS_CU = CUDNN_DIR + "cudnnUtils.cu";
    private static final String CUDNN_PRIMITIVES_CU = CUDNN_DIR + "cudnnPrimitives.cu";
    private static final String MIOPEN_BRIDGE_CPP = "ops/declarable/platform/miopen/miopenBridge.cpp";

    // Anti-vacuity floors: each is a few below today's count, so a refactor passes but a regex that silently stopped
    // matching (and so "found no violation") does not.
    private static final int MIN_STRICT_ATTR_VARIABLES = 4;
    private static final int MIN_STRICT_GRAPHS = 6;
    private static final int MIN_PRIMITIVE_DESCRIPTORS = 25;
    private static final int MIN_STRICT_REORDERS = 15;
    private static final int MIN_LEGACY_ALGORITHM_QUERIES = 6;
    private static final int MIN_CONVOLUTION_DESCRIPTOR_SETS = 3;
    private static final int MIN_RNN_V8_DESCRIPTOR_SETS = 2;

    private static final Pattern SOURCE_FILE = Pattern.compile("\\.(?:cpp|cc|cu|cuh|h|hpp|mm)$");
    private static final Pattern VENDOR_MARKER = Pattern.compile("dnnl|cudnn|CUDNN|miopen|MIOPEN");
    private static final Pattern RAW_STRING = Pattern.compile("\\bR\"[A-Za-z_]{0,16}\\(");

    // ---- oneDNN ----
    /** A primitive_attr value not built by the helper: declared bare, constructed in place, or a temporary. */
    private static final Pattern RAW_ATTR = Pattern.compile("\\bprimitive_attr\\s*(?:[A-Za-z_]\\w*\\s*)?[;({]");
    /** A graph constructed in place, under either spelling of the namespace. */
    private static final Pattern RAW_GRAPH = Pattern.compile("\\b(?:dnnl::graph|dg)::graph\\s*(?:[A-Za-z_]\\w*\\s*)?[;({]");
    /** A graph constructed from an engine kind under any alias of the namespace. */
    private static final Pattern RAW_GRAPH_BY_KIND =
            Pattern.compile("\\bgraph\\s+[A-Za-z_]\\w*\\s*[({]\\s*(?:dnnl::)?engine::kind\\b");
    private static final Pattern ATTR_INITIALIZER = Pattern.compile("\\bprimitive_attr\\s+[A-Za-z_]\\w*\\s*=\\s*");
    private static final Pattern GRAPH_INITIALIZER =
            Pattern.compile("\\b(?:dnnl::graph|dg)::graph\\s+[A-Za-z_]\\w*\\s*=\\s*");
    private static final Pattern STRICT_ATTR_CALL = Pattern.compile("(?:kernelspec::)?oneDnnStrictAttr\\s*\\(\\s*\\)");
    private static final Pattern STRICT_GRAPH_CALL = Pattern.compile("(?:kernelspec::)?oneDnnStrictGraph\\s*\\(");
    /** {@code X::primitive_desc(...)} and {@code X::primitive_desc name(...)}: a construction, never a reference. */
    private static final Pattern PRIMITIVE_DESC_CONSTRUCTION =
            Pattern.compile("\\bprimitive_desc\\s*(?:[A-Za-z_]\\w*\\s*)?\\(");
    private static final Pattern REORDER_CALL = Pattern.compile("(?<![A-Za-z0-9_])reorder\\s*\\(");
    private static final Pattern NUMERICS_SETTER = Pattern.compile(
            "\\b(?:set_fpmath_mode|set_accumulation_mode|set_deterministic|set_default_fpmath_mode)\\s*\\(");
    private static final Pattern HAVE_ONEDNN_GUARD = Pattern.compile("#\\s*if\\s+HAVE_ONEDNN\\b");

    // ---- cuDNN ----
    private static final Pattern MATH_ENUMERATOR =
            Pattern.compile("\\bCUDNN_(?:DEFAULT_MATH|FMA_MATH|TENSOR_OP_MATH(?:_ALLOW_CONVERSION)?)\\b");
    private static final Pattern CUDNN_SET_CONV_MATH = Pattern.compile("\\bcudnnSetConvolutionMathType\\s*\\(");
    private static final Pattern CUDNN_SET_RNN_MATH = Pattern.compile("\\bcudnnSetRNNMatrixMathType\\s*\\(");
    private static final Pattern CUDNN_SET_RNN_V8 = Pattern.compile("\\bcudnnSetRNNDescriptor_v8\\s*\\(");
    private static final Pattern CUDNN_SET_CONV_DESCRIPTOR =
            Pattern.compile("\\bcudnnSetConvolution(?:2d|Nd)Descriptor\\s*\\(");
    private static final Pattern MEMBER_SET = Pattern.compile("\\.\\s*set\\s*\\(");
    /** {@code <receiver>.conv.set(}: a ConvolutionDesc being described (receiver text in group 1). */
    private static final Pattern CONV_DESCRIPTOR_SET =
            Pattern.compile("\\b((?:[A-Za-z_]\\w*\\s*\\.\\s*)*conv)\\s*\\.\\s*set\\s*\\(");
    private static final Pattern LEGACY_ALGORITHM_QUERY = Pattern.compile(
            "\\bcudnn(?:Find|Get)Convolution(?:Forward|BackwardData|BackwardFilter)Algorithm(?:Ex|_v7)?\\s*\\(");
    private static final Pattern ENGINE_CONFIG_BINDING = Pattern.compile("\\bCUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG\\b");

    // ---- MIOpen ----
    private static final Pattern MIOPEN_CREATE_CONVOLUTION =
            Pattern.compile("\\bmiopenCreateConvolutionDescriptor\\s*\\(");
    private static final Pattern MIOPEN_SET_ATTRIBUTE = Pattern.compile("\\bmiopenSetConvolutionAttribute\\s*\\(");

    private static Map<String, String> vendorSources;

    // ---------------------------------------------------------------- oneDNN

    /**
     * The only code that may construct a {@code primitive_attr} or a {@code dnnl::graph::graph} is the helper: every
     * other file takes the value from {@code oneDnnStrictAttr()} / {@code oneDnnStrictGraph()}, which already carry
     * strict fpmath, strict accumulation and deterministic.
     */
    @Test
    void onlyTheCentralHelperBuildsOneDnnAttrsAndGraphs() throws IOException {
        int strictAttrVariables = 0;
        int strictGraphs = 0;
        for (Map.Entry<String, String> source : oneDnnSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();
            for (Pattern bypass : List.of(RAW_ATTR, RAW_GRAPH, RAW_GRAPH_BY_KIND)) {
                Matcher matcher = bypass.matcher(code);
                if (matcher.find()) {
                    fail(where(path, code, matcher.start()) + ": `" + matcher.group().trim() + "` builds a oneDNN attr or "
                            + "graph outside OneDnnNumerics; take it from kernelspec::oneDnnStrictAttr() / "
                            + "oneDnnStrictGraph() (a default attr or one-argument graph takes the process-global "
                            + "fpmath default, which ONEDNN_DEFAULT_FPMATH_MODE can set to bf16)");
                }
            }
            strictAttrVariables += initializersFrom(path, code, ATTR_INITIALIZER, STRICT_ATTR_CALL);
            strictGraphs += initializersFrom(path, code, GRAPH_INITIALIZER, STRICT_GRAPH_CALL);
        }
        assertTrue(strictAttrVariables >= MIN_STRICT_ATTR_VARIABLES,
                "found only " + strictAttrVariables + " primitive_attr variables initialized from oneDnnStrictAttr(); "
                        + "the scan is not seeing the eager primitive helpers");
        assertTrue(strictGraphs >= MIN_STRICT_GRAPHS,
                "found only " + strictGraphs + " graphs initialized from oneDnnStrictGraph(); the scan is not seeing "
                        + "the oneDNN Graph lane");
    }

    /**
     * Every primitive descriptor takes the strict attr as one of its arguments (a descriptor built without one
     * inherits the global default fpmath), and every {@code dnnl::reorder} built from memories carries it as its
     * third argument (the two-argument convenience form uses a default attr).
     */
    @Test
    void everyOneDnnPrimitiveDescriptorAndReorderCarriesTheStrictAttr() throws IOException {
        int descriptors = 0;
        int reorders = 0;
        for (Map.Entry<String, String> source : oneDnnSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();

            Matcher descriptor = PRIMITIVE_DESC_CONSTRUCTION.matcher(code);
            while (descriptor.find()) {
                int at = descriptor.start();
                List<String> arguments = arguments(code, descriptor.end() - 1);
                assertTrue(arguments.stream().anyMatch(OneDnnVendorNumericsSourceTest::isStrictAttr),
                        () -> where(path, code, at) + ": a primitive_desc is built without the strict attr among its "
                                + "arguments " + arguments + "; pass kernelspec::oneDnnStrictAttr() (or a local "
                                + "`attr` initialized from it)");
                descriptors++;
            }

            Matcher reorder = REORDER_CALL.matcher(code);
            while (reorder.find()) {
                int at = reorder.start();
                List<String> arguments = arguments(code, reorder.end() - 1);
                if (arguments.size() == 1) continue; // dnnl::reorder(primitive_desc): that descriptor is checked above
                assertTrue(arguments.size() >= 3 && isStrictAttr(arguments.get(2)),
                        () -> where(path, code, at) + ": dnnl::reorder(" + String.join(", ", arguments) + ") takes the "
                                + "default attr; pass kernelspec::oneDnnStrictAttr() as the third argument");
                reorders++;
            }
        }
        assertTrue(descriptors >= MIN_PRIMITIVE_DESCRIPTORS,
                "found only " + descriptors + " primitive_desc constructions; the scan is not seeing platform/mkldnn");
        assertTrue(reorders >= MIN_STRICT_REORDERS,
                "found only " + reorders + " memory reorders; the scan is not seeing platform/mkldnn");
    }

    /**
     * The helper states every knob oneDNN 3.8.1 exposes with the strict value: fpmath strict (apply_to_int false) on
     * the attr and on the graph, accumulation strict, deterministic true. The graph API has no accumulation or
     * deterministic setter, so its fpmath mode is the whole graph-side configuration. Both files hold every dnnl::
     * use under {@code #if HAVE_ONEDNN}: graph/ is globbed into every backend's build.
     */
    @Test
    void theOneDnnHelperPinsEveryExposedKnobToItsStrictValue() throws IOException {
        String code = sources().get(ONEDNN_NUMERICS_CPP);
        assertNotNull(code, ONEDNN_NUMERICS_CPP + " is the oneDNN numerics helper and must exist");

        List<List<String>> fpmath = callsOf(code, "set_fpmath_mode");
        assertEquals(2, fpmath.size(), "set_fpmath_mode: once on the attr, once on the graph");
        for (List<String> call : fpmath) {
            assertEquals(2, call.size(), "set_fpmath_mode(mode, apply_to_int): " + call);
            assertEquals("dnnl::fpmath_mode::strict", resolved(code, call.get(0)), "fpmath mode");
            assertEquals("false", resolved(code, call.get(1)), "apply_to_int");
        }
        List<List<String>> accumulation = callsOf(code, "set_accumulation_mode");
        assertEquals(1, accumulation.size(), "set_accumulation_mode is called once, on the attr");
        assertEquals("dnnl::accumulation_mode::strict", resolved(code, accumulation.get(0).get(0)),
                "accumulation mode");
        List<List<String>> deterministic = callsOf(code, "set_deterministic");
        assertEquals(1, deterministic.size(), "set_deterministic is called once, on the attr");
        assertEquals("true", resolved(code, deterministic.get(0).get(0)), "deterministic");

        // dnnl::graph::graph name(kind, fpmath_mode); the helper's own signature also matches the pattern, with one argument.
        boolean graphBuiltStrict = false;
        Matcher graph = Pattern.compile("\\bdnnl::graph::graph\\s+\\w+\\s*\\(").matcher(code);
        while (graph.find()) {
            List<String> graphArguments = arguments(code, graph.end() - 1);
            if (graphArguments.size() == 2 && resolved(code, graphArguments.get(1)).equals("dnnl::fpmath_mode::strict"))
                graphBuiltStrict = true;
        }
        assertTrue(graphBuiltStrict, "the helper constructs the graph as dnnl::graph::graph(kind, strict fpmath mode)");

        for (String path : List.of(ONEDNN_NUMERICS_CPP, ONEDNN_NUMERICS_H)) {
            String file = sources().get(path);
            assertNotNull(file, path + " must exist");
            Matcher guard = HAVE_ONEDNN_GUARD.matcher(file);
            int guardAt = guard.find() ? guard.start() : -1;
            int firstUse = file.indexOf("dnnl::");
            assertTrue(guardAt >= 0 && guardAt < firstUse,
                    path + ": every dnnl:: use must sit under #if HAVE_ONEDNN (the graph/ tree is compiled into every "
                            + "backend)");
        }
    }

    /**
     * No file but the helper touches a numerics setter, so a local override cannot weaken one primitive, and the
     * oneDNN Graph lane builds every graph (selftest, island, probe) through the helper.
     */
    @Test
    void noOneDnnNumericsSetterAndEveryGraphLaneGraphUseTheHelper() throws IOException {
        for (Map.Entry<String, String> source : oneDnnSources().entrySet()) {
            Matcher setter = NUMERICS_SETTER.matcher(source.getValue());
            if (setter.find()) {
                fail(where(source.getKey(), source.getValue(), setter.start()) + ": `" + setter.group().trim()
                        + "` overrides a numerics knob outside OneDnnNumerics; change the helper instead");
            }
        }
        assertTrue(count(sources().get(GRAPH_BACKEND_CPP), STRICT_GRAPH_CALL) >= 2,
                GRAPH_BACKEND_CPP + " builds its self-test graph and every island graph through oneDnnStrictGraph()");
        assertTrue(count(sources().get(GRAPH_LANE_CPP), STRICT_GRAPH_CALL) >= 5,
                GRAPH_LANE_CPP + " builds each probe graph through oneDnnStrictGraph()");
    }

    // ----------------------------------------------------------------- cuDNN

    /**
     * Math type: no file but the policy header names a {@code CUDNN_*_MATH} enumerator, every setter takes
     * {@code cudnnStrictMathType()}, and every convolution descriptor is given that math type right after it is
     * described (a descriptor left alone keeps the library default, which permits TF32 on Ampere and later).
     */
    @Test
    void cudnnMathTypeComesOnlyFromTheStrictPolicy() throws IOException {
        int convolutionSets = 0;
        int rnnV8Sets = 0;
        int mathTypeSetters = 0;
        for (Map.Entry<String, String> source : cudnnSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();

            if (!path.equals(CUDNN_NUMERICS_H)) {
                Matcher enumerator = MATH_ENUMERATOR.matcher(code);
                if (enumerator.find()) {
                    fail(where(path, code, enumerator.start()) + ": `" + enumerator.group() + "` names a cuDNN math "
                            + "type outside cudnnNumerics.h; use cudnnStrictMathType()");
                }
            }

            for (Pattern setter : List.of(CUDNN_SET_CONV_MATH, CUDNN_SET_RNN_MATH)) {
                Matcher call = setter.matcher(code);
                while (call.find()) {
                    int at = call.start();
                    List<String> arguments = arguments(code, call.end() - 1);
                    assertTrue(arguments.size() == 2 && compact(arguments.get(1)).equals("cudnnStrictMathType()"),
                            () -> where(path, code, at) + ": a cuDNN math type is set to " + arguments
                                    + "; it must be cudnnStrictMathType()");
                    mathTypeSetters++;
                }
            }

            Matcher member = MEMBER_SET.matcher(code);
            while (member.find()) {
                int at = member.start();
                List<String> arguments = arguments(code, member.end() - 1);
                if (arguments.isEmpty() || !arguments.get(0).startsWith("CUDNN_RNN_ALGO_")) continue;
                assertTrue(arguments.stream().anyMatch(argument -> compact(argument).equals("cudnnStrictMathType()")),
                        () -> where(path, code, at) + ": a cudnnSetRNNDescriptor_v8 descriptor is described without "
                                + "cudnnStrictMathType() among " + arguments);
                rnnV8Sets++;
            }

            for (Pattern direct : List.of(CUDNN_SET_RNN_V8, CUDNN_SET_CONV_DESCRIPTOR)) {
                Matcher call = direct.matcher(code);
                if (call.find()) {
                    assertEquals(CUDNN_UTILS_H, path,
                            where(path, code, call.start()) + ": `" + call.group().trim() + "` is called outside the "
                                    + "RnnDesc / ConvolutionDesc wrappers whose callers are checked here");
                }
            }

            Matcher convolution = CONV_DESCRIPTOR_SET.matcher(code);
            while (convolution.find()) {
                int at = convolution.start();
                String receiver = convolution.group(1).replaceAll("\\s+", "");
                int callEnd = matching(code, convolution.end() - 1);
                String after = compact(code.substring(callEnd, Math.min(code.length(), callEnd + 400)));
                assertTrue(after.contains("setCudnnConvMathType(" + receiver + ")"),
                        () -> where(path, code, at) + ": " + receiver + " is described but setCudnnConvMathType("
                                + receiver + ") does not follow it");
                convolutionSets++;
            }
        }
        assertTrue(mathTypeSetters >= 2, "found only " + mathTypeSetters + " cudnnSet*MathType calls");
        assertTrue(rnnV8Sets >= MIN_RNN_V8_DESCRIPTOR_SETS, "found only " + rnnV8Sets + " RnnDesc::set calls");
        assertTrue(convolutionSets >= MIN_CONVOLUTION_DESCRIPTOR_SETS,
                "found only " + convolutionSets + " ConvolutionDesc::set calls");

        String numerics = sources().get(CUDNN_NUMERICS_H);
        assertNotNull(numerics, CUDNN_NUMERICS_H + " is the cuDNN numerics policy and must exist");
        assertFalse(Pattern.compile("\\bCUDNN_TENSOR_OP_MATH").matcher(numerics).find(),
                "the policy must never select a tensor-op math type");
        String strict = bodyOf(CUDNN_NUMERICS_H, numerics, Pattern.compile("\\bcudnnMathType_t\\s+cudnnStrictMathType\\s*\\("));
        assertTrue(Pattern.compile("return\\s+CUDNN_FMA_MATH\\s*;").matcher(strict).find(),
                "cudnnStrictMathType() returns CUDNN_FMA_MATH on cuDNN 8+ (DEFAULT_MATH permits TF32)");
    }

    /**
     * Legacy-API algorithm choice: every {@code cudnnFind*} / {@code cudnnGet*Algorithm_v7} query lives in
     * cudnnUtils.cu and its result is consumed through {@code pickConvAlgo} or {@code cudnnConvAlgoAcceptable}, and
     * the acceptance rule itself requires success, the descriptor's own math type and determinism.
     */
    @Test
    void cudnnLegacyConvolutionAlgorithmsAreAdmittedOnlyByTheDeterminismPolicy() throws IOException {
        int queries = 0;
        for (Map.Entry<String, String> source : cudnnSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();
            Matcher query = LEGACY_ALGORITHM_QUERY.matcher(code);
            while (query.find()) {
                int at = query.start();
                assertEquals(CUDNN_UTILS_CU, path,
                        where(path, code, at) + ": `" + query.group().trim() + "` queries cuDNN's algorithms outside "
                                + "cudnnUtils.cu, where every result is filtered by cudnnConvAlgoAcceptable");
                int end = matching(code, query.end() - 1);
                String consumer = code.substring(end, Math.min(code.length(), end + 900));
                assertTrue(consumer.contains("pickConvAlgo(") || consumer.contains("cudnnConvAlgoAcceptable("),
                        () -> where(path, code, at) + ": the result of `" + query.group().trim() + "` is not consumed "
                                + "through pickConvAlgo() or cudnnConvAlgoAcceptable()");
                queries++;
            }
        }
        assertTrue(queries >= MIN_LEGACY_ALGORITHM_QUERIES, "found only " + queries + " legacy algorithm queries");

        String numerics = sources().get(CUDNN_NUMERICS_H);
        assertNotNull(numerics, CUDNN_NUMERICS_H + " must exist");
        String acceptable = bodyOf(CUDNN_NUMERICS_H, numerics, Pattern.compile("\\bbool\\s+cudnnConvAlgoAcceptable\\s*\\("));
        for (String requirement : List.of("perf\\.status\\s*==\\s*CUDNN_STATUS_SUCCESS",
                "perf\\.mathType\\s*==\\s*mathType", "perf\\.determinism\\s*==\\s*CUDNN_DETERMINISTIC")) {
            assertTrue(Pattern.compile(requirement).matcher(acceptable).find(),
                    "cudnnConvAlgoAcceptable() must require " + requirement.replace("\\s*", " ").replace("\\.", "."));
        }
    }

    /**
     * Backend-API engine choice: the one place an engine config is bound to an execution plan filters it through
     * {@code cudnnEngineConfigNumericsAcceptable} first, and that policy rejects the non-deterministic,
     * input-down-converting and reduced-precision-reduction numerical notes.
     */
    @Test
    void cudnnBackendEnginesAreAdmittedOnlyByTheNumericalNotePolicy() throws IOException {
        int bindings = 0;
        for (Map.Entry<String, String> source : cudnnSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();
            Matcher binding = ENGINE_CONFIG_BINDING.matcher(code);
            while (binding.find()) {
                int at = binding.start();
                assertEquals(CUDNN_PRIMITIVES_CU, path,
                        where(path, code, at) + ": an engine config is bound to an execution plan outside "
                                + "finalizeSingleOpExecutionPlanNoThrow");
                int heuristic = code.lastIndexOf("CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR", at);
                int filter = code.lastIndexOf("cudnnEngineConfigNumericsAcceptable(", at);
                assertTrue(heuristic >= 0 && filter > heuristic,
                        () -> where(path, code, at) + ": the engine config is bound before "
                                + "cudnnEngineConfigNumericsAcceptable() admitted it");
                bindings++;
            }
        }
        assertTrue(bindings >= 1, "found no engine-config binding; the scan is not seeing cudnnPrimitives.cu");

        String numerics = sources().get(CUDNN_NUMERICS_H);
        assertNotNull(numerics, CUDNN_NUMERICS_H + " must exist");
        String notes = bodyOf(CUDNN_NUMERICS_H, numerics, Pattern.compile("\\bbool\\s+cudnnNumericalNoteAcceptable\\s*\\("));
        for (String note : List.of("NONDETERMINISTIC", "DOWN_CONVERT_INPUTS", "REDUCED_PRECISION_REDUCTION")) {
            Pattern rejected = Pattern.compile("case\\s+CUDNN_NUMERICAL_NOTE_" + note
                    + "\\s*:(?:\\s*case\\s+\\w+\\s*:)*\\s*return\\s+false\\s*;");
            assertTrue(rejected.matcher(notes).find(), "cudnnNumericalNoteAcceptable() must reject " + note);
        }
        String engine = bodyOf(CUDNN_NUMERICS_H, numerics,
                Pattern.compile("\\bbool\\s+cudnnEngineConfigNumericsAcceptable\\s*\\("));
        assertTrue(engine.contains("CUDNN_ATTR_ENGINE_NUMERICAL_NOTE") && engine.contains("cudnnNumericalNoteAcceptable("),
                "cudnnEngineConfigNumericsAcceptable() reads the engine's numerical notes and applies the note policy");
    }

    // ---------------------------------------------------------------- MIOpen

    /**
     * MIOpen has one convolution-descriptor creation site, and the constructor that holds it applies
     * {@code setConvolutionNumerics}, the only caller of {@code miopenSetConvolutionAttribute}: deterministic on,
     * pedantic math, alternative fp16 implementation off.
     */
    @Test
    void miopenConvolutionDescriptorsAreDeterministicAndPedanticAtCreation() throws IOException {
        int creations = 0;
        int attributeSets = 0;
        for (Map.Entry<String, String> source : miopenSources().entrySet()) {
            String path = source.getKey();
            String code = source.getValue();
            Matcher create = MIOPEN_CREATE_CONVOLUTION.matcher(code);
            while (create.find()) {
                assertEquals(MIOPEN_BRIDGE_CPP, path,
                        where(path, code, create.start()) + ": a MIOpen convolution descriptor is created outside "
                                + "NdConvolutionDescriptor, so it skips setConvolutionNumerics");
                creations++;
            }
            Matcher attribute = MIOPEN_SET_ATTRIBUTE.matcher(code);
            while (attribute.find()) {
                assertEquals(MIOPEN_BRIDGE_CPP, path,
                        where(path, code, attribute.start()) + ": miopenSetConvolutionAttribute is called outside "
                                + "setConvolutionNumerics");
                attributeSets++;
            }
        }
        assertEquals(1, creations, "exactly one miopenCreateConvolutionDescriptor call: NdConvolutionDescriptor");
        assertEquals(3, attributeSets, "exactly three attributes are set, each in setConvolutionNumerics");

        String bridge = sources().get(MIOPEN_BRIDGE_CPP);
        assertNotNull(bridge, MIOPEN_BRIDGE_CPP + " must exist");
        String constructor = bodyOf(MIOPEN_BRIDGE_CPP, bridge, Pattern.compile("\\bNdConvolutionDescriptor\\s*\\(\\s*const\\s+ConvolutionND"));
        assertTrue(MIOPEN_CREATE_CONVOLUTION.matcher(constructor).find() && constructor.contains("setConvolutionNumerics("),
                "NdConvolutionDescriptor creates the descriptor and applies setConvolutionNumerics to it");

        Matcher signature = Pattern.compile("\\bmiopenStatus_t\\s+setConvolutionNumerics\\s*\\(").matcher(bridge);
        assertTrue(signature.find(), "setConvolutionNumerics must exist");
        int open = bridge.indexOf('{', signature.end());
        String body = bridge.substring(open, matching(bridge, open) + 1);
        Map<String, String> values = new TreeMap<>();
        Matcher attribute = MIOPEN_SET_ATTRIBUTE.matcher(body);
        while (attribute.find()) {
            List<String> arguments = arguments(body, attribute.end() - 1);
            assertEquals(3, arguments.size(), "miopenSetConvolutionAttribute(descriptor, attribute, value): " + arguments);
            values.put(arguments.get(1), arguments.get(2));
        }
        assertEquals(3, values.size(), "setConvolutionNumerics sets three distinct attributes: " + values);
        assertEquals("1", values.get("MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC"), "deterministic");
        assertTrue(values.getOrDefault("MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE", "").contains("miopenMathPedantic"),
                "math type must be miopenMathPedantic: " + values);
        assertEquals("0", values.get("MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL"), "alternative fp16 implementation");
    }

    // --------------------------------------------------------------- scanning

    private static Path root() {
        Path path = Path.of("").toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("libnd4j/include/ops/declarable"))) return path;
            path = path.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    /** Every libnd4j/include source naming a vendor library: path relative to libnd4j/include, comment-free code. */
    private static synchronized Map<String, String> sources() throws IOException {
        if (vendorSources != null) return vendorSources;
        Path include = root().resolve("libnd4j/include");
        Map<String, String> found = new TreeMap<>();
        try (Stream<Path> paths = Files.walk(include)) {
            for (Path path : (Iterable<Path>) paths.filter(Files::isRegularFile)::iterator) {
                if (!SOURCE_FILE.matcher(path.getFileName().toString()).find()) continue;
                String text = new String(Files.readAllBytes(path), StandardCharsets.ISO_8859_1);
                if (!VENDOR_MARKER.matcher(text).find()) continue;
                String relative = include.relativize(path).toString().replace('\\', '/');
                assertFalse(RAW_STRING.matcher(text).find(),
                        () -> relative + " has a raw string literal; extend code() before scanning it");
                found.put(relative, code(text));
            }
        }
        vendorSources = Collections.unmodifiableMap(found);
        return vendorSources;
    }

    /** The oneDNN-naming sources other than the helper that is allowed to construct attrs and graphs. */
    private static Map<String, String> oneDnnSources() throws IOException {
        Map<String, String> found = new TreeMap<>();
        for (Map.Entry<String, String> source : sources().entrySet()) {
            String path = source.getKey();
            if (path.equals(ONEDNN_NUMERICS_CPP) || path.equals(ONEDNN_NUMERICS_H)) continue;
            if (source.getValue().contains("dnnl")) found.put(path, source.getValue());
        }
        return found;
    }

    private static Map<String, String> cudnnSources() throws IOException {
        Map<String, String> found = new TreeMap<>();
        for (Map.Entry<String, String> source : sources().entrySet())
            if (source.getValue().contains("cudnn") || source.getValue().contains("CUDNN"))
                found.put(source.getKey(), source.getValue());
        return found;
    }

    private static Map<String, String> miopenSources() throws IOException {
        Map<String, String> found = new TreeMap<>();
        for (Map.Entry<String, String> source : sources().entrySet())
            if (source.getValue().contains("miopen") || source.getValue().contains("MIOPEN"))
                found.put(source.getKey(), source.getValue());
        return found;
    }

    /**
     * {@code source} with comments, string literals and character literals blanked to spaces (newlines kept, so
     * offsets and line numbers are unchanged): a pattern run over the result can only match code.
     */
    private static String code(String source) {
        StringBuilder code = new StringBuilder(source.length());
        int length = source.length();
        int i = 0;
        while (i < length) {
            char c = source.charAt(i);
            char next = i + 1 < length ? source.charAt(i + 1) : '\0';
            if (c == '/' && next == '/') {
                while (i < length && source.charAt(i) != '\n') {
                    code.append(' ');
                    i++;
                }
            } else if (c == '/' && next == '*') {
                code.append("  ");
                i += 2;
                while (i < length && !(source.charAt(i) == '*' && i + 1 < length && source.charAt(i + 1) == '/')) {
                    code.append(source.charAt(i) == '\n' ? '\n' : ' ');
                    i++;
                }
                if (i < length) {
                    code.append("  ");
                    i += 2;
                }
            } else if (c == '"' || (c == '\'' && !(i > 0 && Character.isLetterOrDigit(source.charAt(i - 1))))) {
                i = blankLiteral(source, i, code);
            } else {
                code.append(c);
                i++;
            }
        }
        return code.toString();
    }

    /** Blanks the string or character literal opening at {@code open}; returns the index just after it. */
    private static int blankLiteral(String source, int open, StringBuilder code) {
        char quote = source.charAt(open);
        code.append(quote);
        int i = open + 1;
        while (i < source.length() && source.charAt(i) != quote && source.charAt(i) != '\n') {
            if (source.charAt(i) == '\\' && i + 1 < source.length()) {
                code.append(source.charAt(i + 1) == '\n' ? " \n" : "  ");
                i += 2;
            } else {
                code.append(' ');
                i++;
            }
        }
        if (i < source.length() && source.charAt(i) == quote) {
            code.append(quote);
            i++;
        }
        return i;
    }

    /** The index of the bracket closing the one at {@code open}. */
    private static int matching(String code, int open) {
        int depth = 0;
        for (int i = open; i < code.length(); i++) {
            char c = code.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                depth++;
            } else if (c == ')' || c == ']' || c == '}') {
                depth--;
                if (depth == 0) return i;
            }
        }
        throw new AssertionError("unbalanced bracket opening at offset " + open);
    }

    /** The top-level comma-separated arguments of the call whose opening parenthesis is at {@code open}. */
    private static List<String> arguments(String code, int open) {
        int close = matching(code, open);
        List<String> arguments = new ArrayList<>();
        int depth = 0;
        int start = open + 1;
        for (int i = open + 1; i < close; i++) {
            char c = code.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                depth++;
            } else if (c == ')' || c == ']' || c == '}') {
                depth--;
            } else if (c == ',' && depth == 0) {
                arguments.add(code.substring(start, i).trim());
                start = i + 1;
            }
        }
        String last = code.substring(start, close).trim();
        if (!last.isEmpty() || !arguments.isEmpty()) arguments.add(last);
        return arguments;
    }

    /** The braces and everything between them of the first definition whose signature matches {@code signature}. */
    private static String bodyOf(String path, String code, Pattern signature) {
        Matcher matcher = signature.matcher(code);
        assertTrue(matcher.find(), path + ": no definition matches " + signature.pattern());
        int open = code.indexOf('{', matcher.end());
        assertTrue(open >= 0, path + ": no body follows " + signature.pattern());
        return code.substring(open, matching(code, open) + 1);
    }

    /** The argument lists of every {@code .member(...)} call in {@code code}. */
    private static List<List<String>> callsOf(String code, String member) {
        List<List<String>> calls = new ArrayList<>();
        Matcher matcher = Pattern.compile("\\.\\s*" + Pattern.quote(member) + "\\s*\\(").matcher(code);
        while (matcher.find()) calls.add(arguments(code, matcher.end() - 1));
        return calls;
    }

    /** {@code token}'s initializer when it names a constexpr in {@code code}; the token itself otherwise. */
    private static String resolved(String code, String token) {
        Matcher constant = Pattern.compile("\\bconstexpr\\s+[\\w:]+\\s+" + Pattern.quote(token) + "\\s*=\\s*([^;]+);")
                .matcher(code);
        return constant.find() ? constant.group(1).trim() : token;
    }

    /**
     * Every {@code declaration} match in {@code code} must be followed by {@code allowedInitializer}; returns how many
     * declarations there were.
     */
    private static int initializersFrom(String path, String code, Pattern declaration, Pattern allowedInitializer) {
        int count = 0;
        Matcher matcher = declaration.matcher(code);
        while (matcher.find()) {
            Matcher initializer = allowedInitializer.matcher(code);
            initializer.region(matcher.end(), code.length());
            assertTrue(initializer.lookingAt(),
                    where(path, code, matcher.start()) + ": `" + matcher.group().trim() + "` is not initialized from "
                            + allowedInitializer.pattern());
            count++;
        }
        return count;
    }

    private static boolean isStrictAttr(String argument) {
        return STRICT_ATTR_CALL.matcher(argument).matches() || argument.equals("attr");
    }

    private static int count(String code, Pattern pattern) {
        assertNotNull(code, "a file the scan needs is missing from libnd4j/include");
        int count = 0;
        Matcher matcher = pattern.matcher(code);
        while (matcher.find()) count++;
        return count;
    }

    private static String compact(String text) {
        return text.replaceAll("\\s+", "");
    }

    private static String where(String path, String code, int offset) {
        int line = 1;
        for (int i = 0; i < offset && i < code.length(); i++) if (code.charAt(i) == '\n') line++;
        return path + ":" + line;
    }
}
