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
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.ops.SDNN;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.factory.ops.NDNN;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * The key/value cache code format of {@code dot_product_attention_v2} is a typed integer Arg of the op (op-codegen:
 * {@code kvCachePosition} then {@code kvQuantFormat}), not a hand-managed {@code I_ARG(1)}. The typed Args reach the
 * native op as I_ARG(0) and I_ARG(1) in that order, an op left at the defaults (position 0, INT8) still carries no
 * integer argument at all, and the format survives a round trip through {@code configureFromArguments}.
 */
@NativeTag
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestDotProductAttentionV2KvFormatArg extends BaseNd4jTestWithBackends {

    /** The native KVQuantFormat values, one per code format of an INT8-stored cache. */
    private static final int[] FORMATS = {
            KVCacheQuantize.FORMAT_INT8, KVCacheQuantize.FORMAT_FP8_E4M3,
            KVCacheQuantize.FORMAT_FP8_E5M2, KVCacheQuantize.FORMAT_INT4};

    /** Every backend x typed (kvCachePosition, kvQuantFormat) pair, with the integer arguments it must produce. */
    static Stream<Arguments> typedArgCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backendArguments -> {
            Object backend = backendArguments.get()[0];
            return Stream.of(
                    Arguments.of(backend, "defaults: INT8 adds no argument", 0, KVCacheQuantize.FORMAT_INT8, "[]"),
                    Arguments.of(backend, "FP8_E4M3", 0, KVCacheQuantize.FORMAT_FP8_E4M3, "[0, 1]"),
                    Arguments.of(backend, "FP8_E5M2", 0, KVCacheQuantize.FORMAT_FP8_E5M2, "[0, 2]"),
                    Arguments.of(backend, "INT4", 0, KVCacheQuantize.FORMAT_INT4, "[0, 3]"),
                    Arguments.of(backend, "legacy position with INT8", 5, KVCacheQuantize.FORMAT_INT8, "[5]"),
                    Arguments.of(backend, "legacy position with FP8_E4M3", 5, KVCacheQuantize.FORMAT_FP8_E4M3,
                            "[5, 1]"),
                    Arguments.of(backend, "legacy position with INT4", 5, KVCacheQuantize.FORMAT_INT4, "[5, 3]"));
        });
    }

    @ParameterizedTest
    @MethodSource("typedArgCases")
    public void typedArgsAreTheNativeIntegerArguments(Nd4jBackend backend, String label, int kvCachePosition,
                                                      int kvQuantFormat, String expectedIArgs) {
        DotProductAttentionV2 op = cachedAttention(kvCachePosition, kvQuantFormat);

        assertEquals(expectedIArgs, Arrays.toString(op.iArgs()), label);
        assertEquals(kvQuantFormat, op.getKvQuantFormat(), label);

        // Round trip: an op rebuilt from nothing but its packed integer arguments (all a deserialised op has) reads
        // the typed format back through configureFromArguments and keeps the arguments as they were.
        DotProductAttentionV2 restored = new DotProductAttentionV2();
        for (long iArg : op.iArgs()) {
            restored.addIArgument(iArg);
        }
        restored.configureFromArguments();
        assertEquals(kvQuantFormat, restored.getKvQuantFormat(), label + " (restored)");
        assertEquals(expectedIArgs, Arrays.toString(restored.iArgs()), label + " (restored)");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void constructorsWithoutTheIntegerArgsKeepTheDefaults(Nd4jBackend backend) {
        // The 13-argument constructor of the graphs and tests written before the Args existed.
        DotProductAttentionV2 legacy = new DotProductAttentionV2(
                Nd4j.zeros(DataType.FLOAT, 1, 1, 2, 8), Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8),
                Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8), null, null,
                Nd4j.zeros(DataType.INT8, 1, 4, 1, 12), Nd4j.zeros(DataType.INT8, 1, 4, 1, 12),
                Nd4j.scalar(DataType.INT64, 0), null, 1.0, 0.0, false, false);

        assertEquals(0, legacy.iArgs().length, "no integer argument unless one is asked for");
        assertEquals(KVCacheQuantize.FORMAT_INT8, legacy.getKvQuantFormat());

        // setKvQuantFormat after construction fills the same pair the typed constructor does.
        legacy.setKvQuantFormat(KVCacheQuantize.FORMAT_FP8_E4M3);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E4M3}, legacy.iArgs());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void formatsOutsideTheNativeEnumAreRejected(Nd4jBackend backend) {
        for (int format : new int[]{-1, KVCacheQuantize.FORMAT_INT4 + 1, 99}) {
            assertThrows(IllegalArgumentException.class, () -> cachedAttention(0, format), "format " + format);
        }
    }

    /**
     * The op-codegen output (SDNN / NDNN) has the overload with the trailing {@code int kvQuantFormat} the
     * {@code NeuralNetwork.kt} Signature declares, and what it builds carries the format as I_ARG(1). Resolved by
     * reflection so this class still compiles before the generated sources are refreshed; until then it fails
     * here with the regeneration it is waiting for.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void generatedFactoriesCarryTheTypedFormat(Nd4jBackend backend) throws Exception {
        Method unnamed = generatedOverload(SDNN.class, SDVariable.class, false);
        Method named = generatedOverload(SDNN.class, SDVariable.class, true);
        generatedOverload(NDNN.class, INDArray.class, false);
        assertEquals(SDVariable.class, unnamed.getReturnType());

        SameDiff sd = SameDiff.create();
        for (int format : FORMATS) {
            String layer = "layer_format_" + format;
            SDVariable query = sd.placeHolder(layer + "_q", DataType.FLOAT, 1, 1, 2, 8);
            SDVariable key = sd.placeHolder(layer + "_k", DataType.FLOAT, 1, 1, 1, 8);
            SDVariable value = sd.placeHolder(layer + "_v", DataType.FLOAT, 1, 1, 1, 8);
            SDVariable keyCache = sd.placeHolder(layer + "_key_cache", DataType.INT8, 1, 4, 1, 12);
            SDVariable valueCache = sd.placeHolder(layer + "_value_cache", DataType.INT8, 1, 4, 1, 12);
            SDVariable position = sd.placeHolder(layer + "_position", DataType.LONG);

            SDVariable out = (SDVariable) named.invoke(sd.nn(), layer, query, value, key, null, null, keyCache,
                    valueCache, position, null, 1.0, 0.0, false, false, format);
            DotProductAttentionV2 op = (DotProductAttentionV2) out.getCreator();

            assertEquals(format, op.getKvQuantFormat(), "format " + format);
            assertEquals(format == KVCacheQuantize.FORMAT_INT8 ? "[]" : "[0, " + format + "]",
                    Arrays.toString(op.iArgs()), "format " + format);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void slidingWindowSizeUsesNativeIArg2AndRoundTrips(Nd4jBackend backend) {
        DotProductAttentionV2 op = cachedAttention(0, KVCacheQuantize.FORMAT_INT8);
        assertEquals(0, op.getWindowSize());
        assertEquals("[]", Arrays.toString(op.iArgs()));

        // Setting windowSize=0 keeps iArgs untouched.
        op.setWindowSize(0);
        assertEquals("[]", Arrays.toString(op.iArgs()));

        // Setting windowSize>0 pads I_ARG(0) and I_ARG(1) so windowSize lands at I_ARG(2).
        op.setWindowSize(2048);
        assertEquals(2048, op.getWindowSize());
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT8, 2048}, op.iArgs());

        DotProductAttentionV2 restored = new DotProductAttentionV2();
        for (long iArg : op.iArgs()) {
            restored.addIArgument(iArg);
        }
        restored.configureFromArguments();
        assertEquals(2048, restored.getWindowSize());
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_INT8, 2048}, restored.iArgs());

        // Combining non-default kvQuantFormat + windowSize keeps both at their exact indices.
        DotProductAttentionV2 quantWin = cachedAttention(0, KVCacheQuantize.FORMAT_FP8_E4M3).setWindowSize(512);
        assertArrayEquals(new long[]{0, KVCacheQuantize.FORMAT_FP8_E4M3, 512}, quantWin.iArgs());

        assertThrows(IllegalArgumentException.class, () -> op.setWindowSize(-1));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nativeSlidingWindowMatchesExplicitMaskForFloatAndQuantisedKv(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345L);
        final int batch = 1, seqQ = 2, qHeads = 4, kvHeads = 2, headDim = 8, maxKv = 8, pos = 4, window = 2;
        INDArray q = Nd4j.randn(DataType.FLOAT, batch, seqQ, qHeads, headDim);
        INDArray kCur = Nd4j.randn(DataType.FLOAT, batch, seqQ, kvHeads, headDim);
        INDArray vCur = Nd4j.randn(DataType.FLOAT, batch, seqQ, kvHeads, headDim);
        INDArray kHist = Nd4j.randn(DataType.FLOAT, batch, pos, kvHeads, headDim);
        INDArray vHist = Nd4j.randn(DataType.FLOAT, batch, pos, kvHeads, headDim);

        // Explicit causal + sliding window bias [1, 1, seqQ, maxKv].
        float[] explicitBiasData = new float[seqQ * maxKv];
        for (int qi = 0; qi < seqQ; qi++) {
            int qPos = pos + qi;
            for (int ki = 0; ki < maxKv; ki++) {
                if (ki > qPos || ki <= qPos - window) {
                    explicitBiasData[qi * maxKv + ki] = -1e9f;
                }
            }
        }
        INDArray explicitBias = Nd4j.createFromArray(explicitBiasData).reshape(1, 1, seqQ, maxKv);

        // 1. Float KV cache: native windowSize=2 + useCausalMask=true (no bias) vs explicit sliding bias.
        INDArray floatKcRef = Nd4j.zeros(DataType.FLOAT, batch, maxKv, kvHeads, headDim);
        INDArray floatVcRef = Nd4j.zeros(DataType.FLOAT, batch, maxKv, kvHeads, headDim);
        for (int p = 0; p < pos; p++) {
            floatKcRef.get(org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.point(p),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all())
                    .assign(kHist.get(org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.point(p),
                            org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all()));
            floatVcRef.get(org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.point(p),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all())
                    .assign(vHist.get(org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.point(p),
                            org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all()));
        }
        INDArray floatKcNative = floatKcRef.dup();
        INDArray floatVcNative = floatVcRef.dup();

        try (SameDiff sdRef = SameDiff.create(); SameDiff sdNative = SameDiff.create()) {
            SDVariable rOut = sdRef.nn().dotProductAttentionV2("out",
                    sdRef.placeHolder("q", DataType.FLOAT, batch, seqQ, qHeads, headDim),
                    sdRef.placeHolder("v", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    sdRef.placeHolder("k", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    null, null,
                    sdRef.placeHolder("kc", DataType.FLOAT, batch, maxKv, kvHeads, headDim),
                    sdRef.placeHolder("vc", DataType.FLOAT, batch, maxKv, kvHeads, headDim),
                    sdRef.placeHolder("pos", DataType.INT64),
                    sdRef.placeHolder("bias", DataType.FLOAT, 1, 1, seqQ, maxKv),
                    0.0, 0.0, false, false, 0, 0);
            SDVariable nOut = sdNative.nn().dotProductAttentionV2("out",
                    sdNative.placeHolder("q", DataType.FLOAT, batch, seqQ, qHeads, headDim),
                    sdNative.placeHolder("v", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    sdNative.placeHolder("k", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    null, null,
                    sdNative.placeHolder("kc", DataType.FLOAT, batch, maxKv, kvHeads, headDim),
                    sdNative.placeHolder("vc", DataType.FLOAT, batch, maxKv, kvHeads, headDim),
                    sdNative.placeHolder("pos", DataType.INT64),
                    null, 0.0, 0.0, true, false, 0, window);
            INDArray expectedFloat = sdRef.outputSingle(java.util.Map.of(
                    "q", q, "k", kCur, "v", vCur, "kc", floatKcRef, "vc", floatVcRef,
                    "pos", Nd4j.scalar((long) pos), "bias", explicitBias), rOut.name());
            INDArray actualFloat = sdNative.outputSingle(java.util.Map.of(
                    "q", q, "k", kCur, "v", vCur, "kc", floatKcNative, "vc", floatVcNative,
                    "pos", Nd4j.scalar((long) pos)), nOut.name());
            assertEquals(0.0, expectedFloat.sub(actualFloat).amaxNumber().doubleValue(), 1e-4,
                    "Float KV native sliding window must match explicit sliding-window bias");
        }

        // 2. Quantised INT8 row-inline KV cache: native windowSize=2 + useCausalMask=true vs explicit sliding bias.
        INDArray qKcRef = Nd4j.zeros(DataType.INT8, batch, maxKv, kvHeads, headDim + 4);
        INDArray qVcRef = Nd4j.zeros(DataType.INT8, batch, maxKv, kvHeads, headDim + 4);
        // Populate history rows [0, pos) via an initial write at position 0.
        try (SameDiff sdInit = SameDiff.create()) {
            SDVariable initOut = sdInit.nn().dotProductAttentionV2("init",
                    sdInit.placeHolder("q", DataType.FLOAT, batch, pos, qHeads, headDim),
                    sdInit.placeHolder("v", DataType.FLOAT, batch, pos, kvHeads, headDim),
                    sdInit.placeHolder("k", DataType.FLOAT, batch, pos, kvHeads, headDim),
                    null, null,
                    sdInit.placeHolder("kc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdInit.placeHolder("vc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdInit.placeHolder("pos", DataType.INT64),
                    null, 0.0, 0.0, true, false, KVCacheQuantize.FORMAT_INT8, 0);
            sdInit.outputSingle(java.util.Map.of(
                    "q", Nd4j.zeros(DataType.FLOAT, batch, pos, qHeads, headDim),
                    "k", kHist, "v", vHist, "kc", qKcRef, "vc", qVcRef, "pos", Nd4j.scalar(0L)), initOut.name());
        }
        INDArray qKcNative = qKcRef.dup();
        INDArray qVcNative = qVcRef.dup();

        try (SameDiff sdRef = SameDiff.create(); SameDiff sdNative = SameDiff.create()) {
            SDVariable rOut = sdRef.nn().dotProductAttentionV2("out",
                    sdRef.placeHolder("q", DataType.FLOAT, batch, seqQ, qHeads, headDim),
                    sdRef.placeHolder("v", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    sdRef.placeHolder("k", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    null, null,
                    sdRef.placeHolder("kc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdRef.placeHolder("vc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdRef.placeHolder("pos", DataType.INT64),
                    sdRef.placeHolder("bias", DataType.FLOAT, 1, 1, seqQ, maxKv),
                    0.0, 0.0, false, false, KVCacheQuantize.FORMAT_INT8, 0);
            SDVariable nOut = sdNative.nn().dotProductAttentionV2("out",
                    sdNative.placeHolder("q", DataType.FLOAT, batch, seqQ, qHeads, headDim),
                    sdNative.placeHolder("v", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    sdNative.placeHolder("k", DataType.FLOAT, batch, seqQ, kvHeads, headDim),
                    null, null,
                    sdNative.placeHolder("kc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdNative.placeHolder("vc", DataType.INT8, batch, maxKv, kvHeads, headDim + 4),
                    sdNative.placeHolder("pos", DataType.INT64),
                    null, 0.0, 0.0, true, false, KVCacheQuantize.FORMAT_INT8, window);
            INDArray expectedQuant = sdRef.outputSingle(java.util.Map.of(
                    "q", q, "k", kCur, "v", vCur, "kc", qKcRef, "vc", qVcRef,
                    "pos", Nd4j.scalar((long) pos), "bias", explicitBias), rOut.name());
            INDArray actualQuant = sdNative.outputSingle(java.util.Map.of(
                    "q", q, "k", kCur, "v", vCur, "kc", qKcNative, "vc", qVcNative,
                    "pos", Nd4j.scalar((long) pos)), nOut.name());
            assertEquals(0.0, expectedQuant.sub(actualQuant).amaxNumber().doubleValue(), 1e-4,
                    "Quantised INT8 KV native sliding window must match explicit sliding-window bias");
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nativeSlidingWindowBackwardMatchesExplicitSlidingMask(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(54321L);
        final int batch = 1, seq = 5, heads = 2, headDim = 4, window = 2;
        INDArray qArr = Nd4j.randn(DataType.FLOAT, batch, seq, heads, headDim);
        INDArray kArr = Nd4j.randn(DataType.FLOAT, batch, seq, heads, headDim);
        INDArray vArr = Nd4j.randn(DataType.FLOAT, batch, seq, heads, headDim);
        float[] biasData = new float[seq * seq];
        for (int qi = 0; qi < seq; qi++) {
            for (int ki = 0; ki < seq; ki++) {
                if (ki > qi || ki <= qi - window) {
                    biasData[qi * seq + ki] = -1e9f;
                }
            }
        }
        INDArray biasArr = Nd4j.createFromArray(biasData).reshape(1, 1, seq, seq);

        java.util.Map<String, INDArray> refGrads;
        try (SameDiff sdRef = SameDiff.create()) {
            SDVariable q = sdRef.var("q", qArr.dup());
            SDVariable k = sdRef.var("k", kArr.dup());
            SDVariable v = sdRef.var("v", vArr.dup());
            SDVariable bias = sdRef.constant("bias", biasArr);
            SDVariable out = new DotProductAttentionV2(sdRef, q, v, k, null, null, null, null, null, bias, 0.0, 0.0, false, false)
                    .outputVariable();
            SDVariable loss = out.sum("loss");
            sdRef.setLossVariables(loss);
            refGrads = sdRef.calculateGradients(java.util.Collections.emptyMap(), "q", "k", "v");
        }

        java.util.Map<String, INDArray> nativeGrads;
        try (SameDiff sdNative = SameDiff.create()) {
            SDVariable q = sdNative.var("q", qArr.dup());
            SDVariable k = sdNative.var("k", kArr.dup());
            SDVariable v = sdNative.var("v", vArr.dup());
            SDVariable out = new DotProductAttentionV2(sdNative, q, v, k, null, null, null, null, null, null, 0.0, 0.0, true, false)
                    .setWindowSize(window).outputVariable();
            SDVariable loss = out.sum("loss");
            sdNative.setLossVariables(loss);
            nativeGrads = sdNative.calculateGradients(java.util.Collections.emptyMap(), "q", "k", "v");
        }

        for (String name : new String[]{"q", "k", "v"}) {
            assertEquals(0.0, refGrads.get(name).sub(nativeGrads.get(name)).amaxNumber().doubleValue(), 1e-4,
                    "Backward gradient mismatch for " + name + " with native sliding window");
        }
    }

    /** One decode-step attention over INT8-typed row-inline caches (headDim + 4 for the row scale), as INDArrays. */
    private static DotProductAttentionV2 cachedAttention(int kvCachePosition, int kvQuantFormat) {
        return new DotProductAttentionV2(
                Nd4j.zeros(DataType.FLOAT, 1, 1, 2, 8), Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8),
                Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 8), null, null,
                Nd4j.zeros(DataType.INT8, 1, 4, 1, 12), Nd4j.zeros(DataType.INT8, 1, 4, 1, 12),
                Nd4j.scalar(DataType.INT64, 0), null, 1.0, 0.0, false, false, kvCachePosition, kvQuantFormat);
    }

    /**
     * The generated {@code dotProductAttentionV2} overload of {@code factory} whose parameters are the nine inputs
     * (queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias) of
     * {@code inputType}, scaleFactor, dropoutProbability, useCausalMask, training and the trailing kvQuantFormat,
     * optionally preceded by the output name.
     */
    private static Method generatedOverload(Class<?> factory, Class<?> inputType, boolean named) {
        List<Class<?>> parameters = new ArrayList<>();
        if (named) {
            parameters.add(String.class);
        }
        for (int input = 0; input < 9; input++) {
            parameters.add(inputType);
        }
        parameters.addAll(Arrays.asList(double.class, double.class, boolean.class, boolean.class, int.class));
        try {
            return factory.getMethod("dotProductAttentionV2", parameters.toArray(new Class<?>[0]));
        } catch (NoSuchMethodException e) {
            throw new AssertionError(factory.getSimpleName() + ".dotProductAttentionV2 has no overload that ends in"
                    + " an int kvQuantFormat: regenerate the op-codegen output (./generate.sh all) after the"
                    + " NeuralNetwork.kt Signature that declares it", e);
        }
    }
}
