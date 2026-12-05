/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheUpdate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Numerical VJP and second-order checks for cache update, scatter, and paged append ops. Mutating cache inputs are
 * outputs of an upstream {@code add(0)} so finite differences always start from an independent copy,
 * following the ARRAY-input pattern used by the SameDiff second-order gradient tests.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class KvCacheGradientContractTest extends BaseNd4jTestWithBackends {
    private static final double FINITE_DIFFERENCE_EPSILON = 1e-6;
    private static final double FINITE_DIFFERENCE_TOLERANCE = 1e-8;

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @Override
    public char ordering() {
        return 'c';
    }

    private enum InputMode {
        ARRAY_INPUTS,
        PLACEHOLDER_ARRAY_INPUTS
    }

    private static Stream<Arguments> backendCases() {
        return BACKENDS.stream().map(backend -> Arguments.of(backend));
    }

    private static Stream<Arguments> gradientCases() {
        List<String> names = Arrays.asList(
                "kv_cache_update_interior", "kv_cache_update_capacity",
                "kv_scatter_middle", "kv_scatter_single_token",
                "paged_kv_append_cross_block", "paged_kv_append_missing_page");
        List<InputMode> modes = Arrays.asList(InputMode.values());
        return BACKENDS.stream().flatMap(backend -> names.stream().flatMap(name ->
                modes.stream().map(mode -> Arguments.of(backend, name, mode))));
    }

    @ParameterizedTest(name = "firstOrder_{1}_{2}")
    @MethodSource("gradientCases")
    public void testFirstOrderGradient(Nd4jBackend backend, String caseName, InputMode mode) {
        try (Fixture f = fixture(caseName, mode)) {
        f.sd.setLossVariables(weightedOutputLoss(f));
        assertTrue(GradCheckUtil.checkGradients(f.sd, feedsOrNull(f)),
                "First-order gradient check failed for " + caseName + " / " + mode + " / " + backend);
        if (caseName.startsWith("paged_kv_append")) {
            Cotangents cotangents = cotangents(f, false);
            List<SDVariable> gradients = f.op.doDiff(cotangents.variables);
            assertVjpContract(f, cotangents.values, gradients);
            // Retain an independent contract reference in addition to finite-differencing
            // the real DOUBLE native forward op in GradCheckUtil above.
            assertPagedFiniteDifferences(f, gradients, cotangents.values.get(0));
        }
        }
    }

    @ParameterizedTest(name = "dynamicShapeReuse_{0}")
    @MethodSource("backendCases")
    public void testKvCacheUpdateReusesPlaceholderGraphAcrossShapes(Nd4jBackend backend) {
        try (SameDiff sd = SameDiff.create()) {
        SDVariable keyCache = sd.placeHolder("dynamicKeyCache", DataType.DOUBLE, -1, -1, -1, -1).add(0.0);
        SDVariable valueCache = sd.placeHolder("dynamicValueCache", DataType.DOUBLE, -1, -1, -1, -1).add(0.0);
        SDVariable newKeys = sd.placeHolder("dynamicNewKeys", DataType.DOUBLE, -1, -1, -1, -1).add(0.0);
        SDVariable newValues = sd.placeHolder("dynamicNewValues", DataType.DOUBLE, -1, -1, -1, -1).add(0.0);
        KVCacheUpdate update = new KVCacheUpdate(sd, keyCache, valueCache, newKeys, newValues, 1);
        SDVariable[] outputs = update.outputVariables();
        SDVariable loss = outputs[0].mul(0.37).sum().add(outputs[1].mul(0.61).sum());
        sd.setLossVariables(loss);

        INDArray[][] shapes = new INDArray[][]{
                {values(0.23, 1, 4, 1, 2), values(0.41, 1, 4, 1, 2),
                        values(0.67, 1, 2, 1, 2), values(0.83, 1, 2, 1, 2)},
                {values(0.19, 2, 5, 2, 1), values(0.31, 2, 5, 2, 1),
                        values(0.53, 2, 2, 2, 1), values(0.79, 2, 2, 2, 1)}
        };
        for (INDArray[] inputValues : shapes) {
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("dynamicKeyCache", inputValues[0]);
            feeds.put("dynamicValueCache", inputValues[1]);
            feeds.put("dynamicNewKeys", inputValues[2]);
            feeds.put("dynamicNewValues", inputValues[3]);
            assertTrue(GradCheckUtil.checkGradients(sd, feeds),
                    "Dynamic-shape cache update gradient check failed for " + backend + " with cache shape "
                            + Arrays.toString(inputValues[0].shape()));
        }
        }
    }

    @ParameterizedTest(name = "mixedCacheDtypes_{0}")
    @MethodSource("backendCases")
    public void testMixedCacheAndFreshDtypesPreserveStorageAndGradientTypes(Nd4jBackend backend) {
        INDArray keyCacheValue = values(0.17, 1, 4, 1, 2).castTo(DataType.DOUBLE);
        INDArray valueCacheValue = values(0.29, 1, 4, 1, 2).castTo(DataType.BFLOAT16);
        INDArray newKeysValue = values(0.43, 1, 2, 1, 2).castTo(DataType.HALF);
        INDArray newValuesValue = values(0.61, 1, 2, 1, 2).castTo(DataType.DOUBLE);
        INDArray newValuesForCache = newValuesValue.castTo(DataType.BFLOAT16);

        try (SameDiff sd = SameDiff.create()) {
        SDVariable keyCache = sd.var("mixedKeyCache", keyCacheValue);
        SDVariable valueCache = sd.var("mixedValueCache", valueCacheValue);
        SDVariable newKeys = sd.var("mixedNewKeys", newKeysValue);
        SDVariable newValues = sd.var("mixedNewValues", newValuesValue);
        KVCacheUpdate update = new KVCacheUpdate(sd, keyCache, valueCache, newKeys, newValues, 1);
        SDVariable[] outputs = update.outputVariables();
        assertEquals(DataType.DOUBLE, outputs[0].dataType());
        assertEquals(DataType.BFLOAT16, outputs[1].dataType());

        Map<String, INDArray> outputValues = sd.output(null, Arrays.asList(outputs[0].name(), outputs[1].name()));
        INDArray keyOutput = outputValues.get(outputs[0].name());
        INDArray valueOutput = outputValues.get(outputs[1].name());
        assertEquals(DataType.DOUBLE, keyOutput.dataType());
        assertEquals(DataType.BFLOAT16, valueOutput.dataType());
        for (long position = 0; position < keyCacheValue.size(1); position++) {
            for (long d = 0; d < keyCacheValue.size(3); d++) {
                double expectedKey = position == 1 || position == 2
                        ? newKeysValue.getDouble(0, position - 1, 0, d) : keyCacheValue.getDouble(0, position, 0, d);
                double expectedValue = position == 1 || position == 2
                        ? newValuesForCache.getDouble(0, position - 1, 0, d) : valueCacheValue.getDouble(0, position, 0, d);
                assertEquals(expectedKey, keyOutput.getDouble(0, position, 0, d), 0.0);
                assertEquals(expectedValue, valueOutput.getDouble(0, position, 0, d), 0.0);
            }
        }

        SDVariable keyCotangent = sd.constant("mixedKeyCotangent", nonzeroWeights(keyCacheValue, 1));
        SDVariable valueCotangent = sd.constant("mixedValueCotangent", nonzeroWeights(valueCacheValue, 2));
        List<SDVariable> gradients = update.doDiff(Arrays.asList(keyCotangent, valueCotangent));
        assertEquals(DataType.DOUBLE, gradients.get(0).dataType());
        assertEquals(DataType.BFLOAT16, gradients.get(1).dataType());
        assertEquals(DataType.HALF, gradients.get(2).dataType());
        assertEquals(DataType.DOUBLE, gradients.get(3).dataType());
        }
    }

    @ParameterizedTest(name = "mixedPagedDtypes_{0}")
    @MethodSource("backendCases")
    public void testMixedPagedAppendDtypesAndSourceGradientTypes(Nd4jBackend backend) {
        INDArray keyPoolValue = values(0.13, 2, 2, 1, 2).castTo(DataType.DOUBLE);
        INDArray valuePoolValue = values(0.27, 2, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray newKeysValue = values(0.49, 1, 2, 1, 2).castTo(DataType.HALF);
        INDArray newValuesValue = values(0.71, 1, 2, 1, 2).castTo(DataType.DOUBLE);
        INDArray expectedValuePool = valuePoolValue.dup();
        INDArray newValuesForPool = newValuesValue.castTo(DataType.BFLOAT16);
        INDArray pageTablesValue = Nd4j.createFromArray(new int[][]{{1, 2}});
        INDArray contextLensValue = Nd4j.createFromArray(new int[]{1});

        try (SameDiff sd = SameDiff.create()) {
        SDVariable keyPool = sd.var("mixedKeyPool", keyPoolValue);
        SDVariable valuePool = sd.var("mixedValuePool", valuePoolValue);
        SDVariable newKeys = sd.var("mixedPagedKeys", newKeysValue);
        SDVariable newValues = sd.var("mixedPagedValues", newValuesValue);
        assertEquals(DataType.DOUBLE, keyPool.dataType());
        assertEquals(DataType.BFLOAT16, valuePool.dataType());
        assertEquals(DataType.HALF, newKeys.dataType());
        assertEquals(DataType.DOUBLE, newValues.dataType());
        SDVariable pageTables = sd.var("mixedPageTables", pageTablesValue);
        SDVariable contextLens = sd.var("mixedContextLens", contextLensValue);
        PagedKvAppend append = new PagedKvAppend(sd, keyPool, valuePool, newKeys, newValues,
                pageTables, contextLens, 2);
        SDVariable output = append.outputVariables()[0];
        assertEquals(DataType.DOUBLE, output.dataType());
        Map<String, INDArray> forwardValues = sd.output(null, Arrays.asList(output.name(), valuePool.name()));
        INDArray outputValue = forwardValues.get(output.name());
        INDArray mutatedValuePool = forwardValues.get(valuePool.name());
        assertEquals(DataType.DOUBLE, outputValue.dataType());
        assertEquals(DataType.BFLOAT16, mutatedValuePool.dataType());
        for (long block = 0; block < keyPoolValue.size(0); block++) {
            for (long offset = 0; offset < keyPoolValue.size(1); offset++) {
                for (long d = 0; d < keyPoolValue.size(3); d++) {
                    double expected = keyPoolValue.getDouble(block, offset, 0, d);
                    if (block == 1 && offset == 1) expected = newKeysValue.getDouble(0, 0, 0, d);

                    assertEquals(expected, outputValue.getDouble(block, offset, 0, d), 0.0);
                }
            }
        }

        for (long d = 0; d < newValuesValue.size(3); d++) {
            expectedValuePool.putScalar(new long[]{1, 1, 0, d}, newValuesForPool.getDouble(0, 0, 0, d));
        }
        assertArrayClose(expectedValuePool, mutatedValuePool, "mixed paged value-pool converted writes");

        INDArray cotangentValue = nonzeroWeights(keyPoolValue, 5);
        SDVariable cotangent = sd.constant("mixedPagedCotangent", cotangentValue);
        List<SDVariable> gradients = append.doDiff(Arrays.asList(cotangent));
        assertEquals(DataType.DOUBLE, gradients.get(0).dataType());
        assertEquals(DataType.BFLOAT16, gradients.get(1).dataType());
        assertEquals(DataType.HALF, gradients.get(2).dataType());
        assertEquals(DataType.DOUBLE, gradients.get(3).dataType());
        assertEquals(DataType.INT32, gradients.get(4).dataType());
        assertEquals(DataType.INT32, gradients.get(5).dataType());

        List<String> gradientNames = new ArrayList<>();
        for (SDVariable gradient : gradients) {
            gradientNames.add(gradient.name());
        }
        Map<String, INDArray> gradientValues = sd.output(null, gradientNames);
        INDArray expectedPool = cotangentValue.dup();
        INDArray expectedKeys = Nd4j.zeros(DataType.HALF, newKeysValue.shape());
        for (long h = 0; h < newKeysValue.size(2); h++) {
            for (long d = 0; d < newKeysValue.size(3); d++) {
                expectedPool.putScalar(new long[]{1, 1, h, d}, 0.0);
                expectedKeys.putScalar(new long[]{0, 0, h, d}, cotangentValue.getDouble(1, 1, h, d));
            }
        }
        assertArrayClose(expectedPool, gradientValues.get(gradients.get(0).name()), "mixed paged key-pool VJP");
        assertArrayClose(expectedKeys, gradientValues.get(gradients.get(2).name()), "mixed paged new-key VJP");
        for (int i : new int[]{1, 3, 4, 5}) {
            assertAllZero(gradientValues.get(gradients.get(i).name()), "mixed paged nondifferentiable input " + i);
        }
        }
    }

    @ParameterizedTest(name = "uniformBfloat16Forward_{0}")
    @MethodSource("backendCases")
    public void testUniformBfloat16NativeForwards(Nd4jBackend backend) {
        INDArray keyCache = values(0.21, 1, 4, 1, 2).castTo(DataType.BFLOAT16);
        INDArray valueCache = values(0.33, 1, 4, 1, 2).castTo(DataType.BFLOAT16);
        INDArray newKeys = values(0.47, 1, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray newValues = values(0.69, 1, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray expectedKeyCache = keyCache.dup();
        INDArray expectedValueCache = valueCache.dup();
        expectedKeyCache.putScalar(new long[]{0, 1, 0, 0}, newKeys.getDouble(0, 0, 0, 0));
        expectedKeyCache.putScalar(new long[]{0, 1, 0, 1}, newKeys.getDouble(0, 0, 0, 1));
        expectedKeyCache.putScalar(new long[]{0, 2, 0, 0}, newKeys.getDouble(0, 1, 0, 0));
        expectedKeyCache.putScalar(new long[]{0, 2, 0, 1}, newKeys.getDouble(0, 1, 0, 1));
        expectedValueCache.putScalar(new long[]{0, 1, 0, 0}, newValues.getDouble(0, 0, 0, 0));
        expectedValueCache.putScalar(new long[]{0, 1, 0, 1}, newValues.getDouble(0, 0, 0, 1));
        expectedValueCache.putScalar(new long[]{0, 2, 0, 0}, newValues.getDouble(0, 1, 0, 0));
        expectedValueCache.putScalar(new long[]{0, 2, 0, 1}, newValues.getDouble(0, 1, 0, 1));

        INDArray[] cacheOutputs = Nd4j.exec(new KVCacheUpdate(keyCache, valueCache, newKeys, newValues, 1));
        assertEquals(DataType.BFLOAT16, cacheOutputs[0].dataType());
        assertEquals(DataType.BFLOAT16, cacheOutputs[1].dataType());
        assertArrayClose(expectedKeyCache, cacheOutputs[0], "uniform BFLOAT16 kv_cache_update key forward");
        assertArrayClose(expectedValueCache, cacheOutputs[1], "uniform BFLOAT16 kv_cache_update value forward");

        INDArray keyPool = values(0.13, 2, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray valuePool = values(0.27, 2, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray pagedKeys = values(0.49, 1, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray pagedValues = values(0.71, 1, 2, 1, 2).castTo(DataType.BFLOAT16);
        INDArray pageTable = Nd4j.createFromArray(new int[][]{{1, 0}});
        INDArray contextLength = Nd4j.createFromArray(new int[]{1});
        INDArray[] pagedOutputs = Nd4j.exec(new PagedKvAppend(keyPool, valuePool, pagedKeys, pagedValues,
                pageTable, contextLength, 2));
        assertEquals(DataType.BFLOAT16, pagedOutputs[0].dataType());
        assertEquals(pagedKeys.getDouble(0, 0, 0, 0), pagedOutputs[0].getDouble(1, 1, 0, 0), 0.0);
        assertEquals(pagedKeys.getDouble(0, 1, 0, 1), pagedOutputs[0].getDouble(0, 0, 0, 1), 0.0);
        assertEquals(pagedValues.getDouble(0, 0, 0, 0), valuePool.getDouble(1, 1, 0, 0), 0.0);
        assertEquals(pagedValues.getDouble(0, 1, 0, 1), valuePool.getDouble(0, 0, 0, 1), 0.0);
    }

    @ParameterizedTest(name = "secondOrder_{1}_{2}")
    @MethodSource("gradientCases")
    public void testSecondOrderGradient(Nd4jBackend backend, String caseName, InputMode mode) {
        try (Fixture f = fixture(caseName, mode)) {
        Cotangents cotangents = cotangents(f, true);
        List<SDVariable> gradients = f.op.doDiff(cotangents.variables);
        assertEquals(f.inputValues.size(), gradients.size(), caseName + " input gradient count");
        assertVjpContract(f, cotangents.values, gradients);

        SDVariable loss = null;
        for (int i = 0; i < f.floatLeaves.size(); i++) {
            SDVariable input = f.floatLeaves.get(i);
            SDVariable anchor = input.mul(input).sum().mul(0.125);
            loss = loss == null ? anchor : loss.add(anchor);
        }
        for (SDVariable upstream : cotangents.variables) {
            SDVariable anchor = upstream.mul(upstream).sum().mul(0.125);
            loss = loss == null ? anchor : loss.add(anchor);
        }
        for (int i = 0; i < gradients.size(); i++) {
            if (!f.inputValues.get(i).dataType().isFPType()) {
                continue;
            }
            SDVariable weight = f.sd.constant("secondOrderWeight" + i,
                    nonzeroWeights(f.inputValues.get(i), i + 7));
            SDVariable term = gradients.get(i).castTo(DataType.DOUBLE).mul(weight).sum();
            loss = loss.add(term);
        }
        f.sd.setLossVariables(loss);
        assertTrue(GradCheckUtil.checkGradients(f.sd, feedsOrNull(f)),
                "Second-order gradient check failed for " + caseName + " / " + mode + " / " + backend);
        }
    }

    private static final class Fixture implements AutoCloseable {
        final SameDiff sd = SameDiff.create();
        final Map<String, INDArray> placeholderValues = new HashMap<>();
        final List<SDVariable> floatLeaves = new ArrayList<>();
        final List<INDArray> inputValues = new ArrayList<>();
        final List<INDArray> outputShapes = new ArrayList<>();
        DifferentialFunction op;
        int startPosition;
        long cachePosition;
        int blockSize;

        @Override
        public void close() {
            sd.close();
        }

        SDVariable input(String name, INDArray value, InputMode mode) {
            inputValues.add(value);
            SDVariable leaf;
            if (mode == InputMode.PLACEHOLDER_ARRAY_INPUTS) {
                long[] dynamicShape = new long[value.rank()];
                Arrays.fill(dynamicShape, -1L);
                leaf = sd.placeHolder(name, value.dataType(), dynamicShape);
                placeholderValues.put(name, value);
            } else {
                leaf = sd.var(name, value);
            }
            if (value.dataType().isFPType()) {
                floatLeaves.add(leaf);
                // This graph output is VariableType.ARRAY and allocates a fresh buffer before the
                // in-place native cache operations. It also keeps the doDiff shape path dynamic.
                return leaf.add(0.0);
            }
            return leaf;
        }
    }

    private static Fixture fixture(String name, InputMode mode) {
        Fixture f = new Fixture();
        switch (name) {
            case "kv_cache_update_interior": {
                INDArray keyCache = values(0.13, 1, 4, 1, 2);
                INDArray valueCache = values(0.27, 1, 4, 1, 2);
                INDArray newKeys = values(0.41, 1, 2, 1, 2);
                INDArray newValues = values(0.59, 1, 2, 1, 2);
                f.startPosition = 1;
                f.op = new KVCacheUpdate(f.sd,
                        f.input("keyCache", keyCache, mode), f.input("valueCache", valueCache, mode),
                        f.input("newKeys", newKeys, mode), f.input("newValues", newValues, mode), f.startPosition);
                f.outputShapes.add(keyCache);
                f.outputShapes.add(valueCache);
                break;
            }
            case "kv_cache_update_capacity": {
                INDArray keyCache = values(0.17, 2, 5, 2, 1);
                INDArray valueCache = values(0.31, 2, 5, 2, 1);
                INDArray newKeys = values(0.43, 2, 2, 2, 1);
                INDArray newValues = values(0.67, 2, 2, 2, 1);
                f.startPosition = 3; // start + new length reaches the cache capacity exactly
                f.op = new KVCacheUpdate(f.sd,
                        f.input("keyCache", keyCache, mode), f.input("valueCache", valueCache, mode),
                        f.input("newKeys", newKeys, mode), f.input("newValues", newValues, mode), f.startPosition);
                f.outputShapes.add(keyCache);
                f.outputShapes.add(valueCache);
                break;
            }
            case "kv_scatter_middle": {
                INDArray staticBuffer = values(0.11, 1, 2, 4, 2);
                INDArray present = values(0.37, 1, 2, 3, 2);
                f.cachePosition = 2;
                f.op = new KvScatter(f.sd, f.input("staticBuffer", staticBuffer, mode),
                        f.input("present", present, mode), f.cachePosition);
                f.outputShapes.add(staticBuffer);
                break;
            }
            case "kv_scatter_single_token": {
                INDArray staticBuffer = values(0.19, 2, 1, 5, 1);
                INDArray present = values(0.53, 2, 1, 1, 1);
                f.cachePosition = 0;
                f.op = new KvScatter(f.sd, f.input("staticBuffer", staticBuffer, mode),
                        f.input("present", present, mode), f.cachePosition);
                f.outputShapes.add(staticBuffer);
                break;
            }
            case "paged_kv_append_cross_block": {
                INDArray keyPool = values(0.15, 2, 2, 1, 2);
                INDArray valuePool = values(0.29, 2, 2, 1, 2);
                INDArray newKeys = values(0.47, 1, 2, 1, 2);
                INDArray newValues = values(0.71, 1, 2, 1, 2);
                INDArray pageTables = Nd4j.createFromArray(new int[][]{{1, 0}});
                INDArray contextLens = Nd4j.createFromArray(new int[]{1});
                f.blockSize = 2;
                f.op = new PagedKvAppend(f.sd,
                        f.input("keyPool", keyPool, mode), f.input("valuePool", valuePool, mode),
                        f.input("newKeys", newKeys, mode), f.input("newValues", newValues, mode),
                        f.input("pageTables", pageTables, mode), f.input("contextLens", contextLens, mode),
                        f.blockSize);
                f.outputShapes.add(keyPool);
                break;
            }
            case "paged_kv_append_missing_page": {
                INDArray keyPool = values(0.21, 2, 2, 1, 2);
                INDArray valuePool = values(0.35, 2, 2, 1, 2);
                INDArray newKeys = values(0.49, 2, 1, 1, 2);
                INDArray newValues = values(0.73, 2, 1, 1, 2);
                INDArray pageTables = Nd4j.createFromArray(new int[][]{{1}, {-1}});
                INDArray contextLens = Nd4j.createFromArray(new int[]{0, 0});
                f.blockSize = 2;
                f.op = new PagedKvAppend(f.sd,
                        f.input("keyPool", keyPool, mode), f.input("valuePool", valuePool, mode),
                        f.input("newKeys", newKeys, mode), f.input("newValues", newValues, mode),
                        f.input("pageTables", pageTables, mode), f.input("contextLens", contextLens, mode),
                        f.blockSize);
                f.outputShapes.add(keyPool);
                break;
            }
            default:
                throw new IllegalArgumentException(name);
        }
        return f;
    }

    private static SDVariable weightedOutputLoss(Fixture f) {
        SDVariable loss = null;
        SDVariable[] outputs = f.op.outputVariables();
        assertEquals(outputs.length, f.outputShapes.size(), "output reference count");
        for (int i = 0; i < outputs.length; i++) {
            SDVariable weight = f.sd.constant("outputWeight" + i,
                    nonzeroWeights(f.outputShapes.get(i), i + 1));
            SDVariable term = outputs[i].mul(weight).sum();
            loss = loss == null ? term : loss.add(term);
        }
        return loss;
    }

    private static final class Cotangents {
        final List<SDVariable> variables = new ArrayList<>();
        final List<INDArray> values = new ArrayList<>();
    }

    private static Cotangents cotangents(Fixture f, boolean differentiable) {
        Cotangents out = new Cotangents();
        for (int i = 0; i < f.outputShapes.size(); i++) {
            INDArray value = nonzeroWeights(f.outputShapes.get(i), i + 3);
            out.values.add(value);
            String name = "upstream" + i;
            out.variables.add(differentiable ? f.sd.var(name, value) : f.sd.constant(name, value));
        }
        return out;
    }

    private static INDArray nonzeroWeights(INDArray like, int group) {
        INDArray weights = Nd4j.create(DataType.DOUBLE, like.shape());
        for (long i = 0; i < weights.length(); i++) {
            weights.putScalar(i, 0.19 + group * 0.13 + (i % 7) * 0.037);
        }
        return weights;
    }

    private static INDArray values(double base, long... shape) {
        INDArray out = Nd4j.create(DataType.DOUBLE, shape);
        for (long i = 0; i < out.length(); i++) {
            out.putScalar(i, base + (i + 1) * 0.071);
        }
        return out;
    }

    private static Map<String, INDArray> feedsOrNull(Fixture f) {
        return f.placeholderValues.isEmpty() ? null : f.placeholderValues;
    }

    private static Map<String, INDArray> evaluate(Fixture f, List<SDVariable> variables) {
        List<String> names = new ArrayList<>();
        for (SDVariable variable : variables) {
            names.add(variable.name());
        }
        return f.sd.output(feedsOrNull(f), names);
    }

    private static void assertVjpContract(Fixture f, List<INDArray> cotangents, List<SDVariable> gradients) {
        assertEquals(f.inputValues.size(), gradients.size(), "VJP input count");
        Map<String, INDArray> actual = evaluate(f, gradients);
        switch (f.op.opName()) {
            case "kv_cache_update":
                for (int cache = 0; cache < 2; cache++) {
                    INDArray cacheUpstream = cotangents.get(cache);
                    INDArray cacheInput = f.inputValues.get(cache);
                    INDArray freshInput = f.inputValues.get(cache + 2);
                    INDArray expectedCache = Nd4j.zeros(DataType.DOUBLE, cacheInput.shape());
                    INDArray expectedFresh = Nd4j.zeros(DataType.DOUBLE, freshInput.shape());
                    for (long b = 0; b < cacheInput.size(0); b++) {
                        for (long position = 0; position < cacheInput.size(1); position++) {
                            boolean replaced = position >= f.startPosition
                                    && position < f.startPosition + freshInput.size(1);
                            for (long h = 0; h < cacheInput.size(2); h++) {
                                for (long d = 0; d < cacheInput.size(3); d++) {
                                    expectedCache.putScalar(new long[]{b, position, h, d}, replaced ? 0.0
                                            : cacheUpstream.getDouble(b, position, h, d));
                                }
                            }
                        }
                        for (long t = 0; t < freshInput.size(1); t++) {
                            for (long h = 0; h < freshInput.size(2); h++) {
                                for (long d = 0; d < freshInput.size(3); d++) {
                                    expectedFresh.putScalar(new long[]{b, t, h, d},
                                            cacheUpstream.getDouble(b, f.startPosition + t, h, d));
                                }
                            }
                        }
                    }
                    assertArrayClose(expectedCache, actual.get(gradients.get(cache).name()),
                            "kv_cache_update cache input " + cache);
                    assertArrayClose(expectedFresh, actual.get(gradients.get(cache + 2).name()),
                            "kv_cache_update fresh input " + (cache + 2));
                }
                break;
            case "kv_scatter": {
                INDArray staticInput = f.inputValues.get(0);
                INDArray presentInput = f.inputValues.get(1);
                INDArray upstream = cotangents.get(0);
                INDArray expectedStatic = Nd4j.zeros(DataType.DOUBLE, staticInput.shape());
                INDArray expectedPresent = Nd4j.zeros(DataType.DOUBLE, presentInput.shape());
                for (long b = 0; b < staticInput.size(0); b++) {
                    for (long h = 0; h < staticInput.size(1); h++) {
                        for (long position = 0; position < staticInput.size(2); position++) {
                            for (long d = 0; d < staticInput.size(3); d++) {
                                if (position != f.cachePosition) {
                                    expectedStatic.putScalar(new long[]{b, h, position, d},
                                            upstream.getDouble(b, h, position, d));
                                }
                            }
                        }
                        for (long d = 0; d < presentInput.size(3); d++) {
                            expectedPresent.putScalar(new long[]{b, h, presentInput.size(2) - 1, d},
                                    upstream.getDouble(b, h, f.cachePosition, d));
                        }
                    }
                }
                assertArrayClose(expectedStatic, actual.get(gradients.get(0).name()), "kv_scatter untouched cache slots");
                assertArrayClose(expectedPresent, actual.get(gradients.get(1).name()), "kv_scatter last present token");
                break;
            }
            case "paged_kv_append": {
                INDArray upstream = cotangents.get(0);
                INDArray newKeys = f.inputValues.get(2);
                INDArray pageTables = f.inputValues.get(4);
                INDArray contextLens = f.inputValues.get(5);
                INDArray expectedPool = upstream.dup();
                INDArray expectedNewKeys = Nd4j.zeros(DataType.DOUBLE, newKeys.shape());
                for (long b = 0; b < newKeys.size(0); b++) {
                    for (long t = 0; t < newKeys.size(1); t++) {
                        long[] address = pagedAddress(pageTables, contextLens, b, t, f.blockSize);
                        if (address == null) {
                            continue;
                        }
                        for (long h = 0; h < newKeys.size(2); h++) {
                            for (long d = 0; d < newKeys.size(3); d++) {
                                expectedPool.putScalar(new long[]{address[0], address[1], h, d}, 0.0);
                                expectedNewKeys.putScalar(new long[]{b, t, h, d},
                                        upstream.getDouble(address[0], address[1], h, d));
                            }
                        }
                    }
                }
                assertArrayClose(expectedPool, actual.get(gradients.get(0).name()), "paged key pool untouched slots");
                assertArrayClose(expectedNewKeys, actual.get(gradients.get(2).name()), "paged new-key slots");
                for (int i : new int[]{1, 3, 4, 5}) {
                    assertAllZero(actual.get(gradients.get(i).name()), "paged nondifferentiable/unreturned input " + i);
                }
                break;
            }
            default:
                throw new IllegalArgumentException("Unexpected op " + f.op.opName());
        }
    }

    private static long[] pagedAddress(INDArray pageTables, INDArray contextLens, long batch, long token, int blockSize) {
        long position = contextLens.getLong(batch) + token;
        if (position < 0) {
            return null;
        }
        long logicalBlock = position / blockSize;
        if (logicalBlock >= pageTables.size(1)) {
            return null;
        }
        long physicalBlock = pageTables.getLong(batch, logicalBlock);
        if (physicalBlock < 0) {
            return null;
        }
        return new long[]{physicalBlock, position % blockSize};
    }

    private static void assertPagedFiniteDifferences(Fixture f, List<SDVariable> gradients, INDArray upstream) {
        Map<String, INDArray> actual = evaluate(f, gradients);
        for (int input = 0; input < 4; input++) {
            INDArray inputValue = f.inputValues.get(input);
            INDArray analytic = actual.get(gradients.get(input).name());
            for (long i = 0; i < inputValue.length(); i++) {
                double original = inputValue.getDouble(i);
                INDArray plus = inputValue.dup();
                INDArray minus = inputValue.dup();
                plus.putScalar(i, original + FINITE_DIFFERENCE_EPSILON);
                minus.putScalar(i, original - FINITE_DIFFERENCE_EPSILON);
                INDArray plusPool = input == 0 ? plus : f.inputValues.get(0);
                INDArray minusPool = input == 0 ? minus : f.inputValues.get(0);
                INDArray plusKeys = input == 2 ? plus : f.inputValues.get(2);
                INDArray minusKeys = input == 2 ? minus : f.inputValues.get(2);
                double numerical = (pagedLoss(f, plusPool, plusKeys, upstream)
                        - pagedLoss(f, minusPool, minusKeys, upstream)) / (2.0 * FINITE_DIFFERENCE_EPSILON);
                assertEquals(numerical, analytic.getDouble(i), FINITE_DIFFERENCE_TOLERANCE,
                        "paged first-order VJP input=" + input + " element=" + i);
            }
        }
    }

    private static double pagedLoss(Fixture f, INDArray keyPool, INDArray newKeys, INDArray upstream) {
        INDArray output = keyPool.dup();
        INDArray pageTables = f.inputValues.get(4);
        INDArray contextLens = f.inputValues.get(5);
        for (long b = 0; b < newKeys.size(0); b++) {
            for (long t = 0; t < newKeys.size(1); t++) {
                long[] address = pagedAddress(pageTables, contextLens, b, t, f.blockSize);
                if (address == null) {
                    continue;
                }
                for (long h = 0; h < newKeys.size(2); h++) {
                    for (long d = 0; d < newKeys.size(3); d++) {
                        output.putScalar(new long[]{address[0], address[1], h, d}, newKeys.getDouble(b, t, h, d));
                    }
                }
            }
        }
        return output.mul(upstream).sumNumber().doubleValue();
    }

    private static void assertArrayClose(INDArray expected, INDArray actual, String message) {
        assertEquals(0.0, expected.sub(actual).normmaxNumber().doubleValue(), 1e-12, message);
    }

    private static void assertAllZero(INDArray value, String message) {
        assertEquals(0.0, value.normmaxNumber().doubleValue(), 0.0, message);
    }
}
