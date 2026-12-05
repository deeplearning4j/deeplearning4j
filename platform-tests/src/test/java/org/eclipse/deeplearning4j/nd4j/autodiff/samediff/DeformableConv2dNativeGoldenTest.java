/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Call;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Geometry;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Optional;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DeformableConv2dCases.Witness;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Native deformable_conv2d (helpers/cpu/deformable_conv.cpp and helpers/cuda/deformable_conv.cu, now sampling through
 * SpatialSamplingPrimitives.h's sdDeformableBilinearSample) against an independent Java emulation of the helpers'
 * formula as it stood before that rewrite ({@link DeformableConv2dCases#emulate}), bit for bit, at FLOAT, DOUBLE, HALF
 * and BFLOAT16. The expected values never come from the helper under test: they are the before/after golden of the
 * rewrite, so mask x value x weight, the bias seed and the fold order are all held, not only the shared sample.
 *
 * <p>Strided cases feed every operand as a view (odd slices NaN): the bias is read at its logical element through its
 * own strides, which the helpers did not do before this change (they read {@code bias[oc]} off the buffer).
 */
class DeformableConv2dNativeGoldenTest {

    static Stream<Arguments> generalCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : DeformableConv2dCases.FLOATS)
            for (Geometry geometry : DeformableConv2dCases.GEOMETRIES)
                for (boolean nchw : new boolean[] {true, false})
                    for (Optional optional : Optional.values())
                        for (boolean strided : new boolean[] {false, true})
                            cases.add(Arguments.of(dtype, geometry.layout(nchw), optional, strided));
        return cases.stream();
    }

    static Stream<Arguments> witnessCases() {
        final List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : DeformableConv2dCases.FLOATS)
            for (Witness witness : Witness.values()) cases.add(Arguments.of(dtype, witness));
        return cases.stream();
    }

    static Stream<DataType> floatTypes() {
        return Arrays.stream(DeformableConv2dCases.FLOATS);
    }

    @ParameterizedTest(name = "deformable_conv2d golden/{0}/{1}/{2}/strided={3}")
    @MethodSource("generalCases")
    void nativeMatchesTheFormula(DataType dtype, Geometry geometry, Optional optional, boolean strided) {
        final Call call = DeformableConv2dCases.call(geometry, dtype, optional, strided);
        KernelCatalogComparison.assertBitExact("deformable_conv2d golden/" + call + "/strided=" + strided,
                DeformableConv2dCases.emulate(call, false), DeformableConv2dCases.nativeOutput(call));
    }

    /** The position-rounding witnesses and the exact-sum control, and the contraction witness. */
    @ParameterizedTest(name = "deformable_conv2d golden witness/{0}/{1}")
    @MethodSource("witnessCases")
    void nativeMatchesTheFormulaOnTheWitnesses(DataType dtype, Witness witness) {
        final Call call = DeformableConv2dCases.witness(witness, dtype);
        KernelCatalogComparison.assertBitExact("deformable_conv2d golden witness/" + call,
                DeformableConv2dCases.emulate(call, false), DeformableConv2dCases.nativeOutput(call));
    }

    /**
     * The FMA check. Native compiles with contraction off (CompilerOptimizations.cmake -ffp-contract=off, CUDA
     * --fmad=false): the contraction witness must tell a contracted fold from native's at this dtype (else it proves
     * nothing about a lane), and native must be the separately rounded one.
     */
    @ParameterizedTest(name = "deformable_conv2d contraction/{0}")
    @MethodSource("floatTypes")
    void nativeDoesNotContract(DataType dtype) {
        final Call call = DeformableConv2dCases.witness(Witness.CONTRACTION, dtype);
        final INDArray separate = DeformableConv2dCases.emulate(call, false);
        final INDArray fused = DeformableConv2dCases.emulate(call, true);
        assertFalse(DeformableConv2dCases.sameBits(separate, fused),
                "the contraction witness must separate a contracted fold from native's at " + dtype + ": both give "
                        + separate);
        KernelCatalogComparison.assertBitExact("deformable_conv2d contraction/" + dtype, separate,
                DeformableConv2dCases.nativeOutput(call));
    }
}
