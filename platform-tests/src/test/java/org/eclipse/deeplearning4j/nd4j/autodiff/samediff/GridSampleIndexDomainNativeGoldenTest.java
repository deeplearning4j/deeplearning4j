/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.GridSampleIndexDomainCases.Witness;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SpatialViewOperands.execNative;

/**
 * Native grid_sample (platform helpers off) against {@link GridSampleIndexDomainCases}' native-literal emulation, bit
 * for bit, on the tap-index witnesses: NaN coordinates, a tap offset past the integers the storage type holds, and
 * saturated coordinates. Native is the authority for the first two (this test proves the emulation). The saturated
 * rows state the U2 contract: a tap offset past INT64_MAX / INT64_MIN resolves as the exact integer it names, where
 * native's {@code y0 + 1} (and bicubic's {@code y0 - 1}) used to overflow.
 */
class GridSampleIndexDomainNativeGoldenTest {

    static Stream<Arguments> cases() {
        return GridSampleIndexDomainCases.calls().stream().map(Arguments::of);
    }

    @ParameterizedTest(name = "{0}/{1}/mode={2}/padding={3}/align={4}")
    @MethodSource("cases")
    void nativeMatchesTheIndexDomainContract(Witness witness, DataType dtype, int mode, int padding, int align) {
        final INDArray x = GridSampleIndexDomainCases.input(witness, dtype);
        final INDArray grid = GridSampleIndexDomainCases.grid(witness, dtype);
        final INDArray expected = GridSampleIndexDomainCases.emulate(x, grid, dtype, mode, padding, align != 0);
        final INDArray actual = Nd4j.create(dtype, GridSampleIndexDomainCases.outputShape(witness));
        execNative("grid_sample", new INDArray[] {x, grid}, new long[] {mode, padding, align}, actual);
        KernelCatalogComparison.assertBitExact("grid_sample index domain/" + witness + "/" + dtype + "/mode=" + mode
                + "/padding=" + padding + "/align=" + align, expected, actual);
    }
}
