/*
 *  ****************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  ****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.backends;

import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.ShortPointer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Isolates BFLOAT16 input storage from Vulkan's BFLOAT16-to-DOUBLE graph conversion. */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan BFLOAT16 widen input provenance")
public class VulkanBfloatWidenProvenanceTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final double[] VALUES = {0x1p-133, -0x1p-133, 0x1p-126, -0x1p-126, 0.0, -0.0};
    private static final int[] BFLOAT16_WORDS = {0x0001, 0x8001, 0x0080, 0x8080, 0x0000, 0x8000};

    private static NativeOps nativeOps;
    private static int selectedDeviceId;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "Run this test through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "This test requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
    }

    @Test
    void provesSubnormalBfloatInputBitsBeforeGraphWiden() {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), "setDevice must succeed");
        try (INDArray wide = Nd4j.createFromArray(VALUES.clone());
             INDArray input = wide.castTo(DataType.BFLOAT16);
             SameDiff sd = SameDiff.create()) {
            for (int i = 0; i < BFLOAT16_WORDS.length; i++) {
                assertEquals(BFLOAT16_WORDS[i], rawBfloat16Word(input, i),
                        "BFLOAT16 input storage word before graph execution at element " + i);
            }

            sd.placeHolder("input", DataType.BFLOAT16, VALUES.length).castTo("output", DataType.DOUBLE);
            INDArray actual = sd.output(Map.of("input", input), "output").get("output");
            assertEquals(DataType.DOUBLE, actual.dataType(), "output type");
            for (int i = 0; i < VALUES.length; i++) {
                assertEquals(Double.doubleToRawLongBits(VALUES[i]), Double.doubleToRawLongBits(actual.getDouble(i)),
                        "BFLOAT16->DOUBLE element " + i + " after verifying raw input storage");
            }
        }
    }

    @Test
    void preservesFloatSubnormalsAndExceptionalValuesWhenWidening() {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), "setDevice must succeed");
        float[] values = {Float.MIN_VALUE, -Float.MIN_VALUE,
                Float.intBitsToFloat(0x007FFFFF), -Float.intBitsToFloat(0x007FFFFF),
                Float.MIN_NORMAL, -Float.MIN_NORMAL, 0.0f, -0.0f,
                1.25f, -1.25f, Float.MAX_VALUE, -Float.MAX_VALUE,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN};
        try (INDArray input = Nd4j.createFromArray(values.clone());
             SameDiff sd = SameDiff.create()) {
            IntPointer words = new IntPointer(input.data().pointer());
            for (int i = 0; i < values.length; i++) {
                assertEquals(Float.floatToRawIntBits(values[i]), words.get(i),
                        "FLOAT32 input storage word before graph execution at element " + i);
            }
            sd.placeHolder("input", DataType.FLOAT, values.length).castTo("output", DataType.DOUBLE);
            INDArray actual = sd.output(Map.of("input", input), "output").get("output");
            assertEquals(DataType.DOUBLE, actual.dataType(), "output type");
            for (int i = 0; i < values.length; i++) {
                double widened = actual.getDouble(i);
                if (Float.isNaN(values[i])) {
                    assertTrue(Double.isNaN(widened), "FLOAT32->DOUBLE must preserve NaN classification");
                } else {
                    assertEquals(Double.doubleToRawLongBits((double) values[i]),
                            Double.doubleToRawLongBits(widened),
                            "FLOAT32->DOUBLE element " + i + " after verifying raw input storage");
                }
            }
        }
    }

    private static int rawBfloat16Word(INDArray array, int index) {
        // VulkanDataBuffer.pointer() synchronizes the host view, and the ShortPointer reads the
        // physical 16-bit word directly rather than widening BFLOAT16 through a numeric accessor.
        return new ShortPointer(array.data().pointer()).get(index) & 0xFFFF;
    }
}
