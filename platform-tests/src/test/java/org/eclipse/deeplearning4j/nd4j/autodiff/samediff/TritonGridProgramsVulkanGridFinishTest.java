package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.stream.Stream;

/** Vulkan-only selector for the same strict four-lane GRID offset/replay harness. */
@Tag("dsp")
public class TritonGridProgramsVulkanGridFinishTest {
    static Stream<Arguments> vulkanOffsetCases() {
        return TritonGridProgramsReduceParityTest.gpuGridOffsetCases()
                .filter(a -> a.get()[0] == LaneUnderTest.VULKAN);
    }

    @ParameterizedTest(name = "{0} {1} offset=5 stride={2}")
    @MethodSource("vulkanOffsetCases")
    void offsetReplayParity(LaneUnderTest lane, TritonGridProgramsReduceParityTest.Case c, int stride) {
        new TritonGridProgramsReduceParityTest().testGpuGridLaneOffsetReplayParity(lane, c, stride);
    }
}
