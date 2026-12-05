package org.nd4j.linalg.levelzero.backend;

import org.bytedeco.javacpp.LongPointer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ndarray.INDArrayStatistics;
import org.nd4j.linalg.api.ndarray.INDArrayStatisticsProvider;
import org.nd4j.linalg.levelzero.bindings.Nd4jLevelZero;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

/**
 * Level Zero statistics provider for {@link INDArrayStatisticsProvider}
 */
public class LevelZeroStatisticsProvider implements INDArrayStatisticsProvider {

    private NativeOps loop = NativeOpsHolder.getInstance().getDeviceNativeOps();

    @Override
    public INDArrayStatistics inspectArray(INDArray arr) {
        Nd4jLevelZero.DebugInfo debugInfo = new Nd4jLevelZero.DebugInfo();

        loop.inspectArray(null, arr.data().addressPointer(), (LongPointer) arr.shapeInfoDataBuffer().addressPointer(), null, null, debugInfo);

        if (loop.lastErrorCode() != 0)
            throw new RuntimeException(loop.lastErrorMessage());

        return INDArrayStatistics.builder()
                .minValue(debugInfo._minValue())
                .maxValue(debugInfo._maxValue())
                .meanValue(debugInfo._meanValue())
                .stdDevValue(debugInfo._stdDevValue())
                .countInf(debugInfo._infCount())
                .countNaN(debugInfo._nanCount())
                .countNegative(debugInfo._negativeCount())
                .countPositive(debugInfo._positiveCount())
                .countZero(debugInfo._zeroCount())
                .build();
    }
}
