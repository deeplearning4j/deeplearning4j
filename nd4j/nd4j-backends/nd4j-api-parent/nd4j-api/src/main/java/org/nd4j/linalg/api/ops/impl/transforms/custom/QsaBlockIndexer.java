/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Fused Qwen4 QSA compressed-key block indexer ({@code qsa_block_indexer}):
 * raw indexer key cache update + active-prefix mean pooling + optional RMSNorm + group-start RoPE +
 * ReLU(Q @ K_pooled^T) / sqrt(D) + exact causal top-K block selection + direct token-level mask expansion.
 */
public class QsaBlockIndexer extends DynamicCustomOp {

    public QsaBlockIndexer() {
    }

    public QsaBlockIndexer(SameDiff sd, SDVariable idxQ, SDVariable kRaw, SDVariable kNormWeight,
                           SDVariable pastQsaKCache, SDVariable causalMask,
                           SDVariable cachePosition, SDVariable positionOffset,
                           int topKBlocks, int compressRatio, int ropeType, int rotaryDim, int hasKNorm,
                           float scale, float maskFill, float ropeFreqBase, float normEps) {
        this(sd, idxQ, kRaw, kNormWeight, pastQsaKCache, causalMask, cachePosition, positionOffset,
                topKBlocks, compressRatio, ropeType, rotaryDim, hasKNorm, 0,
                scale, maskFill, ropeFreqBase, normEps);
    }

    public QsaBlockIndexer(SameDiff sd, SDVariable idxQ, SDVariable kRaw, SDVariable kNormWeight,
                           SDVariable pastQsaKCache, SDVariable causalMask,
                           SDVariable cachePosition, SDVariable positionOffset,
                           int topKBlocks, int compressRatio, int ropeType, int rotaryDim, int hasKNorm,
                           int compactBlockIndices,
                           float scale, float maskFill, float ropeFreqBase, float normEps) {
        super(null, sd, new SDVariable[]{
                idxQ, kRaw, kNormWeight, pastQsaKCache, causalMask, cachePosition, positionOffset});
        addIArgument(topKBlocks, 0, compressRatio, ropeType, rotaryDim, hasKNorm, compactBlockIndices);
        addTArgument(scale, maskFill, ropeFreqBase, normEps);
    }

    public QsaBlockIndexer(INDArray idxQ, INDArray kRaw, INDArray kNormWeight,
                           INDArray pastQsaKCache, INDArray causalMask,
                           INDArray cachePosition, INDArray positionOffset,
                           int topKBlocks, int inPlaceCache, int compressRatio,
                           int ropeType, int rotaryDim, int hasKNorm,
                           float scale, float maskFill, float ropeFreqBase, float normEps) {
        this(idxQ, kRaw, kNormWeight, pastQsaKCache, causalMask, cachePosition, positionOffset,
                topKBlocks, inPlaceCache, compressRatio, ropeType, rotaryDim, hasKNorm, 0,
                scale, maskFill, ropeFreqBase, normEps);
    }

    public QsaBlockIndexer(INDArray idxQ, INDArray kRaw, INDArray kNormWeight,
                           INDArray pastQsaKCache, INDArray causalMask,
                           INDArray cachePosition, INDArray positionOffset,
                           int topKBlocks, int inPlaceCache, int compressRatio,
                           int ropeType, int rotaryDim, int hasKNorm, int compactBlockIndices,
                           float scale, float maskFill, float ropeFreqBase, float normEps) {
        super(null, new INDArray[]{
                idxQ, kRaw, kNormWeight, pastQsaKCache, causalMask, cachePosition, positionOffset}, null);
        addIArgument(topKBlocks, inPlaceCache, compressRatio, ropeType, rotaryDim, hasKNorm, compactBlockIndices);
        addTArgument(scale, maskFill, ropeFreqBase, normEps);
    }

    @Override
    public String opName() {
        return "qsa_block_indexer";
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 7,
                "QsaBlockIndexer requires 7 inputs");
        boolean compact = iArguments != null && iArguments.size() > 6 && iArguments.get(6) != 0L;
        return Arrays.asList(inputDataTypes.get(3), compact ? DataType.INT32 : DataType.FLOAT);
    }
}
