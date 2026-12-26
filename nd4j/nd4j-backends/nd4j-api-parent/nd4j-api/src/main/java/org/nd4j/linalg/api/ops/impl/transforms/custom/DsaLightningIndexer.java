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
 * Fused QSA key cache update + DSA Lightning Indexer scoring + causal top-K mask ({@code dsa_lightning_indexer}).
 *
 * <p>Eliminates the {@code [B, H_idx, Tq, Tk]} intermediate tensor and the 25+ unfused indexing/gather/topK ops.</p>
 */
public class DsaLightningIndexer extends DynamicCustomOp {

    public DsaLightningIndexer() {
    }

    public DsaLightningIndexer(SameDiff sd, SDVariable idxQ, SDVariable idxK, SDVariable idxW,
                               SDVariable pastQsaKCache, SDVariable causalMask, SDVariable cachePosition,
                               int topK, float wScale, float maskFill) {
        super(null, sd, new SDVariable[]{idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
        addIArgument(topK);
        addTArgument(wScale, maskFill);
    }

    public DsaLightningIndexer(INDArray idxQ, INDArray idxK, INDArray idxW,
                               INDArray pastQsaKCache, INDArray causalMask, INDArray cachePosition,
                               int topK, float wScale, float maskFill) {
        super(null, new INDArray[]{idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition}, null);
        addIArgument(topK);
        addTArgument(wScale, maskFill);
    }

    @Override
    public String opName() {
        return "dsa_lightning_indexer";
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 6,
                "DsaLightningIndexer requires 6 inputs");
        return Arrays.asList(inputDataTypes.get(3), DataType.FLOAT);
    }
}
