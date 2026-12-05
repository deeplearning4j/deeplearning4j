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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Append new KV entries to a paged block pool via page table indirection.
 *
 * Copies new key/value tokens into the correct physical blocks as specified
 * by the page table. Handles block boundaries (tokens that span two blocks).
 *
 * Input 0: keyBlockPool   [numBlocks, blockSize, numKvHeads, headDim] (modified in-place where output 0 aliases it)
 * Input 1: valueBlockPool [numBlocks, blockSize, numKvHeads, headDim] (modified in-place)
 * Input 2: newKeys        [batch, newLen, numKvHeads, headDim]
 * Input 3: newValues      [batch, newLen, numKvHeads, headDim]
 * Input 4: pageTables     [batch, maxBlocksPerSeq] int32
 * Input 5: contextLens    [batch] int32 — current valid lengths BEFORE append
 *
 * Int args:
 *   0: blockSize — tokens per block
 *
 * Output 0: keyBlockPool [numBlocks, blockSize, numKvHeads, headDim] with the new keys appended,
 * declared a view of input 0 (ARRAY_COPY_OFFSET_INPUT_0). An executor that creates the output
 * over input 0 from that flag (imperative execution) updates input 0 in place and returns it; the
 * dynamic shape plan and native-only execution allocate the output as a new array that holds a copy
 * of the key pool with the new keys appended, and input 0 keeps its content. valueBlockPool has no
 * separate output: the native op writes its one true buffer directly, unconditionally in-place.
 */
@NoArgsConstructor
public class PagedKvAppend extends DynamicCustomOp {

    public PagedKvAppend(INDArray keyBlockPool, INDArray valueBlockPool,
                          INDArray newKeys, INDArray newValues,
                          INDArray pageTables, INDArray contextLens,
                          int blockSize) {
        super(null, new INDArray[]{keyBlockPool, valueBlockPool, newKeys, newValues, pageTables, contextLens}, null);
        addIArgument(blockSize);
    }

    public PagedKvAppend(SameDiff sameDiff, SDVariable keyBlockPool, SDVariable valueBlockPool,
                          SDVariable newKeys, SDVariable newValues,
                          SDVariable pageTables, SDVariable contextLens,
                          int blockSize) {
        super(null, sameDiff, new SDVariable[]{keyBlockPool, valueBlockPool, newKeys, newValues, pageTables, contextLens}, false);
        addIArgument(blockSize);
    }

    @Override
    public String opName() {
        return "paged_kv_append";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Collections.singletonList(inputDataTypes.get(0));
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    /**
     * helpers/cpu/paged_attention.cpp pagedKvCacheAppend_: token t of sequence b, at pos = contextLens[b] + t,
     * is written to keyBlockPool[pageTables[b, pos / blockSize], pos % blockSize] unless pos &lt; 0, the
     * logical block is past the page table, or the physical block is outside the key pool. Output 0 is the key pool, so
     * the key pool receives g except at the written slots, and newKeys receives g gathered from its slot
     * (zero for a skipped token). The value pool is written in place but is not an output: it and newValues
     * get zero, as do the integer page table and lengths. A valid page table maps distinct tokens to
     * distinct slots, which is what makes each slot's gradient belong to exactly one token.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable g = gradients.get(0);
        SDVariable keyPool = arg(0);
        SDVariable newKeys = arg(2);
        SDVariable pageTables = arg(4);
        double blockSize = iArgs()[0];
        DataType dt = g.dataType();

        SDVariable zero = sameDiff.constant(0.0);
        SDVariable one = sameDiff.constant(1.0);
        SDVariable batch = sameDiff.range(zero, sameDiff.sizeAt(newKeys, 0).castTo(DataType.DOUBLE), one, DataType.DOUBLE)
                .reshape(-1, 1);
        SDVariable steps = sameDiff.range(zero, sameDiff.sizeAt(newKeys, 1).castTo(DataType.DOUBLE), one, DataType.DOUBLE)
                .reshape(1, -1);
        SDVariable pos = arg(5).castTo(DataType.DOUBLE).reshape(-1, 1).add(steps); // [batch, newLen]
        SDVariable logical = sameDiff.math().floor(pos.div(blockSize));
        SDVariable offset = pos.sub(logical.mul(blockSize));
        SDVariable inTable = pos.gte(0.0).castTo(DataType.DOUBLE)
                .mul(logical.lt(sameDiff.sizeAt(pageTables, 1).castTo(DataType.DOUBLE)).castTo(DataType.DOUBLE));
        SDVariable batchIdx = batch.add(pos.mul(0.0));
        SDVariable physical = sameDiff.gatherNd(pageTables,
                sameDiff.stack(2, batchIdx, logical.mul(inTable)).castTo(DataType.INT32)).castTo(DataType.DOUBLE);
        SDVariable inPool = physical.gte(0.0).castTo(DataType.DOUBLE)
                .mul(physical.lt(sameDiff.sizeAt(keyPool, 0).castTo(DataType.DOUBLE)).castTo(DataType.DOUBLE));
        SDVariable valid = inTable.mul(inPool);
        SDVariable slots = sameDiff.stack(2, physical.mul(valid), offset.mul(valid)).castTo(DataType.INT32);

        SDVariable valid4 = sameDiff.expandDims(sameDiff.expandDims(valid, 2), 3).castTo(dt);
        SDVariable dNewKeys = sameDiff.gatherNd(g, slots).mul(valid4).castTo(newKeys.dataType());
        SDVariable poolSlots = sameDiff.concat(0, sameDiff.reshape(sameDiff.sizeAt(keyPool, 0).castTo(DataType.LONG), 1),
                sameDiff.reshape(sameDiff.sizeAt(keyPool, 1).castTo(DataType.LONG), 1));
        SDVariable written = sameDiff.scatterNdAdd(sameDiff.fill(poolSlots, DataType.DOUBLE, 0.0), slots, valid).gt(0.0);
        SDVariable kept = sameDiff.expandDims(sameDiff.expandDims(written.castTo(dt).rsub(1.0), 2), 3);
        return Arrays.asList(g.mul(kept), sameDiff.zerosLike(arg(1)), dNewKeys, sameDiff.zerosLike(arg(3)),
                sameDiff.zerosLike(pageTables), sameDiff.zerosLike(arg(5)));
    }
}
