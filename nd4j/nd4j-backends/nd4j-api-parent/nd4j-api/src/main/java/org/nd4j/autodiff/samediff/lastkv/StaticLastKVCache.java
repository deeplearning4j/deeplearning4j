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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.Getter;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.List;

/**
 * Pre-allocated zero-copy 1-layer shared Donor KV buffer (plus optional bounded consumer local
 * window buffers) in {@code [B, H_kv, maxSeqLen, D]} (BHSD) layout.
 *
 * <p>Eliminates concatenation reallocations during autoregressive decoding, 3D novel-view
 * synthesis, and long-horizon generation.</p>
 */
public class StaticLastKVCache {

    @Getter
    private final int batchSize;
    @Getter
    private final int numKvHeads;
    @Getter
    private final int maxSeqLen;
    @Getter
    private final int headDim;
    @Getter
    private final DataType dataType;

    @Getter
    private final INDArray kBuf;
    @Getter
    private final INDArray vBuf;
    @Getter
    private int seqLen = 0;

    @Getter
    private final int localWindowSize;
    @Getter
    private final int numLocalLayers;
    @Getter
    private final List<INDArray> localK;
    @Getter
    private final List<INDArray> localV;
    @Getter
    private int localLen = 0;

    public StaticLastKVCache(int batchSize, int numKvHeads, int maxSeqLen, int headDim, DataType dataType) {
        this(batchSize, numKvHeads, maxSeqLen, headDim, dataType, 0, 0);
    }

    public StaticLastKVCache(
            int batchSize,
            int numKvHeads,
            int maxSeqLen,
            int headDim,
            DataType dataType,
            int localWindowSize,
            int numLocalLayers) {
        Preconditions.checkArgument(batchSize > 0 && numKvHeads > 0 && maxSeqLen > 0 && headDim > 0,
                "Cache dimensions must be positive");
        Preconditions.checkNotNull(dataType, "dataType must not be null");
        Preconditions.checkArgument(localWindowSize >= 0 && numLocalLayers >= 0,
                "localWindowSize and numLocalLayers must be >= 0");

        this.batchSize = batchSize;
        this.numKvHeads = numKvHeads;
        this.maxSeqLen = maxSeqLen;
        this.headDim = headDim;
        this.dataType = dataType;

        this.kBuf = Nd4j.zeros(dataType, batchSize, numKvHeads, maxSeqLen, headDim);
        this.vBuf = Nd4j.zeros(dataType, batchSize, numKvHeads, maxSeqLen, headDim);

        this.localWindowSize = localWindowSize;
        this.numLocalLayers = numLocalLayers;
        this.localK = new ArrayList<>();
        this.localV = new ArrayList<>();
        if (localWindowSize > 0 && numLocalLayers > 0) {
            for (int i = 0; i < numLocalLayers; i++) {
                this.localK.add(Nd4j.zeros(dataType, batchSize, numKvHeads, localWindowSize, headDim));
                this.localV.add(Nd4j.zeros(dataType, batchSize, numKvHeads, localWindowSize, headDim));
            }
        }
    }

    public void reset() {
        this.seqLen = 0;
        this.localLen = 0;
    }

    /**
     * Write {@code [B, H_kv, S, D]} keys/values into the shared donor buffer without allocation.
     */
    public int writeDonor(INDArray k, INDArray v, Integer pos) {
        int start = pos == null ? seqLen : pos;
        int s = (int) k.size(2);
        int end = start + s;
        if (end > maxSeqLen) {
            throw new IndexOutOfBoundsException(
                    "StaticLastKVCache overflow: " + end + " > maxSeqLen (" + maxSeqLen + ")");
        }
        INDArray kCast = k.dataType() == dataType ? k : k.castTo(dataType);
        INDArray vCast = v.dataType() == dataType ? v : v.castTo(dataType);
        kBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(start, end), NDArrayIndex.all())
                .assign(kCast);
        vBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(start, end), NDArrayIndex.all())
                .assign(vCast);
        if (pos == null) {
            seqLen = end;
        } else {
            seqLen = Math.max(seqLen, end);
        }
        return seqLen;
    }

    public int writeDonor(INDArray k, INDArray v) {
        return writeDonor(k, v, null);
    }

    /**
     * Return zero-copy views {@code [kView, vView]} covering {@code [:, :, 0:end, :]}.
     * Returns {@code [null, null]} if {@code end == 0}.
     */
    public INDArray[] getDonor(Integer endPos) {
        int end = endPos == null ? seqLen : endPos;
        if (end <= 0) {
            return new INDArray[]{null, null};
        }
        return new INDArray[]{
                kBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, end), NDArrayIndex.all()),
                vBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, end), NDArrayIndex.all())
        };
    }

    public INDArray[] getDonor() {
        return getDonor(null);
    }

    /**
     * Write transient query/target tokens at {@code [pos : pos + S]} and return {@code [0 : pos + S]}
     * views without permanently advancing {@link #seqLen}.
     */
    public INDArray[] writeTailView(INDArray k, INDArray v, int pos) {
        int s = (int) k.size(2);
        int end = pos + s;
        if (end > maxSeqLen) {
            throw new IndexOutOfBoundsException(
                    "StaticLastKVCache tail overflow: " + end + " > maxSeqLen (" + maxSeqLen + ")");
        }
        INDArray kCast = k.dataType() == dataType ? k : k.castTo(dataType);
        INDArray vCast = v.dataType() == dataType ? v : v.castTo(dataType);
        kBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(pos, end), NDArrayIndex.all())
                .assign(kCast);
        vBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(pos, end), NDArrayIndex.all())
                .assign(vCast);
        return new INDArray[]{
                kBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, end), NDArrayIndex.all()),
                vBuf.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, end), NDArrayIndex.all())
        };
    }

    /**
     * Total bytes occupied by donor and optional local buffers.
     */
    public long memoryBytes() {
        long elemBytes = dataType.width();
        long total = (kBuf.length() + vBuf.length()) * elemBytes;
        for (int i = 0; i < localK.size(); i++) {
            total += (localK.get(i).length() + localV.get(i).length()) * elemBytes;
        }
        return total;
    }
}
