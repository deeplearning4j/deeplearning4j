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

package org.nd4j.linalg.dataset.curation.io;

import lombok.Getter;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.dataset.api.MultiDataSetPreProcessor;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.NoSuchElementException;

/**
 * Memory-mapped binary token shard iterator ({@code .bin}) for large-scale causal LM
 * pretraining and continued pretraining (nanoGPT / Megatron / LitData flat token format).
 *
 * <p>Supports {@code UINT16} (2 bytes/token), {@code INT32} (4 bytes/token), and
 * {@code INT64} (8 bytes/token) little-endian shards mapped via {@link FileChannel#map}.</p>
 */
public class MemmapTokenDatasetIterator implements MultiDataSetIterator, Closeable {

    /** Element storage width inside the binary token shard. */
    public enum TokenWidth {
        UINT16(2),
        INT32(4),
        INT64(8);

        @Getter
        private final int bytes;

        TokenWidth(int bytes) {
            this.bytes = bytes;
        }
    }

    private final FileChannel channel;
    private final MappedByteBuffer mapped;
    @Getter
    private final TokenWidth tokenWidth;
    @Getter
    private final int sequenceLength;
    @Getter
    private final int batchSize;
    @Getter
    private final long totalTokens;
    @Getter
    private final long totalWindows;
    private long cursorWindow = 0;
    private MultiDataSetPreProcessor preProcessor;

    public MemmapTokenDatasetIterator(File binFile, TokenWidth tokenWidth, int sequenceLength, int batchSize)
            throws IOException {
        Preconditions.checkNotNull(binFile, "binFile must not be null");
        Preconditions.checkNotNull(tokenWidth, "tokenWidth must not be null");
        Preconditions.checkArgument(sequenceLength >= 2, "sequenceLength must be >= 2");
        Preconditions.checkArgument(batchSize >= 1, "batchSize must be >= 1");

        this.channel = FileChannel.open(binFile.toPath(), StandardOpenOption.READ);
        long fileSize = channel.size();
        Preconditions.checkArgument(fileSize % tokenWidth.getBytes() == 0,
                "Shard byte length (%s) is not divisible by token width (%s)", fileSize, tokenWidth.getBytes());
        this.mapped = channel.map(FileChannel.MapMode.READ_ONLY, 0, fileSize);
        this.mapped.order(ByteOrder.LITTLE_ENDIAN);
        this.tokenWidth = tokenWidth;
        this.sequenceLength = sequenceLength;
        this.batchSize = batchSize;
        this.totalTokens = fileSize / tokenWidth.getBytes();
        // Each causal-LM window needs sequenceLength + 1 tokens (inputs [0..L-1], labels [1..L]).
        this.totalWindows = Math.max(0L, (totalTokens - 1L) / sequenceLength);
    }

    /** Writes a flat token shard file in the specified width for deterministic prep or testing. */
    public static void writeShard(File binFile, long[] tokens, TokenWidth width) throws IOException {
        if (binFile.getParentFile() != null) {
            binFile.getParentFile().mkdirs();
        }
        ByteBuffer buf = ByteBuffer.allocate(tokens.length * width.getBytes()).order(ByteOrder.LITTLE_ENDIAN);
        for (long tok : tokens) {
            switch (width) {
                case UINT16:
                    buf.putShort((short) (tok & 0xFFFFL));
                    break;
                case INT32:
                    buf.putInt((int) tok);
                    break;
                case INT64:
                    buf.putLong(tok);
                    break;
            }
        }
        buf.flip();
        try (FileChannel out = FileChannel.open(binFile.toPath(),
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            while (buf.hasRemaining()) {
                out.write(buf);
            }
        }
    }

    private long readTokenAt(long tokenIndex) {
        int byteOffset = (int) (tokenIndex * tokenWidth.getBytes());
        switch (tokenWidth) {
            case UINT16:
                return mapped.getShort(byteOffset) & 0xFFFFL;
            case INT32:
                return mapped.getInt(byteOffset);
            case INT64:
                return mapped.getLong(byteOffset);
            default:
                throw new IllegalStateException("Unsupported width: " + tokenWidth);
        }
    }

    @Override
    public MultiDataSet next(int num) {
        if (!hasNext()) {
            throw new NoSuchElementException("No more token windows in shard");
        }
        int actualBatch = (int) Math.min(num, totalWindows - cursorWindow);
        long[] inputData = new long[actualBatch * sequenceLength];
        long[] labelData = new long[actualBatch * sequenceLength];
        for (int b = 0; b < actualBatch; b++) {
            long baseTok = (cursorWindow + b) * sequenceLength;
            int rowOff = b * sequenceLength;
            for (int t = 0; t < sequenceLength; t++) {
                inputData[rowOff + t] = readTokenAt(baseTok + t);
                labelData[rowOff + t] = readTokenAt(baseTok + t + 1);
            }
        }
        cursorWindow += actualBatch;

        INDArray inputIds = Nd4j.createFromArray(inputData).castTo(DataType.INT64).reshape(actualBatch, sequenceLength);
        INDArray labels = Nd4j.createFromArray(labelData).castTo(DataType.INT64).reshape(actualBatch, sequenceLength);
        INDArray lossMask = Nd4j.ones(DataType.FLOAT, actualBatch, sequenceLength);
        MultiDataSet mds = new org.nd4j.linalg.dataset.MultiDataSet(
                new INDArray[]{inputIds}, new INDArray[]{labels},
                new INDArray[]{lossMask}, null);
        if (preProcessor != null) {
            preProcessor.preProcess(mds);
        }
        return mds;
    }

    @Override
    public MultiDataSet next() {
        return next(batchSize);
    }

    @Override
    public boolean hasNext() {
        return cursorWindow < totalWindows;
    }

    @Override
    public void reset() {
        cursorWindow = 0;
    }

    @Override
    public boolean resetSupported() {
        return true;
    }

    @Override
    public boolean asyncSupported() {
        return false;
    }

    @Override
    public void setPreProcessor(MultiDataSetPreProcessor preProcessor) {
        this.preProcessor = preProcessor;
    }

    @Override
    public MultiDataSetPreProcessor getPreProcessor() {
        return preProcessor;
    }

    @Override
    public void close() throws IOException {
        channel.close();
    }
}
