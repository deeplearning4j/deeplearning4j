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

package org.nd4j.linalg.api.buffer;

import org.bytedeco.javacpp.ShortPointer;
import org.bytedeco.javacpp.indexer.Bfloat16Indexer;
import org.bytedeco.javacpp.indexer.Bfloat16RawIndexer;
import org.bytedeco.javacpp.indexer.Index;
import org.bytedeco.javacpp.indexer.ShortRawIndexer;

/**
 * A {@link Bfloat16RawIndexer} whose writes round to nearest-even, matching libnd4j's native
 * bfloat16 conversion ({@code bfloat16::operator=(const float&)}, {@code bfloat16.h}) bit-for-bit.
 *
 * <p>javacpp's {@code Bfloat16Indexer.fromFloat} truncates the float to its upper 16 bits. Every
 * element write funnels through {@link #putRaw(long, float)}, and double writes narrow through a
 * round-to-odd float first. {@code Bfloat16Indexer.create(ShortPointer)} builds a plain
 * {@code Bfloat16RawIndexer}, so every call site that writes into a BFLOAT16 {@link DataBuffer}
 * builds this class instead.
 */
public class RneBfloat16Indexer extends Bfloat16RawIndexer {

    // The superclass's base address and raw accessor are package-private to
    // org.bytedeco.javacpp.indexer; a ShortRawIndexer over the same memory writes the rounded bits.
    private final ShortRawIndexer bits;

    public RneBfloat16Indexer(ShortPointer pointer) {
        this(pointer, Index.create(pointer.limit() - pointer.position()));
    }

    public RneBfloat16Indexer(ShortPointer pointer, Index index) {
        super(pointer, index);
        this.bits = new ShortRawIndexer(pointer);
    }

    @Override
    public Bfloat16Indexer putRaw(long i, float h) {
        bits.putRaw(i, HalfPrecisionRounding.bfloat16Bits(h));
        return this;
    }

    @Override
    public Bfloat16Indexer putDouble(long[] indices, double h) {
        return put(indices, HalfPrecisionRounding.floatRoundedToOdd(h));
    }

    @Override
    public Bfloat16Indexer reindex(Index index) {
        return new RneBfloat16Indexer(pointer, index);
    }
}
