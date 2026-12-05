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
import org.bytedeco.javacpp.indexer.HalfIndexer;
import org.bytedeco.javacpp.indexer.HalfRawIndexer;
import org.bytedeco.javacpp.indexer.Index;
import org.bytedeco.javacpp.indexer.ShortRawIndexer;

/**
 * A {@link HalfRawIndexer} whose writes round to nearest-even, matching libnd4j's native float16
 * conversion ({@code cpu_float2ihalf_rn}, {@code float16.h}) bit-for-bit.
 *
 * <p>javacpp's {@code HalfIndexer.fromFloat} rounds ties away from zero and saturates the floats in
 * [65520, 65536) to 65504 instead of rounding them to infinity, so a plain {@code HalfRawIndexer}
 * write disagrees with a native {@code castTo(HALF)} there. Every element write funnels through
 * {@link #putRaw(long, float)}, and double writes narrow through a round-to-odd float first.
 * {@code HalfIndexer.create(ShortPointer)} builds a plain {@code HalfRawIndexer}, so every call site
 * that writes into a HALF {@link DataBuffer} builds this class instead.
 */
public class RneHalfIndexer extends HalfRawIndexer {

    // The superclass's base address and raw accessor are package-private to
    // org.bytedeco.javacpp.indexer; a ShortRawIndexer over the same memory writes the rounded bits.
    private final ShortRawIndexer bits;

    public RneHalfIndexer(ShortPointer pointer) {
        this(pointer, Index.create(pointer.limit() - pointer.position()));
    }

    public RneHalfIndexer(ShortPointer pointer, Index index) {
        super(pointer, index);
        this.bits = new ShortRawIndexer(pointer);
    }

    @Override
    public HalfIndexer putRaw(long i, float h) {
        bits.putRaw(i, HalfPrecisionRounding.halfBits(h));
        return this;
    }

    @Override
    public HalfIndexer putDouble(long[] indices, double h) {
        return put(indices, HalfPrecisionRounding.floatRoundedToOdd(h));
    }

    @Override
    public HalfIndexer reindex(Index index) {
        return new RneHalfIndexer(pointer, index);
    }
}
