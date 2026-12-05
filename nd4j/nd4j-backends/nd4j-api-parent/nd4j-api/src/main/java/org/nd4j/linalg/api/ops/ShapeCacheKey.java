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

package org.nd4j.linalg.api.ops;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Exact identity key for an op's output-shape cache entries.
 *
 * <p>Every shape cache in this codebase used to fold its inputs (shape descriptors, iArgs/bArgs/
 * tArgs/dArgs/sArgs, and -- for value-dependent ops -- small integer input values) into a single
 * 64-bit {@code h = h*31 + v} (or XOR/multiply) running accumulator, and compared cache hits and
 * misses on that one reduced value alone: {@code DynamicCustomOp.calculateOutputShape(OpContext)}'s
 * {@code outputShapes}/{@code cachedInputShapeSignature} pair, {@code BaseOp.getCachedOutputShapes}/
 * {@code setCachedOutputShapes}' {@code cachedOutputShapes}/{@code cachedInputShapeSignature} pair,
 * and {@code InferenceSession.outputShapeCache} (a {@code Map<Long, List<DataBuffer>>}).
 *
 * <p>A 64-bit polynomial accumulator is not collision-free on structured integer sequences: e.g.
 * {@code {3, 62}} and {@code {2, 93}} fold to the identical value because {@code 3*31+62 ==
 * 2*31+93} (both equal 155), and both are valid reshapes of the same 186-element array
 * ({@code 3*62 == 2*93 == 186}). Two {@code sd.output()} calls feeding a reshape/broadcast_to/
 * create shape tensor {@code [3, 62]} then {@code [2, 93]} could return the FIRST call's cached
 * output shape for the SECOND call's genuinely different target shape -- a silent wrong answer,
 * not a crash. Separately, the value-hashing paths above only ever read INT/LONG/INT8/INT16 inputs
 * via {@code getLong()}; a FLOAT/DOUBLE/HALF input (e.g. {@code unique} on float data) was never
 * incorporated into the signature at all, and {@code getLong()} would have truncated e.g. 1.2 and
 * 1.7 to the same value if it had been used -- the same staleness bug, just unconditionally
 * triggered rather than occasionally collision-triggered.
 *
 * <p>This class replaces every one of those folded longs with an EXACT key: every field that fed
 * the old polynomial is instead stored verbatim (defensively copied once at construction, so later
 * in-place mutation of the caller's arrays/lists cannot corrupt an already-cached key) and compared
 * with {@link #equals(Object)}. {@link #hashCode()} exists only to bucket entries in a
 * {@code HashMap} -- it is cheap and allowed to collide; it must never be treated as the identity
 * check anywhere this key is used.
 *
 * <p>Ops carrying {@code OpTraits.DYNAMIC_OUTPUT_SIZE} (unique, unique_with_counts, listdiff,
 * where/nonzero-style compaction, segment_sum/mean/max/min/prod, confusion_matrix, bincount,
 * sequence_mask without maxlen, dynamic_partition, dynamic_stitch, compat_string_split: output
 * SIZE depends on the FULL CONTENT of a potentially large input, discovered only by actually
 * running the native shape function) must never reach this key at all -- see the callers in
 * {@code DynamicCustomOp.calculateOutputShape} and {@code InferenceSession.executeCustomOp},
 * which bypass caching entirely for such ops rather than constructing a key from unbounded
 * content. This is deliberately narrower than {@code OpTraits.DATA_DEPENDENT}: that broader trait
 * also covers reshape/range/create_view/fill/onehot/eye/expand_dims and ~80 other ops whose output
 * VALUES depend on input data but whose output SHAPE is fully determined by a handful of small
 * shape-value-control inputs -- exactly the VALUE_DEPENDENT_SHAPE family described next -- so
 * those ops DO reach this key.
 *
 * <p>For the remaining, VALUE_DEPENDENT_SHAPE family (reshape/broadcast_to/create/tile/gather's
 * 3-input axis-tensor form/range/repeat, where designated control values drive the output shape),
 * {@link #fromOpContext} captures exact values of the
 * invocation's shape-value control inputs when {@code captureValues} is {@code true}. Which inputs
 * those are is answered per input by the native descriptor ({@link OpTraits#isShapeValueControlInput},
 * {@code OpDescriptor::isShapeValueControlInput}): a declared integer control of any length,
 * a tiny integral/BOOL tensor, or a tiny REAL tensor at a declared shape-value index.
 * DSP plans key on the same predicate, including complete per-position repeat counts.
 */
public final class ShapeCacheKey {

    private static final long[] EMPTY_LONG = new long[0];
    private static final boolean[] EMPTY_BOOL = new boolean[0];
    private static final int[] EMPTY_INT = new int[0];
    private static final String[] EMPTY_STRING = new String[0];

    private final String opName;
    private final long[][] inputShapeInfos;
    private final boolean inplace;
    private final long[] iArgs;
    private final boolean[] bArgs;
    private final long[] tArgBits;
    private final int[] dArgOrdinals;
    private final String[] sArgs;
    private final long[] extraStateKey;
    private final long[] valueBits;
    private final int hash;

    private ShapeCacheKey(String opName, long[][] inputShapeInfos, boolean inplace, long[] iArgs,
                           boolean[] bArgs, long[] tArgBits, int[] dArgOrdinals, String[] sArgs,
                           long[] extraStateKey, long[] valueBits) {
        this.opName = opName;
        this.inputShapeInfos = inputShapeInfos;
        this.inplace = inplace;
        this.iArgs = iArgs;
        this.bArgs = bArgs;
        this.tArgBits = tArgBits;
        this.dArgOrdinals = dArgOrdinals;
        this.sArgs = sArgs;
        this.extraStateKey = extraStateKey;
        this.valueBits = valueBits;
        int h = Objects.hashCode(opName);
        h = h * 31 + Arrays.deepHashCode(inputShapeInfos);
        h = h * 31 + (inplace ? 1 : 0);
        h = h * 31 + Arrays.hashCode(iArgs);
        h = h * 31 + Arrays.hashCode(bArgs);
        h = h * 31 + Arrays.hashCode(tArgBits);
        h = h * 31 + Arrays.hashCode(dArgOrdinals);
        h = h * 31 + Arrays.hashCode(sArgs);
        h = h * 31 + Arrays.hashCode(extraStateKey);
        h = h * 31 + Arrays.hashCode(valueBits);
        this.hash = h;
    }

    /**
     * Builds an exact key from the given {@link OpContext}'s current wiring.
     *
     * @param opName         op name; may be {@code null} for a per-instance cache (where the
     *                       instance itself is already specific to one op and the field would be
     *                       a constant) that does not capture values -- only the shared, name-keyed
     *                       caches and value-capturing keys need it, since the native descriptor
     *                       named here decides which inputs are shape-value controls.
     * @param oc             the context whose inputs/args are captured verbatim.
     * @param inplace        the op's current in-place flag, or {@code false} for a cache that
     *                       never tracked one (BaseOp's legacy signature did not).
     * @param extraStateKey  extra op-local state that affects output shape besides inputs/args
     *                       (e.g. {@code BaseReduceOp}'s {@code dimensions}+{@code keepDims});
     *                       {@code null} when not applicable. Defensively copied.
     * @param captureValues  when {@code true}, also captures exact values (see class doc) of
     *                       every shape-value control input of this invocation.
     */
    public static ShapeCacheKey fromOpContext(String opName, OpContext oc, boolean inplace,
                                               long[] extraStateKey, boolean captureValues) {
        if (captureValues && opName == null) {
            throw new IllegalArgumentException("Capturing shape-value inputs requires the op name");
        }
        int n = oc.numInputArguments();
        long[][] shapeInfos = new long[n][];
        for (int i = 0; i < n; i++) {
            INDArray arr = oc.getInputArray(i);
            shapeInfos[i] = arr != null ? arr.shapeInfoJava().clone() : null;
        }

        List<Long> iArgsList = oc.getIArguments();
        long[] iArgs;
        if (iArgsList == null || iArgsList.isEmpty()) {
            iArgs = EMPTY_LONG;
        } else {
            iArgs = new long[iArgsList.size()];
            for (int i = 0; i < iArgs.length; i++) {
                iArgs[i] = iArgsList.get(i);
            }
        }

        List<Boolean> bArgsList = oc.getBArguments();
        boolean[] bArgs;
        if (bArgsList == null || bArgsList.isEmpty()) {
            bArgs = EMPTY_BOOL;
        } else {
            bArgs = new boolean[bArgsList.size()];
            for (int i = 0; i < bArgs.length; i++) {
                bArgs[i] = bArgsList.get(i);
            }
        }

        List<Double> tArgsList = oc.getTArguments();
        long[] tArgBits;
        if (tArgsList == null || tArgsList.isEmpty()) {
            tArgBits = EMPTY_LONG;
        } else {
            tArgBits = new long[tArgsList.size()];
            for (int i = 0; i < tArgBits.length; i++) {
                tArgBits[i] = Double.doubleToLongBits(tArgsList.get(i));
            }
        }

        List<DataType> dArgsList = oc.getDArguments();
        int[] dArgOrdinals;
        if (dArgsList == null || dArgsList.isEmpty()) {
            dArgOrdinals = EMPTY_INT;
        } else {
            dArgOrdinals = new int[dArgsList.size()];
            for (int i = 0; i < dArgOrdinals.length; i++) {
                dArgOrdinals[i] = dArgsList.get(i).ordinal();
            }
        }

        List<String> sArgsList = oc.getSArguments();
        String[] sArgs = (sArgsList == null || sArgsList.isEmpty())
                ? EMPTY_STRING : sArgsList.toArray(new String[0]);

        long[] extraState = (extraStateKey == null) ? null : extraStateKey.clone();
        long[] valueBits = captureValues ? exactValueBits(opName, oc, n, iArgs.length, bArgs) : EMPTY_LONG;

        return new ShapeCacheKey(opName, shapeInfos, inplace, iArgs, bArgs, tArgBits, dArgOrdinals,
                sArgs, extraState, valueBits);
    }

    /**
     * Exact (never truncated, never hashed) values of this invocation's shape-value control
     * inputs (see the class doc): integral/BOOL via {@code getLong}, REAL via
     * {@code Double.doubleToLongBits(getDouble(...))} so distinct float values never alias.
     */
    private static long[] exactValueBits(String opName, OpContext oc, int n, int numIArgs, boolean[] bArgs) {
        long[] buf = EMPTY_LONG;
        int size = 0;
        for (int i = 0; i < n; i++) {
            INDArray arr = oc.getInputArray(i);
            if (arr == null || arr.data() == null || arr.data().wasClosed() || arr.isEmpty()) {
                continue;
            }
            DataType dt = arr.dataType();
            long len = arr.length();
            if (!OpTraits.isShapeValueControlInput(opName, i, n, numIArgs, bArgs, dt, len)) {
                continue;
            }
            int needed = Math.addExact(size, Math.toIntExact(len));
            if (needed > buf.length) {
                buf = Arrays.copyOf(buf, Math.max(buf.length * 2, needed));
            }
            boolean real = dt.isFPType();
            for (long j = 0; j < len; j++) {
                buf[size++] = real ? Double.doubleToLongBits(arr.getDouble(j)) : arr.getLong(j);
            }
        }
        return size == buf.length ? buf : Arrays.copyOf(buf, size);
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof ShapeCacheKey)) {
            return false;
        }
        ShapeCacheKey k = (ShapeCacheKey) o;
        return hash == k.hash
                && inplace == k.inplace
                && Objects.equals(opName, k.opName)
                && Arrays.deepEquals(inputShapeInfos, k.inputShapeInfos)
                && Arrays.equals(iArgs, k.iArgs)
                && Arrays.equals(bArgs, k.bArgs)
                && Arrays.equals(tArgBits, k.tArgBits)
                && Arrays.equals(dArgOrdinals, k.dArgOrdinals)
                && Arrays.equals(sArgs, k.sArgs)
                && Arrays.equals(extraStateKey, k.extraStateKey)
                && Arrays.equals(valueBits, k.valueBits);
    }

    @Override
    public int hashCode() {
        return hash;
    }
}
