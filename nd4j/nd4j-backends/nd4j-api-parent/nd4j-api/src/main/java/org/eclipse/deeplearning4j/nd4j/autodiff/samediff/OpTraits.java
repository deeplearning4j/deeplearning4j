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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * The traits a native op declares on its own descriptor ({@code libnd4j/include/ops/declarable/OpDescriptor.h}),
 * by op name. Each name is queried over JNI once.
 */
public final class OpTraits {

    public static final long TERNARY_ELEMENTWISE = 1L << 2;
    public static final long REDUCTION = 1L << 3;
    public static final long VIEW_PRODUCING = 1L << 7;
    public static final long VALUE_DEPENDENT_SHAPE = 1L << 8;
    public static final long DATA_DEPENDENT = 1L << 9;
    public static final long CONCAT = 1L << 20;
    public static final long SLICE = 1L << 24;
    /**
     * The result holds the input's bytes in logical element order (bitcast): an output element is made of a whole
     * row of input elements, so the op is a reinterpretation, not a value computation -- no per-element map, and
     * no value-preserving widening of its input exists. Native {@code OP_TRAIT_CAST}.
     */
    public static final long CAST = 1L << 28;
    public static final long DYNAMIC_OUTPUT_SIZE = 1L << 31;
    /** Observes or mutates implicit execution state, such as the random generator: never constant-fold. */
    public static final long STATEFUL = 1L << 32;
    /** Reads device data on the host mid-op: must run live, never captured in a device graph. */
    public static final long NATIVE_HOST_LOOP = 1L << 34;
    /**
     * The op updates its outputs instead of producing them: it reads what an output already holds and writes only
     * the elements it has something to record (e.g. {@code kv_scatter_dynamic}'s status record). The output must be
     * zero when the framework allocates it. Native {@code OP_TRAIT_RETAINED_OUTPUT}.
     */
    public static final long RETAINED_OUTPUT = 1L << 46;
    /**
     * A spectral / signal transform (dft, stft, the mel and MFCC spectrograms, griffin_lim, audio_resample): each
     * output element folds a whole frame or kernel window of the input, so it is none of a per-element map, an
     * axis reduction or a normalization. A category only; it implies no layout or shape contract.
     */
    public static final long SPECTRAL = 1L << 48;
    /**
     * Every output element is a copy of one input element, or a constant fill (ADR-0203 section 2). Distinct from
     * the data-movement category, which also sits on ops that compute (segment sums, scatter_add, resize, rope). Its
     * FP8 default is the per-call movement policy: a bit-exact storage copy when every data input and every output
     * share one dtype, else a FLOAT32 widen. Native {@code OP_TRAIT_STRUCTURAL_MOVE}.
     */
    public static final long STRUCTURAL_MOVE = 1L << 49;
    /**
     * A bit pattern's width is its meaning, so the op never converts an input (ADR-0203 section 2). Native
     * {@code OP_TRAIT_BITWISE_EXACT}.
     */
    public static final long BITWISE_EXACT = 1L << 50;

    private static final Map<String, Long> TRAITS = new ConcurrentHashMap<>();

    private static volatile Set<String> registeredNames;

    private OpTraits() {
    }

    /**
     * Whether the native registry holds a descriptor under exactly this name. A registered op may declare no
     * trait, so {@link #of} returning 0 does not tell it apart from an op the registry does not know.
     */
    public static boolean isRegistered(String opName) {
        if (opName == null) {
            return false;
        }
        Set<String> names = registeredNames;
        if (names == null) {
            names = new HashSet<>();
            // "name:hash:inputs:outputs:inplace:tArgs:iArgs;" per registered name, aliases included.
            String list = NativeOpsHolder.getInstance().getDeviceNativeOps().getAllCustomOps();
            if (list != null) {
                for (String entry : list.split(";")) {
                    int end = entry.indexOf(':');
                    if (end > 0) {
                        names.add(entry.substring(0, end));
                    }
                }
            }
            registeredNames = names;
        }
        return names.contains(opName);
    }

    /** The op's complete trait mask; 0 for an op the native registry does not know. */
    public static long of(String opName) {
        if (opName == null) {
            return 0;
        }
        return TRAITS.computeIfAbsent(opName,
                name -> NativeOpsHolder.getInstance().getDeviceNativeOps().getOpTraitMask(name));
    }

    /** Resolve which optional shape-value inputs are used by this concrete invocation. */
    public static boolean shapeDependsOnInputValues(String opName, int numInputs, int numIArgs) {
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .opShapeDependsOnInputValues(opName, numInputs, numIArgs);
    }

    /**
     * Whether input {@code inputIndex} of this invocation is a shape-value control input: a tiny
     * integral/BOOL tensor, or a tiny REAL tensor at an index the op declares as a shape-value input.
     * The native descriptor owns the predicate; DSP plans key on the same answer.
     */
    public static boolean isShapeValueControlInput(String opName, int inputIndex, int numInputs, int numIArgs,
                                                   boolean[] bArgs, DataType dataType, long length) {
        if (bArgs.length > Long.SIZE) {
            throw new IllegalArgumentException("Op " + opName + " has " + bArgs.length
                    + " B-arguments; the shape-value control query carries at most " + Long.SIZE);
        }
        long bArgMask = 0;
        for (int i = 0; i < bArgs.length; i++) {
            if (bArgs[i]) {
                bArgMask |= 1L << i;
            }
        }
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .opInputIsShapeValueControl(opName, inputIndex, numInputs, numIArgs, bArgMask, bArgs.length,
                        dataType.toInt(), length);
    }

    /** Whether the op declares every trait in {@code traits}. */
    public static boolean has(String opName, long traits) {
        return (of(opName) & traits) == traits;
    }

    /** Clears cached op names and trait masks after runtime side-loading or unloading of custom ops. */
    public static void refresh() {
        registeredNames = null;
        TRAITS.clear();
    }
}
