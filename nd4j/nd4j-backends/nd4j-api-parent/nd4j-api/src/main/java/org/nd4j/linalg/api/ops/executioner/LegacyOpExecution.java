/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.executioner;

import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.rng.Random;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.OpaqueRandomGenerator;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * ADR-0203 §7: the one eager execution of a legacy (non-custom) op. Each call builds a context in the plan's
 * legacy-slot argument layout -- the layout {@code DynamicShapePlanCompiler} freezes into a slot and the native
 * {@code Legacy*Op} wrappers read -- and runs the family's wrapper through {@code NativeOps.execLegacyOp}, which
 * executes it through {@code DeclarableOp::execute} with the body {@code execCustomOp2} uses. Call admission
 * (ADR-0203 §2-§4) and the registration-time FP8 default (§6) therefore apply to eager legacy calls too, and no
 * native entry point decodes a raw extraParams buffer.
 *
 * <p>Layout, per family ({@link DynamicShapeSlot} codes):
 * <ul>
 *   <li>transform: inputs {x}</li>
 *   <li>pairwise: inputs {x, y}</li>
 *   <li>scalar: inputs {x, scalar}; along dimensions the per-TAD scalars are viewed at x's rank with a unit
 *       extent on each TAD dimension</li>
 *   <li>broadcast: inputs {x, y}, iArgs = dimensions</li>
 *   <li>reduce, index reduce: inputs {x}, iArgs = dimensions, bArgs = {keepDims}</li>
 *   <li>summary stats: inputs {x}, iArgs = {biasCorrected, dimensions...}, bArgs = {keepDims}</li>
 *   <li>reduce3: inputs {x, y}, iArgs = dimensions, bArgs = {false, allPairs}</li>
 *   <li>random: inputs {x, y} as supplied; native keeps the ones the random-generation wiring names</li>
 * </ul>
 * Empty dimensions mean every dimension. tArgs are the op's extra arguments ({@link #tArgsOf}).
 */
public final class LegacyOpExecution {

    /** The extra-argument count the legacy extraParams buffer always carried ({@code extraArgsDataBuff}). */
    private static final int LEGACY_EXTRA_ARGUMENT_SLOTS = 8;

    private static final long[] NO_LONGS = new long[0];
    private static final double[] NO_DOUBLES = new double[0];
    private static final boolean[] NO_BOOLEANS = new boolean[0];
    private static final ThreadLocal<ContextSlot> REUSABLE_CONTEXT = new ThreadLocal<>();

    private static final class ContextSlot {
        OpExecutioner executioner;
        int deviceId;
        OpContext context;
        boolean dirtyIArgs;
        boolean dirtyTArgs;
        boolean dirtyBArgs;
        boolean inUse;
    }

    private LegacyOpExecution() {
    }

    /** A transform family (same, float, strict, bool, any) on {x}. */
    public static void transform(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                                 INDArray x, INDArray z) {
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x), z, NO_LONGS, NO_BOOLEANS, null);
    }

    /** A pairwise family (transform, bool) on {x, y}. */
    public static void pairwise(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                                INDArray x, INDArray y, INDArray z) {
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x, y), z, NO_LONGS, NO_BOOLEANS, null);
    }

    /** A scalar family (scalar, scalar bool) on {x, scalar}; the scalar keeps its own dtype. */
    public static void scalar(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                              INDArray x, INDArray scalar, INDArray z) {
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x, scalar), z, NO_LONGS, NO_BOOLEANS, null);
    }

    /**
     * A scalar family along dimensions: scalars holds one value per TAD of x over {@code dimensions} (TADs in C
     * order of the remaining dimensions). They are passed at x's rank with a unit extent on each TAD dimension,
     * dense in C order, which is how the native wrappers recognise the along-dimensions form.
     */
    public static void scalarAlongDimensions(OpExecutioner executioner, NativeOps nativeOps, Op op,
                                             int legacyOpType, INDArray x, INDArray scalars, INDArray z,
                                             long[] dimensions) {
        long[] viewShape = x.shape().clone();
        for (long dimension : dimensions) {
            int axis = (int) (dimension < 0 ? dimension + viewShape.length : dimension);
            viewShape[axis] = 1;
        }
        INDArray dense = scalars.isView() || scalars.ordering() != 'c' ? scalars.dup('c') : scalars;
        INDArray view = dense.reshape('c', viewShape);
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x, view), z, NO_LONGS, NO_BOOLEANS, null);
    }

    /** A broadcast family (broadcast, broadcast bool) on {x, y} over {@code dimensions}. */
    public static void broadcast(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                                 INDArray x, INDArray y, INDArray z, long[] dimensions) {
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x, y), z, orEmpty(dimensions), NO_BOOLEANS,
                null);
    }

    /** A reduce family (float, same, bool, long) or index reduce on {x} over {@code dimensions}. */
    public static void reduce(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                              INDArray x, INDArray z, long[] dimensions, boolean keepDims) {
        run(executioner, nativeOps, op, legacyOpType, Arrays.asList(x), z, orEmpty(dimensions),
                new boolean[]{keepDims}, null);
    }

    /** Summary statistics (variance, standard deviation) on {x} over {@code dimensions}. */
    public static void summaryStats(OpExecutioner executioner, NativeOps nativeOps, Op op, INDArray x, INDArray z,
                                    long[] dimensions, boolean keepDims, boolean biasCorrected) {
        long[] axes = orEmpty(dimensions);
        long[] iArgs = new long[axes.length + 1];
        iArgs[0] = biasCorrected ? 1L : 0L;
        System.arraycopy(axes, 0, iArgs, 1, axes.length);
        run(executioner, nativeOps, op, DynamicShapeSlot.LEGACY_STATS, Arrays.asList(x), z, iArgs,
                new boolean[]{keepDims}, null);
    }

    /** Reduce3 on {x, y} over {@code dimensions}; {@code allPairs} reduces every TAD of x against every TAD of y. */
    public static void reduce3(OpExecutioner executioner, NativeOps nativeOps, Op op, INDArray x, INDArray y,
                               INDArray z, long[] dimensions, boolean allPairs) {
        run(executioner, nativeOps, op, DynamicShapeSlot.LEGACY_REDUCE_3, Arrays.asList(x, y), z,
                orEmpty(dimensions), new boolean[]{false, allPairs}, null);
    }

    /**
     * A random op drawing from {@code rng}, which the op reads and advances in place. x and y are the op's own
     * operands, either of which may be null (execRandom passes neither, execRandom2 x, execRandom3 both).
     */
    public static void random(OpExecutioner executioner, NativeOps nativeOps, Op op, INDArray x, INDArray y,
                              INDArray z, Random rng) {
        if (rng == null) {
            throw new ND4JIllegalStateException("Legacy random op " + op.opName() + " requires a random generator");
        }
        if (x == null && y != null) {
            throw new ND4JIllegalStateException("Legacy random op " + op.opName() + " received y without x");
        }
        List<INDArray> inputs = new ArrayList<>(2);
        if (x != null) {
            inputs.add(x);
        }
        if (y != null) {
            inputs.add(y);
        }
        run(executioner, nativeOps, op, DynamicShapeSlot.LEGACY_RANDOM, inputs, z, NO_LONGS, NO_BOOLEANS, rng);
    }

    /**
     * The op's extra arguments as the tArgs its wrapper reads: the values {@code extraArgsDataBuff} delivered, as
     * exact doubles instead of values rounded into an operand dtype. Every slot of the legacy buffer is kept
     * ({@value #LEGACY_EXTRA_ARGUMENT_SLOTS}, zero-padded) and no argument past it is dropped; an argument that is
     * not a Number is 0.0, as it was in that buffer. None for an op without extra arguments.
     */
    public static double[] tArgsOf(Op op) {
        Object[] extraArgs = op.extraArgs();
        if (extraArgs == null) {
            return NO_DOUBLES;
        }
        double[] tArgs = new double[Math.max(LEGACY_EXTRA_ARGUMENT_SLOTS, extraArgs.length)];
        for (int i = 0; i < extraArgs.length; i++) {
            if (extraArgs[i] instanceof Number) {
                tArgs[i] = ((Number) extraArgs[i]).doubleValue();
            }
        }
        return tArgs;
    }

    private static long[] orEmpty(long[] dimensions) {
        return dimensions == null ? NO_LONGS : dimensions;
    }

    private static int currentDeviceId() {
        AffinityManager affinityManager = Nd4j.getAffinityManager();
        Integer device = affinityManager != null ? affinityManager.getDeviceForCurrentThread() : null;
        return device != null ? device : 0;
    }

    private static void run(OpExecutioner executioner, NativeOps nativeOps, Op op, int legacyOpType,
                            List<INDArray> inputs, INDArray z, long[] iArgs, boolean[] bArgs, Random rng) {
        if (z == null) {
            throw new ND4JIllegalStateException("Legacy op " + op.opName() + " has no output array");
        }
        OpaqueRandomGenerator generator = null;
        if (rng != null) {
            Pointer state = rng.getStatePointer();
            if (state == null || state.isNull()) {
                throw new ND4JIllegalStateException("Legacy random op " + op.opName()
                        + " requires a generator with native state");
            }
            generator = new OpaqueRandomGenerator(state);
        }
        int deviceId = currentDeviceId();
        ContextSlot slot = REUSABLE_CONTEXT.get();
        boolean pooled = slot == null || !slot.inUse;
        OpContext context;
        if (!pooled) {
            context = executioner.buildContext();
            context.shapeFunctionOverride(true);
        } else {
            if (slot == null) {
                slot = new ContextSlot();
                REUSABLE_CONTEXT.set(slot);
            }
            if (slot.context == null || slot.executioner != executioner || slot.deviceId != deviceId) {
                if (slot.context != null) {
                    OpContext previous = slot.context;
                    slot.context = null;
                    closeContext(previous, op);
                }
                OpContext built = executioner.buildContext();
                built.shapeFunctionOverride(true);
                slot.executioner = executioner;
                slot.deviceId = deviceId;
                slot.context = built;
                slot.dirtyIArgs = false;
                slot.dirtyTArgs = false;
                slot.dirtyBArgs = false;
            }
            slot.inUse = true;
            context = slot.context;
        }
        try {
            // The caller sized z (as an eager custom op's outputs are): admission runs, the shape function does not.
            context.setInputArrays(inputs);
            context.setOutputArrays(z);
            if (iArgs.length > 0) {
                context.setIArguments(iArgs);
                if (pooled) {
                    slot.dirtyIArgs = true;
                }
            } else if (pooled && slot.dirtyIArgs) {
                context.setIArguments(NO_LONGS);
                slot.dirtyIArgs = false;
            }
            double[] tArgs = tArgsOf(op);
            if (tArgs.length > 0) {
                context.setTArguments(tArgs);
                if (pooled) {
                    slot.dirtyTArgs = true;
                }
            } else if (pooled && slot.dirtyTArgs) {
                context.setTArguments(NO_DOUBLES);
                slot.dirtyTArgs = false;
            }
            if (bArgs.length > 0) {
                context.setBArguments(bArgs);
                if (pooled) {
                    slot.dirtyBArgs = true;
                }
            } else if (pooled && slot.dirtyBArgs) {
                context.setBArguments(NO_BOOLEANS);
                slot.dirtyBArgs = false;
            }
            nativeOps.clearLastError();
            int status = nativeOps.execLegacyOp(null, legacyOpType, op.opNum(), context.contextPointer(), generator);
            if (nativeOps.lastErrorCode() != 0) {
                String message = nativeOps.lastErrorMessage();
                nativeOps.clearLastError();
                throw new ND4JIllegalStateException(describe(op, legacyOpType) + " failed: " + message);
            }
            if (status != 0) {
                throw new ND4JIllegalStateException(describe(op, legacyOpType) + " failed with status " + status);
            }
            context.syncBridgedOutputsAfterExec();
        } finally {
            if (pooled) {
                try {
                    context.purgeForReuse();
                } catch (RuntimeException | Error e) {
                    slot.context = null;
                    throw e;
                } finally {
                    slot.inUse = false;
                }
            } else {
                closeContext(context, op);
            }
        }
    }

    private static String describe(Op op, int legacyOpType) {
        return "Legacy op " + op.opName() + " (legacy type " + legacyOpType + ", opNum " + op.opNum() + ")";
    }

    private static void closeContext(OpContext context, Op op) {
        try {
            context.close();
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new ND4JIllegalStateException("Closing the context of legacy op " + op.opName() + " failed", e);
        }
    }
}
