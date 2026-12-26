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

package org.nd4j.autodiff.samediff.optimize.optimizations;

import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseReduceOp;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.ScalarOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * This set of optimizations looks for functions that are applied to constants, and "pre executes" them, so they don't have
 * to be calculated (returning the same value) on each run.
 *
 * @author Alex Black
 */
@Slf4j
public class ConstantFunctionOptimizations extends BaseOptimizerSet {

    public static final String CONSTANT_FN_FOLDING_MAX_SIZE = "optimizer.constants.function.max.output.size";
    public static final long CONSTANT_FN_FOLDING_MAX_SIZE_DEFAULT = 64L * 1024 * 1024;    // 64MB (covers weight-norm / static conv weights up to 512ch)

    public static class FoldConstantFunctions implements Optimizer {
        /**
         * Legacy random ops implement RandomOp; a custom op that draws from the random generator, or
         * observes other execution state, declares OpTraits.STATEFUL on its native descriptor.
         */
        private static boolean isNonDeterministicOp(DifferentialFunction df) {
            return df instanceof RandomOp || (df instanceof CustomOp && OpTraits.has(df.opName(), OpTraits.STATEFUL));
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op, ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            DifferentialFunction df = op.getOp();
            if (df == null || isNonDeterministicOp(df))
                return false;

            List<String> in = op.getInputsToOp();
            if (in == null || in.isEmpty())
                return false;
            if (in.stream().anyMatch(s -> { var v = sd.getVariable(s); return v == null || !v.isConstant(); }))
                return false;

            long maxSizeToApply = Long.parseLong(helper.getProperties().getProperty(CONSTANT_FN_FOLDING_MAX_SIZE, String.valueOf(CONSTANT_FN_FOLDING_MAX_SIZE_DEFAULT)));

            df.clearArrays();

            for (int i = 0; i < in.size(); i++) {
                String s = in.get(i);
                INDArray arr = sd.getVariable(s).getArr();
                if (df instanceof CustomOp) {
                    ((CustomOp) df).addInputArgument(arr);
                } else {
                    if (i == 0)
                        ((Op) df).setX(arr);
                    else
                        ((Op) df).setY(arr);
                }
            }

            // Degenerate-reduce guard: an upstream constant fold can collapse a reduce op's
            // input to a lower rank (e.g. a scalar 0), leaving reduction axes that exceed the
            // input rank. Reducing over an out-of-range axis is a no-op for that axis (a scalar
            // reduced over any axis is itself), but the op's shape-fn THROWS — which is caught
            // below and silently aborts folding, leaving a degenerate op in the executable graph
            // that later fails at runtime. Clamp the dimensions to the actual input rank so the
            // all-constant op folds and is removed. Type-based over every reduce op — never
            // op-name specific.
            if (df instanceof BaseReduceOp) {
                BaseReduceOp red = (BaseReduceOp) df;
                INDArray x0 = sd.getVariable(in.get(0)).getArr();
                long[] axes = red.getDimensions();
                if (x0 != null && axes != null && axes.length > 0) {
                    int rank = x0.rank();
                    List<Long> kept = new ArrayList<>();
                    for (long ax : axes) {
                        long norm = ax < 0 ? ax + rank : ax;
                        if (norm >= 0 && norm < rank) kept.add(norm);
                    }
                    if (kept.size() != axes.length) {
                        log.debug("Constant-fold: clamping out-of-range reduce axes {} to input rank {} for op {} ({})",
                                Arrays.toString(axes), rank, df.getOwnName(), df.opName());
                        red.setDimensions(kept.stream().mapToLong(Long::longValue).toArray());
                    }
                }
            }

            INDArray[] outputs;
            try {
                if (df instanceof CustomOp) {
                    CustomOp o = (CustomOp) df;
                    OpContext ctx = Nd4j.getExecutioner().buildContext();
                    try {
                        // Transfer all arguments (inputs, iArgs, tArgs, bArgs, dArgs) to the context
                        ctx.setArgsFrom(o);

                        // Pre-allocate output arrays from calculated shapes
                        List<DataBuffer> outputShapes = o.calculateOutputShape(ctx);
                        if (outputShapes != null) {
                            for (int j = 0; j < outputShapes.size(); j++) {
                                INDArray out = Nd4j.createFromDescriptor(outputShapes.get(j));
                                ctx.setOutputArray(j, out);
                            }
                        }

                        // Execute with context
                        Nd4j.getExecutioner().exec(o, ctx);

                        // Retrieve outputs from the context (not the op)
                        int numOut = ctx.numOutputArguments();
                        if (numOut == 0) {
                            return false;
                        }
                        outputs = new INDArray[numOut];
                        for (int j = 0; j < numOut; j++) {
                            outputs[j] = ctx.getOutputArray(j);
                        }
                    } finally {
                        try { ctx.close(); } catch (Exception ignored) {}
                    }
                } else {
                    Op o = (Op) df;
                    // Use OpContext to execute the legacy op. Explicit z pre-allocation avoids
                    // the workspace-backed ulike() allocation that exec(op, null) uses internally —
                    // workspace memory can be reclaimed before the caller reads the result.
                    // If the op is a ScalarOp and its scalar is null after SDNB round-trip,
                    // try to recover the scalar from the DifferentialFunction's scalarValue field.
                    // (The field is defined with @Getter in DifferentialFunction so getScalarValue()
                    //  is always accessible, even for legacy BaseScalarOp subclasses.)
                    if (o instanceof ScalarOp && ((ScalarOp) o).scalar() == null) {
                        INDArray recovered = df.getScalarValue();
                        if (recovered != null) {
                            ((ScalarOp) o).setScalar(recovered);
                        }
                    }
                    OpContext ctx = Nd4j.getExecutioner().buildContext();
                    try {
                        INDArray xArr = o.x();
                        INDArray yArr = o.y();
                        if (yArr != null) {
                            ctx.setInputArrays(xArr, yArr);
                        } else {
                            ctx.setInputArrays(xArr);
                        }
                        // Pre-allocate output array outside any workspace so the result is stable
                        INDArray z = Nd4j.createUninitialized(xArr.dataType(), xArr.shape());
                        ctx.setOutputArray(0, z);
                        Nd4j.getExecutioner().exec(o, ctx);
                        outputs = new INDArray[]{ctx.getOutputArray(0)};
                    } finally {
                        try { ctx.close(); } catch (Exception ignored) {}
                    }
                }
            } catch (Exception e) {
                log.debug("Constant folding failed for op {} ({}): {}",
                        df.getOwnName(), df.opName(), e.getMessage());
                return false;
            }
            //Validate outputs before proceeding
            List<String> outputNames = op.getOutputsOfOp();
            if (outputs.length < outputNames.size()) {
                log.debug("Constant folding skipped for op {}: expected {} outputs but got {}",
                        df.getOwnName(), outputNames.size(), outputs.length);
                return false;
            }

            long sizeCount = 0;
            for (INDArray i : outputs) {
                if (i == null)
                    return false;
                if (!i.dataType().isNumerical())
                    continue;
                sizeCount += i.length() * i.dataType().width();
            }

            if (sizeCount > maxSizeToApply)
                return false;

            //Convert outputs to constants
            for(int i=0; i<outputNames.size(); i++ ){
                String n = outputNames.get(i);
                sd.getVariable(n).setVariableType(VariableType.CONSTANT);
                constantArrays.setArray(n, OptimizationUtils.markConstant(outputs[i]));
                // Use fast O(1) lookup via helper instead of PatriciaTrie O(k)
                helper.getVariable(n).setOutputOfOp(null);
            }

            //Remove the op with fast lookup using SameDiffOp's authoritative graph key
            //(df.getOwnName() can diverge from op.getName() on freshly imported graphs without dup()).
            OptimizationUtils.removeOp(sd, helper, op.getName());

            return true;
        }
    }
}
