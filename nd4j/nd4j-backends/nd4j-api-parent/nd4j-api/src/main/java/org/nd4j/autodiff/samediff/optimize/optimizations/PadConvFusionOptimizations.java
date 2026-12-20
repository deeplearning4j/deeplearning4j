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

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Folds explicit constant-zero {@link Pad} ops directly into downstream {@link Conv1D} and {@link Conv2D}
 * padding parameters whenever the padding is symmetric along spatial axes, zero along non-spatial axes,
 * and the convolution uses {@link PaddingMode#VALID}.
 * <p>
 * Eliminates full-tensor pad buffer allocations and copies (e.g. dilated HiFi-GAN / VITS 1D convolutions)
 * while producing numerically identical outputs.
 */
@Slf4j
public class PadConvFusionOptimizations extends BaseOptimizerSet {

    public static class FoldPadIntoConv implements Optimizer {

        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS = new HashSet<>();
        static {
            APPLICABLE_OPS.add(Conv1D.class);
            APPLICABLE_OPS.add(Conv2D.class);
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return APPLICABLE_OPS;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            DifferentialFunction df = op.getOp();
            boolean isConv1d = df instanceof Conv1D;
            boolean isConv2d = df instanceof Conv2D;
            if (!isConv1d && !isConv2d) {
                return false;
            }

            List<String> convInputs = op.getInputsToOp();
            if (convInputs == null || convInputs.size() < 2) {
                return false;
            }
            String paddedVarName = convInputs.get(0);
            // Guard against aliasing: padded output must not also be fed as weights or bias.
            for (int i = 1; i < convInputs.size(); i++) {
                if (paddedVarName.equals(convInputs.get(i))) {
                    return false;
                }
            }

            Variable paddedVar = helper.getVariable(paddedVarName);
            if (paddedVar == null || paddedVar.getOutputOfOp() == null) {
                return false;
            }
            // Do not delete a graph output or a variable shared with other consumers.
            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(paddedVarName)) {
                return false;
            }
            List<String> consumers = paddedVar.getInputsForOp();
            if (consumers == null || consumers.size() != 1 || !op.getName().equals(consumers.get(0))) {
                return false;
            }

            SameDiffOp padOp = sd.getOps().get(paddedVar.getOutputOfOp());
            if (padOp == null || !(padOp.getOp() instanceof Pad)) {
                return false;
            }
            Pad pad = (Pad) padOp.getOp();
            if (!isConstantZeroPad(sd, padOp, pad)) {
                return false;
            }

            List<String> padInputs = padOp.getInputsToOp();
            if (padInputs == null || padInputs.size() < 2) {
                return false;
            }
            SDVariable padsVar = sd.getVariable(padInputs.get(1));
            if (padsVar == null || !padsVar.isConstant()) {
                return false;
            }
            INDArray padsArr = padsVar.getArr();
            if (padsArr == null || !padsArr.dataType().isIntType() || padsArr.rank() != 2 || padsArr.size(1) != 2) {
                return false;
            }

            if (isConv1d) {
                return foldIntoConv1D(sd, helper, op, (Conv1D) df, padOp, paddedVarName, padInputs.get(0), padsArr);
            } else {
                return foldIntoConv2D(sd, helper, op, (Conv2D) df, padOp, paddedVarName, padInputs.get(0), padsArr);
            }
        }

        private static boolean isConstantZeroPad(SameDiff sd, SameDiffOp padOp, Pad pad) {
            long[] padIArgs = pad.iArgs();
            // Pad.Mode.CONSTANT == ordinal 0 (default when omitted).
            if (padIArgs != null && padIArgs.length > 0 && padIArgs[0] != Pad.Mode.CONSTANT.ordinal()) {
                return false;
            }
            double[] padTArgs = pad.tArgs();
            if (padTArgs != null && padTArgs.length > 0 && padTArgs[0] != 0.0) {
                return false;
            }
            List<String> padInputs = padOp.getInputsToOp();
            if (padInputs != null && padInputs.size() >= 3) {
                SDVariable valVar = sd.getVariable(padInputs.get(2));
                if (valVar == null || !valVar.isConstant()) {
                    return false;
                }
                INDArray valArr = valVar.getArr();
                if (valArr == null || valArr.length() != 1 || valArr.getDouble(0) != 0.0) {
                    return false;
                }
            }
            return true;
        }

        private static boolean foldIntoConv1D(SameDiff sd, OptimizationHelper helper, SameDiffOp convOp, Conv1D conv1d,
                                              SameDiffOp padOp, String paddedVarName, String origInputName,
                                              INDArray padsArr) {
            if (padsArr.size(0) != 3) {
                return false;
            }
            long[] iArgs = conv1d.iArgs();
            if (iArgs == null || iArgs.length < 6) {
                return false;
            }
            // iArgs: [kW, sW, pW, dW, paddingMode, isNWC (0=NCW, 1=NWC), (optional) wFormat]
            if (iArgs[4] != PaddingMode.VALID.index) {
                return false;
            }
            boolean isNCW = (iArgs[5] == 0L);
            int channelAxis = isNCW ? 1 : 2;
            int widthAxis = isNCW ? 2 : 1;

            // Batch and channel axes must be unpadded.
            if (padsArr.getLong(0, 0) != 0L || padsArr.getLong(0, 1) != 0L ||
                padsArr.getLong(channelAxis, 0) != 0L || padsArr.getLong(channelAxis, 1) != 0L) {
                return false;
            }
            long padBefore = padsArr.getLong(widthAxis, 0);
            long padAfter = padsArr.getLong(widthAxis, 1);
            if (padBefore < 0L || padBefore != padAfter) {
                return false;
            }

            long newPW = iArgs[2] + padBefore;
            long[] updatedIArgs = Arrays.copyOf(iArgs, iArgs.length);
            updatedIArgs[2] = newPW;
            conv1d.clearIArguments();
            conv1d.addIArgument(updatedIArgs);
            if (conv1d.getConfig() != null) {
                conv1d.getConfig().setP(newPW);
            }

            OptimizationUtils.replaceOpInputsWith(sd, helper, paddedVarName, origInputName);
            OptimizationUtils.removeOp(sd, helper, padOp.getName());
            OptimizationUtils.removeVariable(sd, helper, paddedVarName);

            log.debug("Folded Pad ({}) into Conv1D ({}) with pW={} -> {}",
                    padOp.getName(), convOp.getName(), iArgs[2], newPW);
            return true;
        }

        private static boolean foldIntoConv2D(SameDiff sd, OptimizationHelper helper, SameDiffOp convOp, Conv2D conv2d,
                                              SameDiffOp padOp, String paddedVarName, String origInputName,
                                              INDArray padsArr) {
            if (padsArr.size(0) != 4) {
                return false;
            }
            long[] iArgs = conv2d.iArgs();
            if (iArgs == null || iArgs.length < 10) {
                return false;
            }
            // iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNHWC (0=NCHW, 1=NHWC), (optional) wFormat]
            if (iArgs[8] != PaddingMode.VALID.index) {
                return false;
            }
            boolean isNCHW = (iArgs[9] == 0L);
            int channelAxis = isNCHW ? 1 : 3;
            int hAxis = isNCHW ? 2 : 1;
            int wAxis = isNCHW ? 3 : 2;

            if (padsArr.getLong(0, 0) != 0L || padsArr.getLong(0, 1) != 0L ||
                padsArr.getLong(channelAxis, 0) != 0L || padsArr.getLong(channelAxis, 1) != 0L) {
                return false;
            }
            long padHBefore = padsArr.getLong(hAxis, 0);
            long padHAfter = padsArr.getLong(hAxis, 1);
            long padWBefore = padsArr.getLong(wAxis, 0);
            long padWAfter = padsArr.getLong(wAxis, 1);
            if (padHBefore < 0L || padHBefore != padHAfter || padWBefore < 0L || padWBefore != padWAfter) {
                return false;
            }

            long newPH = iArgs[4] + padHBefore;
            long newPW = iArgs[5] + padWBefore;
            long[] updatedIArgs = Arrays.copyOf(iArgs, iArgs.length);
            updatedIArgs[4] = newPH;
            updatedIArgs[5] = newPW;
            conv2d.clearIArguments();
            conv2d.addIArgument(updatedIArgs);
            if (conv2d.getConfig() != null) {
                conv2d.getConfig().setPH(newPH);
                conv2d.getConfig().setPW(newPW);
            }

            OptimizationUtils.replaceOpInputsWith(sd, helper, paddedVarName, origInputName);
            OptimizationUtils.removeOp(sd, helper, padOp.getName());
            OptimizationUtils.removeVariable(sd, helper, paddedVarName);

            log.debug("Folded Pad ({}) into Conv2D ({}) with pH={}->{}, pW={}->{}",
                    padOp.getName(), convOp.getName(), iArgs[4], newPH, iArgs[5], newPW);
            return true;
        }
    }
}
