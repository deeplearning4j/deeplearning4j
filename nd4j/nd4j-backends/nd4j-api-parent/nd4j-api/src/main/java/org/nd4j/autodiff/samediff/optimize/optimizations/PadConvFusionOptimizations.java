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
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.impl.shape.Squeeze;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;

import java.util.ArrayList;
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
            if (!isConstantZeroPad(sd, padOp, pad, constantArrays)) {
                return false;
            }

            List<String> padInputs = padOp.getInputsToOp();
            if (padInputs == null || padInputs.size() < 2) {
                return false;
            }
            String padsName = padInputs.get(1);
            SDVariable padsVar = sd.getVariable(padsName);
            if (padsVar == null || !padsVar.isConstant()) {
                return false;
            }
            INDArray padsArr = constantArrays != null && constantArrays.hasArray(padsName)
                    ? constantArrays.getArray(padsName)
                    : padsVar.getArr();
            if (padsArr == null || !padsArr.dataType().isIntType() || padsArr.rank() != 2 || padsArr.size(1) != 2) {
                return false;
            }

            if (isConv1d) {
                return foldIntoConv1D(sd, helper, op, (Conv1D) df, padOp, paddedVarName, padInputs.get(0), padsArr);
            } else {
                return foldIntoConv2D(sd, helper, op, (Conv2D) df, padOp, paddedVarName, padInputs.get(0), padsArr);
            }
        }

        private static boolean isConstantZeroPad(SameDiff sd, SameDiffOp padOp, Pad pad, ArrayHolder constantArrays) {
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
                String valName = padInputs.get(2);
                SDVariable valVar = sd.getVariable(valName);
                if (valVar == null || !valVar.isConstant()) {
                    return false;
                }
                INDArray valArr = constantArrays != null && constantArrays.hasArray(valName)
                        ? constantArrays.getArray(valName)
                        : valVar.getArr();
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

    /**
     * Fuses a trailing broadcast channel-bias {@link AddOp} into an upstream bias-less NCHW
     * {@link DeConv2D} (either directly {@code deconv2d -> add(bias[1,C,1,1])} or via a 1D-lifted
     * {@code deconv2d -> squeeze(axis=2) -> add(bias[1,C,1])}).
     * <p>
     * Eliminates a full-tensor DRAM pass over the upsampled vocoder activation (e.g. pre-existing
     * Piper/VITS {@code .sdz} graphs imported before ConvTranspose bias fusion) while preserving
     * exact numerical output.
     */
    public static class FuseBiasIntoDeConv2D implements Optimizer {

        private static final Set<Class<? extends DifferentialFunction>> APPLICABLE_OPS = new HashSet<>();
        static {
            APPLICABLE_OPS.add(AddOp.class);
        }

        @Override
        public Set<Class<? extends DifferentialFunction>> getApplicableOpTypes() {
            return APPLICABLE_OPS;
        }

        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op,
                                     ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (!(op.getOp() instanceof AddOp)) {
                return false;
            }
            List<String> addInputs = op.getInputsToOp();
            List<String> addOutputs = op.getOutputsOfOp();
            if (addInputs == null || addInputs.size() != 2 || addOutputs == null || addOutputs.size() != 1) {
                return false;
            }
            String addOutName = addOutputs.get(0);
            List<String> graphOutputs = sd.outputs();
            if (graphOutputs != null && graphOutputs.contains(addOutName)) {
                return false;
            }

            if (tryFuse(sd, helper, op, addInputs.get(0), addInputs.get(1), addOutName, graphOutputs,
                    constantArrays, variablesArrays)) {
                return true;
            }
            return tryFuse(sd, helper, op, addInputs.get(1), addInputs.get(0), addOutName, graphOutputs,
                    constantArrays, variablesArrays);
        }

        private static INDArray resolveStaticArray(SDVariable var, String name,
                                                   ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            if (var == null) {
                return null;
            }
            VariableType vt = var.getVariableType();
            if (vt != VariableType.CONSTANT && vt != VariableType.VARIABLE) {
                return null;
            }
            if (constantArrays != null && constantArrays.hasArray(name)) {
                return constantArrays.getArray(name);
            }
            if (variablesArrays != null && variablesArrays.hasArray(name)) {
                return variablesArrays.getArray(name);
            }
            return var.getArr();
        }

        private static boolean tryFuse(SameDiff sd, OptimizationHelper helper, SameDiffOp addOp,
                                       String dataVarName, String biasTermName, String addOutName,
                                       List<String> graphOutputs, ArrayHolder constantArrays,
                                       ArrayHolder variablesArrays) {
            if (dataVarName.equals(biasTermName)) {
                return false;
            }
            Variable dataVar = helper.getVariable(dataVarName);
            if (dataVar == null || dataVar.getOutputOfOp() == null) {
                return false;
            }
            if (graphOutputs != null && graphOutputs.contains(dataVarName)) {
                return false;
            }
            List<String> dataConsumers = dataVar.getInputsForOp();
            if (dataConsumers == null || dataConsumers.size() != 1 || !addOp.getName().equals(dataConsumers.get(0))) {
                return false;
            }

            SameDiffOp producerOp = sd.getOps().get(dataVar.getOutputOfOp());
            if (producerOp == null) {
                return false;
            }

            SameDiffOp deconvOp;
            int expectedBiasRank;
            if (producerOp.getOp() instanceof DeConv2D) {
                deconvOp = producerOp;
                expectedBiasRank = 4;
            } else if (producerOp.getOp() instanceof Squeeze) {
                if (!isSqueezeAxis2(sd, producerOp, (Squeeze) producerOp.getOp())) {
                    return false;
                }
                List<String> sqInputs = producerOp.getInputsToOp();
                if (sqInputs == null || sqInputs.isEmpty()) {
                    return false;
                }
                String deconvOutName = sqInputs.get(0);
                if (graphOutputs != null && graphOutputs.contains(deconvOutName)) {
                    return false;
                }
                Variable deconvOutVar = helper.getVariable(deconvOutName);
                if (deconvOutVar == null || deconvOutVar.getOutputOfOp() == null) {
                    return false;
                }
                List<String> deconvConsumers = deconvOutVar.getInputsForOp();
                if (deconvConsumers == null || deconvConsumers.size() != 1
                        || !producerOp.getName().equals(deconvConsumers.get(0))) {
                    return false;
                }
                SameDiffOp upstream = sd.getOps().get(deconvOutVar.getOutputOfOp());
                if (upstream == null || !(upstream.getOp() instanceof DeConv2D)) {
                    return false;
                }
                deconvOp = upstream;
                expectedBiasRank = 3;
            } else {
                return false;
            }

            // DeConv2D must be bias-less (2 inputs), NCHW (iArgs[9] == 0), YXIO weights (wFormat == 0).
            List<String> deconvInputs = deconvOp.getInputsToOp();
            if (deconvInputs == null || deconvInputs.size() != 2) {
                return false;
            }
            DeConv2D deconv = (DeConv2D) deconvOp.getOp();
            long[] iArgs = deconv.iArgs();
            if (iArgs == null || iArgs.length < 10 || iArgs[9] != 0L) {
                return false;
            }
            long wFormat = iArgs.length >= 11 ? iArgs[10] : 0L;
            if (wFormat != 0L) {
                return false;
            }

            // Determine output channel count oC from YXIO weights [kH, kW, oC, iC].
            String wName = deconvInputs.get(1);
            SDVariable wSdVar = sd.getVariable(wName);
            if (wSdVar == null) {
                return false;
            }
            long[] wShape = wSdVar.getShape();
            INDArray wArr = resolveStaticArray(wSdVar, wName, constantArrays, variablesArrays);
            if (wShape == null && wArr != null) {
                wShape = wArr.shape();
            }
            if (wShape == null || wShape.length != 4 || wShape[2] <= 0) {
                return false;
            }
            long outChannels = wShape[2];

            // Resolve a 1D [outChannels] bias variable from biasTermName (either Reshape(bias1d, [1, C, 1{, 1}])
            // or a constant/parameter array of shape [1, outChannels, 1{, 1}]).
            String bias1dName = null;
            SameDiffOp biasReshapeOp = null;
            Variable biasTermVar = helper.getVariable(biasTermName);
            if (biasTermVar == null) {
                return false;
            }
            if (biasTermVar.getOutputOfOp() != null) {
                SameDiffOp bOp = sd.getOps().get(biasTermVar.getOutputOfOp());
                if (bOp != null && bOp.getOp() instanceof Reshape) {
                    if (!isChannelBroadcastReshape(sd, bOp, (Reshape) bOp.getOp(), expectedBiasRank, outChannels)) {
                        return false;
                    }
                    List<String> rInputs = bOp.getInputsToOp();
                    if (rInputs == null || rInputs.isEmpty()) {
                        return false;
                    }
                    String origBiasName = rInputs.get(0);
                    SDVariable origBiasSd = sd.getVariable(origBiasName);
                    if (origBiasSd == null) {
                        return false;
                    }
                    long[] bShape = origBiasSd.getShape();
                    if (bShape == null) {
                        INDArray origBiasArr = resolveStaticArray(origBiasSd, origBiasName, constantArrays, variablesArrays);
                        if (origBiasArr != null) {
                            bShape = origBiasArr.shape();
                        }
                    }
                    if (bShape == null || bShape.length != 1 || bShape[0] != outChannels) {
                        return false;
                    }
                    if (wSdVar.dataType() != null && origBiasSd.dataType() != null
                            && wSdVar.dataType() != origBiasSd.dataType()) {
                        return false;
                    }
                    bias1dName = origBiasName;
                    biasReshapeOp = bOp;
                }
            }
            if (bias1dName == null) {
                SDVariable biasTermSd = sd.getVariable(biasTermName);
                INDArray bArr = resolveStaticArray(biasTermSd, biasTermName, constantArrays, variablesArrays);
                if (bArr == null || !matchesChannelBroadcastShape(bArr.shape(), expectedBiasRank, outChannels)) {
                    return false;
                }
                if (wSdVar.dataType() != null && bArr.dataType() != wSdVar.dataType()) {
                    return false;
                }
                String flatName = biasTermName + "_deconvBias1d";
                if (sd.hasVariable(flatName)) {
                    return false;
                }
                INDArray flatBias = OptimizationUtils.markConstant(bArr.reshape(outChannels).dup('c'));
                SDVariable created = sd.constant(flatName, flatBias);
                if (constantArrays != null) {
                    constantArrays.setArray(created.name(), flatBias);
                }
                bias1dName = created.name();
            }

            Variable bias1dVar = helper.getVariable(bias1dName);
            if (bias1dVar == null) {
                return false;
            }

            // Wire bias1dName as DeConv2D's 3rd input.
            List<String> updatedDeconvInputs = new ArrayList<>(deconvInputs);
            updatedDeconvInputs.add(bias1dName);
            deconvOp.setInputsToOp(updatedDeconvInputs);
            List<String> biasConsumers = bias1dVar.getInputsForOp();
            if (biasConsumers == null) {
                biasConsumers = new ArrayList<>();
                bias1dVar.setInputsForOp(biasConsumers);
            }
            if (!biasConsumers.contains(deconvOp.getName())) {
                biasConsumers.add(deconvOp.getName());
            }

            // Bypass and remove the trailing AddOp.
            OptimizationUtils.replaceOpInputsWith(sd, helper, addOutName, dataVarName);
            OptimizationUtils.removeOp(sd, helper, addOp.getName());
            OptimizationUtils.removeVariable(sd, helper, addOutName);

            // Clean up now-dead bias reshape if no other consumer references it.
            if (biasReshapeOp != null && (graphOutputs == null || !graphOutputs.contains(biasTermName))) {
                List<String> remBiasConsumers = biasTermVar.getInputsForOp();
                if (remBiasConsumers == null || remBiasConsumers.isEmpty()) {
                    OptimizationUtils.removeOp(sd, helper, biasReshapeOp.getName());
                    OptimizationUtils.removeVariable(sd, helper, biasTermName);
                }
            }

            log.debug("Fused bias ({}) from Add ({}) into DeConv2D ({})",
                    bias1dName, addOp.getName(), deconvOp.getName());
            return true;
        }

        private static boolean isSqueezeAxis2(SameDiff sd, SameDiffOp sqOp, Squeeze squeeze) {
            long[] iArgs = squeeze.iArgs();
            if (iArgs != null && iArgs.length > 0) {
                return iArgs.length == 1 && iArgs[0] == 2L;
            }
            List<String> inputs = sqOp.getInputsToOp();
            if (inputs != null && inputs.size() >= 2) {
                SDVariable axisVar = sd.getVariable(inputs.get(1));
                if (axisVar != null && axisVar.isConstant() && axisVar.getArr() != null) {
                    INDArray arr = axisVar.getArr();
                    return arr.dataType().isIntType() && arr.length() == 1 && arr.getLong(0) == 2L;
                }
            }
            return false;
        }

        private static boolean isChannelBroadcastReshape(SameDiff sd, SameDiffOp reshapeOp, Reshape reshape,
                                                         int expectedRank, long outChannels) {
            long[] shapeSpec = null;
            long[] iArgs = reshape.iArgs();
            if (iArgs != null && iArgs.length >= expectedRank) {
                // Reshape iArgs may carry leading order flag (e.g. -99 for C order) followed by shape dims.
                if (iArgs.length == expectedRank) {
                    shapeSpec = iArgs;
                } else if (iArgs.length == expectedRank + 1 && (iArgs[0] == -99L || iArgs[0] == -102L)) {
                    shapeSpec = Arrays.copyOfRange(iArgs, 1, iArgs.length);
                }
            }
            if (shapeSpec == null) {
                List<String> inputs = reshapeOp.getInputsToOp();
                if (inputs != null && inputs.size() >= 2) {
                    SDVariable shapeVar = sd.getVariable(inputs.get(1));
                    if (shapeVar != null && shapeVar.isConstant() && shapeVar.getArr() != null) {
                        INDArray arr = shapeVar.getArr();
                        if (arr.dataType().isIntType() && arr.length() == expectedRank) {
                            shapeSpec = arr.toLongVector();
                        }
                    }
                }
            }
            if (shapeSpec == null || shapeSpec.length != expectedRank) {
                return false;
            }
            if (shapeSpec[0] != 1L) {
                return false;
            }
            if (shapeSpec[1] != outChannels && shapeSpec[1] != -1L) {
                return false;
            }
            for (int d = 2; d < expectedRank; d++) {
                if (shapeSpec[d] != 1L) {
                    return false;
                }
            }
            return true;
        }

        private static boolean matchesChannelBroadcastShape(long[] shape, int expectedRank, long outChannels) {
            if (shape == null || shape.length != expectedRank) {
                return false;
            }
            if (shape[0] != 1L || shape[1] != outChannels) {
                return false;
            }
            for (int d = 2; d < expectedRank; d++) {
                if (shape[d] != 1L) {
                    return false;
                }
            }
            return true;
        }
    }
}
