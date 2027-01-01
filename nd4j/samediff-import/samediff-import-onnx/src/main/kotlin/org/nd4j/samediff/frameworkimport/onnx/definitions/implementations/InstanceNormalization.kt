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
package org.nd4j.samediff.frameworkimport.onnx.definitions.implementations

import org.nd4j.autodiff.samediff.SDIndex
import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX InstanceNormalization operation for arbitrary rank [N, C, D1, ..., Dn].
 *
 * ONNX InstanceNormalization spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#InstanceNormalization
 *
 * Computes:
 * y = scale * (x - mean) / sqrt(variance + epsilon) + B
 * where mean and variance are computed per instance per channel over all spatial dimensions.
 * Works dynamically for 3D ([N, C, L]), 4D ([N, C, H, W]), 5D, etc. without requiring static shapes.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["InstanceNormalization"], frameworkName = "onnx")
class InstanceNormalization : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val opName = op.name

        val input = sd.getVariable(op.inputsToOp[0])
        val scale = sd.getVariable(op.inputsToOp[1])
        val bias = sd.getVariable(op.inputsToOp[2])
        val epsilon = (attributes.getOrDefault("epsilon", 1e-5) as Number).toDouble()

        // Widen FP16/BF16 inputs to FP32 before spatial mean/variance to avoid divisor overflow
        // when spatial size exceeds FP16 max (e.g. 256x256 = 65536 > 65504 -> +inf, TVM PR #21384).
        val origType = input.dataType()
        val widenToFloat = origType == DataType.HALF || origType == DataType.BFLOAT16
        val workInput = if (widenToFloat) input.castTo("${opName}_inFp32", DataType.FLOAT) else input
        val workScale = if (widenToFloat) scale.castTo("${opName}_scaleFp32", DataType.FLOAT) else scale
        val workBias = if (widenToFloat) bias.castTo("${opName}_biasFp32", DataType.FLOAT) else bias

        // Flatten all spatial dims into a single axis: [N, C, D1, ...] -> [N, C, S]
        val origShape = sd.shape("${opName}_origShape", workInput)
        val nDim = origShape.get(SDIndex.point(0)).reshape(1)
        val cDim = origShape.get(SDIndex.point(1)).reshape(1)
        val minusOne = sd.constant(Nd4j.createFromArray(-1L))
        val flatShape = sd.concat("${opName}_flatShape", 0, nDim, cDim, minusOne)
        val xFlat = sd.reshape("${opName}_xFlat", workInput, flatShape)

        val mean = sd.mean("${opName}_mean", xFlat, true, 2)
        val variance = sd.variance("${opName}_var", xFlat, false, true, 2)
        val centered = sd.math.sub("${opName}_centered", xFlat, mean)
        val stddev = sd.math.sqrt("${opName}_std", variance.add(epsilon))
        val normalized = sd.math.div("${opName}_normalized", centered, stddev)

        val scaleReshaped = sd.reshape("${opName}_scaleReshaped", workScale, 1, -1, 1)
        val biasReshaped = sd.reshape("${opName}_biasReshaped", workBias, 1, -1, 1)
        val scaled = sd.math.mul("${opName}_scaled", normalized, scaleReshaped)
        val shifted = sd.math.add("${opName}_shifted", scaled, biasReshaped)

        val output = if (widenToFloat) {
            val reshapedFp32 = sd.reshape("${opName}_outFp32", shifted, origShape)
            reshapedFp32.castTo(outputNames[0], origType)
        } else {
            sd.reshape(outputNames[0], shifted, origShape)
        }
        return mapOf(outputNames[0] to listOf(output))
    }
}
