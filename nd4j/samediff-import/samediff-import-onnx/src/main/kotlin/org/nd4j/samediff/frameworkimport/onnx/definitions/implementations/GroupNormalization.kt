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

import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX GroupNormalization operation.
 *
 * ONNX GroupNormalization spec: https://onnx.ai/onnx/operators/onnx__GroupNormalization.html
 *
 * Group Normalization normalizes the input tensor by first separating the channels into groups
 * and computing the mean and variance within each group. The normalization is then applied
 * as: y = scale * (x - mean) / sqrt(variance + epsilon) + bias
 *
 * When num_groups equals the number of channels, this is equivalent to Instance Normalization.
 * When num_groups equals 1, this is equivalent to Layer Normalization over all channels.
 *
 * Inputs:
 * - X: Input tensor of shape [N, C, ...] where N is batch, C is channels
 * - scale: Scale tensor of shape [C]
 * - bias: Bias tensor of shape [C]
 *
 * Attributes:
 * - epsilon: Small constant for numerical stability (default: 1e-5)
 * - num_groups: Number of groups to divide channels into
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["GroupNormalization"], frameworkName = "onnx")
class GroupNormalization : PreImportHook {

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

        // Get inputs: X, scale, bias
        val input = sd.getVariable(op.inputsToOp[0])
        val scale = sd.getVariable(op.inputsToOp[1])
        val bias = sd.getVariable(op.inputsToOp[2])

        // Get attributes
        val epsilon = (attributes.getOrDefault("epsilon", 1e-5) as Number).toDouble()
        val numGroups = (attributes["num_groups"] as? Number)?.toInt()
            ?: throw IllegalArgumentException("GroupNormalization requires 'num_groups' attribute")

        // Get input shape dynamically: [N, C, spatial...]
        val inputShape = sd.shape(input)
        val numGroupsVal = numGroups.toLong()
        val n = sd.slice("${opName}_n", inputShape, intArrayOf(0), 1)
        val negOne = sd.constant("${opName}_neg1", Nd4j.createFromArray(-1L))
        val numGroupsVec = sd.constant("${opName}_numGroups", Nd4j.createFromArray(numGroupsVal))

        // Reshape to [N, G, -1] so normalization always reduces over axis 2 for any input rank >= 2
        val groupShape = sd.concat("${opName}_groupShape", 0, n, numGroupsVec, negOne)
        val reshaped = sd.reshape("${opName}_reshaped", input, groupShape)

        // Compute mean and variance per (N, G) group over axis 2
        val mean = sd.mean("${opName}_mean", reshaped, true, 2)
        val variance = sd.variance("${opName}_var", reshaped, false, true, 2)

        // Normalize: (x - mean) / sqrt(variance + epsilon)
        val centered = sd.math.sub("${opName}_centered", reshaped, mean)
        val stddev = sd.math.sqrt("${opName}_std", variance.add(epsilon))
        val normalized = sd.math.div("${opName}_normalized", centered, stddev)

        // Apply scale and bias: supports both ONNX opset 18 ([G]) and opset 21 ([C])
        // by reshaping normalized to [N, len(scale), -1] and scale/bias to [1, len(scale), 1]
        val scaleLen = sd.shape(scale)
        val affineShape = sd.concat("${opName}_affineShape", 0, n, scaleLen, negOne)
        val normForAffine = sd.reshape("${opName}_normAffine", normalized, affineShape)

        val oneVec = sd.constant("${opName}_one", Nd4j.createFromArray(1L))
        val paramBcastShape = sd.concat("${opName}_paramBcastShape", 0, oneVec, scaleLen, oneVec)
        val scaleBroadcast = sd.reshape("${opName}_scaleBcast", scale, paramBcastShape)
        val biasBroadcast = sd.reshape("${opName}_biasBcast", bias, paramBcastShape)

        val scaled = sd.math.mul("${opName}_scaled", normForAffine, scaleBroadcast)
        val shifted = sd.math.add("${opName}_shifted", scaled, biasBroadcast)

        // Reshape back to original input shape
        val output = sd.reshape(outputNames[0], shifted, inputShape)

        return mapOf(outputNames[0] to listOf(output))
    }
}
