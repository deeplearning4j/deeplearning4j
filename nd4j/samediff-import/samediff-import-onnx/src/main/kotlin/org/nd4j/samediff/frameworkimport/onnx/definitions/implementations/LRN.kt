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
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalization
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * ONNX LRN (https://github.com/onnx/onnx/blob/main/docs/Operators.md#LRN).
 *
 * ONNX normalises across the channel axis 1 of an (N, C, D1, ..., Dk) input:
 * ```
 * square_sum[n, c, d...] = sum_{c' = max(0, c - floor((size - 1) / 2))}^{min(C - 1, c + ceil((size - 1) / 2))} X[n, c', d...]^2
 * Y = X / (bias + alpha / size * square_sum)^beta
 * ```
 * The native `lrn` op normalises across the LAST axis of a rank-4 input with
 * `y_i = x_i / (bias + alpha' * sum_{s = i - depthBefore}^{i + depthAfter} x_s^2)^beta` (window clipped, alpha' as
 * given). So the import is: move the channel axis last, run lrn with
 * - depthBefore (INT arg 0) = floor((size - 1) / 2)
 * - depthAfter (INT arg 1, emitted only when it differs) = ceil((size - 1) / 2) = floor(size / 2)
 * - alpha' = alpha / size
 *
 * and move the channel axis back. An even `size` gives the asymmetric window ONNX defines (one more channel after
 * the centre than before it); an odd `size` is symmetric and keeps the single-INT-arg form the platform helpers take.
 *
 * Rank 4 (the image case) is a pair of static permutes. Any other rank (ONNX admits rank >= 2) collapses the trailing
 * dimensions into one: [N, C, D1..Dk] -> [N, C, P] -> [N, 1, P, C] -> lrn -> back.
 */
@PreHookRule(nodeNames = [], opNames = ["LRN"], frameworkName = "onnx")
class LRN : PreImportHook {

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

        val size = when (val sizeAttr = attributes["size"]) {
            is Number -> sizeAttr.toLong()
            null -> throw IllegalArgumentException("LRN import ($opName): the required attribute size is missing")
            else -> throw IllegalArgumentException("LRN import ($opName): size must be an integer, got $sizeAttr")
        }
        if (size < 1L || size > Int.MAX_VALUE.toLong()) {
            throw IllegalArgumentException("LRN import ($opName): size must be in [1, ${Int.MAX_VALUE}], got $size")
        }
        val alpha = floatAttribute(attributes, "alpha", 1e-4, opName)
        val beta = floatAttribute(attributes, "beta", 0.75, opName)
        val bias = floatAttribute(attributes, "bias", 1.0, opName)

        val depthBefore = ((size - 1L) / 2L).toInt()   // floor((size - 1) / 2)
        val depthAfter = (size / 2L).toInt()           // ceil((size - 1) / 2)
        val config = LocalResponseNormalizationConfig.builder()
            .alpha(alpha / size.toDouble())
            .beta(beta)
            .bias(bias)
            .depth(depthBefore)
            .depthAfter(if (depthAfter != depthBefore) depthAfter else null)
            .build()

        val rank = input.shape?.size
        if (rank != null && rank < 2) {
            throw IllegalArgumentException("LRN import ($opName): input must have rank >= 2 (N, C, ...), got rank $rank")
        }

        val output = if (rank == 4) {
            // [N, C, H, W] -> [N, H, W, C] -> lrn over C -> [N, C, H, W]
            val channelsLast = sd.permute("${opName}_channels_last", input, 0, 2, 3, 1)
            val normalised = LocalResponseNormalization(sd, channelsLast, config).outputVariable()
            sd.permute(outputNames[0], normalised, 0, 3, 1, 2)
        } else {
            // [N, C, D1..Dk] -> [N, C, P] -> [N, P, C] -> [N, 1, P, C] -> lrn over C -> back to the input shape
            val inputShape = sd.shape("${opName}_input_shape", input).castTo(DataType.INT64)
            val batchAndChannels = inputShape.get(SDIndex.interval(0L, 2L))
            val collapsedShape = sd.concat("${opName}_collapsed_shape", 0, batchAndChannels,
                sd.constant("${opName}_minus_one", Nd4j.createFromArray(-1L)))
            val collapsed = sd.reshape("${opName}_collapsed", input, collapsedShape)
            val channelsLast = sd.permute("${opName}_channels_last", collapsed, 0, 2, 1)
            val rank4 = sd.expandDims("${opName}_rank4", channelsLast, 1)
            val normalised = LocalResponseNormalization(sd, rank4, config).outputVariable()
            val squeezed = sd.squeeze("${opName}_squeezed", normalised, 1)
            val channelsFirst = sd.permute("${opName}_channels_first", squeezed, 0, 2, 1)
            sd.reshape(outputNames[0], channelsFirst, inputShape)
        }

        return mapOf(outputNames[0] to listOf(output))
    }

    private fun floatAttribute(attributes: Map<String, Any>, name: String, default: Double, opName: String): Double =
        when (val value = attributes[name]) {
            null -> default
            is Number -> value.toDouble()
            else -> throw IllegalArgumentException("LRN import ($opName): $name must be a float, got $value")
        }
}
