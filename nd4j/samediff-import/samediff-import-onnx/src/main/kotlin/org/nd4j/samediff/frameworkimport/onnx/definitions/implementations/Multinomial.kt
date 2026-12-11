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
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX Multinomial operation.
 *
 * ONNX Multinomial spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#Multinomial
 *
 * Generate random samples from a multinomial distribution.
 *
 * Inputs:
 * - input: Input tensor with unnormalized log-probabilities of shape [batch_size, class_size]
 *
 * Attributes:
 * - dtype: Output data type (default: INT32)
 * - sample_size: Number of samples to draw per batch (default: 1)
 * - seed: Random seed (optional)
 *
 * Output:
 * - output: Tensor of shape [batch_size, sample_size] with sampled indices
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["Multinomial"], frameworkName = "onnx")
class Multinomial : PreImportHook {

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

        // Get input (unnormalized log-probabilities)
        val input = sd.getVariable(op.inputsToOp[0])

        // Get attributes
        val sampleSize = (attributes.getOrDefault("sample_size", 1L) as Number).toInt()

        // Get dtype
        val dtypeAttr = attributes["dtype"]
        val dtype = if (dtypeAttr != null) {
            val dtypeInt = (dtypeAttr as Number).toInt()
            when (dtypeInt) {
                6 -> DataType.INT32
                7 -> DataType.INT64
                else -> DataType.INT32
            }
        } else {
            DataType.INT32
        }

        // Convert log-probabilities to probabilities using softmax
        val probs = sd.nn.softmax("${opName}_probs", input, -1)

        // Multinomial sampling implementation using Gumbel trick:
        // argmax(log(probs) + Gumbel(0, 1)) gives samples from categorical distribution
        // For multiple samples, we repeat this process
        val logProbs = sd.math.log("${opName}_logprobs", probs.add(1e-10))

        // Generate Gumbel noise: -log(-log(U)) where U ~ Uniform(0, 1)
        // Build [batch_size, sample_size, class_size] dynamically from probs shape
        val probsShape = sd.shape(probs)
        val batchDim = sd.slice("${opName}_batch", probsShape, intArrayOf(0), 1)
        val classDim = sd.slice("${opName}_classes", probsShape, intArrayOf(1), 1)
        val sampleDim = sd.constant("${opName}_sampleSize", Nd4j.createFromArray(sampleSize.toLong()))
        val noiseShape = sd.concat("${opName}_noiseShape", 0, batchDim, sampleDim, classDim)

        val uniform = DistributionUniform(sd, noiseShape, 1e-7, 1.0, DataType.FLOAT).outputVariable()
        val gumbel = sd.math.neg(sd.math.log(sd.math.neg(sd.math.log("${opName}_log1", uniform))))

        // Broadcast logProbs [batch, 1, classes] + gumbel [batch, sample_size, classes] and argmax over classes
        val logProbsExpanded = sd.expandDims("${opName}_logProbsExp", logProbs, 1)
        val perturbed = sd.math.add("${opName}_perturbed", logProbsExpanded, gumbel)
        val samples = sd.argmax("${opName}_argmax", perturbed, false, -1L)

        val output = samples.castTo(dtype).rename(outputNames[0])

        return mapOf(outputNames[0] to listOf(output))
    }
}
