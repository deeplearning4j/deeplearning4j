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
import org.nd4j.linalg.api.ops.random.custom.RandomNormal as Nd4jRandomNormal
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

@PreHookRule(nodeNames = [], opNames = ["RandomNormal"], frameworkName = "onnx")
class RandomNormal : PreImportHook {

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
        val mean = (attributes.getOrDefault("mean", 0.0) as Number).toDouble()
        val scale = (attributes.getOrDefault("scale", 1.0) as Number).toDouble()
        val dtypeInt = (attributes.getOrDefault("dtype", 1) as Number).toInt()
        val dtype = onnxDtypeToNd4j(dtypeInt)
        val shapeAttr = attributes["shape"]
        val shapeArr = when (shapeAttr) {
            is List<*> -> shapeAttr.map { (it as Number).toLong() }.toLongArray()
            is LongArray -> shapeAttr
            is IntArray -> shapeAttr.map { it.toLong() }.toLongArray()
            else -> throw IllegalArgumentException("RandomNormal ($opName): missing or invalid shape attribute: $shapeAttr")
        }

        val shapeVar = sd.constant("${opName}_shape", Nd4j.createFromArray(*shapeArr))
        val output = Nd4jRandomNormal(sd, shapeVar, mean, scale, dtype).outputVariable()
        output.rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }

    private fun onnxDtypeToNd4j(onnxDtype: Int): DataType {
        return when (onnxDtype) {
            1 -> DataType.FLOAT
            10 -> DataType.FLOAT16
            11 -> DataType.DOUBLE
            14 -> DataType.BFLOAT16
            else -> DataType.FLOAT
        }
    }
}
