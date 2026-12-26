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
import org.nd4j.linalg.api.ops.impl.transforms.custom.ConvInteger as NativeConvInteger
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX ConvInteger operation (1D and 2D) backed by the native {@code conv_integer} op.
 * Keeps weights as 1-byte INT8/UINT8 in ONNX OIW/OIHW layout (no 4x FP32 expansion, no permute,
 * native group support, native asymmetric/SAME padding with x_zero_point fill).
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["ConvInteger"], frameworkName = "onnx")
class ConvInteger : PreImportHook {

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

        val x = sd.getVariable(op.inputsToOp[0])
        val w = sd.getVariable(op.inputsToOp[1])
        val xZeroPoint = if (op.inputsToOp.size > 2 && op.inputsToOp[2].isNotEmpty()) sd.getVariable(op.inputsToOp[2]) else null
        val wZeroPoint = if (op.inputsToOp.size > 3 && op.inputsToOp[3].isNotEmpty()) sd.getVariable(op.inputsToOp[3]) else null

        val autoPad = attributes.getOrDefault("auto_pad", "NOTSET") as? String ?: "NOTSET"
        val autoPadMode = when (autoPad) {
            "SAME_UPPER" -> 1L
            "SAME_LOWER" -> 2L
            else -> 0L
        }
        val group = (attributes.getOrDefault("group", 1L) as Number).toLong()
        val kernelShape = getIntList(attributes, "kernel_shape", listOf())
        val wShape = w.shape
        val spatialDims = when {
            wShape != null && wShape.size >= 3 -> wShape.size - 2
            kernelShape.isNotEmpty() -> kernelShape.size
            else -> 2
        }

        val opInputs = when {
            wZeroPoint != null -> {
                val xzp = xZeroPoint ?: sd.constant("${opName}_xzp0", Nd4j.scalar(x.dataType(), 0))
                arrayOf(x, w, xzp, wZeroPoint)
            }
            xZeroPoint != null -> arrayOf(x, w, xZeroPoint)
            else -> arrayOf(x, w)
        }

        val iArgs: LongArray = if (spatialDims == 1) {
            val strides = getIntList(attributes, "strides", listOf(1))
            val dilations = getIntList(attributes, "dilations", listOf(1))
            val pads = getIntList(attributes, "pads", listOf(0, 0))
            val pLeft = pads.getOrElse(0) { 0 }.toLong()
            val pRight = pads.getOrElse(1) { pLeft.toInt() }.toLong()
            val kW = (if (kernelShape.isNotEmpty()) kernelShape[0] else wShape?.get(2)?.toInt() ?: 1).toLong()
            longArrayOf(
                kW,
                strides.getOrElse(0) { 1 }.toLong(),
                pLeft,
                pRight,
                dilations.getOrElse(0) { 1 }.toLong(),
                group,
                autoPadMode
            )
        } else {
            val strides = getIntList(attributes, "strides", listOf(1, 1))
            val dilations = getIntList(attributes, "dilations", listOf(1, 1))
            val pads = getIntList(attributes, "pads", listOf(0, 0, 0, 0))
            val pTop = pads.getOrElse(0) { 0 }.toLong()
            val pLeft = pads.getOrElse(1) { 0 }.toLong()
            val pBottom = pads.getOrElse(2) { pTop.toInt() }.toLong()
            val pRight = pads.getOrElse(3) { pLeft.toInt() }.toLong()
            val kH = (if (kernelShape.isNotEmpty()) kernelShape[0] else wShape?.get(2)?.toInt() ?: 1).toLong()
            val kW = (if (kernelShape.size > 1) kernelShape[1] else wShape?.get(3)?.toInt() ?: 1).toLong()
            longArrayOf(
                kH,
                kW,
                strides.getOrElse(0) { 1 }.toLong(),
                strides.getOrElse(1) { 1 }.toLong(),
                pTop,
                pLeft,
                pBottom,
                pRight,
                dilations.getOrElse(0) { 1 }.toLong(),
                dilations.getOrElse(1) { 1 }.toLong(),
                group,
                autoPadMode
            )
        }

        val output = NativeConvInteger(sd, opInputs, *iArgs).outputVariable().rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(output))
    }

    private fun getIntList(attributes: Map<String, Any>, key: String, default: List<Int>): List<Int> {
        val value = attributes[key] ?: return default
        return when (value) {
            is List<*> -> value.map { (it as Number).toInt() }
            is LongArray -> value.map { it.toInt() }
            is IntArray -> value.toList()
            else -> default
        }
    }
}
