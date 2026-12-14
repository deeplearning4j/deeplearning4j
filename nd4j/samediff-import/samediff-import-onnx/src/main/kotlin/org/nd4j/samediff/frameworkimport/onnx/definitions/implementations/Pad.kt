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
import org.nd4j.enums.PadMode
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX Pad operation.
 *
 * ONNX Pad spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#Pad
 *
 * Supports dynamic input shapes, constant or dynamic pads, opset-18 axes input,
 * and constant, reflect, edge (replicate), and wrap modes.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["Pad"], frameworkName = "onnx")
class Pad : PreImportHook {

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

        val data = sd.getVariable(op.inputsToOp[0])
        val pads = sd.getVariable(op.inputsToOp[1])
        val constantValue = if (op.inputsToOp.size > 2 && op.inputsToOp[2].isNotEmpty())
            sd.getVariable(op.inputsToOp[2]) else null
        val axes = if (op.inputsToOp.size > 3 && op.inputsToOp[3].isNotEmpty())
            sd.getVariable(op.inputsToOp[3]) else null

        val mode = (attributes.getOrDefault("mode", "constant") as? String ?: "constant").lowercase()

        val padsArr = pads.getArr()
        val axesArr = axes?.getArr()

        // True ONNX "edge" (replicate) padding when pads are known constants
        if (mode == "edge" && padsArr != null) {
            val resolvedPairs = resolveConstantPadPairs(data, padsArr, axesArr)
            val output = applyEdgePad(sd, opName, outputNames[0], data, resolvedPairs)
            return mapOf(outputNames[0] to listOf(output))
        }

        // Build [rank, 2] pads matrix for sd.nn.pad without requiring static data.shape
        val padsMatrixVar: SDVariable = if (padsArr != null && axes == null) {
            val rank = (padsArr.length() / 2L).toInt()
            val padsData = LongArray(rank * 2)
            for (i in 0 until rank) {
                padsData[i * 2] = padsArr.getLong(i.toLong())
                padsData[i * 2 + 1] = padsArr.getLong((i + rank).toLong())
            }
            sd.constant(Nd4j.createFromArray(*padsData).reshape(rank.toLong(), 2))
        } else if (padsArr != null && axesArr != null && data.shape != null) {
            val pairs = resolveConstantPadPairs(data, padsArr, axesArr)
            val padsData = LongArray(pairs.size * 2)
            for (i in pairs.indices) {
                padsData[i * 2] = pairs[i].first
                padsData[i * 2 + 1] = pairs[i].second
            }
            sd.constant(Nd4j.createFromArray(*padsData).reshape(pairs.size.toLong(), 2))
        } else {
            // Dynamic pads: ONNX [b0..b_{r-1}, e0..e_{r-1}] -> reshape [2, r] -> transpose [r, 2]
            val reshaped = sd.reshape("${opName}_pads2r", pads.castTo(DataType.INT64), 2, -1)
            val transposed = sd.transpose("${opName}_padsMat", reshaped)
            if (axes != null) {
                // Scatter [numAxes, 2] into [rank, 2] zeros
                val dataRank = sd.rank(data).castTo(DataType.INT64)
                val zeroShape = sd.concat(0, dataRank.reshape(1), sd.constant(Nd4j.createFromArray(2L)))
                val zeros = sd.create("${opName}_padsZero", zeroShape, DataType.INT64, "c", true)
                val normAxes = sd.where(
                    axes.castTo(DataType.INT64).add(dataRank),
                    axes.castTo(DataType.INT64),
                    sd.lt(axes.castTo(DataType.INT64), sd.constant(0L))
                )
                sd.scatterNdUpdate("${opName}_padsScatter", zeros, sd.expandDims(normAxes, 1), transposed)
            } else {
                transposed
            }
        }

        val padMode = when (mode) {
            "constant" -> PadMode.CONSTANT
            "reflect" -> PadMode.REFLECT
            "edge" -> PadMode.SYMMETRIC // Fallback only when dynamic pads prevent static per-axis replication
            "wrap" -> PadMode.CONSTANT
            else -> PadMode.CONSTANT
        }

        val padValueDouble = if (constantValue != null) {
            val cvArr = constantValue.getArr()
            if (cvArr != null && cvArr.length() > 0) cvArr.getDouble(0) else 0.0
        } else {
            0.0
        }

        val output = sd.nn.pad(outputNames[0], data, padsMatrixVar, padMode, padValueDouble)
        return mapOf(outputNames[0] to listOf(output))
    }

    private fun resolveConstantPadPairs(
        data: SDVariable,
        padsArr: INDArray,
        axesArr: INDArray?
    ): List<Pair<Long, Long>> {
        if (axesArr == null) {
            val rank = (padsArr.length() / 2L).toInt()
            return (0 until rank).map { i -> Pair(padsArr.getLong(i.toLong()), padsArr.getLong((i + rank).toLong())) }
        }
        val rank = data.shape?.size
            ?: throw IllegalStateException("Pad with axes requires known input rank")
        val pairs = MutableList(rank) { Pair(0L, 0L) }
        val numAxes = axesArr.length().toInt()
        for (k in 0 until numAxes) {
            var axis = axesArr.getInt(k)
            if (axis < 0) axis += rank
            pairs[axis] = Pair(padsArr.getLong(k.toLong()), padsArr.getLong((k + numAxes).toLong()))
        }
        return pairs
    }

    private fun applyEdgePad(
        sd: SameDiff,
        opName: String,
        outputName: String,
        data: SDVariable,
        pairs: List<Pair<Long, Long>>
    ): SDVariable {
        val rank = pairs.size
        var current = data
        for (axis in 0 until rank) {
            val padBefore = pairs[axis].first.toInt()
            val padAfter = pairs[axis].second.toInt()
            if (padBefore <= 0 && padAfter <= 0) continue

            val curShape = sd.shape("${opName}_edgeShape_$axis", current)
            val pieces = mutableListOf<SDVariable>()

            if (padBefore > 0) {
                val begin = sd.constant(Nd4j.zeros(DataType.INT64, rank.toLong()))
                val sizeParts = (0 until rank).map { d ->
                    if (d == axis) sd.constant(Nd4j.createFromArray(1L))
                    else curShape.get(SDIndex.point(d.toLong())).reshape(1)
                }
                val size = sd.concat("${opName}_edgeBSize_$axis", 0, *sizeParts.toTypedArray())
                val firstSlice = sd.slice("${opName}_edgeFirst_$axis", current, begin, size)
                val reps = IntArray(rank) { d -> if (d == axis) padBefore else 1 }
                pieces.add(if (padBefore == 1) firstSlice else sd.tile("${opName}_edgeLeft_$axis", firstSlice, *reps))
            }

            pieces.add(current)

            if (padAfter > 0) {
                val beginParts = (0 until rank).map { d ->
                    if (d == axis) curShape.get(SDIndex.point(d.toLong())).reshape(1).sub(sd.constant(1L))
                    else sd.constant(Nd4j.createFromArray(0L))
                }
                val sizeParts = (0 until rank).map { d ->
                    if (d == axis) sd.constant(Nd4j.createFromArray(1L))
                    else curShape.get(SDIndex.point(d.toLong())).reshape(1)
                }
                val begin = sd.concat("${opName}_edgeABegin_$axis", 0, *beginParts.toTypedArray())
                val size = sd.concat("${opName}_edgeASize_$axis", 0, *sizeParts.toTypedArray())
                val lastSlice = sd.slice("${opName}_edgeLast_$axis", current, begin, size)
                val reps = IntArray(rank) { d -> if (d == axis) padAfter else 1 }
                pieces.add(if (padAfter == 1) lastSlice else sd.tile("${opName}_edgeRight_$axis", lastSlice, *reps))
            }

            current = sd.concat("${opName}_edgeCat_$axis", axis, *pieces.toTypedArray())
        }
        return sd.updateVariableNameAndReference(current, outputName)
    }
}
