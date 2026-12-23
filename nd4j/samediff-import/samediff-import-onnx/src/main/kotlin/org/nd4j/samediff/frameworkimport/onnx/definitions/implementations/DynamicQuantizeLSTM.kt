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
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX Runtime {@code com.microsoft::DynamicQuantizeLSTM}.
 *
 * <p>Unlike standard {@code ai.onnx::LSTM} where W is {@code [num_directions, 4*H, I]} and
 * R is {@code [num_directions, 4*H, H]}, {@code DynamicQuantizeLSTM} stores quantized weights
 * pre-transposed as {@code W [num_directions, I, 4*H]} and {@code R [num_directions, H, 4*H]}
 * with gates still in ONNX {@code [i, o, f, c]} order along the last axis.</p>
 *
 * <p>Inputs:
 * 0: X, 1: W (int8/uint8), 2: R (int8/uint8), 3: B (opt), 4: sequence_lens (opt),
 * 5: initial_h (opt), 6: initial_c (opt), 7: P (opt),
 * 8: W_scale, 9: W_zero_point (opt), 10: R_scale, 11: R_zero_point (opt).</p>
 */
@PreHookRule(nodeNames = [], opNames = ["DynamicQuantizeLSTM"], frameworkName = "onnx")
class DynamicQuantizeLSTM : PreImportHook {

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
        val inputs = op.inputsToOp

        val direction = (attributes["direction"] as? String) ?: "forward"
        val reverseFlags = when (direction) {
            "forward" -> listOf(false)
            "reverse" -> listOf(true)
            "bidirectional" -> listOf(false, true)
            else -> throw IllegalArgumentException("DynamicQuantizeLSTM ($opName): unknown direction \"$direction\"")
        }
        val numDirections = reverseFlags.size
        val layout = (attributes["layout"] as? Number)?.toLong() ?: 0L
        val clip = (attributes["clip"] as? Number)?.toDouble() ?: 0.0

        val xInput = sd.getVariable(inputs[0])
        val computeType = if (xInput.dataType().isFPType()) xInput.dataType() else DataType.FLOAT
        val x = if (layout == 1L) sd.permute("${opName}_x_tns", xInput, 1, 0, 2) else xInput

        val wQuant = sd.getVariable(inputs[1]) // [num_directions, I, 4*H]
        val rQuant = sd.getVariable(inputs[2]) // [num_directions, H, 4*H]
        val b = optInput(sd, inputs, 3)
        val seqLens = optInput(sd, inputs, 4)
        val initialHInput = optInput(sd, inputs, 5)
        val initialCInput = optInput(sd, inputs, 6)
        val peepholes = optInput(sd, inputs, 7)
        val wScale = optInput(sd, inputs, 8)
            ?: throw IllegalArgumentException("DynamicQuantizeLSTM ($opName): missing required W_scale input")
        val wZeroPoint = optInput(sd, inputs, 9)
        val rScale = optInput(sd, inputs, 10)
            ?: throw IllegalArgumentException("DynamicQuantizeLSTM ($opName): missing required R_scale input")
        val rZeroPoint = optInput(sd, inputs, 11)

        val initialH = if (initialHInput != null && layout == 1L)
            sd.permute("${opName}_init_h_dir", initialHInput, 1, 0, 2) else initialHInput
        val initialC = if (initialCInput != null && layout == 1L)
            sd.permute("${opName}_init_c_dir", initialCInput, 1, 0, 2) else initialCInput

        val resultMap = mutableMapOf<String, List<SDVariable>>()
        val yName = outputNames.getOrNull(0)
        val yHName = outputNames.getOrNull(1)
        val yCName = outputNames.getOrNull(2)

        if (direction == "bidirectional") {
            val wxRaw = dequantizeBidirectionalWeight(sd, wQuant, wScale, wZeroPoint, computeType, "${opName}_w")
            val wx = reorderGatesAxis(sd, wxRaw, 2, "${opName}_wx")

            val wrRaw = dequantizeBidirectionalWeight(sd, rQuant, rScale, rZeroPoint, computeType, "${opName}_r")
            val wr = reorderGatesAxis(sd, wrRaw, 2, "${opName}_wr")

            val bias = if (b != null) {
                val bCast = b.castTo(computeType)
                val bHalves = sd.split(bCast, 2, 1)
                val bSum = bHalves[0].add("${opName}_b_sum", bHalves[1])
                reorderGatesAxis(sd, bSum, 1, "${opName}_b")
            } else null

            val wp = if (peepholes != null) {
                val pCast = peepholes.castTo(computeType)
                val pGates = sd.split(pCast, 3, 1)
                sd.concat("${opName}_wp", 1, pGates[0], pGates[2], pGates[1])
            } else null

            val h0 = initialH?.castTo(computeType)
            val c0 = initialC?.castTo(computeType)

            val config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.T2NS)
                .directionMode(LSTMDirectionMode.BIDIR_EXTRA_DIM)
                .cellClip(clip)
                .retFullSequence(true)
                .retLastH(true)
                .retLastC(true)
                .build()

            val weights = LSTMLayerWeights.builder()
                .weights(wx)
                .rWeights(wr)
                .bias(bias)
                .peepholeWeights(wp)
                .build()

            val outNames = arrayOf(
                if (layout == 0L && !yName.isNullOrEmpty()) yName else "${opName}_y_seq_major",
                if (layout == 0L && !yHName.isNullOrEmpty()) yHName else "${opName}_yh_dir_major",
                if (layout == 0L && !yCName.isNullOrEmpty()) yCName else "${opName}_yc_dir_major"
            )
            val outs = sd.rnn.lstmLayer(outNames, x, c0, h0, seqLens, weights, config)

            if (!yName.isNullOrEmpty()) {
                val y = if (layout == 1L) sd.permute(yName, outs[0], 2, 0, 1, 3) else outs[0]
                resultMap[yName] = listOf(y)
            }
            if (!yHName.isNullOrEmpty()) {
                val yH = if (layout == 1L) sd.permute(yHName, outs[1], 1, 0, 2) else outs[1]
                resultMap[yHName] = listOf(yH)
            }
            if (!yCName.isNullOrEmpty()) {
                val yC = if (layout == 1L) sd.permute(yCName, outs[2], 1, 0, 2) else outs[2]
                resultMap[yCName] = listOf(yC)
            }
            return resultMap
        }

        val dirResults = reverseFlags.mapIndexed { d, reverse ->
            val tag = "${opName}_d$d"

            // Dequantize W for direction d: [I, 4*H]
            val wDir = dequantizeDirectionWeight(sd, wQuant, wScale, wZeroPoint, d, numDirections, computeType, "${tag}_w")
            val wx = reorderGatesAxis(sd, wDir, 1, "${tag}_wx")

            // Dequantize R for direction d: [H, 4*H]
            val rDir = dequantizeDirectionWeight(sd, rQuant, rScale, rZeroPoint, d, numDirections, computeType, "${tag}_r")
            val wr = reorderGatesAxis(sd, rDir, 1, "${tag}_wr")

            val biasDir = if (b != null) {
                val bSlice = directionSlice(sd, b, d, numDirections, "${tag}_b_dir").castTo(computeType)
                val bHalves = sd.split(bSlice, 2, 0)
                val bSum = bHalves[0].add("${tag}_b_sum", bHalves[1])
                reorderGatesAxis(sd, bSum, 0, "${tag}_b")
            } else null

            val wpDir = if (peepholes != null) {
                val pSlice = directionSlice(sd, peepholes, d, numDirections, "${tag}_p_dir").castTo(computeType)
                val pGates = sd.split(pSlice, 3, 0)
                sd.concat("${tag}_wp", 0, pGates[0], pGates[2], pGates[1])
            } else null

            val h0Dir = if (initialH != null)
                directionSlice(sd, initialH, d, numDirections, "${tag}_h0").castTo(computeType) else null
            val c0Dir = if (initialC != null)
                directionSlice(sd, initialC, d, numDirections, "${tag}_c0").castTo(computeType) else null

            val config = LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(if (reverse) LSTMDirectionMode.BWD else LSTMDirectionMode.FWD)
                .cellClip(clip)
                .retFullSequence(true)
                .retLastH(true)
                .retLastC(true)
                .build()

            val weights = LSTMLayerWeights.builder()
                .weights(wx)
                .rWeights(wr)
                .bias(biasDir)
                .peepholeWeights(wpDir)
                .build()

            val outs = sd.rnn.lstmLayer(x, c0Dir, h0Dir, seqLens, weights, config)
            Triple(outs[0], outs[1], outs[2])
        }

        if (!yName.isNullOrEmpty()) {
            val ySeqName = if (layout == 1L) "${opName}_y_seq_major" else yName
            val ySeqMajor = if (numDirections == 1) sd.expandDims(ySeqName, dirResults[0].first, 1)
            else sd.stack(ySeqName, 1, *dirResults.map { it.first }.toTypedArray())
            val y = if (layout == 1L) sd.permute(yName, ySeqMajor, 2, 0, 1, 3) else ySeqMajor
            resultMap[yName] = listOf(y)
        }

        if (!yHName.isNullOrEmpty()) {
            val yHDirName = if (layout == 1L) "${opName}_yh_dir_major" else yHName
            val yHDirMajor = if (numDirections == 1) sd.expandDims(yHDirName, dirResults[0].second, 0)
            else sd.stack(yHDirName, 0, *dirResults.map { it.second }.toTypedArray())
            val yH = if (layout == 1L) sd.permute(yHName, yHDirMajor, 1, 0, 2) else yHDirMajor
            resultMap[yHName] = listOf(yH)
        }

        if (!yCName.isNullOrEmpty()) {
            val yCDirName = if (layout == 1L) "${opName}_yc_dir_major" else yCName
            val yCDirMajor = if (numDirections == 1) sd.expandDims(yCDirName, dirResults[0].third, 0)
            else sd.stack(yCDirName, 0, *dirResults.map { it.third }.toTypedArray())
            val yC = if (layout == 1L) sd.permute(yCName, yCDirMajor, 1, 0, 2) else yCDirMajor
            resultMap[yCName] = listOf(yC)
        }

        return resultMap
    }

    private fun optInput(sd: SameDiff, inputs: List<String>, index: Int): SDVariable? {
        return if (inputs.size > index && inputs[index].isNotEmpty()) sd.getVariable(inputs[index]) else null
    }

    private fun dequantizeBidirectionalWeight(
        sd: SameDiff,
        weight: SDVariable,
        scale: SDVariable,
        zeroPoint: SDVariable?,
        computeType: DataType,
        tag: String
    ): SDVariable {
        val scaleBroad = broadcastDirectionParam(sd, scale, 2, "${tag}_s")
        val zpBroad = if (zeroPoint != null) broadcastDirectionParam(sd, zeroPoint, 2, "${tag}_zp") else null
        if (scaleBroad != null && (zeroPoint == null || zpBroad != null)) {
            val wCast = weight.castTo(computeType)
            val shifted = if (zpBroad != null) {
                sd.math.sub("${tag}_shift", wCast, zpBroad.castTo(computeType))
            } else {
                wCast
            }
            return sd.math.mul("${tag}_dequant", shifted, scaleBroad.castTo(computeType))
        }
        val d0 = dequantizeDirectionWeight(sd, weight, scale, zeroPoint, 0, 2, computeType, "${tag}_d0")
        val d1 = dequantizeDirectionWeight(sd, weight, scale, zeroPoint, 1, 2, computeType, "${tag}_d1")
        return sd.stack("${tag}_dequant", 0, d0, d1)
    }

    private fun broadcastDirectionParam(
        sd: SameDiff,
        param: SDVariable,
        numDirections: Int,
        name: String
    ): SDVariable? {
        val shape = param.shape ?: return null
        return when {
            shape.isEmpty() -> param
            shape.size == 1 && shape[0] == 1L -> sd.squeeze(name, param, 0)
            shape.size == 1 && shape[0] == numDirections.toLong() ->
                sd.reshape(name, param, numDirections.toLong(), 1L, 1L)
            shape.size == 2 -> sd.expandDims(name, param, 1)
            shape.size == 3 -> param
            else -> null
        }
    }

    private fun dequantizeDirectionWeight(
        sd: SameDiff,
        weight: SDVariable,
        scale: SDVariable,
        zeroPoint: SDVariable?,
        d: Int,
        numDirections: Int,
        computeType: DataType,
        tag: String
    ): SDVariable {
        val wDir = directionSlice(sd, weight, d, numDirections, "${tag}_q").castTo(computeType)
        val sDir = directionParamSlice(sd, scale, d, numDirections, "${tag}_s").castTo(computeType)
        val shifted = if (zeroPoint != null) {
            val zpDir = directionParamSlice(sd, zeroPoint, d, numDirections, "${tag}_zp").castTo(computeType)
            sd.math.sub("${tag}_shift", wDir, zpDir)
        } else {
            wDir
        }
        return sd.math.mul("${tag}_dequant", shifted, sDir)
    }

    /**
     * Slice a scale or zero-point parameter for direction {@code d}.
     * Handles scalar {@code []}, per-direction {@code [num_directions]}, and
     * per-column {@code [num_directions, 4*H]} tensors so the result broadcasts cleanly against {@code [K, 4*H]}.
     */
    private fun directionParamSlice(
        sd: SameDiff,
        param: SDVariable,
        d: Int,
        numDirections: Int,
        name: String
    ): SDVariable {
        val shape = param.shape
        if (shape != null) {
            return when {
                shape.isEmpty() -> param
                shape.size == 1 && shape[0] == 1L -> sd.squeeze(name, param, 0)
                shape.size == 1 && shape[0] == numDirections.toLong() -> {
                    val piece = if (numDirections == 1) param else sd.split(param, numDirections, 0)[d]
                    sd.squeeze(name, piece, 0)
                }
                shape.size >= 2 -> {
                    val piece = if (numDirections == 1) param else sd.split(param, numDirections, 0)[d]
                    // Keep leading dim 1 so [1, 4*H] broadcasts cleanly with [K, 4*H]
                    piece.rename(name)
                }
                else -> param
            }
        }
        // Fallback when static shape is unavailable: slice along axis 0
        val piece = if (numDirections == 1) param else sd.split(param, numDirections, 0)[d]
        return sd.squeeze(name, piece, 0)
    }

    private fun directionSlice(sd: SameDiff, value: SDVariable, d: Int, numDirections: Int, name: String): SDVariable {
        val slice = if (numDirections == 1) value else sd.split(value, numDirections, 0)[d]
        return sd.squeeze(name, slice, 0)
    }

    /** ONNX gate blocks [i; o; f; c] along {@code axis} -> native order [i; f; c; o]. */
    private fun reorderGatesAxis(sd: SameDiff, value: SDVariable, axis: Int, name: String): SDVariable {
        val gates = sd.split(value, 4, axis)
        return sd.concat("${name}_ifco", axis, gates[0], gates[2], gates[3], gates[1])
    }
}
