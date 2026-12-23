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
 * Implementation of ONNX LSTM operation.
 *
 * ONNX LSTM spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#LSTM
 *
 * ONNX packs gates in [i, o, f, c] order and stores W as [num_directions, 4*H, I],
 * R as [num_directions, 4*H, H], B as [num_directions, 8*H] (Wb || Rb), and P as [num_directions, 3*H] ([i, o, f]).
 * Native lstmLayer expects gate order [i, f, c, o], Wx [I, 4*H], Wr [H, 4*H], b [4*H] (Wb + Rb),
 * and Wp [3*H] ([i, f, o]).
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["LSTM"], frameworkName = "onnx")
class LSTM : PreImportHook {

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
            else -> throw IllegalArgumentException("LSTM import ($opName): unknown direction \"$direction\"")
        }
        val numDirections = reverseFlags.size
        val layout = (attributes["layout"] as? Number)?.toLong() ?: 0L
        val clip = (attributes["clip"] as? Number)?.toDouble() ?: 0.0

        val xInput = sd.getVariable(inputs[0])
        val x = if (layout == 1L) sd.permute("${opName}_x_tns", xInput, 1, 0, 2) else xInput
        val w = sd.getVariable(inputs[1]) // [num_directions, 4*H, I]
        val r = sd.getVariable(inputs[2]) // [num_directions, 4*H, H]
        val b = if (inputs.size > 3 && inputs[3].isNotEmpty()) sd.getVariable(inputs[3]) else null
        val seqLens = if (inputs.size > 4 && inputs[4].isNotEmpty()) sd.getVariable(inputs[4]) else null
        val initialHInput = if (inputs.size > 5 && inputs[5].isNotEmpty()) sd.getVariable(inputs[5]) else null
        val initialCInput = if (inputs.size > 6 && inputs[6].isNotEmpty()) sd.getVariable(inputs[6]) else null
        val peepholes = if (inputs.size > 7 && inputs[7].isNotEmpty()) sd.getVariable(inputs[7]) else null

        val initialH = if (initialHInput != null && layout == 1L)
            sd.permute("${opName}_init_h_dir", initialHInput, 1, 0, 2) else initialHInput
        val initialC = if (initialCInput != null && layout == 1L)
            sd.permute("${opName}_init_c_dir", initialCInput, 1, 0, 2) else initialCInput

        val resultMap = mutableMapOf<String, List<SDVariable>>()
        val yName = outputNames.getOrNull(0)
        val yHName = outputNames.getOrNull(1)
        val yCName = outputNames.getOrNull(2)

        if (direction == "bidirectional") {
            // Native bidirectional lstmLayer (T2NS + BIDIR_EXTRA_DIM) executes forward & backward
            // directions concurrently in a single op and directly emits ONNX shapes
            // Y [sL, 2, bS, H], Y_h [2, bS, H], Y_c [2, bS, H] with zero stack ops.
            val wReordered = reorderGates4Axis(sd, w, 1, "${opName}_w")
            val wx = sd.permute("${opName}_wx", wReordered, 0, 2, 1)

            val rReordered = reorderGates4Axis(sd, r, 1, "${opName}_r")
            val wr = sd.permute("${opName}_wr", rReordered, 0, 2, 1)

            val bias = if (b != null) {
                val bHalves = sd.split(b, 2, 1) // Wb [2, 4*H], Rb [2, 4*H]
                val bSum = bHalves[0].add("${opName}_b_sum", bHalves[1])
                reorderGates4Axis(sd, bSum, 1, "${opName}_b")
            } else null

            val wp = if (peepholes != null) {
                val pGates = sd.split(peepholes, 3, 1) // [2, H] each: [i, o, f]
                sd.concat("${opName}_wp", 1, pGates[0], pGates[2], pGates[1]) // [i, f, o]
            } else null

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
            val outs = sd.rnn.lstmLayer(outNames, x, initialC, initialH, seqLens, weights, config)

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
            // Slice direction d -> [4*H, I], reorder gates [i, o, f, c] -> [i, f, c, o], transpose -> [I, 4*H]
            val wDir = directionSlice(sd, w, d, numDirections, "${tag}_w_dir")
            val wReordered = reorderGates4Axis(sd, wDir, 0, "${tag}_w")
            val wx = sd.permute("${tag}_wx", wReordered, 1, 0)

            val rDir = directionSlice(sd, r, d, numDirections, "${tag}_r_dir")
            val rReordered = reorderGates4Axis(sd, rDir, 0, "${tag}_r")
            val wr = sd.permute("${tag}_wr", rReordered, 1, 0)

            val biasDir = if (b != null) {
                val bSlice = directionSlice(sd, b, d, numDirections, "${tag}_b_dir") // [8*H]
                val bHalves = sd.split(bSlice, 2, 0) // Wb [4*H], Rb [4*H]
                val bSum = bHalves[0].add("${tag}_b_sum", bHalves[1])
                reorderGates4Axis(sd, bSum, 0, "${tag}_b")
            } else null

            val wpDir = if (peepholes != null) {
                val pSlice = directionSlice(sd, peepholes, d, numDirections, "${tag}_p_dir") // [3*H] [i, o, f]
                val pGates = sd.split(pSlice, 3, 0)
                sd.concat("${tag}_wp", 0, pGates[0], pGates[2], pGates[1]) // [i, f, o]
            } else null

            val h0Dir = if (initialH != null) directionSlice(sd, initialH, d, numDirections, "${tag}_h0") else null
            val c0Dir = if (initialC != null) directionSlice(sd, initialC, d, numDirections, "${tag}_c0") else null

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

    private fun directionSlice(sd: SameDiff, value: SDVariable, d: Int, numDirections: Int, name: String): SDVariable {
        val slice = if (numDirections == 1) value else sd.split(value, numDirections, 0)[d]
        return sd.squeeze(name, slice, 0)
    }

    /** ONNX gate blocks [i; o; f; c] along {@code axis} -> native order [i; f; c; o]. */
    private fun reorderGates4Axis(sd: SameDiff, value: SDVariable, axis: Int, name: String): SDVariable {
        val gates = sd.split(value, 4, axis)
        return sd.concat("${name}_ifco", axis, gates[0], gates[2], gates[3], gates[1])
    }
}
