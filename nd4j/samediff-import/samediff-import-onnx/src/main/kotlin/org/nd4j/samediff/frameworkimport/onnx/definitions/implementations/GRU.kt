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
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU as GRUOp
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Import of the ONNX GRU operator (https://github.com/onnx/onnx/blob/main/docs/Operators.md#GRU) onto the native
 * `gru` op.
 *
 * ONNX packs the gates as [z, r, h] (update, reset, hidden) along the 3*hidden_size axis of W [num_directions,
 * 3*hidden, input], R [num_directions, 3*hidden, hidden] and the two halves of B [num_directions, 6*hidden] = [Wb, Rb].
 * Native `gru` packs them as [r, u, c] along the columns of Wx [input, 3*hidden] and Wh [hidden, 3*hidden], with one
 * bias b [3*hidden] and an optional recurrent cell bias bRc [hidden]. Each direction is therefore imported as:
 *   Wx = transpose([Wr; Wz; Wh]), Wh = transpose([Rr; Rz; Rh])
 *   linear_before_reset = 0: ht = tanh(x Wh^T + (rt * H) Rh^T + Rbh + Wbh)  ->  native mode false,
 *       b = [Wbr + Rbr, Wbz + Rbz, Wbh + Rbh] (Rbh sits outside the reset product, so it is an ordinary bias)
 *   linear_before_reset = 1: ht = tanh(x Wh^T + Wbh + rt * (H Rh^T + Rbh))  ->  native mode true,
 *       b = [Wbr + Rbr, Wbz + Rbz, Wbh], bRc = Rbh (it is scaled by rt, so it must be the recurrent cell bias)
 *
 * Supported: direction forward / reverse / bidirectional, layout 0 and 1, optional B and initial_h (zeros when
 * absent), outputs Y [seq, num_directions, batch, hidden] (layout 1: [batch, seq, num_directions, hidden]) and
 * Y_h [num_directions, batch, hidden] (layout 1: [batch, num_directions, hidden]).
 * sequence_lens bounds each batch entry's valid prefix; reverse directions reverse only that prefix.
 * Configurable ONNX activations and preactivation clipping use the shared lstmLayer activation helpers.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [],opNames = ["GRU"],frameworkName = "onnx")
class GRU : PreImportHook  {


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
            else -> throw IllegalArgumentException("GRU import ($opName): unknown direction \"$direction\"; " +
                    "expected forward, reverse or bidirectional")
        }
        val numDirections = reverseFlags.size

        val linearBeforeReset = when (val lbr = attributes["linear_before_reset"]) {
            null -> false
            is Number -> lbr.toLong() != 0L
            is Boolean -> lbr
            else -> throw IllegalArgumentException("GRU import ($opName): linear_before_reset must be an integer, got $lbr")
        }

        val layout = (attributes["layout"] as? Number)?.toLong() ?: 0L
        if (layout != 0L && layout != 1L) {
            throw IllegalArgumentException("GRU import ($opName): layout must be 0 or 1, got $layout")
        }

        val activations = stringList(attributes["activations"])
            ?: (0 until numDirections).flatMap { listOf("Sigmoid", "Tanh") }
        require(activations.size == 2 * numDirections) { "GRU import ($opName): expected two activations per direction" }
        val activationIds = activations.map { activationId(it) }
        val alphas = numberList(attributes["activation_alpha"])
        val betas = numberList(attributes["activation_beta"])
        require(alphas.size <= activations.size && betas.size <= activations.size) { "GRU import ($opName): too many activation parameters" }
        // Alpha and beta are independent streams, consumed only by activations using that parameter.
        val resolvedAlphas = resolveActivationParameters(activationIds, alphas, true)
        val resolvedBetas = resolveActivationParameters(activationIds, betas, false)
        val clip = if (attributes.containsKey("clip")) {
            val value = (attributes["clip"] as? Number)?.toDouble()
            require(value != null && value.isFinite() && value >= 0) { "GRU import ($opName): clip must be finite and nonnegative" }
            value
        } else -1.0
        val sequenceLengths = if (inputs.size > 4 && inputs[4].isNotEmpty()) sd.getVariable(inputs[4]) else null

        // [seq, batch, input] (layout 1 stores [batch, seq, input])
        val xInput = sd.getVariable(inputs[0])
        val x = if (layout == 1L) sd.permute("${opName}_x_seq_major", xInput, 1, 0, 2) else xInput
        val dataType = x.dataType()
        val w = sd.getVariable(inputs[1])   // [num_directions, 3*hidden, input]
        val r = sd.getVariable(inputs[2])   // [num_directions, 3*hidden, hidden]
        val b = if (inputs.size > 3 && inputs[3].isNotEmpty()) sd.getVariable(inputs[3]) else null  // [num_directions, 6*hidden]
        val initialHInput = if (inputs.size > 5 && inputs[5].isNotEmpty()) sd.getVariable(inputs[5]) else null
        // [num_directions, batch, hidden] (layout 1 stores [batch, num_directions, hidden])
        val initialH = if (initialHInput != null && layout == 1L)
            sd.permute("${opName}_initial_h_direction_major", initialHInput, 1, 0, 2) else initialHInput

        val directionOutputs = reverseFlags.mapIndexed { d, reverse ->
            val tag = "${opName}_d$d"
            val wd = directionSlice(sd, w, d, numDirections, "${tag}_w")                 // [3h, input]
            val rd = directionSlice(sd, r, d, numDirections, "${tag}_r")                 // [3h, hidden]
            val inputWeights = sd.transpose("${tag}_wx", reorderGates(sd, wd, "${tag}_w"))   // [input, 3h]
            val recurrentWeights = sd.transpose("${tag}_wh", reorderGates(sd, rd, "${tag}_r")) // [hidden, 3h]

            var bias: SDVariable
            var recurrentCellBias: SDVariable? = null
            if (b != null) {
                val bd = directionSlice(sd, b, d, numDirections, "${tag}_b")             // [6h]
                val parts = sd.split(bd, 6, 0)  // Wbz, Wbr, Wbh, Rbz, Rbr, Rbh
                val resetBias = sd.math().add("${tag}_b_r", parts[1], parts[4])
                val updateBias = sd.math().add("${tag}_b_u", parts[0], parts[3])
                if (linearBeforeReset) {
                    bias = sd.concat("${tag}_bias", 0, resetBias, updateBias, parts[2])
                    recurrentCellBias = parts[5]
                } else {
                    val cellBias = sd.math().add("${tag}_b_c", parts[2], parts[5])
                    bias = sd.concat("${tag}_bias", 0, resetBias, updateBias, cellBias)
                }
            } else {
                // [3h] of zeros, shaped from the recurrent weights
                bias = sd.zerosLike("${tag}_bias", sd.sum(rd, 1))
            }
            bias = bias.castTo(dataType)
            recurrentCellBias = recurrentCellBias?.castTo(dataType)

            val h0 = if (initialH != null) {
                directionSlice(sd, initialH, d, numDirections, "${tag}_h0")
            } else {
                // zeros [batch, hidden]
                val batch = sd.shape(x).get(SDIndex.interval(1L, 2L))
                val hidden = sd.shape(rd).get(SDIndex.interval(1L, 2L))
                sd.fill("${tag}_h0", sd.concat(0, batch, hidden), dataType, 0.0)
            }.castTo(dataType)

            val xd = if (!reverse) x else if (sequenceLengths != null)
                sd.reverseSequence("${tag}_x_reversed", x, sequenceLengths, 0, 1)
            else sd.reverse("${tag}_x_reversed", x, 0L)
            val f = activationIds[2 * d]
            val g = activationIds[2 * d + 1]
            val gruOut = GRUOp(sd, xd, h0, inputWeights, recurrentWeights, bias, recurrentCellBias,
                sequenceLengths, linearBeforeReset, f, g, clip,
                resolvedAlphas[2 * d], resolvedBetas[2 * d],
                resolvedAlphas[2 * d + 1], resolvedBetas[2 * d + 1])
                .outputVariable()                                                        // [seq, batch, hidden]
            // hidden state per original time step, and the final state of the direction's own time order
            val y = if (!reverse) gruOut else if (sequenceLengths != null)
                sd.reverseSequence("${tag}_y", gruOut, sequenceLengths, 0, 1)
            else sd.reverse("${tag}_y", gruOut, 0L)
            val yH = if (sequenceLengths == null) {
                val lastState = if (reverse) y else sd.reverse("${tag}_y_reversed", gruOut, 0L)
                lastState.get(SDIndex.point(0L), SDIndex.all(), SDIndex.all())
            } else {
                // Select t=length-1 without negative gathers; length zero selects nothing => Y_h=0,
                // including when initial_h is nonzero. All shapes and masks remain graph variables.
                val time = sd.squeeze(sd.shape(gruOut).get(SDIndex.interval(0L, 1L)), 0)
                val steps = sd.range(sd.constant(0L), time, sd.constant(1L), DataType.LONG).reshape(-1L, 1L)
                val last = sequenceLengths.castTo(DataType.LONG).sub(sd.constant(1L)).reshape(1L, -1L)
                val mask = steps.eq(last).castTo(dataType)
                sd.sum(gruOut.mul(sd.expandDims(mask, 2)), 0)
            }
            Pair(y, yH)
        }

        val resultMap = mutableMapOf<String, List<SDVariable>>()
        val yName = outputNames.getOrNull(0)
        if (!yName.isNullOrEmpty()) {
            val yLayout0Name = if (layout == 1L) "${opName}_y_seq_major" else yName
            val ySeqMajor = if (numDirections == 1) sd.expandDims(yLayout0Name, directionOutputs[0].first, 1)
            else sd.stack(yLayout0Name, 1, *directionOutputs.map { it.first }.toTypedArray())   // [seq, dirs, batch, hidden]
            val y = if (layout == 1L) sd.permute(yName, ySeqMajor, 2, 0, 1, 3) else ySeqMajor
            resultMap[yName] = listOf(y)
        }
        val yHName = outputNames.getOrNull(1)
        if (!yHName.isNullOrEmpty()) {
            val yHLayout0Name = if (layout == 1L) "${opName}_y_h_direction_major" else yHName
            val yHDirectionMajor = if (numDirections == 1) sd.expandDims(yHLayout0Name, directionOutputs[0].second, 0)
            else sd.stack(yHLayout0Name, 0, *directionOutputs.map { it.second }.toTypedArray())  // [dirs, batch, hidden]
            val yH = if (layout == 1L) sd.permute(yHName, yHDirectionMajor, 1, 0, 2) else yHDirectionMajor
            resultMap[yHName] = listOf(yH)
        }
        return resultMap
    }

    /** Slice direction [d] of a [num_directions, ...] tensor, dropping the direction axis. */
    private fun directionSlice(sd: SameDiff, value: SDVariable, d: Int, numDirections: Int, name: String): SDVariable {
        val slice = if (numDirections == 1) value else sd.split(value, numDirections, 0)[d]
        return sd.squeeze(name, slice, 0)
    }

    /** ONNX gate blocks [z; r; h] along axis 0 -> native order [r; u(=z); c(=h)]. */
    private fun reorderGates(sd: SameDiff, value: SDVariable, name: String): SDVariable {
        val gates = sd.split(value, 3, 0)
        return sd.concat("${name}_rzh", 0, gates[1], gates[0], gates[2])
    }

    private fun activationId(name: String): Int = when (name.lowercase()) {
        "tanh" -> 0
        "relu" -> 1
        "sigmoid" -> 2
        "affine" -> 3
        "leakyrelu" -> 4
        "thresholdedrelu" -> 5
        "scaledtanh" -> 6
        "hardsigmoid" -> 7
        "elu" -> 8
        "softsign" -> 9
        "softplus" -> 10
        else -> throw IllegalArgumentException("GRU import: unsupported ONNX activation $name")
    }

    private fun resolveActivationParameters(ids: List<Int>, values: List<Double>, alpha: Boolean): List<Double> {
        var cursor = 0
        return ids.map { id ->
            val used = if (alpha) id in 3..8 else id == 3 || id == 6 || id == 7
            val fallback = if (alpha) defaultAlpha(id) else defaultBeta(id)
            if (used) values.getOrElse(cursor++) { fallback } else fallback
        }
    }

    private fun defaultAlpha(id: Int): Double = when (id) {
        4 -> 0.01
        7 -> 0.2
        3, 5, 6, 8 -> 1.0
        else -> 0.0
    }

    private fun defaultBeta(id: Int): Double = when (id) {
        6 -> 1.0
        7 -> 0.5
        else -> 0.0
    }

    private fun numberList(value: Any?): List<Double> = when (value) {
        null -> emptyList()
        is List<*> -> value.map { (it as Number).toDouble() }
        is Array<*> -> value.map { (it as Number).toDouble() }
        is FloatArray -> value.map { it.toDouble() }
        is DoubleArray -> value.toList()
        else -> listOf((value as Number).toDouble())
    }.also { values -> require(values.all { it.isFinite() }) { "GRU activation parameters must be finite" } }

    private fun stringList(value: Any?): List<String>? = when (value) {
        null -> null
        is List<*> -> value.map { it.toString() }
        is Array<*> -> value.map { it.toString() }
        else -> listOf(value.toString())
    }

}
