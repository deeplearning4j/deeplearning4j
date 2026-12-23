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
import org.nd4j.autodiff.samediff.VariableType
import org.nd4j.linalg.api.buffer.DataType

/**
 * Sound static analysis for ONNX index tensors that are provably non-negative at runtime.
 *
 * ONNX Gather and GatherND allow negative indices (wrapping against dim size), whereas libnd4j's
 * native gather / gather_nd kernels follow ADR-0128 (out-of-range coordinates do not wrap). When an
 * index tensor is statically provable to contain only non-negative values (e.g. non-negative
 * constants, NonZero / 1-arg Where coordinates, ArgMax/ArgMin, Shape/Rank, or pure rearrangements
 * and widening casts of them), ONNX import can skip the runtime negative-wrapping subgraph and
 * emit the native op directly.
 */
internal fun isProvablyNonNegative(sd: SameDiff, variable: SDVariable): Boolean {
    return isProvablyNonNegativeRec(sd, variable, HashSet(), 0)
}

private fun isProvablyNonNegativeRec(
    sd: SameDiff,
    variable: SDVariable,
    visited: MutableSet<String>,
    depth: Int
): Boolean {
    if (depth > 8 || !visited.add(variable.name())) return false

    if (variable.variableType == VariableType.CONSTANT) {
        val arr = variable.arr ?: return false
        val dt = arr.dataType()
        if (arr.isEmpty) return true
        if (arr.length() > 4096) return false
        return when {
            dt == DataType.BOOL || dt == DataType.UINT8 || dt == DataType.UINT16 ||
                dt == DataType.UINT32 || dt == DataType.UINT64 -> true
            dt.isIntType -> {
                val flat = arr.reshape(arr.length())
                for (i in 0 until flat.length()) {
                    if (flat.getLong(i) < 0L) return false
                }
                true
            }
            else -> false
        }
    }

    val varMeta = sd.variables[variable.name()] ?: return false
    val producerName = varMeta.outputOfOp ?: return false
    val producer = sd.ops[producerName] ?: return false
    val opName = producer.op?.opName()?.lowercase() ?: return false
    val inputs = producer.inputsToOp ?: return false

    return when (opName) {
        // 1-arg Where (ONNX NonZero) outputs non-negative coordinates in [0, dim).
        "where", "where_np" -> inputs.size == 1
        // Always non-negative metadata / index / constant-generation ops.
        "shape_of", "rank", "size", "size_at", "zeroslike", "zeros_as", "ones_as", "argmax", "argmin" -> true
        // Pure layout / view / selection ops preserve element values from input 0.
        "permute", "transpose", "reshape", "reshape_no_copy", "expand_dims", "squeeze",
        "identity", "strided_slice", "slice", "gather", "gather_nd", "tile", "broadcast_to" -> {
            inputs.isNotEmpty() &&
                isProvablyNonNegativeRec(sd, sd.getVariable(inputs[0]), visited, depth + 1)
        }
        // Concat / stack preserve non-negativity when all tensor inputs are non-negative.
        "concat", "stack" -> {
            inputs.isNotEmpty() && inputs.all { inpName ->
                val v = sd.getVariable(inpName)
                v != null && isProvablyNonNegativeRec(sd, v, visited, depth + 1)
            }
        }
        // Overflow-safe integer/bool casts preserve non-negativity.
        "cast" -> {
            if (inputs.size != 1) return false
            val src = sd.getVariable(inputs[0]) ?: return false
            val srcDt = src.dataType()
            val dstDt = variable.dataType()
            val safeCast = when (dstDt) {
                DataType.INT64 -> srcDt == DataType.BOOL || srcDt == DataType.UINT8 ||
                    srcDt == DataType.UINT16 || srcDt == DataType.UINT32 ||
                    srcDt == DataType.INT8 || srcDt == DataType.INT16 ||
                    srcDt == DataType.INT32 || srcDt == DataType.INT64
                DataType.INT32 -> srcDt == DataType.BOOL || srcDt == DataType.UINT8 ||
                    srcDt == DataType.UINT16 || srcDt == DataType.INT8 ||
                    srcDt == DataType.INT16 || srcDt == DataType.INT32
                else -> false
            }
            safeCast && isProvablyNonNegativeRec(sd, src, visited, depth + 1)
        }
        // Range(start, limit, delta) is non-negative when start >= 0 and delta > 0.
        "range" -> {
            if (inputs.size != 3) return false
            val startVar = sd.getVariable(inputs[0]) ?: return false
            val deltaVar = sd.getVariable(inputs[2]) ?: return false
            val deltaPositive = deltaVar.variableType == VariableType.CONSTANT &&
                deltaVar.arr != null && !deltaVar.arr.isEmpty &&
                deltaVar.arr.length() == 1L && deltaVar.arr.getDouble(0) > 0.0
            deltaPositive && isProvablyNonNegativeRec(sd, startVar, visited, depth + 1)
        }
        else -> false
    }
}
