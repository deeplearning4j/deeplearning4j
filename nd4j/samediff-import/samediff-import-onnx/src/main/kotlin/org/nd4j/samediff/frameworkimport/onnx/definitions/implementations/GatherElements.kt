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
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX GatherElements operation mapping for SameDiff.
 *
 * ONNX GatherElements spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#GatherElements
 *
 * GatherElements takes an input data tensor and an indices tensor of the same rank.
 * The output is computed as: output[i][j][k] = data[indices[i][j][k]][j][k] (for axis=0)
 *
 * This differs from regular Gather in that:
 * - The indices tensor has the same rank as the data tensor
 * - Gathering happens element-wise along the specified axis
 * - The output has the same shape as the indices tensor
 *
 * Inputs:
 * - data: The data tensor to gather from
 * - indices: The indices tensor (same rank as data)
 *
 * Attributes:
 * - axis: Which axis to gather on (default: 0)
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["GatherElements"], frameworkName = "onnx")
class GatherElements : PreImportHook {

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

        // Get inputs: data, indices. All index arithmetic below runs in INT64.
        val data = sd.getVariable(op.inputsToOp[0])
        var indices = sd.getVariable(op.inputsToOp[1])
        if (indices.dataType() != DataType.INT64) {
            indices = sd.castTo("${opName}_indices_i64", indices, DataType.INT64)
        }

        // Get axis attribute (default is 0)
        val axis = (attributes.getOrDefault("axis", 0L) as Number).toLong()

        // Every shape comes from runtime shape/rank ops, so the mapping is rank-generic and holds
        // for shapes unknown at import time. data and indices have the same rank r.
        val dataShape = sd.shape("${opName}_data_shape", data)
        val indicesShape = sd.shape("${opName}_indices_shape", indices)
        val zero = sd.constant("${opName}_zero", 0L)
        val one = sd.constant("${opName}_one", 1L)

        // A negative axis counts from the last dimension: normalise it against the runtime rank.
        val axisIndex = if (axis < 0) {
            sd.rank("${opName}_data_rank", data)
                .add("${opName}_axis_norm", sd.constant("${opName}_axis_neg", axis))
        } else {
            sd.constant("${opName}_axis_const", axis)
        }

        // ONNX: index i < 0 addresses i + data.shape[axis] (valid range [-dim, dim-1]). When
        // indices are provably non-negative, skip the 5-op runtime negative-wrapping subgraph.
        val wrapped = if (isProvablyNonNegative(sd, indices)) {
            indices
        } else {
            val axisDim = sd.gather("${opName}_axis_dim", dataShape, axisIndex, 0)
            val isNegative = sd.castTo("${opName}_idx_negative",
                sd.lt("${opName}_idx_lt_zero", indices, 0.0), DataType.INT64)
            indices.add("${opName}_idx_wrapped",
                isNegative.mul("${opName}_idx_offset", axisDim))
        }
        val flatIdx = sd.reshape("${opName}_idx_flat", wrapped, -1L)

        // output[p] = data[coords(p) with coordinate `axis` replaced by idx'(p)], where coords(p) is
        // the position p in the indices tensor. With row-major strides this is the flat data offset
        //   sum_k coords_k(p) * dataStride[k] + (idx'(p) - coords_axis(p)) * dataStride[axis]
        val indicesStrides = rowMajorStrides(sd, "${opName}_indices", indicesShape)
        val dataStrides = rowMajorStrides(sd, "${opName}_data", dataShape)

        // coords[p, k] = (p / indicesStride[k]) mod indicesShape[k], shape [N, r]
        val numElements = sd.gather("${opName}_num_elements",
            sd.shape("${opName}_idx_flat_shape", flatIdx), zero, 0)
        val positions = sd.reshape("${opName}_positions",
            sd.range("${opName}_position_range", zero, numElements, one, DataType.INT64), -1L, 1L)
        val coords = sd.math.floorMod("${opName}_coords",
            sd.math.floorDiv("${opName}_coords_div", positions, indicesStrides), indicesShape)

        val baseOffset = sd.sum("${opName}_base_offset",
            coords.mul("${opName}_coords_weighted", dataStrides), 1L)
        val axisCoord = sd.gather("${opName}_axis_coord", coords, axisIndex, 1)
        val axisStride = sd.gather("${opName}_axis_stride", dataStrides, axisIndex, 0)
        val axisShift = flatIdx.sub("${opName}_axis_delta", axisCoord)
            .mul("${opName}_axis_shift", axisStride)
        val linear = baseOffset.add("${opName}_linear", axisShift)

        val flatData = sd.reshape("${opName}_flat_data", data, -1L)
        val gathered = sd.gather("${opName}_gathered", flatData, linear, 0)

        // Output has the shape of indices
        val output = sd.reshape(outputNames[0], gathered, indicesShape)

        return mapOf(outputNames[0] to listOf(output))
    }

    /**
     * Row-major (C-order) strides of a shape vector: stride[k] = prod(shape[k+1..r-1]), the
     * exclusive reverse cumulative product. Native cumprod supports INT64 directly across CPU,
     * CUDA, and Vulkan, avoiding DOUBLE casts and software-emulated FP64 on V3D/mobile GPUs.
     */
    private fun rowMajorStrides(sd: SameDiff, prefix: String, shape: SDVariable): SDVariable {
        return sd.cumprod("${prefix}_strides", shape, true, true, 0L)
    }
}
