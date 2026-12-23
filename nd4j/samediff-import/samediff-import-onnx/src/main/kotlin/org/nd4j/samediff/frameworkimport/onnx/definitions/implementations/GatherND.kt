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
 * Custom import hook for ONNX GatherND operation.
 *
 * ONNX GatherND spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#GatherND
 *
 * GatherND gathers slices from data tensor using indices.
 * The indices tensor has shape [i_0, ..., i_{r-1}, Q] where Q is the number of dimensions to index.
 * Output has shape [i_0, ..., i_{r-1}, j_{Q+1}, ..., j_{m-1}] where m is data rank.
 *
 * Mapped for any Q and batch_dims with dynamic shapes: negative coordinates are wrapped
 * against their data dim, each index tuple is turned into a row-major (C-order) linear offset
 * into the indexed dims, and the slices are gathered on axis 0 of data reshaped to
 * [batch * prod(indexed dims), trailing dims...].
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["GatherND"], frameworkName = "onnx")
class GatherND : PreImportHook {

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

        // Get batch_dims attribute (default is 0)
        val batchDims = (attributes.getOrDefault("batch_dims", 0L) as Number).toLong()

        // Fast path for batch_dims == 0: libnd4j's native gather_nd implements exact ONNX
        // GatherND(batch_dims=0) for any Q in [1, rank(data)] and any dynamic shapes, with
        // direct KernelSpec/Vulkan/CUDA/CPU lowering and zero shape-control segment splits.
        if (batchDims == 0L) {
            if (isProvablyNonNegative(sd, indices)) {
                val result = sd.gatherNd(outputNames[0], data, indices)
                return mapOf(outputNames[0] to listOf(result))
            }
            // ONNX allows negative coordinates c < 0 -> c + data.shape[k]. Native gather_nd
            // writes zeros for out-of-range coordinates (ADR-0128), so wrap negatives against
            // data.shape[:Q] before dispatching to native gather_nd.
            val dataShape = sd.shape("${opName}_data_shape", data)
            val indicesShape = sd.shape("${opName}_indices_shape", indices)
            val indicesRank = sd.rank("${opName}_indices_rank", indices)
            val zero = sd.constant("${opName}_zero", 0L)
            val one = sd.constant("${opName}_one", 1L)
            val indicesLastAxis = indicesRank.sub("${opName}_indices_last_axis", one)
            val q = sd.gather("${opName}_q", indicesShape, indicesLastAxis, 0)
            val indexedDims = sd.gather("${opName}_indexed_dims", dataShape,
                sd.range("${opName}_indexed_axes", zero, q, one, DataType.INT64), 0)
            val isNegative = sd.castTo("${opName}_idx_negative",
                sd.lt("${opName}_idx_lt_zero", indices, 0.0), DataType.INT64)
            val wrapped = indices.add("${opName}_idx_wrapped",
                isNegative.mul("${opName}_idx_offset", indexedDims))
            val result = sd.gatherNd(outputNames[0], data, wrapped)
            return mapOf(outputNames[0] to listOf(result))
        }

        // Every shape comes from runtime shape/rank ops, so the mapping holds for shapes
        // unknown at import time. Indices have shape [batch..., inner..., Q]; each index tuple
        // addresses data dims [b, b + Q).
        val dataShape = sd.shape("${opName}_data_shape", data)
        val indicesShape = sd.shape("${opName}_indices_shape", indices)
        val dataRank = sd.rank("${opName}_data_rank", data)
        val indicesRank = sd.rank("${opName}_indices_rank", indices)
        val zero = sd.constant("${opName}_zero", 0L)
        val one = sd.constant("${opName}_one", 1L)
        val indicesLastAxis = indicesRank.sub("${opName}_indices_last_axis", one)
        val q = sd.gather("${opName}_q", indicesShape, indicesLastAxis, 0)
        val batch = sd.constant("${opName}_batch_dims", batchDims)
        val indexedEnd = batch.add("${opName}_indexed_end", q)
        // indexedDims[k] = data.shape[b + k], k in [0, Q)
        val indexedDims = sd.gather("${opName}_indexed_dims", dataShape,
            sd.range("${opName}_indexed_axes", batch, indexedEnd, one, DataType.INT64), 0)
        // trailingDims = data.shape[b + Q:], the slice each index tuple selects (may be empty)
        val trailingDims = sd.gather("${opName}_trailing_dims", dataShape,
            sd.range("${opName}_trailing_axes", indexedEnd, dataRank, one, DataType.INT64), 0)

        // ONNX: coordinate k of an index tuple may be negative and then addresses
        // c + data.shape[b + k] (valid range [-dim, dim-1]). The native kernels never wrap
        // negatives, so wrap here: c' = c + (c < 0) * dim, with dims broadcast along the last axis.
        val isNegative = sd.castTo("${opName}_idx_negative",
            sd.lt("${opName}_idx_lt_zero", indices, 0.0), DataType.INT64)
        val wrapped = indices.add("${opName}_idx_wrapped",
            isNegative.mul("${opName}_idx_offset", indexedDims))

        // Row-major (C-order) strides over the indexed dims: stride[k] = prod(dims[k+1..Q-1]),
        // i.e. the exclusive reverse cumulative product. Linear offset = sum_k c'_k * stride[k].
        // The cumprod runs in DOUBLE (exact for any addressable size) and is cast back to INT64.
        val strides = sd.castTo("${opName}_strides",
            sd.cumprod("${opName}_strides_f64",
                sd.castTo("${opName}_indexed_dims_f64", indexedDims, DataType.DOUBLE), true, true, 0L),
            DataType.INT64)
        val localLinear = sd.sum("${opName}_local_linear",
            wrapped.mul("${opName}_idx_weighted", strides), -1L)

        // Size of the indexed block as a [1] vector: prod(dims) = stride[0] * dims[0].
        val firstAxis = intArrayOf(0)
        val indexedSize = sd.gather("${opName}_stride0", strides, firstAxis, 0)
            .mul("${opName}_indexed_size", sd.gather("${opName}_dim0", indexedDims, firstAxis, 0))

        val result = if (batchDims == 0L) {
            // data [d_0..d_{Q-1}, trailing...] -> [prod(d_0..d_{Q-1}), trailing...]; gathering the
            // linear offsets on axis 0 yields [indices.shape[:-1], trailing...], the GatherND output.
            val flatData = sd.reshape("${opName}_flat_data", data,
                sd.concat("${opName}_flat_data_shape", 0, indexedSize, trailingDims))
            sd.gather(outputNames[0], flatData, localLinear, 0)
        } else {
            // batch_dims b > 0: data.shape[:b] == indices.shape[:b]. Flatten the batch dims to B and
            // the indexed dims to P: data -> [B * P, trailing...], local offsets -> [B, M], and
            // offset batch row i by i * P.
            val batchSize = sd.prod("${opName}_batch_size", sd.gather("${opName}_batch_shape",
                dataShape, IntArray(batchDims.toInt()) { it }, 0), 0L)
            val batchSizeVec = sd.reshape("${opName}_batch_size_vec", batchSize, 1L)
            val minusOne = sd.reshape("${opName}_minus_one", sd.constant("${opName}_minus_one_scalar", -1L), 1L)
            val localPerBatch = sd.reshape("${opName}_local_per_batch", localLinear,
                sd.concat("${opName}_local_per_batch_shape", 0, batchSizeVec, minusOne))
            val batchOffset = sd.reshape("${opName}_batch_rows",
                sd.range("${opName}_batch_range", zero, batchSize, one, DataType.INT64), -1L, 1L)
                .mul("${opName}_batch_offset", indexedSize)
            val linear = localPerBatch.add("${opName}_linear", batchOffset)
            val flatData = sd.reshape("${opName}_flat_data", data,
                sd.concat("${opName}_flat_data_shape", 0,
                    batchSizeVec.mul("${opName}_flat_rows", indexedSize), trailingDims))
            val gathered = sd.gather("${opName}_gathered", flatData, linear, 0)
            // Output shape: [indices.shape[:-1], trailing...]
            val outerShape = sd.gather("${opName}_indices_outer_shape", indicesShape,
                sd.range("${opName}_indices_outer_axes", zero, indicesLastAxis, one, DataType.INT64), 0)
            sd.reshape(outputNames[0], gathered,
                sd.concat("${opName}_output_shape", 0, outerShape, trailingDims))
        }

        return mapOf(outputNames[0] to listOf(result))
    }
}
