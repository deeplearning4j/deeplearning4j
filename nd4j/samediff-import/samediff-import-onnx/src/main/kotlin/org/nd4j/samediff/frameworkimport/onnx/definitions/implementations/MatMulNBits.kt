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
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX MatMulNBits operation.
 *
 * Reference: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#MatMulNBits
 *
 * B layout: [N, n_blocks_per_col, blob_size] uint8, where n_blocks_per_col = ceil(K / block_size)
 * and blob_size = block_size * bits / 8. For 4-bit weights, each uint8 packs two consecutive K values
 * (lower nibble = even index, upper nibble = odd index) with default zero point 8.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["MatMulNBits"], frameworkName = "onnx")
class MatMulNBits : PreImportHook {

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

        val a = sd.getVariable(op.inputsToOp[0])
        val bPacked = sd.getVariable(op.inputsToOp[1])
        val scales = sd.getVariable(op.inputsToOp[2])
        val zeroPoints = if (op.inputsToOp.size > 3 && op.inputsToOp[3].isNotEmpty()) sd.getVariable(op.inputsToOp[3]) else null
        val bias = if (op.inputsToOp.size > 5 && op.inputsToOp[5].isNotEmpty()) sd.getVariable(op.inputsToOp[5]) else null

        val k = (attributes.getOrDefault("K", 0) as Number).toLong()
        val n = (attributes.getOrDefault("N", 0) as Number).toLong()
        val bits = (attributes.getOrDefault("bits", 4) as Number).toInt()
        val blockSize = (attributes.getOrDefault("block_size", 32) as Number).toLong()
        val nBlocks = (k + blockSize - 1L) / blockSize
        val paddedK = nBlocks * blockSize
        val computeDtype = if (a.dataType().isFPType) a.dataType() else DataType.FLOAT

        val unpacked: SDVariable = if (bits == 4) {
            // bPacked: [N, nBlocks, blockSize/2] uint8 -> interleave lower/upper nibbles into [N, nBlocks, blockSize]
            val bFloat = bPacked.castTo(DataType.FLOAT)
            val lowerNibble = sd.math.floorMod("${opName}_lo", bFloat, sd.constant(16.0f))
            val upperNibble = sd.math.floor("${opName}_hi", sd.math.div(bFloat, sd.constant(16.0f)))
            val interleaved = sd.stack("${opName}_interleave", -1, lowerNibble, upperNibble)
            sd.reshape("${opName}_unpacked", interleaved, n, nBlocks, blockSize)
        } else if (bits == 8) {
            sd.reshape("${opName}_unpacked", bPacked.castTo(DataType.FLOAT), n, nBlocks, blockSize)
        } else {
            throw UnsupportedOperationException("MatMulNBits ($opName): unsupported bits=$bits (supported: 4, 8)")
        }

        val zpBlock: SDVariable = if (zeroPoints == null) {
            val defaultZp = (1 shl (bits - 1)).toFloat()
            sd.constant(defaultZp)
        } else if (bits == 4 && zeroPoints.dataType() == DataType.UINT8) {
            // Packed 4-bit zero points: [N, ceil(nBlocks / 2)] -> unpack and slice to [N, nBlocks, 1]
            val zpFloat = zeroPoints.castTo(DataType.FLOAT)
            val zpLo = sd.math.floorMod("${opName}_zplo", zpFloat, sd.constant(16.0f))
            val zpHi = sd.math.floor("${opName}_zphi", sd.math.div(zpFloat, sd.constant(16.0f)))
            val zpInterleaved = sd.stack("${opName}_zpstack", -1, zpLo, zpHi)
            val zpFlat = sd.reshape("${opName}_zpflat", zpInterleaved, n, -1)
            val zpSliced = if (nBlocks % 2L == 1L) {
                sd.slice("${opName}_zpslice", zpFlat, intArrayOf(0, 0), n.toInt(), nBlocks.toInt())
            } else {
                zpFlat
            }
            sd.reshape("${opName}_zpblock", zpSliced, n, nBlocks, 1)
        } else {
            sd.reshape("${opName}_zpblock", zeroPoints.castTo(DataType.FLOAT), n, nBlocks, 1)
        }

        val scalesBlock = sd.reshape("${opName}_scales", scales.castTo(DataType.FLOAT), n, nBlocks, 1)
        val deqBlocks = sd.math.mul("${opName}_deq", sd.math.sub("${opName}_shifted", unpacked, zpBlock), scalesBlock)
        var bNK = sd.reshape("${opName}_bnk", deqBlocks, n, paddedK)
        if (paddedK > k) {
            bNK = sd.slice("${opName}_bkslice", bNK, intArrayOf(0, 0), n.toInt(), k.toInt())
        }
        var bKN = sd.transpose("${opName}_bkn", bNK)
        if (bKN.dataType() != computeDtype) {
            bKN = bKN.castTo(computeDtype)
        }

        var result = sd.mmul("${opName}_mmul", a, bKN)
        if (bias != null) {
            val biasCast = if (bias.dataType() != result.dataType()) bias.castTo(result.dataType()) else bias
            result = sd.math.add("${opName}_bias", result, biasCast)
        }
        val finalOut = sd.updateVariableNameAndReference(result, outputNames[0])
        return mapOf(outputNames[0] to listOf(finalOut))
    }
}
