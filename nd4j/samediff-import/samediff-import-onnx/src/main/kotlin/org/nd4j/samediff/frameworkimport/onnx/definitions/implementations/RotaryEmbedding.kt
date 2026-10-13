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
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxDeclaredShapes
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Imports RotaryEmbedding, both the com.microsoft contrib op and ai.onnx RotaryEmbedding-23, onto
 * fused_rope with cos/sin rows gathered by position.
 *
 * com.microsoft (https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#RotaryEmbedding):
 * - inputs: input [B,S,hidden] or [B,N,S,H]; position_ids, either one start position p0 (scalar
 *   or 1 element, giving positions p0..p0+S-1) or [B,S]; cos_cache and sin_cache [maxPos, w].
 * - the head size is 2w unless rotary_embedding_dim is set. Then it is hidden/num_heads, and the
 *   caches must be rotary_embedding_dim/2 wide, because onnxruntime reads position p at the flat
 *   offset p*rotary_embedding_dim/2.
 * - scale is accepted and unused, as in onnxruntime.
 *
 * ai.onnx RotaryEmbedding-23 (https://onnx.ai/onnx/operators/onnx__RotaryEmbedding.html):
 * - inputs: X [B,N,S,H] or [B,S,hidden] (num_heads required); cos_cache and sin_cache, which are
 *   [maxPos, w] when position_ids [B,S] is given and [B,S,w] when it is not. Only their first
 *   rotary_embedding_dim/2 columns are used.
 *
 * Both rotate the first rotary_embedding_dim channels of every head (the whole head when it is
 * 0), as halves or, with interleaved=1, as adjacent pairs, and pass the other channels through.
 * fused_rope takes [B,S,heads,H]: 3D input is split into heads, and 4D input is viewed as
 * [B*N,S,1,H] for a start position, or as [B,N*S,1,H] with the cos/sin rows repeated per head.
 *
 * Ranks come from the variable itself or, for an intermediate, from the shape the graph declares
 * for it ([OnnxDeclaredShapes]). A contract the lowering cannot honour is rejected at import; a
 * rank the import has to assume is checked when the graph runs.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["RotaryEmbedding"], frameworkName = "onnx")
class RotaryEmbedding : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val inputs = op.inputsToOp
        val input = sd.getVariable(inputs[0])
        // Position ids are integers and caches are not, which tells the two input orders apart.
        val microsoft = sd.getVariable(inputs[1]).dataType().isIntType
        fun unsupported(reason: String): Nothing = throw IllegalArgumentException(
                "RotaryEmbedding ${op.name} (${if (microsoft) "com.microsoft" else "ai.onnx"}): $reason")

        val positionIds: SDVariable?
        val cosCache: SDVariable
        val sinCache: SDVariable
        if (microsoft) {
            positionIds = sd.getVariable(inputs[1])
            cosCache = sd.getVariable(inputs[2])
            sinCache = sd.getVariable(inputs[3])
        } else {
            cosCache = sd.getVariable(inputs[1])
            sinCache = sd.getVariable(inputs[2])
            positionIds = inputs.getOrNull(3)?.takeIf { it.isNotEmpty() }?.let { sd.getVariable(it) }
        }

        fun attr(name: String) = (attributes[name] as? Number)?.toLong() ?: 0L
        val interleaved = attr("interleaved") == 1L
        val numHeads = attr("num_heads")
        val rotaryDim = attr("rotary_embedding_dim")
        if (attr("is_packed_batching") == 1L) unsupported("is_packed_batching=1 is not supported")
        if (rotaryDim < 0 || rotaryDim % 2 != 0L) unsupported("rotary_embedding_dim=$rotaryDim must be even")
        if (microsoft && rotaryDim > 0 && numHeads <= 0) unsupported("rotary_embedding_dim=$rotaryDim needs num_heads")

        val inputShape = knownShape(input)
        val cosShape = knownShape(cosCache)
        val sinShape = knownShape(sinCache)
        val pidShape = positionIds?.let { knownShape(it) }
        // Undeclared, com.microsoft input is taken as [B,S,hidden], and ai.onnx input as [B,N,S,H]
        // unless it carries num_heads, which only 3D input needs.
        val rank = inputShape?.size ?: if (microsoft || numHeads > 0) 3 else 4
        if (rank != 3 && rank != 4) unsupported("input must be 3D or 4D, got shape ${inputShape.contentToString()}")
        if (!microsoft && rank == 3 && numHeads <= 0) unsupported("3D input needs num_heads")

        val cacheRank = if (microsoft || positionIds != null) 2 else 3
        for ((name, shape) in listOf("cos_cache" to cosShape, "sin_cache" to sinShape)) {
            if (shape != null && shape.size != cacheRank) {
                unsupported("$name must be ${cacheRank}D here, got shape ${shape.contentToString()}")
            }
        }
        val width = known(cosShape, cacheRank - 1)
        val sinWidth = known(sinShape, cacheRank - 1)
        if (width != null && sinWidth != null && width != sinWidth) {
            unsupported("cos_cache is $width wide but sin_cache is $sinWidth wide")
        }
        // com.microsoft takes one start position (scalar or 1 element) or [B,S]; ai.onnx takes [B,S].
        val startPosition = microsoft && pidShape != null && pidShape.size < 2
        if (pidShape != null && pidShape.size != 2 && !(startPosition && (known(pidShape, 0) ?: 1L) == 1L)) {
            unsupported("position_ids must be ${if (microsoft) "one start position or " else ""}[batch, sequence], " +
                    "got shape ${pidShape.contentToString()}")
        }

        val hidden = if (rank == 3) known(inputShape, 2) else null
        // Channels per head, where the import can tell. Without rotary_embedding_dim, com.microsoft
        // defines the head by the cache: twice its width.
        val head: Long? = when {
            microsoft && rotaryDim == 0L -> width?.times(2)
            rank == 4 -> known(inputShape, 3)
            else -> hidden?.let {
                if (it % numHeads != 0L) unsupported("hidden size $it is not a multiple of num_heads=$numHeads")
                it / numHeads
            }
        }
        if (rotaryDim > 0 && head != null && rotaryDim > head) {
            unsupported("rotary_embedding_dim=$rotaryDim exceeds the head size $head")
        }
        val rotated = if (rotaryDim > 0) rotaryDim else head
        if (rotated != null && rotated % 2 != 0L) unsupported("cannot rotate an odd number ($rotated) of channels")
        if (microsoft) {
            // onnxruntime walks the input in heads of exactly `head` channels.
            if (rank == 3 && rotaryDim == 0L && hidden != null && head != null &&
                    (hidden % head != 0L || (numHeads > 0 && numHeads * head != hidden))) {
                unsupported("hidden size $hidden is not ${if (numHeads > 0) "num_heads=$numHeads" else "a whole number of"} " +
                        "heads of $head channels (twice the cache width)")
            }
            val n = if (rank == 4) known(inputShape, 1) else null
            val h = if (rank == 4) known(inputShape, 3) else null
            if (rotaryDim == 0L && h != null && head != null && h != head) {
                unsupported("[B,N,S,H] input has H=$h but heads of $head channels (twice the cache width)")
            }
            if (numHeads > 0 && n != null && numHeads != n) unsupported("[B,N,S,H] input has N=$n but num_heads=$numHeads")
            if (rotaryDim > 0 && width != rotaryDim / 2) {
                unsupported("the cache is ${width?.let { "$it wide" } ?: "of unknown width"} but rotary_embedding_dim=$rotaryDim; " +
                        "onnxruntime reads position p at the flat offset p*${rotaryDim / 2}, which is row p only " +
                        "for a ${rotaryDim / 2}-wide cache")
            }
        } else if (rotated != null && width != null && width < rotated / 2) {
            unsupported("the cache is $width wide, narrower than the ${rotated / 2} columns that rotate $rotated channels")
        }

        fun scalar(value: Long) = sd.constant(Nd4j.scalar(value))
        // The value in the shape given by dims. When the graph runs it insists that the value has exactly
        // as many elements, which a reshape alone would not: it spreads a single element over any shape.
        // Two copies of the value fill twice the shape only when the value has exactly its elements.
        fun insist(guard: String, value: SDVariable, vararg dims: SDVariable): SDVariable {
            val copies = sd.reshape(sd.generateNewVarName("${op.name}/$guard", 0), sd.concat(0, value, value),
                    sd.stack(0, scalar(2), *dims))
            return sd.gather(copies, scalar(0), 0)
        }
        // Without a declared rank, the graph insists on the assumed one.
        val inputShapeVar = if (inputShape != null) sd.shape(input) else
            insist("expects_rank_$rank", sd.shape(input), scalar(rank.toLong()))
        fun sizeOf(axis: Int) = sd.gather(inputShapeVar, scalar(axis.toLong()), 0)
        val seqAxis = if (rank == 4) 2 else 1

        var cos = cosCache
        var sin = sinCache
        if (positionIds != null) {
            val ids = when {
                startPosition -> {
                    // Positions p0 .. p0+S-1, shared by every batch row. Nothing declares how many
                    // elements a 1D start position has, so the graph insists on one.
                    val start = if (pidShape!!.size == 1 && known(pidShape, 0) == null)
                        insist("expects_one_start_position", positionIds, scalar(1))
                    else positionIds
                    sd.math.add(sd.range(scalar(0), sizeOf(seqAxis), scalar(1), DataType.INT64), start)
                }
                // Nothing declares their rank, so the graph insists on one per token, read as [B,S].
                pidShape == null -> insist("expects_one_position_per_token", positionIds, sizeOf(0), sizeOf(seqAxis))
                else -> positionIds
            }
            cos = sd.gather(cosCache, ids, 0)
            sin = sd.gather(sinCache, ids, 0)
        }
        if (!microsoft && rotated != null && width != rotated / 2) {
            // Only the first rotated/2 columns take part; slicing to them also fails a narrower cache at run time.
            val half = (rotated / 2).toInt()
            cos = sd.slice(cos, intArrayOf(0, 0, 0), -1, -1, half)
            sin = sd.slice(sin, intArrayOf(0, 0, 0), -1, -1, half)
        }
        if (rank == 4 && !startPosition) {
            // [B,N,S,H] is viewed as [B,N*S,1,H], so every head needs its own copy of the [B,S] rows.
            val reps = sd.stack(0, scalar(1), sizeOf(1), scalar(1))
            cos = sd.tile(cos, reps)
            sin = sd.tile(sin, reps)
        }

        fun headVar() = when {
            head != null -> scalar(head)
            rank == 4 -> sizeOf(3)
            else -> sd.math.mul(sd.sizeAt(cosCache, -1), scalar(2))
        }
        val target = when {
            rank == 3 && microsoft && rotaryDim == 0L -> sd.stack(0, sizeOf(0), sizeOf(1), scalar(-1), headVar())
            rank == 3 -> sd.stack(0, sizeOf(0), sizeOf(1), scalar(numHeads), scalar(-1))
            startPosition -> sd.stack(0, scalar(-1), sizeOf(2), scalar(1), headVar())
            else -> sd.stack(0, sizeOf(0), scalar(-1), scalar(1), headVar())
        }
        val heads = sd.reshape(input, target)

        // Whatever the constant names suggest, fused_rope type 1 rotates adjacent pairs and type 0 the two halves.
        val ropeType = if (interleaved) FusedRoPE.ROPE_TYPE_NEOX else FusedRoPE.ROPE_TYPE_STANDARD
        // fused_rope rotates every channel it is given, so channels past rotary_embedding_dim bypass it.
        val roped = if (rotaryDim == 0L || rotaryDim == head) {
            FusedRoPE(sd, heads, cos, sin, ropeType).outputVariable()
        } else {
            val split = rotaryDim.toInt()
            val rotatedPart = FusedRoPE(sd, sd.slice(heads, intArrayOf(0, 0, 0, 0), -1, -1, -1, split),
                    cos, sin, ropeType).outputVariable()
            sd.concat(3, rotatedPart, sd.slice(heads, intArrayOf(0, 0, 0, split), -1, -1, -1, -1))
        }

        val result = sd.reshape(roped, inputShapeVar)
        result.rename(outputNames[0])
        return mapOf(outputNames[0] to listOf(result))
    }

    /** The variable's own shape, or the shape the graph declares for it; -1 marks an unknown dimension. */
    private fun knownShape(variable: SDVariable): LongArray? {
        OnnxDeclaredShapes.of(variable.name())?.let { return it }
        val shape = variable.shape ?: return null
        // A placeholder declared without a shape reports an empty one, which says nothing about its rank.
        return if (shape.isEmpty() && variable.variableType == VariableType.PLACEHOLDER) null else shape
    }

    private fun known(shape: LongArray?, axis: Int): Long? = shape?.getOrNull(axis)?.takeIf { it > 0 }
}
