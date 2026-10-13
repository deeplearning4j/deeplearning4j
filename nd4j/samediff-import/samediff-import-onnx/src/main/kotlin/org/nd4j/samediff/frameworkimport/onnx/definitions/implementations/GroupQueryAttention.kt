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
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of Microsoft ONNX GroupQueryAttention (GQA) operation.
 *
 * GroupQueryAttention is an efficient variant of multi-head attention where
 * key-value heads are shared across multiple query heads. This is used in
 * models like LLaMA 2, Mistral, etc.
 *
 * Reference: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#GroupQueryAttention
 *
 * Inputs:
 * - query: Query tensor [batch, seq_len, num_heads * head_dim]
 * - key: Key tensor [batch, kv_seq_len, num_kv_heads * head_dim]
 * - value: Value tensor [batch, kv_seq_len, num_kv_heads * head_dim]
 * - past_key: Optional cached key [batch, num_kv_heads, past_seq, head_dim]
 * - past_value: Optional cached value [batch, num_kv_heads, past_seq, head_dim]
 * - seqlens_k: Sequence lengths for key (not forwarded, see below)
 * - total_sequence_length: Total sequence length (not forwarded, see below)
 * - cos_cache / sin_cache: Rotary caches, read only when do_rotary = 1
 *
 * Attributes:
 * - num_heads: Number of query heads
 * - kv_num_heads: Number of key-value heads; the op derives it from the key width
 * - scale: Optional scaling factor (0 = 1/sqrt(head_dim))
 *
 * GQA is always causal: query i of the current chunk sees the past plus the current
 * positions up to its own. It imports as causal onnx_multi_head_attention over
 * past ++ current, which is ORT's result whenever no sequence is padded
 * (seqlens_k = past length + current length - 1), so seqlens_k and
 * total_sequence_length are not forwarded. Fixed-capacity padded caches need the
 * cache_position form of the op instead; samediff-vlm rewrites imported decoders to it.
 *
 * Features the op does not implement fail the import rather than being dropped:
 * packed QKV, do_rotary, local_window_size, softcap, smooth_softmax, qk_output, and the
 * inputs after sin_cache (position_ids, attention_bias, head_sink).
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["GroupQueryAttention"], frameworkName = "onnx")
class GroupQueryAttention : PreImportHook {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        rejectUnsupportedFeatures(op, attributes, outputNames)

        val query = sd.getVariable(op.inputsToOp[0])
        val key = sd.getVariable(op.inputsToOp[1])
        val value = sd.getVariable(op.inputsToOp[2])

        // Optional inputs — ONNX often uses empty strings for missing optionals
        val pastKeyInput = op.inputsToOp.getOrNull(3)
        val hasPastKey = !pastKeyInput.isNullOrEmpty()
        val pastKey = if (hasPastKey) sd.getVariable(pastKeyInput) else null

        val pastValueInput = op.inputsToOp.getOrNull(4)
        val hasPastValue = !pastValueInput.isNullOrEmpty()
        val pastValue = if (hasPastValue) sd.getVariable(pastValueInput) else null

        if (hasPastKey != hasPastValue) {
            throw IllegalArgumentException("GroupQueryAttention ${op.name}: past_key and past_value " +
                    "must be given together, got past_key='${pastKeyInput.orEmpty()}' past_value='${pastValueInput.orEmpty()}'")
        }

        // Get attributes
        val numHeads = (attributes.getOrDefault("num_heads", 1) as Number).toInt()
        val scaleAttr = attributes["scale"]
        val scale = (scaleAttr as? Number)?.toDouble() ?: 0.0

        // Determine number of requested outputs. The op writes present K/V with or
        // without a past, so every named present output is produced.
        val hasPresentKeyOut = !outputNames.getOrNull(1).isNullOrEmpty()
        val hasPresentValueOut = !outputNames.getOrNull(2).isNullOrEmpty()
        val requestedOutputs = when {
            hasPresentValueOut -> 3
            hasPresentKeyOut -> 2
            else -> 1
        }

        // Use the native onnx_multi_head_attention op which handles GQA natively.
        // Q is [batch, seq, numHeads * headDim], K/V are [batch, seq, kvNumHeads * headDim].
        // The C++ op derives numKvHeads = kvHidden / headDim and dispatches to
        // fusedGQADecodeCuda for GQA decode (seqQ=1), eliminating repeat_kv expansion.
        // Its causal mask is aligned to the end of past ++ current, as GQA's is.
        val outputs = OnnxMultiHeadAttention(
            sd, query, key, value,
            null, pastKey, pastValue,
            numHeads, scale, true, requestedOutputs
        ).outputVariables()

        // Rename outputs to match expected names
        outputs[0].rename(outputNames[0])
        val results = mutableMapOf(outputNames[0] to listOf(outputs[0]))

        // Output present key/value for caching if requested
        // The C++ op outputs present K/V in BHSD [batch, numKvHeads, totalSeq, headDim]
        if (hasPresentKeyOut && outputs.size > 1) {
            outputs[1].rename(outputNames[1])
            results[outputNames[1]] = listOf(outputs[1])
        }
        if (hasPresentValueOut && outputs.size > 2) {
            outputs[2].rename(outputNames[2])
            results[outputNames[2]] = listOf(outputs[2])
        }

        return results
    }

    private fun rejectUnsupportedFeatures(op: SameDiffOp, attributes: Map<String, Any>, outputNames: List<String>) {
        val inputs = op.inputsToOp
        if (inputs.size < 3 || inputs[1].isNullOrEmpty() || inputs[2].isNullOrEmpty()) {
            unsupported(op, "packed QKV (no separate key and value inputs)")
        }
        val doRotary = (attributes.getOrDefault("do_rotary", 0L) as Number).toLong()
        if (doRotary != 0L) {
            unsupported(op, "do_rotary=$doRotary (rotary embedding inside the op)")
        }
        val localWindowSize = (attributes.getOrDefault("local_window_size", -1L) as Number).toLong()
        if (localWindowSize != -1L) {
            unsupported(op, "local_window_size=$localWindowSize (sliding-window attention)")
        }
        val softcap = (attributes.getOrDefault("softcap", 0.0) as Number).toDouble()
        if (softcap != 0.0) {
            unsupported(op, "softcap=$softcap")
        }
        val smoothSoftmax = (attributes.getOrDefault("smooth_softmax", 0L) as Number).toLong()
        if (smoothSoftmax == 1L) {
            unsupported(op, "smooth_softmax=1")
        }
        val qkOutput = (attributes.getOrDefault("qk_output", 0L) as Number).toLong()
        if (qkOutput != 0L || outputNames.drop(3).any { it.isNotEmpty() }) {
            unsupported(op, "qk_output=$qkOutput (attention-score output)")
        }
        val extraInputs = inputs.drop(9).filter { !it.isNullOrEmpty() }
        if (extraInputs.isNotEmpty()) {
            unsupported(op, "position_ids, attention_bias or head_sink inputs $extraInputs")
        }
    }

    private fun unsupported(op: SameDiffOp, feature: String): Nothing =
        throw IllegalArgumentException("GroupQueryAttention ${op.name}: $feature is not supported " +
                "by onnx_multi_head_attention; importing it would silently change the attention result")
}
