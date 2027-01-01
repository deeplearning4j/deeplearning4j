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
 * ONNX HardSigmoid pre-import hook.
 *
 * ONNX HardSigmoid spec: y = max(0, min(1, alpha * x + beta)) with defaults alpha = 0.2, beta = 0.5.
 *
 * - Default (alpha == 0.2 && beta == 0.5): uses the fused native `hardsigmoid` op directly.
 * - Zero slope (alpha == 0.0, TVM PR #21411): preserves IEEE-754 nonfinite semantics where
 *   `0 * +-Inf = NaN` and `0 * NaN = NaN` via `where(isFinite(x), clip(beta, 0, 1), NaN)` so
 *   constant folding cannot turn nonfinite inputs into `clip(beta, 0, 1)`.
 * - Custom non-zero (alpha, beta): widens HALF/BFLOAT16 to FLOAT32 before `clip(alpha * x + beta, 0, 1)`
 *   and casts back to the input dtype.
 */
@PreHookRule(nodeNames = [], opNames = ["HardSigmoid"], frameworkName = "onnx")
class HardSigmoid : PreImportHook {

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
        val outName = outputNames[0]
        val x = sd.getVariable(op.inputsToOp[0])

        val alpha = (attributes["alpha"] as? Number)?.toDouble() ?: 0.2
        val beta = (attributes["beta"] as? Number)?.toDouble() ?: 0.5

        // Exact default parameters (match both float 0.2f and double 0.2 representations from ONNX protobuf).
        val isDefaultAlpha = kotlin.math.abs(alpha - 0.2) <= 1e-7
        val isDefaultBeta = kotlin.math.abs(beta - 0.5) <= 1e-7
        if (isDefaultAlpha && isDefaultBeta) {
            val out = sd.nn.hardSigmoid(outName, x)
            return mapOf(outName to listOf(out))
        }

        val inputType = x.dataType()
        val widen = inputType == DataType.FLOAT16 || inputType == DataType.BFLOAT16
        val workX = if (widen) sd.castTo("${opName}_f32", x, DataType.FLOAT) else x

        val computed: SDVariable = if (alpha == 0.0) {
            // TVM PR #21411: preserve NaN for NaN and +-Inf inputs when slope is zero.
            val clampedBeta = if (beta.isNaN()) Double.NaN else minOf(1.0, maxOf(0.0, beta))
            val isFin = sd.math.isFinite("${opName}_isfinite", workX)
            val zeros = sd.zerosLike("${opName}_zeros", workX)
            val finiteVal = sd.math.add("${opName}_beta_val", zeros, clampedBeta)
            val nanVal = sd.math.add("${opName}_nan_val", zeros, Double.NaN)
            if (widen) {
                sd.where("${opName}_zero_slope_f32", finiteVal, nanVal, isFin)
            } else {
                sd.where(outName, finiteVal, nanVal, isFin)
            }
        } else {
            val scaled = sd.math.mul("${opName}_scaled", workX, alpha)
            val shifted = sd.math.add("${opName}_shifted", scaled, beta)
            val clamped = sd.math.clipByValue("${opName}_clip_raw", shifted, 0.0, 1.0)
            val isNan = sd.math.isNaN("${opName}_isnan", shifted)
            if (widen) {
                sd.where("${opName}_clip_f32", shifted, clamped, isNan)
            } else {
                sd.where(outName, shifted, clamped, isNan)
            }
        }

        val finalOutput = if (widen) {
            sd.castTo(outName, computed, inputType)
        } else {
            computed
        }

        return mapOf(outName to listOf(finalOutput))
    }
}
