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
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicQuantizeLinear as NativeDynamicQuantizeLinear
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * Implementation of ONNX DynamicQuantizeLinear operation backed by the native
 * {@code dynamic_quantize_linear} fused op (replaces 16 decomposed ops with 1).
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["DynamicQuantizeLinear"], frameworkName = "onnx")
class DynamicQuantizeLinear : PreImportHook {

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
        val x = sd.getVariable(op.inputsToOp[0])

        val outs = NativeDynamicQuantizeLinear(sd, x).outputVariables()
        val y = outs[0].rename(outputNames[0])
        val yScale = outs[1].rename(outputNames.getOrElse(1) { "${opName}_y_scale" })
        val yZeroPoint = outs[2].rename(outputNames.getOrElse(2) { "${opName}_y_zero_point" })

        return mapOf(
            outputNames[0] to listOf(y),
            outputNames.getOrElse(1) { "${opName}_y_scale" } to listOf(yScale),
            outputNames.getOrElse(2) { "${opName}_y_zero_point" } to listOf(yZeroPoint)
        )
    }
}
