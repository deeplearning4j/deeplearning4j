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
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.api.ops.impl.shape.Shape as ShapeOp
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * A port of constant_of_shape.py from onnx tensorflow for samediff:
 * https://github.com/onnx/onnx-tensorflow/blob/master/onnx_tf/handlers/backend/constant_of_shape.py
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [],opNames = ["ConstantOfShape"],frameworkName = "onnx")
class ConstantOfShape : PreImportHook  {


    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val outputVarName = outputNames[0]
        var outputVar: SDVariable? = null
        val inputShape = sd.getVariable(op.inputsToOp[0])

        // Fast path: ConstantOfShape(Shape(x), value) is semantically zeros_like/ones_like/full_like(x).
        // Emitting zerosLike/onesLike directly on `x` avoids reading a shape-control tensor
        // (InputRole::CONTROL on `create`), preventing DSP shapeControlValue segment splits and
        // GPU-to-host syncs across dynamic decoder blocks.
        val producerOp = sd.variables[inputShape.name()]?.outputOfOp?.let { sd.ops[it] }
        val shapeSourceVar = if (producerOp?.op is ShapeOp &&
            producerOp.inputsToOp != null && producerOp.inputsToOp.size == 1
        ) {
            sd.getVariable(producerOp.inputsToOp[0])
        } else {
            null
        }
        val srcDtype = shapeSourceVar?.dataType()
        val canUseLikeOp = shapeSourceVar != null && srcDtype != null &&
            (srcDtype.isFPType || srcDtype.isIntType || srcDtype == DataType.BOOL)

        if (canUseLikeOp) {
            val firstVal = attributes["value"] as? INDArray
            val targetDtype = firstVal?.dataType() ?: DataType.FLOAT
            val firstValue = firstVal?.getDouble(0) ?: 0.0
            outputVar = when {
                firstValue == 0.0 -> {
                    if (srcDtype == targetDtype) {
                        sd.zerosLike(outputVarName, shapeSourceVar!!)
                    } else {
                        sd.zerosLike("${outputVarName}_z", shapeSourceVar!!).castTo(outputVarName, targetDtype)
                    }
                }
                firstValue == 1.0 || targetDtype == DataType.BOOL -> {
                    if (srcDtype == targetDtype) {
                        sd.onesLike(outputVarName, shapeSourceVar!!)
                    } else {
                        sd.onesLike("${outputVarName}_o", shapeSourceVar!!).castTo(outputVarName, targetDtype)
                    }
                }
                else -> {
                    val zeros = if (srcDtype == targetDtype) {
                        sd.zerosLike("${outputVarName}_z", shapeSourceVar!!)
                    } else {
                        sd.zerosLike("${outputVarName}_z", shapeSourceVar!!).castTo("${outputVarName}_zc", targetDtype)
                    }
                    val scalarArr = if (targetDtype.isIntType && firstVal != null) {
                        Nd4j.scalar(targetDtype, firstVal.getLong(0))
                    } else {
                        Nd4j.scalar(targetDtype, firstValue)
                    }
                    zeros.add(outputVarName, sd.constant("${outputVarName}_fill_val", scalarArr))
                }
            }
            return mapOf(outputVar.name() to listOf(outputVar))
        }

        if(!attributes.containsKey("value")) {
            //zeros float 32 as according to onnx spec
            outputVar = sd.create(outputVarName,inputShape, DataType.FLOAT,"c",true)
        } else {
            val firstVal = attributes["value"] as INDArray
            val firstValue = firstVal.getDouble(0)
            if (firstValue == 0.0) {
                // Zero fill — just create with init=true (zeroed)
                outputVar = sd.create(outputVarName, inputShape, firstVal.dataType(), "c", true)
            } else {
                // Non-zero fill: create zeroed, then add the constant value.
                // Using add instead of assign avoids broadcast-view strides that
                // corrupt downstream ops like scatter_nd_update.
                outputVar = sd.create(inputShape, firstVal.dataType(), "c", true)
                outputVar = outputVar.add(sd.constant(firstValue)).castTo(outputVarName, firstVal.dataType())
            }
        }

        return mapOf(outputVar.name() to listOf(outputVar))
    }


}