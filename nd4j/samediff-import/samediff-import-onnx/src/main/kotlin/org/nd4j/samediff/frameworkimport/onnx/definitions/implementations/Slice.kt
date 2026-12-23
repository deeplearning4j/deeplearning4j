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


import onnx.Onnx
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
import java.nio.ByteOrder

@PreHookRule(nodeNames = [], opNames = ["Slice"], frameworkName = "onnx")
class Slice : PreImportHook {

    private fun extractStaticLongs(
        sd: SameDiff,
        dynamicVariables: Map<String, GeneratedMessageV3>,
        varName: String
    ): LongArray? {
        val existingArr = sd.getVariable(varName)?.getArr()
        if (existingArr != null && existingArr.length() > 0L) {
            val n = existingArr.length().toInt()
            val flat = existingArr.reshape(-1)
            return LongArray(n) { i -> flat.getLong(i.toLong()) }
        }
        val tensor = dynamicVariables[varName] as? Onnx.TensorProto ?: return null
        if (tensor.int64DataCount > 0) {
            return LongArray(tensor.int64DataCount) { i -> tensor.getInt64Data(i) }
        }
        if (tensor.int32DataCount > 0) {
            return LongArray(tensor.int32DataCount) { i -> tensor.getInt32Data(i).toLong() }
        }
        if (tensor.rawData != null && tensor.rawData.size() > 0) {
            val buf = tensor.rawData.asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN)
            return when (tensor.dataType) {
                Onnx.TensorProto.DataType.INT64.number -> {
                    val lb = buf.asLongBuffer()
                    LongArray(lb.remaining()) { lb.get() }
                }
                Onnx.TensorProto.DataType.INT32.number -> {
                    val ib = buf.asIntBuffer()
                    LongArray(ib.remaining()) { ib.get().toLong() }
                }
                else -> null
            }
        }
        return null
    }

    private fun ensure1dInt64(sd: SameDiff, suffix: String, variable: SDVariable, staticVals: LongArray?): SDVariable {
        if (staticVals != null) {
            return sd.constant(suffix, Nd4j.createFromArray(*staticVals))
        }
        var v = variable
        val shape = v.shape
        if (shape == null || shape.size != 1) {
            v = v.reshape(-1)
        }
        if (v.dataType() != DataType.INT64) {
            v = v.castTo(DataType.INT64)
        }
        return v
    }

    private fun buildMaskedAxisVector(
        sd: SameDiff,
        name: String,
        axesList: List<Int>,
        numSpec: Int,
        defaultVal: Long,
        dyn1d: SDVariable,
        staticVals: LongArray?
    ): SDVariable? {
        if (staticVals != null && staticVals.size == axesList.size) {
            val full = LongArray(numSpec) { defaultVal }
            for (i in axesList.indices) {
                full[axesList[i]] = staticVals[i]
            }
            return sd.constant(name, Nd4j.createFromArray(*full))
        }
        if (axesList.size == 1) {
            val axis = axesList[0]
            return if (axis == 0) {
                dyn1d
            } else {
                val prefix = sd.constant("${name}_pre", Nd4j.createFromArray(*LongArray(axis) { defaultVal }))
                sd.concat(name, 0, prefix, dyn1d)
            }
        }
        return null
    }

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {

        val inputVariable = sd.getVariable(op.inputsToOp[0])

        val startsName = op.inputsToOp[1]
        val endsName = op.inputsToOp[2]
        val startsStatic = extractStaticLongs(sd, dynamicVariables, startsName)
        val endsStatic = extractStaticLongs(sd, dynamicVariables, endsName)

        val hasAxes = op.inputsToOp.size >= 4 && op.inputsToOp[3] != null && op.inputsToOp[3].isNotEmpty()
        val hasSteps = op.inputsToOp.size >= 5 && op.inputsToOp[4] != null && op.inputsToOp[4].isNotEmpty()
        val stepsName = if (hasSteps) op.inputsToOp[4] else null
        val stepsStatic: LongArray? = if (hasSteps && stepsName != null) {
            extractStaticLongs(sd, dynamicVariables, stepsName)
        } else if (startsStatic != null) {
            LongArray(startsStatic.size) { 1L }
        } else if (endsStatic != null) {
            LongArray(endsStatic.size) { 1L }
        } else {
            null
        }

        if (!hasAxes) {
            if (startsStatic != null && endsStatic != null && stepsStatic != null &&
                startsStatic.isNotEmpty() && startsStatic.size == endsStatic.size &&
                startsStatic.size == stepsStatic.size
            ) {
                val result = sd.stridedSlice(
                    outputNames[0],
                    inputVariable,
                    startsStatic,
                    endsStatic,
                    stepsStatic,
                    0, 0, 0, 0, 0
                )
                return mapOf(outputNames[0] to listOf(result))
            }
            val starts = ensure1dInt64(sd, "${op.name}_starts", sd.getVariable(startsName), startsStatic)
            val ends = ensure1dInt64(sd, "${op.name}_ends", sd.getVariable(endsName), endsStatic)
            val steps = if (hasSteps && stepsName != null) {
                ensure1dInt64(sd, "${op.name}_steps", sd.getVariable(stepsName), stepsStatic)
            } else if (stepsStatic != null) {
                sd.constant("${op.name}_steps", Nd4j.createFromArray(*stepsStatic))
            } else {
                sd.onesLike(starts).castTo(DataType.INT64)
            }
            val result = sd.stridedSlice(
                outputNames[0],
                inputVariable,
                starts,
                ends,
                steps,
                0, 0, 0, 0, 0
            )
            return mapOf(outputNames[0] to listOf(result))
        }

        val axesName = op.inputsToOp[3]
        val axesStatic = extractStaticLongs(sd, dynamicVariables, axesName)
        if (axesStatic != null && axesStatic.isNotEmpty()) {
            val axesList = axesStatic.map { it.toInt() }
            val distinctCount = axesList.toSet().size

            // Fast path 1: distinct non-negative static axes -> direct strided_slice with beginMask/endMask
            // (trailing axes beyond maxAxis are auto-expanded as full slices via strided_slice's trailing ellipsis).
            if (distinctCount == axesList.size && axesList.all { it in 0..15 }) {
                val maxAxis = axesList.maxOrNull()!!
                val numSpec = maxAxis + 1
                var mask = 0
                val axisSet = axesList.toSet()
                for (d in 0 until numSpec) {
                    if (d !in axisSet) {
                        mask = mask or (1 shl d)
                    }
                }
                val effStepsStatic = if (hasSteps) stepsStatic else LongArray(axesList.size) { 1L }

                // Wave 69: When starts, ends, and steps are all static constants, emit the 1-input
                // iArgs form of strided_slice so DSP treats it as an argument-shaped capturable view
                // (argumentShapedSlice=true, runtimeSlice=false) instead of splitting segments and
                // materializing 3-6 helper constant tensors per Slice node.
                if (startsStatic != null && endsStatic != null && effStepsStatic != null &&
                    startsStatic.size == axesList.size && endsStatic.size == axesList.size &&
                    effStepsStatic.size == axesList.size
                ) {
                    val fullStartsArr = LongArray(numSpec) { 0L }
                    val fullEndsArr = LongArray(numSpec) { 0L }
                    val fullStepsArr = LongArray(numSpec) { 1L }
                    for (i in axesList.indices) {
                        fullStartsArr[axesList[i]] = startsStatic[i]
                        fullEndsArr[axesList[i]] = endsStatic[i]
                        fullStepsArr[axesList[i]] = effStepsStatic[i]
                    }
                    val result = sd.stridedSlice(
                        outputNames[0],
                        inputVariable,
                        fullStartsArr,
                        fullEndsArr,
                        fullStepsArr,
                        mask, mask, 0, 0, 0
                    )
                    return mapOf(outputNames[0] to listOf(result))
                }

                val starts1d = ensure1dInt64(sd, "${op.name}_starts1d", sd.getVariable(startsName), startsStatic)
                val ends1d = ensure1dInt64(sd, "${op.name}_ends1d", sd.getVariable(endsName), endsStatic)
                val steps1d = if (hasSteps && stepsName != null) {
                    ensure1dInt64(sd, "${op.name}_steps1d", sd.getVariable(stepsName), stepsStatic)
                } else {
                    sd.constant("${op.name}_steps1d", Nd4j.createFromArray(*LongArray(axesList.size) { 1L }))
                }

                val fullStarts = buildMaskedAxisVector(sd, "${op.name}_s", axesList, numSpec, 0L, starts1d, startsStatic)
                val fullEnds = buildMaskedAxisVector(sd, "${op.name}_e", axesList, numSpec, 0L, ends1d, endsStatic)
                val fullSteps = buildMaskedAxisVector(sd, "${op.name}_st", axesList, numSpec, 1L, steps1d, effStepsStatic)
                if (fullStarts != null && fullEnds != null && fullSteps != null) {
                    val result = sd.stridedSlice(
                        outputNames[0],
                        inputVariable,
                        fullStarts,
                        fullEnds,
                        fullSteps,
                        mask, mask, 0, 0, 0
                    )
                    return mapOf(outputNames[0] to listOf(result))
                }
            }

            // Fast path 2: single last-axis slice (axes = [-1]) -> leading ellipsisMask = 1.
            if (axesList.size == 1 && axesList[0] == -1) {
                if (startsStatic != null && startsStatic.size == 1 &&
                    endsStatic != null && endsStatic.size == 1 &&
                    (!hasSteps || (stepsStatic != null && stepsStatic.size == 1))
                ) {
                    val stepVal = if (!hasSteps) 1L else stepsStatic!![0]
                    val result = sd.stridedSlice(
                        outputNames[0],
                        inputVariable,
                        longArrayOf(0L, startsStatic[0]),
                        longArrayOf(0L, endsStatic[0]),
                        longArrayOf(1L, stepVal),
                        0, 0, 1, 0, 0
                    )
                    return mapOf(outputNames[0] to listOf(result))
                }
                val starts1d = ensure1dInt64(sd, "${op.name}_starts1d", sd.getVariable(startsName), startsStatic)
                val ends1d = ensure1dInt64(sd, "${op.name}_ends1d", sd.getVariable(endsName), endsStatic)
                val fullStarts = if (startsStatic != null && startsStatic.size == 1) {
                    sd.constant("${op.name}_s", Nd4j.createFromArray(0L, startsStatic[0]))
                } else {
                    sd.concat("${op.name}_s", 0, sd.constant("${op.name}_s0", Nd4j.createFromArray(0L)), starts1d)
                }
                val fullEnds = if (endsStatic != null && endsStatic.size == 1) {
                    sd.constant("${op.name}_e", Nd4j.createFromArray(0L, endsStatic[0]))
                } else {
                    sd.concat("${op.name}_e", 0, sd.constant("${op.name}_e0", Nd4j.createFromArray(0L)), ends1d)
                }
                val fullSteps = if (!hasSteps) {
                    sd.constant("${op.name}_st", Nd4j.createFromArray(1L, 1L))
                } else if (stepsStatic != null && stepsStatic.size == 1) {
                    sd.constant("${op.name}_st", Nd4j.createFromArray(1L, stepsStatic[0]))
                } else {
                    val steps1d = ensure1dInt64(sd, "${op.name}_steps1d", sd.getVariable(stepsName!!), stepsStatic)
                    sd.concat("${op.name}_st", 0, sd.constant("${op.name}_st0", Nd4j.createFromArray(1L)), steps1d)
                }
                val result = sd.stridedSlice(
                    outputNames[0],
                    inputVariable,
                    fullStarts,
                    fullEnds,
                    fullSteps,
                    0, 0, 1, 0, 0
                )
                return mapOf(outputNames[0] to listOf(result))
            }
        }

        // General fallback for dynamic axes or complex negative multi-axes: build full per-dim arrays via scatterNdUpdate.
        val starts = ensure1dInt64(sd, "${op.name}_starts", sd.getVariable(startsName), startsStatic)
        val ends = ensure1dInt64(sd, "${op.name}_ends", sd.getVariable(endsName), endsStatic)
        val steps = if (hasSteps && stepsName != null) {
            ensure1dInt64(sd, "${op.name}_steps", sd.getVariable(stepsName), stepsStatic)
        } else if (stepsStatic != null) {
            sd.constant("${op.name}_steps", Nd4j.createFromArray(*stepsStatic))
        } else {
            sd.onesLike(starts).castTo(DataType.INT64)
        }
        val axes = ensure1dInt64(sd, "${op.name}_axes", sd.getVariable(axesName), axesStatic)

        val inputShape = sd.shape(inputVariable).castTo(DataType.INT64)
        val defaultStarts = sd.zerosLike(inputShape)
        val defaultEnds = inputShape
        val defaultSteps = sd.onesLike(inputShape)
        val axesExpanded = sd.expandDims(axes, 1)

        val fullStarts = sd.scatterNdUpdate("${op.name}_fullStarts", defaultStarts, axesExpanded, starts)
        val fullEnds = sd.scatterNdUpdate("${op.name}_fullEnds", defaultEnds, axesExpanded, ends)
        val fullSteps = sd.scatterNdUpdate("${op.name}_fullSteps", defaultSteps, axesExpanded, steps)

        val result = sd.stridedSlice(
            outputNames[0],
            inputVariable,
            fullStarts,
            fullEnds,
            fullSteps,
            0, 0, 0, 0, 0
        )

        return mapOf(outputNames[0] to listOf(result))
    }
}