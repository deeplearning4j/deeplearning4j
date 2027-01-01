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

import org.nd4j.autodiff.samediff.SDIndex
import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.enums.CoordinateTransformationMode
import org.nd4j.enums.ImageResizeMethod
import org.nd4j.enums.NearestMode
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.impl.image.ImageResize
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * ONNX Resize operation supporting both 3D ([N, C, L]) and 4D ([N, C, H, W]) dynamic tensors,
 * scales/sizes inputs, coordinate transformation modes, and nearest rounding modes.
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [], opNames = ["Resize"], frameworkName = "onnx")
class Resize : PreImportHook {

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
        val origInput = sd.getVariable(op.inputsToOp[0])
        val inputShape = sd.shape("${opName}_inShape", origInput)
        val roi = if (op.inputsToOp.size > 1 && op.inputsToOp[1].isNotEmpty()) sd.getVariable(op.inputsToOp[1]) else null
        val scales = if (op.inputsToOp.size > 2 && op.inputsToOp[2].isNotEmpty()) sd.getVariable(op.inputsToOp[2]) else null
        val sizes = if (op.inputsToOp.size > 3 && op.inputsToOp[3].isNotEmpty()) sd.getVariable(op.inputsToOp[3]) else null

        val coordTransformationMode = (attributes.getOrDefault("coordinate_transformation_mode", "half_pixel") as? String) ?: "half_pixel"
        val extrapolationValue = (attributes.getOrDefault("extrapolation_value", 0.0) as Number).toDouble()
        val mode = (attributes.getOrDefault("mode", "nearest") as? String) ?: "nearest"
        val nearestModeStr = (attributes.getOrDefault("nearest_mode", "round_prefer_floor") as? String) ?: "round_prefer_floor"
        val cubicCoeff = (attributes.getOrDefault("cubic_coeff_a", -0.75) as Number).toDouble()
        val excludeOutside = (attributes.getOrDefault("exclude_outside", 0) as Number).toInt() != 0

        val rank = inferRank(sd, origInput, scales, sizes)
        val outputVarName = outputNames[0]
        val hasSizes = sizes != null && (sizes.getArr() == null || sizes.getArr()!!.length() > 0)
        val explicitScales = if (!hasSizes) resolveConstantSpatialScales(sd, scales, rank) else null
        val outputSize = computeOutputSize(sd, opName, rank, inputShape, scales, sizes)

        // Lift 3D [N, C, L] to 4D [N, C, 1, L], then permute NCHW -> NHWC
        val in4d = if (rank == 3) sd.expandDims("${opName}_in4d", origInput, 2) else origInput
        val inputNhwc = sd.permute("${opName}_nhwc", in4d, 0, 2, 3, 1)

        val resizedNhwc: SDVariable = when (coordTransformationMode) {
            "tf_crop_and_resize" -> {
                val roiVar = roi ?: throw IllegalArgumentException("Resize ($opName): tf_crop_and_resize requires roi input")
                val indices = mutableListOf<Int>()
                for (i in 2 until rank) {
                    indices.add(i - 2, i)
                    indices.add(i, i + rank)
                }
                val boxes = sd.expandDims(sd.gather(roiVar, indices.toIntArray(), 0), 0)
                val batchSizeVar = inputShape.get(SDIndex.point(0)).castTo(DataType.DOUBLE)
                val boxIndices = sd.range(sd.constant(0.0), batchSizeVar, sd.constant(1.0), DataType.INT64)
                sd.image().cropAndResize(inputNhwc, boxes, boxIndices, outputSize, extrapolationValue)
            }
            "align_corners" -> {
                when (mode) {
                    "linear" -> invokeImageResize(sd, inputNhwc, outputSize, ImageResizeMethod.ResizeBilinear,
                        CoordinateTransformationMode.HALF_PIXEL, parseNearestMode(nearestModeStr), cubicCoeff,
                        excludeOutside, null)
                    "cubic" -> sd.image().resizeBiCubic(inputNhwc, outputSize, true, false)
                    "nearest" -> invokeImageResize(sd, inputNhwc, outputSize, ImageResizeMethod.ResizeNearest,
                        CoordinateTransformationMode.ASYMMETRIC, parseNearestMode(nearestModeStr), cubicCoeff,
                        excludeOutside, null)
                    else -> throw IllegalArgumentException("Resize ($opName): unsupported mode $mode")
                }
            }
            else -> {
                val coorMode = when (coordTransformationMode) {
                    "asymmetric" -> CoordinateTransformationMode.ASYMMETRIC
                    "pytorch_half_pixel" -> CoordinateTransformationMode.PYTORCH_HALF_PIXEL
                    "half_pixel" -> CoordinateTransformationMode.HALF_PIXEL
                    else -> CoordinateTransformationMode.HALF_PIXEL
                }
                val resizeMethod = when (mode) {
                    "nearest" -> ImageResizeMethod.ResizeNearest
                    "linear" -> ImageResizeMethod.ResizeBilinear
                    "cubic" -> ImageResizeMethod.ResizeBicubic
                    else -> throw IllegalArgumentException("Resize ($opName): unsupported mode $mode")
                }
                invokeImageResize(sd, inputNhwc, outputSize, resizeMethod, coorMode,
                    parseNearestMode(nearestModeStr), cubicCoeff, excludeOutside, explicitScales)
            }
        }

        val resizedNchw = sd.permute("${opName}_nchw", resizedNhwc, 0, 3, 1, 2)
        val finalOutput = if (rank == 3) {
            sd.squeeze(outputVarName, resizedNchw, 2)
        } else {
            sd.updateVariableNameAndReference(resizedNchw, outputVarName)
        }
        return mapOf(outputVarName to listOf(finalOutput))
    }

    private fun inferRank(sd: SameDiff, input: SDVariable, scales: SDVariable?, sizes: SDVariable?): Int {
        resolveVectorLength(sd, scales)?.let { return it }
        resolveVectorLength(sd, sizes)?.let { return it }
        resolveTensorRank(sd, input)?.let { if (it >= 3) return it }
        return 4
    }

    /** Trace through shape-preserving unary ops (e.g. Cast in FP16/Q8F16 graphs) to resolve 1D scales/sizes length. */
    private fun resolveVectorLength(sd: SameDiff, variable: SDVariable?): Int? {
        var cur = variable ?: return null
        val visited = HashSet<String>()
        while (visited.add(cur.name())) {
            val arr = cur.getArr()
            if (arr != null && arr.length() > 0) {
                return arr.length().toInt()
            }
            val sh = cur.shape
            if (sh != null && sh.size == 1 && sh[0] > 0) {
                return sh[0].toInt()
            }
            val prod = sd.ops.values.firstOrNull { it.outputsOfOp.contains(cur.name()) } ?: break
            val opName = prod.op?.opName()?.lowercase() ?: break
            if ((opName == "cast" || opName == "identity") && prod.inputsToOp.isNotEmpty()) {
                cur = sd.getVariable(prod.inputsToOp[0]) ?: break
            } else {
                break
            }
        }
        return null
    }

    /** Trace through shape-preserving unary ops to resolve input tensor rank. */
    private fun resolveTensorRank(sd: SameDiff, variable: SDVariable?): Int? {
        var cur = variable ?: return null
        val visited = HashSet<String>()
        while (visited.add(cur.name())) {
            val sh = cur.shape
            if (sh != null && sh.isNotEmpty()) {
                return sh.size
            }
            val prod = sd.ops.values.firstOrNull { it.outputsOfOp.contains(cur.name()) } ?: break
            val opName = prod.op?.opName()?.lowercase() ?: break
            if ((opName == "cast" || opName == "identity" || opName == "leakyrelu" || opName == "relu"
                        || opName == "tanh" || opName == "sigmoid") && prod.inputsToOp.isNotEmpty()) {
                cur = sd.getVariable(prod.inputsToOp[0]) ?: break
            } else {
                break
            }
        }
        return null
    }

    private fun computeOutputSize(
        sd: SameDiff,
        opName: String,
        rank: Int,
        inputShape: SDVariable,
        scales: SDVariable?,
        sizes: SDVariable?
    ): SDVariable {
        val hasSizes = sizes != null && (sizes.getArr() == null || sizes.getArr()!!.length() > 0)
        if (hasSizes && sizes != null) {
            return if (rank == 3) {
                val outW = sizes.get(SDIndex.point(2)).reshape(1).castTo(DataType.INT32)
                val one = sd.constant(Nd4j.createFromArray(1))
                sd.concat("${opName}_outSize", 0, one, outW)
            } else {
                val outH = sizes.get(SDIndex.point(2)).reshape(1).castTo(DataType.INT32)
                val outW = sizes.get(SDIndex.point(3)).reshape(1).castTo(DataType.INT32)
                sd.concat("${opName}_outSize", 0, outH, outW)
            }
        }

        val scalesVar = scales ?: throw IllegalStateException("Resize ($opName): neither scales nor sizes provided")
        return if (rank == 3) {
            val inL = inputShape.get(SDIndex.point(2)).reshape(1).castTo(DataType.DOUBLE)
            val scaleL = scalesVar.get(SDIndex.point(2)).reshape(1).castTo(DataType.DOUBLE)
            val outW = sd.math.floor(inL.mul(scaleL)).castTo(DataType.INT32)
            val one = sd.constant(Nd4j.createFromArray(1))
            sd.concat("${opName}_outSize", 0, one, outW)
        } else {
            val inH = inputShape.get(SDIndex.point(2)).reshape(1).castTo(DataType.DOUBLE)
            val inW = inputShape.get(SDIndex.point(3)).reshape(1).castTo(DataType.DOUBLE)
            val scaleH = scalesVar.get(SDIndex.point(2)).reshape(1).castTo(DataType.DOUBLE)
            val scaleW = scalesVar.get(SDIndex.point(3)).reshape(1).castTo(DataType.DOUBLE)
            val outH = sd.math.floor(inH.mul(scaleH)).castTo(DataType.INT32)
            val outW = sd.math.floor(inW.mul(scaleW)).castTo(DataType.INT32)
            sd.concat("${opName}_outSize", 0, outH, outW)
        }
    }

    /** Resolve constant spatial (scaleH, scaleW) from ONNX scales input (tracing through Cast/Identity) so native
     *  image_resize uses exact inv_scale = 1/scale instead of inSize/floor(inSize*scale) (TVM PR #19698 / #19570). */
    private fun resolveConstantSpatialScales(sd: SameDiff, scales: SDVariable?, rank: Int): Pair<Double, Double>? {
        var cur = scales ?: return null
        val visited = HashSet<String>()
        while (visited.add(cur.name())) {
            val arr = cur.getArr()
            if (arr != null && arr.length() >= rank) {
                val scaleH = if (rank == 3) 1.0 else arr.getDouble(2)
                val scaleW = if (rank == 3) arr.getDouble(2) else arr.getDouble(3)
                return if (scaleH.isFinite() && scaleW.isFinite() && scaleH > 0.0 && scaleW > 0.0) {
                    Pair(scaleH, scaleW)
                } else {
                    null
                }
            }
            val prod = sd.ops.values.firstOrNull { it.outputsOfOp.contains(cur.name()) } ?: break
            val opName = prod.op?.opName()?.lowercase() ?: break
            if ((opName == "cast" || opName == "identity") && prod.inputsToOp.isNotEmpty()) {
                cur = sd.getVariable(prod.inputsToOp[0]) ?: break
            } else {
                break
            }
        }
        return null
    }

    private fun invokeImageResize(
        sd: SameDiff,
        inputNhwc: SDVariable,
        size: SDVariable,
        method: ImageResizeMethod,
        coorMode: CoordinateTransformationMode,
        nearestMode: NearestMode,
        cubicCoeff: Double,
        excludeOutside: Boolean,
        explicitScales: Pair<Double, Double>?
    ): SDVariable {
        val resizeOp = if (method == ImageResizeMethod.ResizeBicubic) {
            ImageResize(sd, inputNhwc, size, cubicCoeff, false, false).also {
                // ONNX default is exclude_outside=0 (false); native image_resize defaults bArg[2] to true if omitted.
                it.addBArgument(excludeOutside)
            }
        } else {
            ImageResize(sd, inputNhwc, size, false, false, method)
        }
        resizeOp.addIArgument(coorMode.index.toLong())
        if (method == ImageResizeMethod.ResizeNearest) {
            resizeOp.addIArgument(nearestMode.index.toLong())
        }
        if (explicitScales != null) {
            if (method == ImageResizeMethod.ResizeBicubic) {
                resizeOp.addTArgument(explicitScales.first, explicitScales.second)
            } else {
                resizeOp.addTArgument(cubicCoeff, explicitScales.first, explicitScales.second)
            }
        }
        resizeOp.configureFromArguments()
        return resizeOp.outputVariable()
    }

    private fun parseNearestMode(mode: String): NearestMode {
        return when (mode.lowercase()) {
            "floor" -> NearestMode.FLOOR
            "ceil" -> NearestMode.CEIL
            "round_prefer_ceil" -> NearestMode.ROUND_PREFER_CEIL
            "round_prefer_floor" -> NearestMode.ROUND_PREFER_FLOOR
            else -> NearestMode.FLOOR
        }
    }
}
