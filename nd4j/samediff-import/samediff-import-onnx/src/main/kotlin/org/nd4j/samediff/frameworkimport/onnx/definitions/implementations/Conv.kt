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

import org.apache.commons.lang3.StringUtils
import org.nd4j.autodiff.samediff.SDIndex
import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.common.util.ArrayUtil
import org.nd4j.enums.Mode
import org.nd4j.enums.WeightsFormat
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.ImportUtils
import org.nd4j.samediff.frameworkimport.hooks.PreImportHook
import org.nd4j.samediff.frameworkimport.hooks.annotations.PreHookRule
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum
import onnx.Onnx

/**
 * A port of cast.py from onnx tensorflow for samediff:
 * https://github.com/onnx/onnx-tensorflow/blob/master/onnx_tf/handlers/backend/cast.py
 *
 * @author Adam Gibson
 */
@PreHookRule(nodeNames = [],opNames = ["Conv"],frameworkName = "onnx")
class Conv : PreImportHook  {

    override fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String, List<SDVariable>> {
        val inWeights = sd.getVariable(op.inputsToOp[1])
        var inputVariable = sd.getVariable(op.inputsToOp[0])

        // Get kernel_shape from ONNX attributes - this determines the rank
        // If kernel_shape is not provided, infer it from weights tensor shape
        // Weights shape is [C_out, C_in/groups, kernel_shape...]
        val kernelShape: IntArray
        val kernelShapeAttr = attributes["kernel_shape"]
        if (kernelShapeAttr != null && kernelShapeAttr is List<*> && kernelShapeAttr.isNotEmpty()) {
            @Suppress("UNCHECKED_CAST")
            val kernelShapeList = kernelShapeAttr as List<Int>
            kernelShape = kernelShapeList.map { input -> input }.toIntArray()
        } else {
            // Infer from weights - weights are [out_channels, in_channels/groups, *kernel_shape]
            val weightsArr = inWeights.arr
            if (weightsArr != null) {
                val wShape = weightsArr.shape()
                kernelShape = wShape.drop(2).map { it.toInt() }.toIntArray()
            } else {
                // Default to 2D conv with kernel size 1 if we can't determine
                throw IllegalArgumentException("kernel_shape attribute is required when weights shape is not statically known")
            }
        }
        val spatialSize = kernelShape.size
        val rank = spatialSize + 2

        val dilations = if(attributes.containsKey("dilations")) {
            val dilationsList = attributes["dilations"] as List<Int>
            dilationsList.map { input -> input.toLong() }
        } else {
            List<Long>(spatialSize) { _ -> 1}
        }

        val strides = if(attributes.containsKey("strides")) {
            val stridesList = attributes["strides"] as List<Int>
            stridesList.map { input -> input.toLong() }
        } else {
            List<Long>(spatialSize) { _ -> 1}
        }

        val pads = if(attributes.containsKey("pads")) {
            val padsList = attributes["pads"] as List<Int>
            padsList.map { input -> input.toLong() }
        } else {
            List<Long>(2 * spatialSize) { _ -> 0L }
        }

        val padsAllZero = pads.all { it == 0L }
        var padMode = attributes["auto_pad"] as String?
        val isNotSetAutoPad = !attributes.containsKey("auto_pad") || attributes["auto_pad"] == "NOTSET"
        if (!isNotSetAutoPad) {
            if (padMode == "SAME_UPPER") {
                padMode = "SAME"
            } else if (padMode == "VALID") {
                padMode = "VALID"
            } else if (padMode == "SAME_LOWER") {
                throw IllegalArgumentException("Unable to convert model running SAME_LOWER")
            }
        }

        var groups = attributes.getOrDefault("group",1) as Number
        groups = groups.toLong()

        // Fast path for standard 1D convolution (rank == 3, group == 1):
        // libnd4j conv1d natively supports NCW data format, OIYX ([oC, iC, kW]) weights,
        // symmetric padding p, and fused bias — avoiding ~10 redundant shape/permute/pad/split/concat/add ops per layer.
        if (rank == 3 && groups == 1L) {
            val directPadW: Long
            if (isNotSetAutoPad) {
                padMode = "NOTSET"
                if (pads.size >= 2 && pads[0] == pads[1]) {
                    directPadW = pads[0]
                } else {
                    if (!padsAllZero) {
                        inputVariable = paddingOp(sd, inputVariable, pads)
                    }
                    directPadW = 0L
                }
            } else {
                directPadW = 0L
            }

            val oneDConfig = Conv1DConfig.builder()
                .k(kernelShape[0].toLong())
                .s(strides[0])
                .p(directPadW)
                .d(dilations[0])
                .dataFormat(Conv1DConfig.NCW)
                .weightsFormat(WeightsFormat.OIYX)
                .paddingMode(padModeForName(padMode ?: "NOTSET"))
                .build()

            val output = if (op.inputsToOp.size > 2) {
                val bias = sd.getVariable(op.inputsToOp[2])
                sd.cnn().conv1d(outputNames[0], inputVariable, inWeights, bias, oneDConfig)
            } else {
                sd.cnn().conv1d(outputNames[0], inputVariable, inWeights, oneDConfig)
            }
            return mapOf(output.name() to listOf(output))
        }

        val storageComputeFormat = ImportUtils.getDataFormat(rank)
        val perm = ((2 until rank).toList() + listOf(1,0)).map { input -> input.toLong() }.toLongArray()
        var weights = sd.permute("${op.name}_w_perm", inWeights, *perm)

        if (isNotSetAutoPad) {
            if (!padsAllZero) {
                inputVariable = paddingOp(sd,inputVariable,pads)
                //note our padding is not quite the same is onnx
                //our valid is equivalent to NOTSET and paddings should not be modified
                padMode = "NOTSET"
            } else if (padMode == null) {
                padMode = "NOTSET"
            }
        }

        val rawWeightShape = inWeights.shape
        val depthWise1D = (rank == 3 && groups > 1L && rawWeightShape != null && rawWeightShape.size == 3
                && rawWeightShape[1] == 1L && rawWeightShape[0] > 0L && rawWeightShape[0] % groups == 0L)
        // depthWise only applies to 2D conv (rank 4) with groups > 1
        var depthWise = (rank == 4 && groups.toInt() != 1)
        // For depthwise, groups should equal input channels - we check this dynamically via graph ops
        var xs = mutableListOf<SDVariable>()
        var weightGroupsList = mutableListOf<SDVariable>()
        if(depthWise1D) {
            val permuteFormat = ImportUtils.getPermFromFormats(storageComputeFormat.first, storageComputeFormat.second)
            inputVariable = sd.permute(inputVariable, *permuteFormat) // NWC: [N, W, C_in]
            val x4d = sd.expandDims(inputVariable, 1) // NHWC: [N, 1, W, C_in]
            val mC = rawWeightShape!![0] / groups
            // weights is [kW, 1, C_out] -> [1, kW, groups, mC] (YXIO: [kH, kW, iC, mC])
            val w4d = sd.reshape(weights, 1L, kernelShape[0].toLong(), groups, mC)
            xs.add(x4d)
            weightGroupsList.add(w4d)
        } else if(depthWise) {
            val weightsShape = sd.shape(inWeights)
            val inWeightsShape = sd.gather(weightsShape, sd.constant(Nd4j.createFromArray(*perm.map { it.toInt() }.toIntArray())), 0)
            // Build depthwise filter shape dynamically: [inWeightsShape[0], inWeightsShape[1], -1, inWeightsShape[3]/groups]
            val dim0 = sd.squeeze(sd.gather(inWeightsShape, sd.constant(0), 0), 0)
            val dim1 = sd.squeeze(sd.gather(inWeightsShape, sd.constant(1), 0), 0)
            val dim3 = sd.squeeze(sd.gather(inWeightsShape, sd.constant(3), 0), 0)
            val lastDim = sd.math.floorDiv(dim3, sd.constant(Nd4j.createFromArray(groups.toLong())))
            val depthWiseFilterShape = sd.stack(0, dim0, dim1, sd.constant(Nd4j.createFromArray(-1L)), lastDim)
            weights = sd.reshape(weights, depthWiseFilterShape)
            inputVariable = sd.permute(inputVariable,*ImportUtils.getPermFromFormats(storageComputeFormat.first,storageComputeFormat.second))
            xs.add(inputVariable)
            weightGroupsList.add(weights)

        } else {
            val permuteFormat = ImportUtils.getPermFromFormats(storageComputeFormat.first,storageComputeFormat.second)
            inputVariable = sd.permute(inputVariable,*permuteFormat)
            if(groups.toInt() == 1) {
                xs.add(inputVariable)
                weightGroupsList.add(weights)
            } else {
                xs.addAll(sd.split(inputVariable,groups.toInt(),-1))
                weightGroupsList.addAll(sd.split(weights,groups.toInt(),-1))
            }
        }

        val convolvedList = mutableListOf<SDVariable>()
        var stridesList = mutableListOf<Long>()
        if(depthWise1D) {
            val dwConfig = Conv2DConfig.builder()
                .kH(1L)
                .kW(kernelShape[0].toLong())
                .sH(1L)
                .sW(strides[0])
                .pH(0L)
                .pW(0L)
                .dH(1L)
                .dW(dilations[0])
                .dataFormat("NHWC")
                .weightsFormat(WeightsFormat.YXIO)
                .paddingMode(padModeForName(padMode ?: "NOTSET"))
                .build()
            val dwOut = sd.cnn().depthWiseConv2d("${op.name}_dwconv1d", xs[0], weightGroupsList[0], dwConfig)
            convolvedList.add(sd.squeeze("${op.name}_dwconv1d_sq", dwOut, 1))
        } else if(depthWise) {
            if(storageComputeFormat.second == "NHWC") {
                stridesList.add(1)
                stridesList.addAll(strides)
                stridesList.add(1)
            } else {
                stridesList.add(1)
                stridesList.add(1)
                stridesList.addAll(strides)
            }

            val convConfig = Conv2DConfig.builder()
                .kH(kernelShape[0].toLong())
                .kW(kernelShape[1].toLong())
                .sH(strides[0])
                .sW(strides[1])
                .dH(dilations[0])
                .dW(dilations[1])
                .dataFormat("NHWC")
                .weightsFormat(WeightsFormat.YXIO)
                .paddingMode(padModeForName(padMode ?: "NOTSET"))
                .build()

            for(i in 0 until xs.size) {
                var depthWiseConv2d = sd.cnn().depthWiseConv2d("${op.name}_dwconv2d_$i", xs[i.toInt()], weightGroupsList[i.toInt()], convConfig)
                convolvedList.add(depthWiseConv2d)
            }
        } else {
            for(i in 0 until groups) {
                if(rank == 3) {
                    // Explicit pads were already applied UPSTREAM: the NOTSET branch
                    // above pre-pads the input via paddingOp() and keeps
                    // padMode="NOTSET". The conv itself therefore always runs
                    // unpadded (p=0, VALID); SAME computes its own padding. This
                    // branch had never executed before: PaddingMode.valueOf("NOTSET")
                    // threw (no such constant — padModeForName is the translator,
                    // NOTSET->VALID), and the old post-conv indicesForPads crop would
                    // have cropped the already-correct output of the pre-padded conv.
                    // First exercised end-to-end by Whisper's kernel-3/pads-1 stem.
                    val oneDConfig = Conv1DConfig.builder()
                        .k(kernelShape[0].toLong())
                        .dataFormat("NWC")
                        .d(dilations[0])
                        .p(0)
                        .s(strides[0])
                        .paddingMode(padModeForName(padMode!!))
                        .build()
                    val convolved = sd.cnn().conv1d("${op.name}_conv1d_$i", xs[i.toInt()], weightGroupsList[i.toInt()], oneDConfig)
                    convolvedList.add(convolved)

                } else if(rank == 4) {
                    //notset => valid
                    //valid => valid + pads zeroed
                    var totalPadHeight = if(padMode == "NOTSET") {
                        0
                    } else {
                        pads[1]
                    }
                    var totalPadWidth = if(padMode == "NOTSET") {
                        0
                    } else {
                        pads[2]
                    }

                    val convConfig = Conv2DConfig.builder()
                        .kH(kernelShape[0].toLong())
                        .kW(kernelShape[1].toLong())
                        .sH(strides[0])
                        .sW(strides[1])
                        .pH(totalPadHeight)
                        .pW(totalPadWidth)
                        .dH(dilations[0])
                        .dW(dilations[1])
                        .dataFormat("NHWC")
                        .weightsFormat(WeightsFormat.YXIO)
                        .paddingMode(padModeForName(padMode!!))
                        .build()
                    var conv2d = sd.cnn().conv2d("${op.name}_conv2d_$i", xs[i.toInt()], weightGroupsList[i.toInt()], convConfig)
                    convolvedList.add(conv2d)

                } else if(rank == 5) {
                    var totalPadHeight = if(padMode == "NOTSET") {
                        0
                    } else {
                        pads[1]
                    }
                    var totalPadWidth = if(padMode == "NOTSET") {
                        0
                    } else {
                        pads[2]
                    }

                    var totalPadDepth = if(padMode == "NOTSET") {
                        0
                    } else {
                        pads[2]
                    }

                    val threeDConfig = Conv3DConfig.builder()
                        .kD(kernelShape[0].toLong())
                        .kH(kernelShape[1].toLong())
                        .kW(kernelShape[2].toLong())
                        .dD(dilations[0])
                        .dH(dilations[1])
                        .dW(dilations[2])
                        .pD(totalPadDepth).pH(totalPadHeight)
                        .pW(totalPadWidth)
                        .biasUsed(false)
                        .dataFormat("NWHDC")
                        .paddingMode(padModeForName(padMode!!))
                        .build()
                    var conv3d = sd.cnn().conv3d("${op.name}_conv3d_$i", xs[i.toInt()], weightGroupsList[i.toInt()], threeDConfig)
                    convolvedList.add(conv3d)

                }
            }
        }



        //grouped convolutions need to handle bias differently
        var output = if (convolvedList.size == 1) {
            convolvedList[0]
        } else {
            sd.concat("${op.name}_concat", -1, *convolvedList.toTypedArray())
        }
        if (op.inputsToOp.size > 2) {
            val bias = sd.getVariable(op.inputsToOp[2])
            output = sd.math.add("${op.name}_bias_add", output, bias)
        }
        val newPermute = ImportUtils.getPermFromFormats(storageComputeFormat.second, storageComputeFormat.first)
        output = sd.permute(outputNames[0], output, *newPermute)
        return mapOf(output.name() to listOf(output))
    }



    fun padModeForName(name: String): PaddingMode {
        return when(name) {
            "VALID" -> PaddingMode.VALID
            "SAME" -> PaddingMode.SAME
            // ONNX auto_pad spells the SAME variants explicitly; nd4j SAME matches
            // SAME_UPPER (TensorFlow convention). SAME_LOWER differs by one cell on
            // odd padding — mapped to SAME as the closest supported mode.
            "SAME_UPPER", "SAME_LOWER" -> PaddingMode.SAME
            // NOTSET = "use the explicit pads attribute": VALID mode + p from pads.
            "NOTSET" -> PaddingMode.VALID
            else -> PaddingMode.CAUSAL
        }
    }

    fun indicesForPads(dataFormat: String,pads: List<Long>): List<SDIndex> {
        val ret = ArrayList<SDIndex>()
        val rank = dataFormat.length
        when(pads.size) {
            //1D cnn
            3 -> {
                val widthIdx = dataFormat.indexOf("W")
                for(i in 0 until rank) {
                    if(i == widthIdx) {
                        ret.add(SDIndex.interval(pads[i], - pads[i] - 1))
                    } else {
                        ret.add(SDIndex.all())

                    }
                }
            }
            //2d CNN
            4 -> {
                val widthIdx = dataFormat.indexOf("W")
                val heightIdx = dataFormat.indexOf("H")
                for(i in 0 until rank) {
                    if(i == widthIdx) {
                        ret.add(SDIndex.interval(pads[i], - pads[i] - 1))

                    } else if(i == heightIdx) {
                        ret.add(SDIndex.interval(pads[i],- pads[i] - 1))

                    } else {
                        ret.add(SDIndex.all())

                    }
                }
            }
            //3D CNN
            5 -> {
                val widthIdx = dataFormat.indexOf("W")
                val heightIdx = dataFormat.indexOf("H")
                val depthIdx = dataFormat.indexOf("D")
                for(i in 0 until rank) {
                    if(i == widthIdx) {
                        ret.add(SDIndex.interval(pads[i], - pads[i] - 1))

                    } else if(i == heightIdx) {
                        ret.add(SDIndex.interval(pads[i], - pads[i] - 1))

                    } else if(i == depthIdx) {
                        ret.add(SDIndex.interval(pads[i], - pads[i] - 1))

                    } else {
                        ret.add(SDIndex.all())
                    }
                }

            }
        }

        return ret
    }


    fun adaptPads(inputPads: List<Long>): List<Long> {
        if(inputPads.size == 4) {
            return listOf(inputPads[0], inputPads[2], inputPads[1], inputPads[3])
        }

        return inputPads
    }

    fun defaultPads(spatialSize : Int): List<Int> {
        val newPadsList = mutableListOf(0,0)
        for(i in 0 until spatialSize) {
            newPadsList.add(0)
        }
        return newPadsList
    }

    fun paddingOp(sd: SameDiff,x: SDVariable,pads: List<Long>): SDVariable {
        val adaptedPads = adaptPads(pads)
        val numDim = adaptedPads.size / 2
        val newPads = Nd4j.create(Nd4j.createBuffer(adaptedPads.toLongArray())).transpose().reshape('c',2,numDim)
        val firstConcat = Nd4j.create(Nd4j.createBuffer(longArrayOf(0,0,0,0))).reshape(4)
        val secondConcat = newPads.ravel()
        val newPads2 = Nd4j.concat(0,firstConcat,secondConcat)
        val inputPadding = sd.constant(newPads2.reshape('c',numDim + 2,2).castTo(DataType.INT32))
        return sd.image().pad(x,inputPadding,Mode.CONSTANT,0.0)
    }

}