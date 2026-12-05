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
package org.nd4j.samediff.frameworkimport.onnx

import onnx.Onnx
import org.nd4j.linalg.api.buffer.DataType
import org.nd4j.linalg.api.buffer.HalfPrecisionRounding
import org.nd4j.linalg.api.ndarray.INDArray

import org.nd4j.samediff.frameworkimport.ir.*
import org.nd4j.samediff.frameworkimport.onnx.ir.OnnxIRAttr
import org.nd4j.samediff.frameworkimport.rule.attribute.AttributeValueType
import org.nd4j.shade.protobuf.ByteString
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import kotlin.collections.ArrayList




fun attrDefaultValue(): IRAttribute<Onnx.AttributeProto, Onnx.AttributeProto, Onnx.TensorProto, Onnx.TensorProto.DataType> {
    return OnnxIRAttr(Onnx.AttributeProto.getDefaultInstance(), Onnx.AttributeProto.getDefaultInstance())
}


fun Onnx.GraphProto.nodeByName(name: String): Onnx.NodeProto {
    return this.nodeList.first { it.name == name }!!
}


fun onnxAttributeTypeFor(attributeName: String,opDef: Onnx.NodeProto): AttributeValueType {
    if(isOnnxTensorName(attributeName,opDef))
        return AttributeValueType.TENSOR
    return OnnxIRAttr(opDef.attributeList.first {
            attributeProto -> attributeProto.name == attributeName },
        Onnx.AttributeProto.getDefaultInstance()).attributeValueType()
}

fun isOnnxTensorName(name: String, opDef: Onnx.NodeProto): Boolean {
    return opDef.inputList.contains(name)
}


fun isOnnxAttributeName(name: String, opDef: Onnx.NodeProto): Boolean {
    return opDef.attributeList.map { attrDef -> attrDef.name }.contains(name)
}

fun prepareGraphForExecAndExport(graphDef: Onnx.GraphProto,outputNames: List<String>,opset: Long = 13L,ir: Long = 7): Onnx.ModelProto {
    //onnx runtime doesn't allow any outputs that aren't defined
    //already in the model, we need to dynamically modify the model at runtime
    //to allow things like intermediate results

    val modelProto = ModelProto {
        OpSetImport(OperatorSetIdProto {
            version = opset
        })

        irVersion = ir
        graph = graphDef
    }

    return modelProto
}


fun convertToOnnxDataType(dataType: DataType): Onnx.TensorProto.DataType {
    return when (dataType) {
        DataType.UINT16 -> Onnx.TensorProto.DataType.UINT16
        DataType.UINT32 ->  Onnx.TensorProto.DataType.UINT32
        DataType.UINT64 ->  Onnx.TensorProto.DataType.UINT64
        DataType.BOOL ->  Onnx.TensorProto.DataType.BOOL
        DataType.FLOAT ->  Onnx.TensorProto.DataType.FLOAT
        DataType.INT,DataType.INT32 ->  Onnx.TensorProto.DataType.INT32
        DataType.LONG,DataType.INT64 ->  Onnx.TensorProto.DataType.INT64
        DataType.BYTE,DataType.INT8 ->  Onnx.TensorProto.DataType.INT8
        DataType.SHORT,DataType.INT16 -> Onnx.TensorProto.DataType.INT16
        DataType.DOUBLE -> Onnx.TensorProto.DataType.DOUBLE
        DataType.UBYTE,DataType.UINT8 ->  Onnx.TensorProto.DataType.UINT8
        DataType.HALF,DataType.FLOAT16 ->  Onnx.TensorProto.DataType.FLOAT16
        DataType.BFLOAT16 ->  Onnx.TensorProto.DataType.BFLOAT16
        DataType.UTF8 ->  Onnx.TensorProto.DataType.STRING
        else -> throw UnsupportedOperationException("Unknown Onnx data type: [" + dataType.name + "]")
    }
}





fun convertToOnnxTensor(inputArray: INDArray, name: String): Onnx.TensorProto {
    val dtype = convertToOnnxDataType(inputArray.dataType())
    val newBuilder = Onnx.TensorProto.newBuilder()
    newBuilder.dataType = dtype.ordinal
    newBuilder.addAllDims(inputArray.shape().toList())
    newBuilder.name = name
    // An empty array has no buffer (data() is null). Its dims hold the zero extent and are the whole tensor.
    if (inputArray.isEmpty) {
        return newBuilder.build()
    }

    if (dtype == Onnx.TensorProto.DataType.STRING) {
        val stringList = ArrayList<ByteString>()
        for (i in 0 until inputArray.length()) {
            stringList.add(ByteString.copyFrom(inputArray.getString(i).toByteArray(StandardCharsets.UTF_8)))
        }
        newBuilder.addAllStringData(stringList)
        return newBuilder.build()
    }

    // TensorProto data is dense row-major. data() is the storage buffer: an 'f'-ordered array stores column-major,
    // and a view reads its parent's storage. A 'c' copy makes buffer order equal to row-major order.
    // The copy and the BOOL cast below are temporaries owned here. Every branch copies their data out (Java arrays,
    // ByteString) before they are closed; the caller's inputArray is never closed.
    val array = if (inputArray.ordering() == 'c' && !inputArray.isView) inputArray else inputArray.dup('c')
    try {
        when(dtype) {
            Onnx.TensorProto.DataType.DOUBLE -> {
                newBuilder.addAllDoubleData(array.data().asDouble().asList())
            }

            Onnx.TensorProto.DataType.FLOAT -> {
                newBuilder.addAllFloatData(array.data().asFloat().asList())
            }

            Onnx.TensorProto.DataType.BOOL -> {
                val ints = array.castTo(DataType.INT32)
                try {
                    newBuilder.addAllInt32Data(ints.data().asInt().asList())
                } finally {
                    if (ints !== array) {
                        ints.close()
                    }
                }
            }

            Onnx.TensorProto.DataType.INT32 -> {
                newBuilder.addAllInt32Data(array.data().asInt().asList())
            }

            Onnx.TensorProto.DataType.INT64 -> {
                newBuilder.addAllInt64Data(array.data().asLong().asList())
            }

            else -> {
                newBuilder.rawData = littleEndianRawData(array)
            }
        }
    } finally {
        if (array !== inputArray) {
            array.close()
        }
    }
    return newBuilder.build()

}

/**
 * TensorProto.raw_data is little-endian (onnx.proto), and both readers decode it that way
 * (OnnxIRTensor.loadOnnxRawDataDirect, loadDataBufferFromRawData). DataBuffer.asBytes() writes big-endian, so it
 * cannot fill raw_data for a multi-byte type. [array] is dense row-major (see convertToOnnxTensor).
 */
private fun littleEndianRawData(array: INDArray): ByteString {
    val dataType = array.dataType()
    val length = Math.toIntExact(array.length())
    val bytes = ByteBuffer.allocate(Math.multiplyExact(length, dataType.width())).order(ByteOrder.LITTLE_ENDIAN)
    val data = array.data()
    when (dataType) {
        DataType.INT8, DataType.UINT8 -> for (value in data.asInt()) bytes.put(value.toByte())
        DataType.INT16, DataType.UINT16 -> for (value in data.asInt()) bytes.putShort(value.toShort())
        DataType.UINT32 -> for (value in data.asLong()) bytes.putInt(value.toInt())
        DataType.UINT64 -> for (value in data.asLong()) bytes.putLong(value)
        DataType.FLOAT16 -> for (value in data.asFloat()) bytes.putShort(HalfPrecisionRounding.halfBits(value))
        // A bfloat16 is the high half of the float it widens to exactly, so the top 16 bits are its bits.
        DataType.BFLOAT16 -> for (value in data.asFloat()) bytes.putShort((value.toRawBits() ushr 16).toShort())
        else -> throw UnsupportedOperationException("No ONNX raw_data encoding for data type [" + dataType.name + "]")
    }
    bytes.flip()
    return ByteString.copyFrom(bytes)
}


fun attributeValueTypeForOnnxAttribute(attributeDef: Onnx.AttributeProto) : AttributeValueType {
    when(attributeDef.type) {
        Onnx.AttributeProto.AttributeType.STRING -> return AttributeValueType.STRING
        Onnx.AttributeProto.AttributeType.STRINGS -> return AttributeValueType.LIST_STRING
        Onnx.AttributeProto.AttributeType.INT-> return AttributeValueType.INT
        Onnx.AttributeProto.AttributeType.INTS -> return AttributeValueType.LIST_INT
        Onnx.AttributeProto.AttributeType.FLOAT -> return AttributeValueType.FLOAT
        Onnx.AttributeProto.AttributeType.FLOATS -> return AttributeValueType.LIST_FLOAT
        Onnx.AttributeProto.AttributeType.TENSOR -> return AttributeValueType.TENSOR
        Onnx.AttributeProto.AttributeType.TENSORS -> return AttributeValueType.LIST_TENSOR
        else -> return AttributeValueType.INVALID
    }

    return AttributeValueType.INVALID
}



