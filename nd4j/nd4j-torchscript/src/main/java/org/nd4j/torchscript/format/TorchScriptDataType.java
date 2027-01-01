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

package org.nd4j.torchscript.format;

import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;

import java.util.HashMap;
import java.util.Map;

/**
 * PyTorch data types and their ND4J equivalents.
 */
@Getter
public enum TorchScriptDataType {
    FLOAT32("torch.float32", "F32", DataType.FLOAT, 4),
    FLOAT16("torch.float16", "F16", DataType.HALF, 2),
    BFLOAT16("torch.bfloat16", "BF16", DataType.BFLOAT16, 2),
    FLOAT64("torch.float64", "F64", DataType.DOUBLE, 8),
    FLOAT8_E4M3("torch.float8_e4m3fn", "F8_E4M3", DataType.FLOAT8, 1),
    FLOAT8_E5M2("torch.float8_e5m2", "F8_E5M2", DataType.FLOAT8_E5M2, 1),
    INT8("torch.int8", "I8", DataType.INT8, 1),
    INT16("torch.int16", "I16", DataType.INT16, 2),
    INT32("torch.int32", "I32", DataType.INT32, 4),
    INT64("torch.int64", "I64", DataType.INT64, 8),
    UINT8("torch.uint8", "U8", DataType.UINT8, 1),
    UINT16("torch.uint16", "U16", DataType.UINT16, 2),
    UINT32("torch.uint32", "U32", DataType.UINT32, 4),
    UINT64("torch.uint64", "U64", DataType.UINT64, 8),
    BOOL("torch.bool", "BOOL", DataType.BOOL, 1),
    COMPLEX64("torch.complex64", "C64", null, 8),
    COMPLEX128("torch.complex128", null, null, 16);

    private final String torchName;
    private final String safetensorsName;
    private final DataType nd4jType;
    private final int bytesPerElement;

    private static final Map<String, TorchScriptDataType> TORCH_NAME_MAP = new HashMap<>();
    private static final Map<String, TorchScriptDataType> SAFETENSORS_MAP = new HashMap<>();
    private static final Map<String, TorchScriptDataType> STORAGE_TYPE_MAP = new HashMap<>();

    static {
        for (TorchScriptDataType type : values()) {
            TORCH_NAME_MAP.put(type.torchName, type);
            String shortName = type.torchName.replace("torch.", "");
            TORCH_NAME_MAP.put(shortName, type);
            if (type.safetensorsName != null) {
                SAFETENSORS_MAP.put(type.safetensorsName, type);
            }
        }
        // PyTorch aliases
        TORCH_NAME_MAP.put("torch.float", FLOAT32);
        TORCH_NAME_MAP.put("torch.double", FLOAT64);
        TORCH_NAME_MAP.put("torch.half", FLOAT16);
        TORCH_NAME_MAP.put("torch.int", INT32);
        TORCH_NAME_MAP.put("torch.long", INT64);
        TORCH_NAME_MAP.put("torch.short", INT16);
        TORCH_NAME_MAP.put("torch.char", INT8);
        TORCH_NAME_MAP.put("torch.byte", UINT8);
        TORCH_NAME_MAP.put("torch.cfloat", COMPLEX64);
        TORCH_NAME_MAP.put("torch.cdouble", COMPLEX128);
        TORCH_NAME_MAP.put("float", FLOAT32);
        TORCH_NAME_MAP.put("double", FLOAT64);
        TORCH_NAME_MAP.put("half", FLOAT16);
        TORCH_NAME_MAP.put("int", INT32);
        TORCH_NAME_MAP.put("long", INT64);
        TORCH_NAME_MAP.put("short", INT16);
        TORCH_NAME_MAP.put("char", INT8);
        TORCH_NAME_MAP.put("byte", UINT8);
        TORCH_NAME_MAP.put("cfloat", COMPLEX64);
        TORCH_NAME_MAP.put("cdouble", COMPLEX128);

        // PyTorch storage class names (from pickle PersistentId)
        registerStorage("FloatStorage", FLOAT32);
        registerStorage("DoubleStorage", FLOAT64);
        registerStorage("HalfStorage", FLOAT16);
        registerStorage("BFloat16Storage", BFLOAT16);
        registerStorage("Float8_e4m3fnStorage", FLOAT8_E4M3);
        registerStorage("Float8_e5m2Storage", FLOAT8_E5M2);
        registerStorage("CharStorage", INT8);
        registerStorage("ShortStorage", INT16);
        registerStorage("IntStorage", INT32);
        registerStorage("LongStorage", INT64);
        registerStorage("ByteStorage", UINT8);
        registerStorage("UInt16Storage", UINT16);
        registerStorage("UInt32Storage", UINT32);
        registerStorage("UInt64Storage", UINT64);
        registerStorage("BoolStorage", BOOL);
        registerStorage("ComplexFloatStorage", COMPLEX64);
        registerStorage("ComplexDoubleStorage", COMPLEX128);
    }

    private static void registerStorage(String name, TorchScriptDataType type) {
        STORAGE_TYPE_MAP.put(name, type);
        STORAGE_TYPE_MAP.put("torch." + name, type);
        STORAGE_TYPE_MAP.put("torch.storage." + name, type);
    }

    TorchScriptDataType(String torchName, String safetensorsName, DataType nd4jType, int bytesPerElement) {
        this.torchName = torchName;
        this.safetensorsName = safetensorsName;
        this.nd4jType = nd4jType;
        this.bytesPerElement = bytesPerElement;
    }

    /**
     * Get TorchScriptDataType from PyTorch type name.
     *
     * @param name PyTorch type name (e.g., "torch.float32" or "float32")
     * @return the corresponding TorchScriptDataType, or null if not found
     */
    public static TorchScriptDataType fromTorchName(String name) {
        if (name == null) {
            return null;
        }
        return TORCH_NAME_MAP.get(name);
    }

    /**
     * Get TorchScriptDataType from Safetensors dtype string.
     *
     * @param dtype Safetensors dtype (e.g., "F32", "F16", "F8_E4M3")
     * @return the corresponding TorchScriptDataType, or null if not found
     */
    public static TorchScriptDataType fromSafetensorsType(String dtype) {
        if (dtype == null) {
            return null;
        }
        return SAFETENSORS_MAP.get(dtype);
    }

    /**
     * Get TorchScriptDataType from a PyTorch storage class name (e.g., "FloatStorage",
     * "torch.HalfStorage", "torch.LongStorage").
     *
     * @param storageName PyTorch storage class name
     * @return the corresponding TorchScriptDataType, or null if not recognized
     */
    public static TorchScriptDataType fromStorageType(String storageName) {
        if (storageName == null) {
            return null;
        }
        TorchScriptDataType found = STORAGE_TYPE_MAP.get(storageName);
        if (found != null) {
            return found;
        }
        int lastDot = storageName.lastIndexOf('.');
        if (lastDot >= 0 && lastDot < storageName.length() - 1) {
            return STORAGE_TYPE_MAP.get(storageName.substring(lastDot + 1));
        }
        return null;
    }

    /**
     * Check if this data type is supported by ND4J.
     *
     * @return true if there is a direct ND4J mapping
     */
    public boolean isSupported() {
        return nd4jType != null;
    }

    /**
     * Check if this is a floating point type.
     *
     * @return true if floating point
     */
    public boolean isFloatingPoint() {
        return this == FLOAT32 || this == FLOAT16 || this == BFLOAT16 ||
               this == FLOAT64 || this == FLOAT8_E4M3 || this == FLOAT8_E5M2 ||
               this == COMPLEX64 || this == COMPLEX128;
    }

    /**
     * Check if this is an integer type.
     *
     * @return true if integer
     */
    public boolean isInteger() {
        return this == INT8 || this == INT16 || this == INT32 || this == INT64 ||
               this == UINT8 || this == UINT16 || this == UINT32 || this == UINT64;
    }
}
