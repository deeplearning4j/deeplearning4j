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

package org.nd4j.linalg.api.buffer;

/**
 * Enum lists supported data types.
 *
 */
public enum DataType {

    DOUBLE,
    FLOAT,

    /**
     * @deprecated Replaced by {@link DataType#FLOAT16}, use that instead
     */
    @Deprecated
    HALF,

    /**
     * @deprecated Replaced by {@link DataType#INT64}, use that instead
     */
    @Deprecated
    LONG,

    /**
     * @deprecated Replaced by {@link DataType#INT32}, use that instead
     */
    @Deprecated
    INT,

    /**
     * @deprecated Replaced by {@link DataType#INT16}, use that instead
     */
    @Deprecated
    SHORT,

    /**
     * @deprecated Replaced by {@link DataType#UINT8}, use that instead
     */
    @Deprecated
    UBYTE,

    /**
     * @deprecated Replaced by {@link DataType#INT8}, use that instead
     */
    @Deprecated
    BYTE,

    BOOL,
    UTF8,
    COMPRESSED,
    BFLOAT16,
    UINT16,
    UINT32,
    UINT64,
    UNKNOWN,
    UTF16,
    UTF32,

    /**
     * FP8 E4M3FN format (1-sign, 4-bit exponent, 3-bit mantissa, bias=7).
     * Used for quantized inference on SM 89+ (Ada Lovelace / Hopper).
     * Range: ±448, Precision: ~2-3 significant digits. No Inf representation.
     */
    FLOAT8,

    /**
     * FP8 E5M2 format (1-sign, 5-bit exponent, 2-bit mantissa, bias=15).
     * Used for gradients/accumulation on SM 89+ (Ada Lovelace / Hopper).
     * Range: ±57344, Precision: ~2 significant digits. Has Inf and NaN.
     */
    FLOAT8_E5M2;

    public static final DataType FLOAT16 = DataType.HALF;
    public static final DataType INT32 = DataType.INT;
    public static final DataType INT64 = DataType.LONG;
    public static final DataType INT16 = DataType.SHORT;
    public static final DataType INT8 = DataType.BYTE;
    public static final DataType UINT8 = DataType.UBYTE;
    public static final DataType FP8 = DataType.FLOAT8;
    public static final DataType FP8_E5M2 = DataType.FLOAT8_E5M2;


    /**
     * Values inherited from
     *  https://github.com/eclipse/deeplearning4j/blob/master/libnd4j/include/array/DataType.h
     * @param type the input int type
     * @return the appropriate data type
     */
    public static DataType fromInt(int type) {
        switch (type) {
            case 1: return BOOL;
            case 2: return FLOAT8;
            case 3: return HALF;
            case 4: return HALF;
            case 5: return FLOAT;
            case 6: return DOUBLE;
            case 7: return BYTE;
            case 8: return SHORT;
            case 9: return INT;
            case 10: return LONG;
            case 11: return UBYTE;
            case 12: return UINT16;
            case 13: return UINT32;
            case 14: return UINT64;
            case 17: return BFLOAT16;
            case 19: return FLOAT8_E5M2;
            case 50: return UTF8;
            case 51: return UTF16;
            case 52: return UTF32;
            case 100: return DataType.UNKNOWN;
            default: throw new UnsupportedOperationException("Unknown data type: [" + type + "]");
        }
    }

    public int toInt() {
        switch (this) {
            case BOOL: return 1;
            case HALF: return 3;
            case FLOAT: return 5;
            case DOUBLE: return 6;
            case BYTE: return 7;
            case SHORT: return 8;
            case INT: return 9;
            case LONG: return 10;
            case UBYTE: return 11;
            case UINT16: return 12;
            case UINT32: return 13;
            case UINT64: return 14;
            case BFLOAT16: return 17;
            case FLOAT8: return 2;
            case FLOAT8_E5M2: return 19;
            case UTF8: return 50;
            case UTF16: return 51;
            case UTF32: return 52;
            default: throw new UnsupportedOperationException("Non-covered data type: [" + this + "]");
        }
    }

    /**
     * @return Returns true if the datatype is a floating point type (double, float or half precision)
     */
    public boolean isFPType(){
        return this == FLOAT || this == DOUBLE || this == HALF || this == BFLOAT16 || this == FLOAT8 || this == FLOAT8_E5M2;
    }

    /**
     * @return Returns true if the datatype is an integer type (long, integer, short, ubyte or byte)
     */
    public boolean isIntType() {
        return this == LONG || this == INT || this == SHORT || this == UBYTE || this == BYTE || this == UINT16 || this == UINT32 || this == UINT64;
    }

    /**
     * Return true if the value is numerical and fully supported for array creation.<br>
     * Excludes string types (UTF8, UTF16, UTF32), BOOL, COMPRESSED, and UNKNOWN.<br>
     */
    public boolean isNumerical(){
        return this != UTF8 && this != UTF16 && this != UTF32 && this != BOOL && this != COMPRESSED && this != UNKNOWN;
    }

    /**
     * @return True if the datatype is a numerical type and is signed (supports negative values)
     */
    public boolean isSigned() {
        switch (this){
            case DOUBLE:
            case FLOAT:
            case HALF:
            case LONG:
            case INT:
            case SHORT:
            case BYTE:
            case BFLOAT16:
            case FLOAT8:
            case FLOAT8_E5M2:
                return true;
            case UBYTE:
            case BOOL:
            case UTF8:
            case UTF16:
            case UTF32:
            case COMPRESSED:
            case UINT16:
            case UINT32:
            case UINT64:
            case UNKNOWN:
            default:
                return false;
        }
    }

    /**
     * @return the max number of significant decimal digits
     */
    public int precision() {
        switch (this){
            case DOUBLE:
                return 17;
            case FLOAT:
                return 9;
            case HALF:
                return 5;
            case BFLOAT16:
                return 4;
            case FLOAT8:
            case FLOAT8_E5M2:
                return 2;
            case LONG:
            case INT:
            case SHORT:
            case BYTE:
            case UBYTE:
            case BOOL:
            case UTF8:
            case UTF16:
            case UTF32:
            case COMPRESSED:
            case UINT16:
            case UINT32:
            case UINT64:
            case UNKNOWN:
            default:
                return -1;
        }
    }

    /**
     * @return For fixed-width types, this returns the number of bytes per array element
     */
    public int width() {
        switch (this) {
            case DOUBLE:
            case LONG:
            case UINT64:
                return 8;
            case FLOAT:
            case INT:
            case UINT32:
                return 4;
            case HALF:
            case SHORT:
            case BFLOAT16:
            case UINT16:
                return 2;
            case UBYTE:
            case BYTE:
            case BOOL:
            case FLOAT8:
            case FLOAT8_E5M2:
                return 1;
            case UTF8:
            case UTF16:
            case UTF32:
            case COMPRESSED:
            case UNKNOWN:
            default:
                return -1;
        }
    }

    /**
     * @return True if this is an unsigned integer type (UINT8, UINT16, UINT32 or UINT64)
     */
    public boolean isUnsigned() {
        return this == UINT8 || this == UINT16 || this == UINT32 || this == UINT64;
    }

    /**
     * @return IEEE-754-style exponent bits for a floating type; 0 for a non-float type
     */
    public int exponentBits() {
        if (this == FLOAT8) return 4;
        if (this == FLOAT8_E5M2) return 5;
        if (this == FLOAT16) return 5;
        if (this == BFLOAT16) return 8;
        if (this == FLOAT) return 8;
        if (this == DOUBLE) return 11;
        return 0;
    }

    /**
     * @return IEEE-754-style explicit mantissa bits for a floating type; 0 for a non-float type
     */
    public int mantissaBits() {
        if (this == FLOAT8) return 3;
        if (this == FLOAT8_E5M2) return 2;
        if (this == FLOAT16) return 10;
        if (this == BFLOAT16) return 7;
        if (this == FLOAT) return 23;
        if (this == DOUBLE) return 52;
        return 0;
    }

    private static int kindRank(DataType type) {
        if (type == BOOL) return 0;
        if (type.isIntType()) return 1;
        if (type.isFPType()) return 2;
        return -1;
    }

    private static DataType narrowestFloatCovering(DataType a, DataType b) {
        int needExponent = Math.max(a.exponentBits(), b.exponentBits());
        int needMantissa = Math.max(a.mantissaBits(), b.mantissaBits());
        for (DataType candidate : new DataType[]{FLOAT8, FLOAT8_E5M2, FLOAT16, BFLOAT16, FLOAT, DOUBLE}) {
            if (candidate.exponentBits() >= needExponent && candidate.mantissaBits() >= needMantissa)
                return candidate;
        }
        return DOUBLE;
    }

    private static DataType smallestSignedWiderThan(int unsignedBytes) {
        for (DataType candidate : new DataType[]{INT8, INT16, INT32, INT64}) {
            if (candidate.width() > unsignedBytes) return candidate;
        }
        return null;
    }

    /**
     * The type-promotion join (ADR-0166): bool &lt; integer &lt; float by kind, a higher-kind
     * operand winning unchanged. Within a kind: two floats join to the narrowest float whose
     * exponent and mantissa bits both cover both operands (FLOAT16 joined with BFLOAT16 is
     * FLOAT, since neither individually dominates the other); two integers of the same
     * signedness widen to the wider one; mixed signedness widens to the smallest signed type
     * with strictly more value bits than the unsigned operand (never narrower than the signed
     * operand either), or DOUBLE when no signed type is wide enough (UINT64 vs any signed
     * type -- NumPy's int64/uint64 answer). Mirrors {@code DataTypeUtils::resultType} in
     * libnd4j exactly; {@link org.nd4j.linalg.api.shape.Shape#pickPairwiseDataType(DataType, DataType)}
     * delegates here.
     */
    public DataType resultType(DataType other) {
        if (this == other) return this;

        int kindThis = kindRank(this);
        int kindOther = kindRank(other);
        if (kindThis < 0 || kindOther < 0) return this;
        if (kindThis != kindOther) return kindThis > kindOther ? this : other;

        if (kindThis == 2) return narrowestFloatCovering(this, other);

        boolean thisUnsigned = this.isUnsigned();
        boolean otherUnsigned = other.isUnsigned();
        if (thisUnsigned == otherUnsigned) return this.width() >= other.width() ? this : other;

        DataType unsignedType = thisUnsigned ? this : other;
        DataType signedType = thisUnsigned ? other : this;
        DataType widerSigned = smallestSignedWiderThan(unsignedType.width());
        if (widerSigned == null) return DOUBLE;
        return widerSigned.width() >= signedType.width() ? widerSigned : signedType;
    }

    /**
     * Per-type accumulator policy (ADR-0166): narrow floats widen to FLOAT, DOUBLE stays
     * DOUBLE, narrow integers widen to their 32-bit same-signedness counterpart, and every
     * other type (INT32/64, UINT32/64, BOOL) accumulates as itself. Matches
     * {@code simdOps::AggregateType<T>} for every T it specializes.
     */
    public DataType accumulator() {
        if (this == FLOAT || this == DOUBLE) return this;
        if (isFPType()) return FLOAT;
        if (this == INT8) return INT32;
        if (this == UINT8) return UINT32;
        if (this == INT16) return INT32;
        if (this == UINT16) return UINT32;
        return this;
    }

    /**
     * The DOUBLE_OR_FLOAT32 accumulator policy (ADR-0166) over every storage a computation reads or
     * writes: DOUBLE when any of them is DOUBLE, FLOAT otherwise (integers and BOOL included).
     * Mirrors {@code kernelspec::doubleOrFloat32Accumulator} / {@code DoubleOrFloat32AccT} in libnd4j
     * (graph/kernelspec/AccumulatorPolicyTypes.h), which the native kernels of such ops fold in.
     */
    public static DataType doubleOrFloat32Accumulator(DataType... storages) {
        for (DataType storage : storages) {
            if (storage == DOUBLE) return DOUBLE;
        }
        return FLOAT;
    }

    /**
     * Returns the data type for a given numpy type
     * @param numpyDtypeName the numpy type name
     * @return the data type for the given numpy type
     */
    public static DataType fromNumpy(String numpyDtypeName) {
        switch (numpyDtypeName.toLowerCase()) {
            case "bool": return BOOL;
            case "byte":
            case "int8":
                return INT8;
            case "int16": return INT16;
            case "int32": return INT32;
            case "int64": return INT64;
            case "uint8": return UINT8;
            case "float16": return FLOAT16;
            case "float32": return FLOAT;
            case "float64": return DOUBLE;
            case "uint16": return UINT16;
            case "uint32": return UINT32;
            case "uint64": return UINT64;
            case "complex64":
            case "complex128":
            case "complex_":
            default:
                throw new IllegalStateException("Unknown datatype or no ND4J equivalent datatype exists: " + numpyDtypeName);
        }
    }
}
