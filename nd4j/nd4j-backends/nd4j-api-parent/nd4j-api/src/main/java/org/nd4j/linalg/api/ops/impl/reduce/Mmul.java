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

package org.nd4j.linalg.api.ops.impl.reduce;

import lombok.EqualsAndHashCode;
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.lang.reflect.Field;
import java.util.*;

@EqualsAndHashCode
public class Mmul extends DynamicCustomOp {

    /** Serialized iArg[3]: ordered K recurrence, +0 then explicit FMA, not a BLAS tuning hint. */
    public enum Arithmetic {
        LEGACY(0), SERIAL_FMA(1);
        private final long argument;
        Arithmetic(long argument) { this.argument = argument; }
    }

    /** Arguments are the sole authority; there is no mutable global or shadow policy field. */
    @EqualsAndHashCode.Include
    public Arithmetic arithmetic() {
        long value = numIArguments() > 3 ? getIArgument(3) : 0;
        Preconditions.checkState(value == 0 || value == 1, "Invalid matmul arithmetic: %s", value);
        return value == 1 ? Arithmetic.SERIAL_FMA : Arithmetic.LEGACY;
    }

    public Mmul(SameDiff sd, SDVariable a, SDVariable b, MMulTranspose transpose, Arithmetic arithmetic) {
        this(sd, a, b, transpose);
        addIArgument(Objects.requireNonNull(arithmetic, "arithmetic").argument);
    }

    public Mmul(INDArray a, INDArray b, INDArray c, double alpha, double beta,
                MMulTranspose transpose, Arithmetic arithmetic) {
        this(a, b, c, alpha, beta, transpose == null ? MMulTranspose.allFalse() : transpose);
        addIArgument(Objects.requireNonNull(arithmetic, "arithmetic").argument);
    }

    /**
     * Explicit output storage constructor. FLOAT output accepts HALF/BFLOAT16/FLOAT
     * operands with FP32 accumulation without materializing converted operands.
     * Under SERIAL_FMA, other output types must match both inputs; under LEGACY,
     * explicit output storage currently supports DataType.FLOAT.
     */
    public Mmul(SameDiff sd, SDVariable a, SDVariable b, MMulTranspose transpose,
                Arithmetic arithmetic, DataType outputType) {
        this(sd, a, b, transpose == null ? MMulTranspose.allFalse() : transpose, arithmetic);
        Objects.requireNonNull(outputType, "outputType");
        if (arithmetic != Arithmetic.SERIAL_FMA) {
            Preconditions.checkArgument(outputType == DataType.FLOAT,
                    "Explicit output storage with LEGACY arithmetic requires DataType.FLOAT, got %s", outputType);
        }
        addDArgument(outputType);
    }

    /** Array equivalent of the explicit output-storage contract. */
    public Mmul(INDArray a, INDArray b, INDArray c, double alpha, double beta,
                MMulTranspose transpose, Arithmetic arithmetic, DataType outputType) {
        this(a, b, c, alpha, beta, transpose, arithmetic);
        Objects.requireNonNull(outputType, "outputType");
        if (arithmetic != Arithmetic.SERIAL_FMA) {
            Preconditions.checkArgument(outputType == DataType.FLOAT,
                    "Explicit output storage with LEGACY arithmetic requires DataType.FLOAT, got %s", outputType);
        }
        addDArgument(outputType);
    }

    protected MMulTranspose mt;
    protected double alpha = 1.0;
    protected double beta = 0.0;

    public Mmul(SameDiff sameDiff,
                SDVariable i_v1,
                SDVariable i_v2,
                double alpha,
                double beta,
                MMulTranspose mt) {
        super(null, sameDiff, new SDVariable[]{i_v1, i_v2});
        this.mt = mt == null ? MMulTranspose.allFalse() : mt;
        this.alpha = alpha;
        this.beta = beta;
        addIArgument(ArrayUtil.fromBoolean(this.mt.isTransposeA()),
                ArrayUtil.fromBoolean(this.mt.isTransposeB()),
                ArrayUtil.fromBoolean(this.mt.isTransposeResult()));
        addTArgument(alpha, beta);
    }

    /**
     *
     * @param sameDiff
     * @param i_v1
     * @param i_v2
     * @param mt
     */
    public Mmul(SameDiff sameDiff,
                SDVariable i_v1,
                SDVariable i_v2,
                MMulTranspose mt) {
        this(sameDiff, i_v1, i_v2, 1.0, 0.0, mt);
    }


    /**
     *
     * @param sameDiff
     * @param i_v1
     * @param i_v2
     */
    public Mmul(SameDiff sameDiff,
                SDVariable i_v1,
                SDVariable i_v2) {
        this(sameDiff,i_v1,i_v2,MMulTranspose.allFalse());
    }

    public Mmul(INDArray x,
                INDArray y,
                INDArray z,
                double alpha,
                double beta,
                MMulTranspose mt) {
        addInputArgument(x, y);

        if (z != null)
            addOutputArgument(z);

        if (mt != null) {
            this.mt = mt;
            addIArgument(ArrayUtil.fromBoolean(mt.isTransposeA()),
                    ArrayUtil.fromBoolean(mt.isTransposeB()),
                    ArrayUtil.fromBoolean(mt.isTransposeResult()));
        }

        this.alpha = alpha;
        this.beta = beta;

        addTArgument(alpha, beta);
    }

    /**
     *
     * @param x
     * @param y
     * @param z
     */
    public Mmul(INDArray x,
                INDArray y,
                INDArray z,
                MMulTranspose mt) {
        this(x, y, z, 1.0, 0.0, mt);
    }

    public Mmul(INDArray x, INDArray y, boolean transposeX, boolean transposeY,  boolean transposeZ) {
        this(x, y, 1.0, 0.0, transposeX, transposeY, transposeZ);
    }

    public Mmul(INDArray x, INDArray y, double alpha, double beta, boolean transposeX, boolean transposeY,  boolean transposeZ) {
        addInputArgument(x, y);
        addIArgument(ArrayUtil.fromBoolean(transposeX),
                ArrayUtil.fromBoolean(transposeY),
                ArrayUtil.fromBoolean(transposeZ));
        mt = MMulTranspose.builder().transposeA(transposeX).transposeB(transposeY).transposeResult(transposeZ).build();
        addTArgument(alpha, beta);
        this.alpha = alpha;
        this.beta = beta;
    }

    public Mmul(INDArray x, INDArray y, double alpha, double beta) {
        this(x,y,null, alpha, beta,null);
    }

    public Mmul(INDArray x, INDArray y) {
        this(x, y, 1.0, 0.0);
    }

    public Mmul(SameDiff sameDiff, SDVariable x, SDVariable y, boolean transposeX, boolean transposeY,
                boolean transposeZ) {
        super(null,sameDiff,new SDVariable[]{x,y});
        addIArgument(ArrayUtil.fromBoolean(transposeX),
                ArrayUtil.fromBoolean(transposeY),
                ArrayUtil.fromBoolean(transposeZ));

        addTArgument(alpha, beta);
        mt = MMulTranspose.builder().transposeA(transposeX).transposeB(transposeY).transposeResult(transposeZ).build();
    }

    public Mmul() {
    }

    public Mmul(SameDiff sd, SDVariable a, SDVariable b, double alpha, double beta, boolean transA, boolean transB) {
        super(null,sd,new SDVariable[]{a,b});
        addIArgument(ArrayUtil.fromBoolean(transA),
                ArrayUtil.fromBoolean(transB),
                ArrayUtil.fromBoolean(false));
        this.alpha = alpha;
        this.beta = beta;
        addTArgument(alpha, beta);
        mt = MMulTranspose.builder().transposeA(transA).transposeB(transB).transposeResult(false).build();

    }

    public Mmul(INDArray a, INDArray b, double alpha, double beta, boolean transA, boolean transB) {
        addInputArgument(a, b);
        addIArgument(ArrayUtil.fromBoolean(transA),
                ArrayUtil.fromBoolean(transB),
                ArrayUtil.fromBoolean(false));
        this.alpha = alpha;
        this.beta = beta;
        addTArgument(alpha, beta);
        mt = MMulTranspose.builder().transposeA(transA).transposeB(transB).transposeResult(false).build();

    }

    @Override
    public Object getValue(Field property) {
        if (mt == null) {
            mt = MMulTranspose.builder().build();
        }

        return mt.getValue(property);
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        if(mt == null)
            return Collections.emptyMap();
        return mt.toProperties();
    }

    @Override
    public void configureFromArguments() {
        arithmetic(); // Validate restored contract without rewriting the serialized arguments.
        this.mt = MMulTranspose.builder()
                .transposeA(numIArguments() > 0 && getIArgument(0) > 0)
                .transposeB(numIArguments() > 1 && getIArgument(1) > 0)
                .transposeResult(numIArguments() > 2 && getIArgument(2) > 0)
                .build();
    }

    @Override
    public boolean isConfigProperties() {
        return true;
    }

    @Override
    public String configFieldName() {
        return "mt";
    }

    public void setPropertiesForFunction(Map<String,Object> properties) {
        if(mt == null)
            mt = MMulTranspose.builder().build();
        mt.setProperties(properties);
    }

    /**
     * For a 2D matrix of shape (M, N) we return (N, M).
     * For a 3D matrix with leading mini-batch dimension (mb, M, N)
     * we return (mb, N, M)
     *
     * @param shape input shape array
     * @return
     */
    public long[] transposeShapeArray(long[] shape) {
        if (shape.length == 2) {
            return ArrayUtil.reverseCopy(shape);
        } else if (shape.length == 3) {
            return new long[] {shape[0], shape[2], shape[1]};
        } else {
            throw new IllegalArgumentException("Matrix input has to be of length 2 or 3, got: " + shape.length );
        }

    }

    @Override
    public String onnxName() {
        return "MatMul";
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"MatMul", "BatchMatMul", "BatchMatMulV2"};
    }



    @Override
    public String opName() {
        return "matmul";
    }



    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        super.initFromTensorFlow(nodeDef, initWith, attributesForNode, graph);

        boolean isTransposeA;
        boolean isTransposeB;
        if(nodeDef.getOp().equalsIgnoreCase("MatMul")){
            isTransposeA = attributesForNode.get("transpose_a").getB();
            isTransposeB = attributesForNode.get("transpose_b").getB();

        } else {
            //BatchMatMul, BatchMatMulV2
            //In practice, BatchMatMul seems to use "adj_x" and "adj_y" instead of "transpose_a" and "transpose_b"
            if(attributesForNode.containsKey("transpose_a")){
                isTransposeA = attributesForNode.get("transpose_a").getB();
            } else {
                isTransposeA = attributesForNode.get("adj_x").getB();
            }
            if(attributesForNode.containsKey("transpose_b")){
                isTransposeB = attributesForNode.get("transpose_b").getB();
            } else {
                isTransposeB = attributesForNode.get("adj_y").getB();
            }
        }
        MMulTranspose mMulTranspose = MMulTranspose.builder()
                .transposeA(isTransposeA).transposeB(isTransposeB)
                .build();
        this.mt = mMulTranspose;
        iArguments.clear();
        addIArgument(ArrayUtil.fromBoolean(mt.isTransposeA()), ArrayUtil.fromBoolean(mt.isTransposeB()));
    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
        val isTransposeA = !attributesForNode.containsKey("transA") ? false : attributesForNode.get("transA").getI() > 0;
        val isTransposeB = !attributesForNode.containsKey("transB") ? false : attributesForNode.get("transB").getI() > 0;
        MMulTranspose mMulTranspose = MMulTranspose.builder()
                .transposeA(isTransposeA).transposeB(isTransposeB)
                .build();
        this.mt = mMulTranspose;
    }





    @Override
    public boolean requiresZeroedOutput() {
        double effectiveBeta = numTArguments() > 1 ? getTArgument(1) : beta;
        return Double.isNaN(effectiveBeta) || effectiveBeta != 0.0;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        Preconditions.checkState(arithmetic() == Arithmetic.LEGACY,
                "SERIAL_FMA is an inference arithmetic contract; its rounded recurrence has no matmul_bp contract");
        // The alpha/beta fields are not restored from a saved graph; the serialized tArgs are.
        double alpha = numTArguments() > 0 ? getTArgument(0) : 1.0;
        SDVariable x = arg(0);
        SDVariable y = arg(1);
        SDVariable eps = gradients.get(0);
        // When exactly one operand is a frozen CONSTANT (e.g., frozen transformer weights in LoRA/PEFT
        // or linear-probe fine-tuning), emitting matmul_bp would still compute and allocate a full-size
        // dead weight gradient (tens to hundreds of MB per layer) that accumulateInputGradients discards.
        // For a 2D constant operand, matmul_bp's live-operand branch (matmul.cpp lines 439-491) is an
        // unconditional single matmul for all operand ranks >= 1, so emit that matmul directly.
        boolean xConst = x.getVariableType() == VariableType.CONSTANT;
        boolean yConst = y.getVariableType() == VariableType.CONSTANT;
        if (xConst != yConst) {
            boolean transX = numIArguments() > 0 ? getIArgument(0) != 0 : (mt != null && mt.isTransposeA());
            boolean transY = numIArguments() > 1 ? getIArgument(1) != 0 : (mt != null && mt.isTransposeB());
            boolean transZ = numIArguments() > 2 ? getIArgument(2) != 0 : (mt != null && mt.isTransposeResult());
            if (yConst) {
                long[] yShape = y.getShape();
                if (yShape != null && yShape.length == 2) {
                    MMulTranspose dxMt = MMulTranspose.builder()
                            .transposeA(transZ).transposeB(!transY).transposeResult(transX).build();
                    SDVariable dx = new Mmul(sameDiff, eps, y, alpha, 0.0, dxMt).outputVariable();
                    if (x.dataType() != null && x.dataType().isFPType() && dx.dataType() != x.dataType()) {
                        dx = dx.castTo(x.dataType());
                    }
                    return Arrays.asList(dx, null);
                }
            } else {
                long[] xShape = x.getShape();
                if (xShape != null && xShape.length == 2) {
                    MMulTranspose dyMt = MMulTranspose.builder()
                            .transposeA(!transX).transposeB(transZ).transposeResult(transY).build();
                    SDVariable dy = new Mmul(sameDiff, x, eps, alpha, 0.0, dyMt).outputVariable();
                    if (y.dataType() != null && y.dataType().isFPType() && dy.dataType() != y.dataType()) {
                        dy = dy.castTo(y.dataType());
                    }
                    return Arrays.asList(null, dy);
                }
            }
        }
        return Arrays.asList(new MmulBp(sameDiff, x, y, eps, mt, alpha).outputVariables());
    }


    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String,Map<String,PropertyMapping>> ret = new HashMap<>();
        Map<String,PropertyMapping> map = new HashMap<>();

        val transposeA = PropertyMapping.builder()
                .onnxAttrName("transA")
                .tfAttrName("transpose_a")
                .propertyNames(new String[]{"transposeA"})
                .build();

        val transposeB = PropertyMapping.builder()
                .onnxAttrName("transB")
                .tfAttrName("transpose_b")
                .propertyNames(new String[]{"transposeB"})
                .build();

        map.put("transposeA",transposeA);
        map.put("transposeB",transposeB);

        for(String s : tensorflowNames()) {
            ret.put(s,map);
        }
        ret.put(onnxName(),map);

        return ret;
    }

    private static boolean serialFloatStorage(DataType type) {
        return type == DataType.HALF || type == DataType.BFLOAT16 || type == DataType.FLOAT;
    }

    private static DataType serialOutputDataType(List<DataType> dataTypes, List<DataType> outputTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 2,
                "SERIAL_FMA requires two operand storage dtypes: %s", dataTypes);
        Preconditions.checkState(outputTypes.size() <= 1, "SERIAL_FMA accepts at most one output dtype");
        DataType type = dataTypes.get(0);
        DataType other = dataTypes.get(1);
        if (!outputTypes.isEmpty() && outputTypes.get(0) == DataType.FLOAT) {
            Preconditions.checkState(serialFloatStorage(type) && serialFloatStorage(other),
                    "SERIAL_FMA FLOAT output requires HALF/BFLOAT16/FLOAT operands: %s", dataTypes);
        } else {
            Preconditions.checkState(type == other && (serialFloatStorage(type) || type == DataType.DOUBLE),
                    "SERIAL_FMA requires matching HALF/BFLOAT16/FLOAT/DOUBLE storage: %s", dataTypes);
            Preconditions.checkState(outputTypes.isEmpty() || outputTypes.get(0) == type,
                    "SERIAL_FMA requires matching output storage or explicit FLOAT output");
        }
        return outputTypes.isEmpty() ? type : outputTypes.get(0);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        if (arithmetic() == Arithmetic.SERIAL_FMA)
            return Collections.singletonList(serialOutputDataType(dataTypes, dArguments));
        if(!dArguments.isEmpty())
            return Collections.singletonList(dArguments.get(0));
        Preconditions.checkState(dataTypes != null && dataTypes.size() >= 2, "Expected at least 2 inputs to mmul op, got %s", dataTypes);
        // matmul's native DECLARE_TYPES (ops/declarable/generic/blas/matmul.cpp) allows
        // ALL_FLOATS and ALL_INTS on both inputs and the output -- integer matmul (ADR-0123)
        // uses a narrow same-dtype accumulator or the shared INT64 mixed-storage
        // compute type (helpers::mixedGemmComputeType), never a floating accumulator. This Java
        // dtype-inference method must accept the same two type families the native op does, or a
        // SameDiff graph can never construct an integer-output matmul node in the first place,
        // regardless of how complete the native/backend support is.
        Preconditions.checkState((dataTypes.get(0).isFPType() || dataTypes.get(0).isIntType())
                        && (dataTypes.get(1).isFPType() || dataTypes.get(1).isIntType()),
                "Inputs to mmul op must both be a floating point or integer type: got %s", dataTypes);
        // Promote to the wider input dtype (by byte width) so a mixed-dtype matmul (e.g. HALF
        // activation × FLOAT32 weight) computes and outputs at the higher precision instead of
        // truncating to the first input's dtype — the latter bypasses MmulHelper::mmulMxM's
        // mixed-dtype normalization (gated on cType==FLOAT32/DOUBLE) and yields NaN/garbage.
        return Collections.singletonList(promoteMatmulOutputDataType(dataTypes.get(0), dataTypes.get(1)));
    }

    /**
     * Promote a mixed-dtype matmul output to the higher-precision input dtype. Mirrors
     * {@code helpers::matmulOutputType} (ops/declarable/helpers/matmul.h), which now delegates to
     * {@code DataTypeUtils::resultType}'s join (ADR-0166 migration item 2): a floating input
     * outranks an integer input regardless of width, two float inputs join to the narrowest float
     * covering both (exponent and mantissa bits), and two integer inputs join to the wider
     * same-signedness type, or (mixed signedness) the smallest signed type wider than the unsigned
     * operand. This replaces the previous first-input-wins-the-tie, byte-width-only rule, which was
     * not symmetric for two float inputs (HALF, BFLOAT16) and discarded signedness for two integer
     * inputs (UINT8, INT8) — resultType widens both cases instead of narrowing either operand. This
     * mirrors the C++ matmul DECLARE_SHAPE_FN (whose dtypeZ is this same rule) and the FLOAT32/
     * DOUBLE mixed-dtype normalization in MmulHelper::mmulMxM. It is matmul-specific and
     * deliberately does NOT use {@code Shape.pickPairwiseDataType}'s Number overload, whose
     * weak-scalar promotion rules (a double literal must not upcast a float array) are wrong for
     * array&times;array matmul.
     */
    private static DataType promoteMatmulOutputDataType(DataType a, DataType b) {
        return a.resultType(b);
    }

    /**
     * Calculate matmul output shape directly from input arrays in Java, avoiding JNI overhead.
     * For A[..., M, K] x B[..., K, N] -&gt; output[..., M, N] with batch dimension broadcasting.
     */
    @Override
    public List<DataBuffer> calculateOutputShapeFromInputs(OpContext oc) {
        if (oc == null || oc.numInputArguments() < 2) {
            return null;
        }

        INDArray a = oc.getInputArray(0);
        INDArray b = oc.getInputArray(1);
        if (a == null || b == null) {
            return null;
        }

        long[] aShape = a.shape();
        long[] bShape = b.shape();

        if (aShape.length < 2 || bShape.length < 2) {
            return null; // Fall back to C++ for edge cases
        }

        // Get transpose flags from iArgs
        List<Long> iArgs = oc.getIArguments();
        long arithmeticArg = iArgs != null && iArgs.size() > 3 ? iArgs.get(3) : 0;
        Preconditions.checkState(arithmeticArg == 0 || arithmeticArg == 1,
                "Invalid matmul arithmetic: %s", arithmeticArg);
        boolean serial = arithmeticArg == 1;
        boolean transposeA = iArgs != null && iArgs.size() > 0 && iArgs.get(0) != 0;
        boolean transposeB = iArgs != null && iArgs.size() > 1 && iArgs.get(1) != 0;
        boolean transposeResult = iArgs != null && iArgs.size() > 2 && iArgs.get(2) != 0;

        int aRank = aShape.length;
        int bRank = bShape.length;

        // Get M, K from A (after transpose if needed)
        long aM = transposeA ? aShape[aRank - 1] : aShape[aRank - 2];
        long aK = transposeA ? aShape[aRank - 2] : aShape[aRank - 1];

        // Get K, N from B (after transpose if needed)
        long bK = transposeB ? bShape[bRank - 1] : bShape[bRank - 2];
        long bN = transposeB ? bShape[bRank - 2] : bShape[bRank - 1];

        // K dimensions must match
        if (aK != bK) {
            return null; // Dimensions don't match - fall back to C++ for error handling
        }

        // Compute batch dimensions with broadcasting
        int maxBatchRank = Math.max(aRank, bRank) - 2;
        long[] outputShape = new long[maxBatchRank + 2];

        // Broadcast batch dimensions (from the end, excluding last 2)
        for (int i = 0; i < maxBatchRank; i++) {
            int aIdx = aRank - 3 - i;
            int bIdx = bRank - 3 - i;
            long aDim = aIdx >= 0 ? aShape[aIdx] : 1;
            long bDim = bIdx >= 0 ? bShape[bIdx] : 1;

            if (aDim != bDim && aDim != 1 && bDim != 1) {
                return null; // Not broadcastable - fall back to C++
            }
            outputShape[maxBatchRank - 1 - i] = Math.max(aDim, bDim);
        }

        // Set M and N dimensions
        outputShape[maxBatchRank] = aM;
        outputShape[maxBatchRank + 1] = bN;

        // Apply result transpose if needed
        if (transposeResult) {
            long temp = outputShape[maxBatchRank];
            outputShape[maxBatchRank] = outputShape[maxBatchRank + 1];
            outputShape[maxBatchRank + 1] = temp;
        }

        // Promote to the wider input dtype (by byte width) so this Java output-shape shortcut
        // matches calculateOutputDataTypes and the C++ matmul DECLARE_SHAPE_FN. Using the first
        // input's dtype would allocate a HALF output for a HALF×FLOAT32 matmul, which bypasses
        // MmulHelper::mmulMxM's FLOAT32 mixed-dtype normalization (gated on cType==FLOAT32) and
        // yields NaN. All three dtype-inference sites must agree on the promoted output dtype.
        DataType dtype = serial
                ? serialOutputDataType(Arrays.asList(a.dataType(), b.dataType()), oc.getDArguments())
                : promoteMatmulOutputDataType(a.dataType(), b.dataType());
        char order = serial && (a.ordering() != 'c' || b.ordering() != 'c') ? 'f' : 'c';
        long[] strides = Nd4j.getStrides(outputShape, order);
        // Decide emptiness from outputShape alone (matching matmul.cpp DECLARE_SHAPE_FN):
        // K == 0 with non-zero M and N produces a non-empty zero-filled [M, N] output.
        boolean isEmpty = false;
        for (long dim : outputShape) {
            if (dim == 0) { isEmpty = true; break; }
        }
        LongShapeDescriptor descriptor = LongShapeDescriptor.fromShape(outputShape, strides, 1, order, dtype, isEmpty);
        DataBuffer shapeInfo = Shape.createShapeInformation(descriptor);
        return Collections.singletonList(shapeInfo);
    }
}
