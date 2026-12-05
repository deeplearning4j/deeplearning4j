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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.shape.SequenceMask;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * FP8 legalization (ADR-0166, "FP8 legalization"; OpDescriptor.h's Fp8Legalization). Every op below admits FP8 only
 * through ANY and has no FP8 kernel of its own; each declares in its DECLARE_TYPES how an FP8 call runs, and
 * DeclarableOp::execute's Fp8LegalizationGuard applies it.
 *
 * <ul>
 *   <li>STORAGE_COPY rows move elements without reading values. The oracle is the same op on UINT8 arrays holding the
 *   same bytes, compared bit for bit; the first data array of every row holds all 256 codes, so every NaN code
 *   (0x7F/0xFF in e4m3; 0x7D/0x7E/0x7F/0xFD/0xFE/0xFF in e5m2), both zeros, the subnormals and the e5m2 infinities
 *   must survive.</li>
 *   <li>WIDEN_COMPUTE rows compute in FLOAT32 and round each FP8 output once. The oracle is the same op on the inputs'
 *   exact FLOAT32 values (castTo(FLOAT)), cast to the output dtype the FP8 call produced (castTo: TransformAny's
 *   Assign, the conversion the guard narrows with), compared exactly. Data draws finite codes.</li>
 *   <li>pad and scatter_update pick their mode per call (a T-argument pad value, an arithmetic op code): both branches
 *   run.</li>
 *   <li>In place: cumprod (WIDEN_COMPUTE) rounds into the caller's own FP8 buffer; reverse (STORAGE_COPY) writes its
 *   bytes.</li>
 * </ul>
 *
 * <p>Expected state before the legalization: RED, every FP8 row reporting "threw ... Unexpected error with data type
 * FLOAT8" (or l2_loss's reduceNumber target check). With it: GREEN on nd4j-native and nd4j-cuda-12.9. The controls
 * (FLOAT32 calls of a STORAGE_COPY and a WIDEN_COMPUTE op, and an FP8 permute, which stays NONE) are GREEN either
 * way.
 */
@NativeTag
public class Fp8LegalizationTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    private enum Mode {
        STORAGE_COPY, WIDEN_COMPUTE
    }

    /** The output dtype an FP8 call must produce. */
    private enum Out {
        /** The input's FP8 type. */
        SAME,
        /** The floating output rule's pick for an FP8 input on an ALL_FLOATS output (DataTypeAdmission.h). */
        HALF,
        /** ismax's framework-allocated default. */
        BOOL,
        /**
         * FLOAT32: zero_fraction's shape function types its scalar FLOAT32 for every input; a convolution of an FP8 data
         * input against FLOAT32 weights (helpers::matmulOutputType of the widened pair); onehot's default output dtype.
         */
        FLOAT32
    }

    /** How one execution makes a row's data arrays. */
    private enum Flavor {
        /** FP8 arrays holding the row's codes: the call under test. */
        FP8,
        /** UINT8 arrays holding the same bytes: the STORAGE_COPY oracle. */
        BYTES,
        /** FLOAT32 arrays holding the codes' exact values: the WIDEN_COMPUTE oracle. */
        WIDE
    }

    private interface Builder {
        DynamicCustomOp build(Maker m);
    }

    private static final class Row {
        final String name;
        final Mode mode;
        final Out out;
        final Builder builder;

        Row(String name, Mode mode, Out out, Builder builder) {
            this.name = name;
            this.mode = mode;
            this.out = out;
            this.builder = builder;
        }
    }

    /** Makes a row's data arrays from a code pool, the same codes for every flavor of one row. */
    private static final class Maker {
        private final DataType type;
        private final Flavor flavor;
        private final int[] pool;
        private int arrays;

        Maker(DataType type, Flavor flavor, int[] pool) {
            this.type = type;
            this.flavor = flavor;
            this.pool = pool;
        }

        /** The next data array: consecutive pool codes, the first array starting at the pool's first code. */
        INDArray data(long... shape) {
            long length = 1;
            for (long d : shape) length *= d;
            int start = 37 * arrays++;
            byte[] bytes = new byte[(int) length];
            for (int i = 0; i < bytes.length; i++) bytes[i] = (byte) pool[(start + i) % pool.length];
            if (flavor == Flavor.BYTES) return fromBytes(DataType.UINT8, bytes).reshape('c', shape);
            INDArray fp8 = fromBytes(type, bytes).reshape('c', shape);
            return flavor == Flavor.FP8 ? fp8 : fp8.castTo(DataType.FLOAT);
        }

        /** The output dtype a row requests explicitly (sequence_mask). */
        DataType requestedType() {
            return flavor == Flavor.FP8 ? type : flavor == Flavor.BYTES ? DataType.UINT8 : DataType.FLOAT;
        }
    }

    private static DynamicCustomOp.DynamicCustomOpsBuilder op(String name) {
        return DynamicCustomOp.builder(name);
    }

    private static INDArray paddings() {
        return Nd4j.createFromArray(new int[][] {{1, 2}, {0, 3}});
    }

    /** A FLOAT32 operand that is not FP8 data (convolution weights, gradients): the same values in every flavor. */
    private static INDArray floats(long... shape) {
        long length = 1;
        for (long d : shape) length *= d;
        return Nd4j.linspace(DataType.FLOAT, -1.0, 1.0, length).reshape('c', shape);
    }

    private static Row s(String name, Builder builder) {
        return new Row(name, Mode.STORAGE_COPY, Out.SAME, builder);
    }

    private static Row w(String name, Out out, Builder builder) {
        return new Row(name, Mode.WIDEN_COMPUTE, out, builder);
    }

    /**
     * The nn/ ANY-input ops (convolution, pooling, upsampling, normalization). An op whose shape function would not
     * pick the FP8 type (matmulOutputType for an FP8 x FLOAT32 convolution) gets a caller-supplied output of the
     * requested type, so every WIDEN_COMPUTE row is Out.SAME. Pooling iArgs: kH, kW, sH, sW, pH, pW, dH, dW, isSame,
     * extraParam0, NHWC (0 = NCHW); convolution iArgs: kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, NHWC (0 = NCHW);
     * upsampling2d iArgs: factorH, factorW (NHWC by default).
     */
    private static List<Row> nnRows() {
        List<Row> rows = new ArrayList<>();
        rows.add(s("upsampling2d", m -> op("upsampling2d").addInputs(m.data(1, 4, 4, 2)).addIntegerArguments(2, 2)
                .build()));
        rows.add(w("upsampling2d_bp", Out.SAME, m -> op("upsampling2d_bp")
                .addInputs(m.data(1, 4, 4, 2), m.data(1, 8, 8, 2))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 4, 4, 2)).build()));
        rows.add(w("maxpool2d", Out.SAME, m -> op("maxpool2d").addInputs(m.data(1, 2, 4, 4))
                .addIntegerArguments(2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 0).build()));
        rows.add(w("maxpool2d FP8 output", Out.SAME, m -> op("maxpool2d").addInputs(m.data(1, 2, 4, 4))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 2, 2, 2))
                .addIntegerArguments(2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 0).build()));
        rows.add(w("avgpool2d", Out.SAME, m -> op("avgpool2d").addInputs(m.data(1, 2, 4, 4))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 2, 2, 2))
                .addIntegerArguments(2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 0).build()));
        rows.add(w("maxpool2d_bp", Out.SAME, m -> op("maxpool2d_bp").addInputs(m.data(1, 2, 4, 4), m.data(1, 2, 2, 2))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 2, 4, 4))
                .addIntegerArguments(2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 0).build()));
        // depthwise weights [kH, kW, iC, mC]; deconv2d weights [kH, kW, oC, iC].
        rows.add(w("depthwise_conv2d", Out.SAME, m -> op("depthwise_conv2d")
                .addInputs(m.data(1, 2, 4, 4), floats(2, 2, 2, 2))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 4, 3, 3))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0, 0).build()));
        rows.add(w("deconv2d", Out.SAME, m -> op("deconv2d").addInputs(m.data(1, 2, 3, 3), floats(2, 2, 3, 2))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 3, 4, 4))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0, 0).build()));
        // lrn tArgs: bias, alpha, beta; iArg: depth.
        // A framework-allocated lrn output is the output rule's HALF for an FP8 input; a caller FP8 output is admitted.
        rows.add(w("lrn", Out.HALF, m -> op("lrn").addInputs(m.data(1, 4, 3, 3)).addIntegerArguments(2)
                .addFloatingPointArguments(1.0, 1.0, 0.5).build()));
        rows.add(w("lrn FP8 output", Out.SAME, m -> op("lrn").addInputs(m.data(1, 4, 3, 3))
                .addOutputs(Nd4j.create(m.requestedType(), 1, 4, 3, 3)).addIntegerArguments(2)
                .addFloatingPointArguments(1.0, 1.0, 0.5).build()));
        rows.add(w("biasadd_bp", Out.SAME, m -> op("biasadd_bp").addInputs(m.data(2, 3), m.data(3), m.data(2, 3))
                .build()));
        return rows;
    }

    /**
     * The activations. A same-mode forward op (relu, relu6, thresholdedrelu, cube, crelu; crelu doubles the last extent)
     * keeps input 0's FP8 type: Out.SAME. Every other forward op, prelu and every *_bp has a floating-only output, which
     * the output rule gives HALF for an FP8 input (DataTypeAdmission.h): Out.HALF, computed in FLOAT32 and rounded once
     * (the guard computes that output in the compute type too). An "FP8 output" row passes a caller-supplied FP8
     * output, which the legalization admits and rounds into: Out.SAME. relu6 needs its cutoff tArg; prelu's alpha has
     * the input's shape without the batch axis.
     */
    private static List<Row> activationRows() {
        List<Row> rows = new ArrayList<>();
        for (String name : new String[] {"relu", "cube", "thresholdedrelu"}) {
            rows.add(w(name, Out.SAME, m -> op(name).addInputs(m.data(16, 16)).build()));
        }
        for (String name : new String[] {"elu", "selu", "lrelu", "hardtanh", "rationaltanh", "rectifiedtanh",
                "softsign", "softplus", "sigmoid", "hardsigmoid", "tanh"}) {
            rows.add(w(name, Out.HALF, m -> op(name).addInputs(m.data(16, 16)).build()));
        }
        for (String name : new String[] {"relu", "relu6", "cube", "thresholdedrelu", "elu", "selu", "lrelu",
                "hardtanh", "rationaltanh", "rectifiedtanh", "softsign", "softplus", "sigmoid", "hardsigmoid",
                "tanh"}) {
            rows.add(w(name + "_bp", Out.HALF, m -> op(name + "_bp").addInputs(m.data(16, 16), m.data(16, 16)).build()));
        }
        rows.add(w("tanh FP8 output", Out.SAME, m -> op("tanh").addInputs(m.data(16, 16))
                .addOutputs(Nd4j.create(m.requestedType(), 16, 16)).build()));
        rows.add(w("sigmoid_bp FP8 output", Out.SAME, m -> op("sigmoid_bp").addInputs(m.data(16, 16), m.data(16, 16))
                .addOutputs(Nd4j.create(m.requestedType(), 16, 16)).build()));
        rows.add(w("relu6", Out.SAME, m -> op("relu6").addInputs(m.data(16, 16)).addFloatingPointArguments(0.0).build()));
        rows.add(w("crelu", Out.SAME, m -> op("crelu").addInputs(m.data(16, 16)).build()));
        rows.add(w("prelu", Out.HALF, m -> op("prelu").addInputs(m.data(4, 4), m.data(4)).build()));
        rows.add(w("prelu_bp", Out.HALF, m -> op("prelu_bp").addInputs(m.data(4, 4), m.data(4), m.data(4, 4)).build()));
        return rows;
    }

    /**
     * The nn/ root ops whose FP8 outputs are legalized: xw_plus_b's result and every adapter/xw_plus_b gradient keep
     * the FP8 operand type. Shapes: batch 4, in 8, out 4, rank 2; lokr factors (2, 2) with C [2,2], A [2,4], B [2,2].
     */
    private static List<Row> nnRootRows() {
        List<Row> rows = new ArrayList<>();
        rows.add(w("xw_plus_b", Out.SAME, m -> op("xw_plus_b").addInputs(m.data(4, 8), m.data(8, 4), m.data(4)).build()));
        rows.add(w("xw_plus_b_bp", Out.SAME, m -> op("xw_plus_b_bp")
                .addInputs(m.data(4, 8), m.data(8, 4), m.data(4), m.data(4, 4)).build()));
        rows.add(w("lora_matmul_bp", Out.SAME, m -> op("lora_matmul_bp")
                .addInputs(m.data(4, 8), m.data(4, 8), m.data(2, 8), m.data(4, 2), m.data(4, 4)).build()));
        rows.add(w("lokr_matmul_bp", Out.SAME, m -> op("lokr_matmul_bp")
                .addInputs(m.data(4, 8), m.data(4, 8), m.data(2, 2), m.data(2, 4), m.data(2, 2), m.data(4, 4))
                .addIntegerArguments(2, 2).build()));
        rows.add(w("loha_matmul_bp", Out.SAME, m -> op("loha_matmul_bp")
                .addInputs(m.data(4, 8), m.data(4, 8), m.data(2, 8), m.data(4, 2), m.data(2, 8), m.data(4, 2),
                        m.data(4, 4)).build()));
        rows.add(w("dora_matmul_bp", Out.SAME, m -> op("dora_matmul_bp")
                .addInputs(m.data(4, 8), m.data(4, 8), m.data(2, 8), m.data(4, 2), m.data(4), m.data(4, 4)).build()));
        return rows;
    }

    private static List<Row> rows() {
        List<Row> rows = new ArrayList<>();
        rows.add(s("embedding_lookup", m -> op("embedding_lookup")
                .addInputs(m.data(16, 16), Nd4j.createFromArray(3L, 0L, 15L, 7L, 7L, 1L)).addIntegerArguments(0).build()));
        rows.add(s("identity_n", m -> op("identity_n").addInputs(m.data(16, 16), m.data(4, 5)).build()));
        rows.add(s("parallel_stack", m -> op("parallel_stack").addInputs(m.data(16, 16), m.data(16, 16)).build()));
        // proc-499's sampled shape for the rows it reported (40169dd2 a): [4,8].
        rows.add(s("parallel_stack [4,8]", m -> op("parallel_stack").addInputs(m.data(4, 8), m.data(4, 8)).build()));
        rows.add(s("stack", m -> op("stack").addInputs(m.data(16, 16), m.data(16, 16)).addIntegerArguments(0).build()));
        rows.add(s("repeat", m -> op("repeat").addInputs(m.data(16, 16)).addIntegerArguments(2, 0).build()));
        rows.add(s("reverse", m -> op("reverse").addInputs(m.data(16, 16)).addIntegerArguments(1).build()));
        rows.add(s("reverse_bp", m -> op("reverse_bp").addInputs(m.data(16, 16), m.data(16, 16))
                .addIntegerArguments(0).build()));
        // reverse_bp's three-input form (x, axes, eps): the axes are a CONTROL input carried as their FLOAT32 value, so
        // an FP8 1.0 reverses axis 1 (a byte view read it as axis 56 / 60) while eps's codes, NaNs included, move bit
        // for bit. The UINT8 oracle's axes are the byte 1.
        rows.add(s("reverse_bp FP8 axes", m -> op("reverse_bp").addInputs(m.data(16, 16),
                Nd4j.createFromArray(1.0f).castTo(m.requestedType()), m.data(16, 16)).build()));
        rows.add(s("roll", m -> op("roll").addInputs(m.data(16, 16)).addIntegerArguments(3, 1).build()));
        rows.add(s("tile", m -> op("tile").addInputs(m.data(16, 16)).addIntegerArguments(2, 1).build()));
        // tile_to_shape broadcasts its input to the target (NDArray::tile(target) requires each trailing-aligned extent
        // to be equal or 1, as tile_to_shape_bp's evalBroadcastBackwardAxis assumes): unit axes tile, others match.
        rows.add(s("tile_to_shape", m -> op("tile_to_shape").addInputs(m.data(1, 16)).addIntegerArguments(32, 16)
                .build()));
        rows.add(s("tile_to_shape [4,8]", m -> op("tile_to_shape").addInputs(m.data(4, 1)).addIntegerArguments(4, 8)
                .build()));
        rows.add(s("pad CONSTANT", m -> op("pad").addInputs(m.data(16, 16), paddings()).addIntegerArguments(0).build()));
        rows.add(s("pad REFLECT", m -> op("pad").addInputs(m.data(16, 16), paddings()).addIntegerArguments(1).build()));
        rows.add(s("scatter_update assign", m -> op("scatter_update").addInputs(m.data(16, 16), m.data(2, 16))
                .addIntegerArguments(6, 1, 1, 2, 3, 9).build()));

        rows.add(w("pad CONSTANT tArg value", Out.SAME, m -> op("pad").addInputs(m.data(16, 16), paddings())
                .addIntegerArguments(0).addFloatingPointArguments(1.5).build()));
        rows.add(w("scatter_update add", Out.SAME, m -> op("scatter_update").addInputs(m.data(16, 16), m.data(2, 16))
                .addIntegerArguments(0, 1, 1, 2, 3, 9).build()));
        // The r4 per-call policies. slice_bp and strided_slice_bp place dL/dz into a zeroed x-shaped gradient (+0 is the
        // byte 0x00): one dtype throughout copies bytes, while a FLOAT32 dL/dz beside an FP8 x converts (the gradient
        // keeps x's FP8 type, operand_gradient_type.h), so it widens. FP8 begin/size/end/strides tensors are storage-copy
        // controls read as their values (a byte view read e4m3 2.0 as 64), so those calls still copy bytes; the UINT8
        // oracle's controls are the same numbers as bytes. Windows of [16, 16]: rows 2..9 with columns 4..7 (slice_bp,
        // the four-input strided_slice_bp) or 4, 6, 8, 10 (strided_slice_bp with strides), every bound exact in both FP8
        // formats. top_k ranks values, so it widens; its INT64 indices are compared exactly.
        rows.add(s("slice_bp", m -> op("slice_bp").addInputs(m.data(16, 16), m.data(8, 4))
                .addIntegerArguments(2, 4, 8, 4).build()));
        rows.add(w("slice_bp FLOAT32 gradient", Out.SAME, m -> op("slice_bp").addInputs(m.data(16, 16), floats(8, 4))
                .addIntegerArguments(2, 4, 8, 4).build()));
        rows.add(s("slice_bp FP8 begin/size", m -> op("slice_bp").addInputs(m.data(16, 16),
                Nd4j.createFromArray(2.0f, 4.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(8.0f, 4.0f).castTo(m.requestedType()), m.data(8, 4)).build()));
        rows.add(s("strided_slice_bp", m -> op("strided_slice_bp").addInputs(m.data(16, 16), m.data(8, 4))
                .addIntegerArguments(0, 0, 0, 0, 0, 2, 4, 10, 12, 1, 2).build()));
        rows.add(w("strided_slice_bp FLOAT32 gradient", Out.SAME, m -> op("strided_slice_bp")
                .addInputs(m.data(16, 16), floats(8, 4)).addIntegerArguments(0, 0, 0, 0, 0, 2, 4, 10, 12, 1, 2).build()));
        rows.add(s("strided_slice_bp FP8 begin/end/strides", m -> op("strided_slice_bp").addInputs(
                m.data(16, 16), m.data(8, 4), Nd4j.createFromArray(2.0f, 4.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(10.0f, 12.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(1.0f, 2.0f).castTo(m.requestedType())).addIntegerArguments(0, 0, 0, 0, 0).build()));
        // The four-input tensor form (x, dL/dz, begin, end): strides default to 1 (the width fix of draft A), so the
        // window is rows 2..9, columns 4..7.
        rows.add(s("strided_slice_bp FP8 begin/end 4-input", m -> op("strided_slice_bp").addInputs(
                m.data(16, 16), m.data(8, 4), Nd4j.createFromArray(2.0f, 4.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(10.0f, 8.0f).castTo(m.requestedType())).addIntegerArguments(0, 0, 0, 0, 0).build()));
        rows.add(w("top_k", Out.SAME, m -> op("top_k").addInputs(m.data(16, 16)).addIntegerArguments(5)
                .addBooleanArguments(true).build()));
        rows.add(w("cumprod", Out.SAME, m -> op("cumprod").addInputs(m.data(16, 16)).addIntegerArguments(0, 0, 1).build()));
        rows.add(w("ismax", Out.BOOL, m -> op("ismax").addInputs(m.data(16, 16)).addIntegerArguments(1).build()));
        rows.add(w("l2_loss", Out.HALF, m -> op("l2_loss").addInputs(m.data(16, 16)).build()));
        // norm and reduce_sqnorm keep a floating input's type: DeclarableReductionOp::calculateOutputShape and
        // reduce_sqnorm's shape function pick DataTypeUtils::pickFloatingType(input), the input itself for FP8.
        rows.add(w("norm", Out.SAME, m -> op("norm").addInputs(m.data(16, 16)).addFloatingPointArguments(3.0)
                .addIntegerArguments(1).build()));
        rows.add(w("norm [4,8]", Out.SAME, m -> op("norm").addInputs(m.data(4, 8)).addFloatingPointArguments(3.0)
                .addIntegerArguments(1).build()));
        // range over FP8 operands (WIDEN_COMPUTE): the shape function reads start/limit/delta exactly from FP8 storage
        // (NDArray::e's FP8 decode), so the count is 11; the output takes the operands' FP8 type and rounds once. The
        // operand values are exact in both formats, so every flavor holds the same numbers.
        rows.add(w("range FP8 operands", Out.SAME, m -> op("range").addInputs(
                Nd4j.createFromArray(-2.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(2.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(0.375f).castTo(m.requestedType())).build()));
        rows.add(w("ones_as", Out.SAME, m -> op("ones_as").addInputs(m.data(16, 16)).build()));
        rows.add(w("zeros_as", Out.SAME, m -> op("zeros_as").addInputs(m.data(16, 16)).build()));
        for (String reduce : new String[] {"reduce_max", "reduce_min", "reduce_prod", "reduce_sum"}) {
            rows.add(w(reduce, Out.SAME, m -> op(reduce).addInputs(m.data(16, 16)).addIntegerArguments(1)
                    .addBooleanArguments(false).build()));
        }
        rows.add(w("reduce_sqnorm", Out.SAME, m -> op("reduce_sqnorm").addInputs(m.data(16, 16)).addIntegerArguments(1)
                .addBooleanArguments(false).build()));
        rows.add(w("sequence_mask", Out.SAME, m -> new SequenceMask(Nd4j.createFromArray(0, 3, 16, 7, 1), 16,
                m.requestedType())));
        rows.add(w("zero_fraction", Out.FLOAT32, m -> op("zero_fraction").addInputs(m.data(16, 16)).build()));
        // The constant generators (WIDEN_COMPUTE): a caller-supplied FP8 output, which their {ALL_FLOATS, ALL_INTS}
        // output lists refused before the legalization. eye: 3 x 4 from iArgs. lin_space: -1.5 .. 14.5 in 9 points
        // (B_ARG end specified, step 2). range: -2 + 0.375 k for k < 11, which e5m2 cannot all represent, so the single
        // rounding is visible.
        rows.add(w("eye", Out.SAME, m -> op("eye").addIntegerArguments(3, 4)
                .addOutputs(Nd4j.create(m.requestedType(), 3, 4)).build()));
        rows.add(w("lin_space", Out.SAME, m -> op("lin_space").addFloatingPointArguments(-1.5, 14.5)
                .addIntegerArguments(9).addBooleanArguments(true).addOutputs(Nd4j.create(m.requestedType(), 9))
                .build()));
        rows.add(w("range", Out.SAME, m -> op("range").addFloatingPointArguments(-2.0, 2.0, 0.375)
                .addOutputs(Nd4j.create(m.requestedType(), 11)).build()));
        // FP8 inputs of a legalized op (ADR-0166): a position whose declared set admits FLOAT32 takes an FP8 value in
        // the guard's carrier. lin_space's start and stop ({ALL_FLOATS, ALL_INTS}) as FP8 tensors: -2 .. 14 in 9 points,
        // every value exact in both formats. igamma's x and y ({ALL_FLOATS}, the class-legalized broadcastable rule):
        // positive operands exact in both formats, so the one rounding is the output's. mod_bp's gradient
        // ({ALL_FLOATS}) beside FLOAT32 x and y (no zero divisor), into caller-supplied FLOAT32 gradients.
        rows.add(w("lin_space FP8 start/stop", Out.SAME, m -> op("lin_space").addInputs(
                Nd4j.createFromArray(-2.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(14.0f).castTo(m.requestedType()), Nd4j.createFromArray(9L))
                .addOutputs(Nd4j.create(m.requestedType(), 9)).build()));
        rows.add(w("igamma FP8 x/y", Out.SAME, m -> op("igamma").addInputs(
                Nd4j.createFromArray(0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(0.25f, 0.5f, 1.0f, 2.0f, 3.0f, 6.0f).castTo(m.requestedType()))
                .addOutputs(Nd4j.create(m.requestedType(), 6)).build()));
        rows.add(w("mod_bp FP8 eps", Out.FLOAT32, m -> op("mod_bp").addInputs(floats(4, 4), floats(4, 4).add(1.5),
                m.data(4, 4)).addOutputs(Nd4j.create(DataType.FLOAT, 4, 4), Nd4j.create(DataType.FLOAT, 4, 4))
                .build()));

        // The proc-504 compute rows (im2col family, convolutions, onehot). iArgs: im2col/im2col_bp kH, kW, sH, sW,
        // pH, pW, dH, dW, isSame; col2im/col2im_bp sH, sW, pH, pW, iH, iW, dH, dW, isSame; conv2d kH, kW, sH, sW,
        // pH, pW, dH, dW, paddingMode, NCHW; conv3dnew kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW,
        // paddingMode, NCDHW.
        rows.add(s("im2col", m -> op("im2col").addInputs(m.data(1, 2, 4, 4))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0).build()));
        rows.add(s("im2col +0.0 padding", m -> op("im2col").addInputs(m.data(1, 2, 4, 4))
                .addIntegerArguments(2, 2, 1, 1, 1, 1, 1, 1, 0).build()));
        rows.add(s("col2im_bp", m -> op("col2im_bp").addInputs(m.data(1, 2, 2, 2, 3, 3), m.data(1, 2, 4, 4))
                .addIntegerArguments(1, 1, 0, 0, 4, 4, 1, 1, 0).build()));
        rows.add(w("im2col tArg pad value", Out.SAME, m -> op("im2col").addInputs(m.data(1, 2, 4, 4))
                .addIntegerArguments(2, 2, 1, 1, 1, 1, 1, 1, 0).addFloatingPointArguments(1.5).build()));
        rows.add(w("col2im", Out.SAME, m -> op("col2im").addInputs(m.data(1, 2, 2, 2, 3, 3))
                .addIntegerArguments(1, 1, 0, 0, 4, 4, 1, 1, 0).build()));
        rows.add(w("im2col_bp", Out.SAME, m -> op("im2col_bp").addInputs(m.data(1, 2, 4, 4), m.data(1, 2, 2, 2, 3, 3))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0).build()));
        rows.add(w("conv2d", Out.FLOAT32, m -> op("conv2d").addInputs(m.data(1, 2, 4, 4), floats(2, 2, 2, 3))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0, 0).build()));
        rows.add(w("conv2d_bp", Out.FLOAT32, m -> op("conv2d_bp")
                .addInputs(m.data(1, 2, 4, 4), floats(2, 2, 2, 3), floats(1, 3, 3, 3))
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0, 0).build()));
        rows.add(w("conv3dnew", Out.FLOAT32, m -> op("conv3dnew").addInputs(m.data(1, 2, 3, 3, 3), floats(2, 2, 2, 2, 3))
                .addIntegerArguments(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0).build()));
        rows.add(w("onehot", Out.FLOAT32, m -> op("onehot").addInputs(m.data(4, 4)).addIntegerArguments(-1, 5).build()));
        // A caller-supplied FP8 output on a legalized op (LegalizedOutputAdmission.h): computed in FLOAT32 and rounded
        // once; the oracle is the FLOAT32 call cast to the FP8 type.
        rows.add(w("onehot FP8 output", Out.SAME, m -> op("onehot").addInputs(m.data(4, 4))
                .addOutputs(Nd4j.create(m.requestedType(), 4, 4, 5)).addIntegerArguments(-1, 5)
                .addFloatingPointArguments(2.5, -0.5).build()));

        // The r3 declarations: ANY ops with no FP8 kernel. Before them every FP8 row below threw "Unexpected error with
        // data type FLOAT8" from the dtype selector (a clean Java exception). Floor and square keep x's FP8 type (same
        // mode); rint's floating-only output is the output rule's HALF for an FP8 x; gt_scalar writes BOOL.
        rows.add(w("Floor", Out.SAME, m -> op("Floor").addInputs(m.data(16, 16)).build()));
        rows.add(w("square", Out.SAME, m -> op("square").addInputs(m.data(16, 16)).build()));
        rows.add(w("rint", Out.HALF, m -> op("rint").addInputs(m.data(16, 16)).build()));
        rows.add(w("gt_scalar", Out.BOOL, m -> op("gt_scalar").addInputs(m.data(16, 16), m.data(1)).build()));
        rows.add(w("fill_as", Out.SAME, m -> op("fill_as").addInputs(m.data(16, 16)).addFloatingPointArguments(1.5)
                .build()));
        rows.add(s("matrix_diag", m -> op("matrix_diag").addInputs(m.data(4, 16)).build()));
        rows.add(s("matrix_diag_part", m -> op("matrix_diag_part").addInputs(m.data(16, 16)).build()));
        rows.add(s("slice", m -> op("slice").addInputs(m.data(16, 16)).addIntegerArguments(2, 3, 8, 4).build()));
        rows.add(s("broadcast_to", m -> op("broadcast_to").addInputs(m.data(1, 16), Nd4j.createFromArray(4L, 16L))
                .build()));
        // Controls of a storage copy (ADR-0166): FP8 begin/size and an FP8 target shape are read as their values, so the
        // window is rows 2..9, columns 4..7 and the target [4, 16] (a byte view read e4m3 2.0 as 64); the data codes,
        // NaNs included, copy bit for bit. The UINT8 oracle's controls are the same numbers as bytes.
        rows.add(s("slice FP8 begin/size", m -> op("slice").addInputs(m.data(16, 16),
                Nd4j.createFromArray(2.0f, 4.0f).castTo(m.requestedType()),
                Nd4j.createFromArray(8.0f, 4.0f).castTo(m.requestedType())).build()));
        rows.add(s("broadcast_to FP8 shape", m -> op("broadcast_to").addInputs(m.data(1, 16),
                Nd4j.createFromArray(4.0f, 16.0f).castTo(m.requestedType())).build()));
        return rows;
    }

    /**
     * ADR-0203 section 6: the FP8 default declared at registration for an op that declares nothing and owns no FP8
     * kernel. matrix_inverse (no STRUCTURAL_MOVE trait) takes WIDEN_COMPUTE; its matrix is explicit and diagonally
     * dominant, because consecutive pool codes inside one exponent band form arithmetic progressions, which make a
     * singular matrix. diag and diag_part (OP_TRAIT_STRUCTURAL_MOVE) take the movement policy: a call whose data and
     * output share one FP8 type is a bit-exact STORAGE_COPY, every code (NaN payloads included) placed or read back
     * unchanged. Before the default every row threw "Unexpected error with data type FLOAT8" from the op's selector.
     */
    private static List<Row> defaultRows() {
        List<Row> rows = new ArrayList<>();
        rows.add(w("matrix_inverse (WIDEN_COMPUTE default)", Out.SAME, m -> op("matrix_inverse").addInputs(
                Nd4j.createFromArray(new float[][] {{4, 1, 0, 0}, {1, 4, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 4}})
                        .castTo(m.requestedType())).build()));
        rows.add(s("diag (STRUCTURAL_MOVE default)", m -> op("diag").addInputs(m.data(16)).build()));
        rows.add(s("diag_part (STRUCTURAL_MOVE default)", m -> op("diag_part").addInputs(m.data(16, 16)).build()));
        return rows;
    }

    /** ADR-0203 section 2: the pure-movement ops, each declaring OP_TRAIT_STRUCTURAL_MOVE in its own DECLARE_TYPES. */
    private static final String[] STRUCTURAL_MOVE_OPS = {
            "reshape", "flatten", "squeeze", "expand_dims", "transpose", "order", "slice", "strided_slice", "concat",
            "split", "split_v", "stack", "unstack", "parallel_stack", "tear", "tile", "tile_to_shape", "repeat",
            "broadcast_to", "linear_copy", "reverse", "reverse_bp", "reverse_sequence", "roll", "mirror_pad", "pad",
            "gather", "gather_nd", "embedding_lookup", "csr_edge_gather", "scatter_update", "scatter_nd_update",
            "dynamic_partition", "dynamic_stitch", "batch_to_space", "batch_to_space_nd", "space_to_batch",
            "space_to_batch_nd", "space_to_depth", "depth_to_space", "matrix_diag", "matrix_diag_part", "diag",
            "diag_part", "matrix_set_diag", "matrix_band_part", "triu", "spdiags", "identity_n", "stop_gradient",
            "random_shuffle", "random_crop", "resize_nearest_neighbor", "fill"};

    /** ADR-0203 section 2: the bitwise ops, each declaring OP_TRAIT_BITWISE_EXACT in its own DECLARE_TYPES. */
    private static final String[] BITWISE_EXACT_OPS = {
            "bitwise_and", "bitwise_or", "bitwise_xor", "shift_bits", "rshift_bits", "cyclic_shift_bits",
            "cyclic_rshift_bits", "toggle_bits", "bits_hamming_distance"};

    /**
     * ADR-0203 section 2: every listed op carries exactly its trait, read back from its own descriptor. The FP8
     * movement default (section 6) keys on OP_TRAIT_STRUCTURAL_MOVE, so a missing trait would silently widen a pure
     * move instead of copying its bytes.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void structuralMoveTraitAudit(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (String name : STRUCTURAL_MOVE_OPS) {
            if (!OpTraits.isRegistered(name)) {
                failures.add(name + ": not registered");
                continue;
            }
            long traits = OpTraits.of(name);
            if ((traits & OpTraits.STRUCTURAL_MOVE) == 0) failures.add(name + ": no OP_TRAIT_STRUCTURAL_MOVE");
            if ((traits & OpTraits.BITWISE_EXACT) != 0) failures.add(name + ": also OP_TRAIT_BITWISE_EXACT");
        }
        for (String name : BITWISE_EXACT_OPS) {
            if (!OpTraits.isRegistered(name)) {
                failures.add(name + ": not registered");
                continue;
            }
            long traits = OpTraits.of(name);
            if ((traits & OpTraits.BITWISE_EXACT) == 0) failures.add(name + ": no OP_TRAIT_BITWISE_EXACT");
            if ((traits & OpTraits.STRUCTURAL_MOVE) != 0) failures.add(name + ": also OP_TRAIT_STRUCTURAL_MOVE");
        }
        report("ADR-0203 trait audit", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyLegalizedRowRunsFp8(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            for (Row row : rows()) checkRow(row, type, failures);
            for (Row row : nnRows()) checkRow(row, type, failures);
            for (Row row : activationRows()) checkRow(row, type, failures);
            for (Row row : nnRootRows()) checkRow(row, type, failures);
            for (Row row : defaultRows()) checkRow(row, type, failures);
            checkInPlaceWiden(type, failures);
            checkInPlaceStorage(type, failures);
            checkInPlaceValueInput(type, failures);
        }
        report("FP8 legalization", failures);
    }

    /**
     * FP8 inputs of a legalized op (ADR-0166): an integer-only position refuses an FP8 value before the body runs.
     * batch_to_space's crops (input 1, {ALL_INTS}, a shape-value input carried as FLOAT32, which the set does not admit)
     * refuse an FP8 crop exactly as they refuse any floating crop, with validateDataTypes' input-1 message.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerOnlyPositionsRefuseFp8Inputs(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            Maker m = new Maker(type, Flavor.FP8, allCodes());
            String context = type + " batch_to_space FP8 crops";
            DynamicCustomOp call = op("batch_to_space").addInputs(m.data(4, 2, 2, 1),
                    Nd4j.createFromArray(new float[][] {{0, 0}, {0, 0}}).castTo(type)).addIntegerArguments(2).build();
            try {
                INDArray[] out = Nd4j.exec(call);
                failures.add(context + ": returned " + (out.length > 0 ? out[0].dataType() + " "
                        + out[0].shapeInfoToString() : "no output") + ", expected a clean refusal");
            } catch (RuntimeException e) {
                boolean named = false;
                for (Throwable t = e; t != null && !named; t = t.getCause())
                    named = t.getMessage() != null && t.getMessage().contains("for input: 1 DataType:");
                if (!named)
                    failures.add(context + ": refused with \"" + firstLine(e) + "\", expected validateDataTypes' input-1 message");
            }
        }
        report("FP8 integer-only input refusals", failures);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nonFp8CallsAndNoneRowsAreUntouched(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        // A STORAGE_COPY op on FLOAT32: the guard does nothing.
        // (DataType, double lower, double step, long num): 0..15. Int literals would bind (lower, num, step).
        INDArray x = Nd4j.linspace(DataType.FLOAT, 0.0, 1.0, 16).reshape(4, 4);
        INDArray reversed = Nd4j.exec(op("reverse").addInputs(x).addIntegerArguments(1).build())[0];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                float expected = 4 * r + (3 - c);
                if (reversed.getFloat(r, c) != expected)
                    failures.add("FLOAT32 reverse [" + r + ", " + c + "]: " + reversed.getFloat(r, c) + ", expected " + expected);
            }
        }
        // A WIDEN_COMPUTE op on FLOAT32.
        INDArray sums = Nd4j.exec(op("reduce_sum").addInputs(x).addIntegerArguments(1).addBooleanArguments(false).build())[0];
        if (sums.dataType() != DataType.FLOAT) failures.add("FLOAT32 reduce_sum: output dtype " + sums.dataType());
        for (int r = 0; r < 4; r++) {
            float expected = 16 * r + 6;
            if (sums.getFloat(r) != expected) failures.add("FLOAT32 reduce_sum [" + r + "]: " + sums.getFloat(r) + ", expected " + expected);
        }
        // An FP8 permute stays NONE (VIEW_PRODUCING): its view still holds every code of its input, transposed.
        for (DataType type : FP8) {
            Maker maker = new Maker(type, Flavor.FP8, allCodes());
            INDArray in = maker.data(16, 16);
            INDArray permuted;
            try {
                permuted = Nd4j.exec(op("permute").addInputs(in).addIntegerArguments(1, 0).build())[0];
            } catch (RuntimeException e) {
                failures.add(type + " permute: threw " + firstLine(e));
                continue;
            }
            int[] inCodes = codesOf(in);
            int[] outCodes = codesOf(permuted);
            for (int r = 0; r < 16; r++) {
                for (int c = 0; c < 16; c++) {
                    if (outCodes[r * 16 + c] != inCodes[c * 16 + r]) {
                        failures.add(String.format("%s permute [%d, %d]: code 0x%02x, expected 0x%02x", type, r, c,
                                outCodes[r * 16 + c], inCodes[c * 16 + r]));
                    }
                }
            }
        }
        report("FP8 legalization controls", failures);
    }

    /**
     * A dtype still outside every Floor path: Floor's ANY descriptor admits UTF8 (floor.cpp), and NDArray::applyTransform
     * (SameOps) refuses a string array on the calling thread before any parallel region. The JVM sees a clean exception;
     * it never crashes, and it never writes an output.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floorRefusesAStringInputCleanly(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        INDArray strings = Nd4j.create(Arrays.asList("first", "second"), 2);
        try {
            INDArray[] out = Nd4j.exec(op("Floor").addInputs(strings).build());
            failures.add("UTF8 Floor: returned " + (out.length > 0 ? out[0].dataType() + " " + out[0].shapeInfoToString()
                    : "no output") + ", expected a clean refusal");
        } catch (RuntimeException e) {
            // The refusal under test.
        }
        report("FP8 legalization: string refusal", failures);
    }

    /**
     * random_crop's shape (input 1) is a declared storage-copy control: an FP8 {2.0, 3.0} is the crop [2, 3]. A byte
     * view read e4m3 2.0 as 64 (e5m2 as 64 too), past the [4, 5] input, and the body's extent REQUIRE refused. The window
     * is a random draw, so the crop is checked against every [2, 3] window of x instead of an oracle: the output keeps
     * x's FP8 type and its codes, NaNs included, are exactly one window's.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void randomCropReadsAnFp8ShapeAsItsValue(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            INDArray x = new Maker(type, Flavor.FP8, allCodes()).data(4, 5);
            INDArray shape = Nd4j.createFromArray(2.0f, 3.0f).castTo(type);
            INDArray crop;
            try {
                crop = Nd4j.exec(op("random_crop").addInputs(x, shape).addIntegerArguments(7).build())[0];
            } catch (RuntimeException e) {
                failures.add(type + " random_crop FP8 shape: threw " + firstLine(e));
                continue;
            }
            if (crop.dataType() != type || !Arrays.equals(crop.shape(), new long[] {2, 3})) {
                failures.add(type + " random_crop FP8 shape: " + crop.dataType() + " " + Arrays.toString(crop.shape())
                        + ", expected " + type + " [2, 3]");
                continue;
            }
            int[] xCodes = codesOf(x);
            int[] cropCodes = codesOf(crop);
            boolean window = false;
            for (int r0 = 0; r0 + 2 <= 4 && !window; r0++) {
                for (int c0 = 0; c0 + 3 <= 5 && !window; c0++) {
                    boolean same = true;
                    for (int r = 0; r < 2 && same; r++) {
                        for (int c = 0; c < 3 && same; c++) same = cropCodes[r * 3 + c] == xCodes[(r0 + r) * 5 + c0 + c];
                    }
                    window = same;
                }
            }
            if (!window) {
                failures.add(type + " random_crop FP8 shape: codes " + Arrays.toString(cropCodes)
                        + " are no [2, 3] window of x's codes " + Arrays.toString(xCodes));
            }
        }
        report("FP8 random_crop shape control", failures);
    }

    private static void checkRow(Row row, DataType type, List<String> failures) {
        String context = row.name + " " + type + " " + row.mode;
        int[] pool = row.mode == Mode.STORAGE_COPY ? allCodes() : finiteCodes(type);
        INDArray[] actual = run(row, new Maker(type, Flavor.FP8, pool), context, failures);
        if (actual == null) return;
        Flavor oracleFlavor = row.mode == Mode.STORAGE_COPY ? Flavor.BYTES : Flavor.WIDE;
        INDArray[] oracle = run(row, new Maker(type, oracleFlavor, pool), context + " (oracle)", failures);
        if (oracle == null) return;
        if (actual.length != oracle.length) {
            failures.add(context + ": " + actual.length + " outputs, oracle " + oracle.length);
            return;
        }
        DataType expectedType = row.out == Out.SAME ? type
                : row.out == Out.HALF ? DataType.HALF
                : row.out == Out.FLOAT32 ? DataType.FLOAT
                : DataType.BOOL;
        for (int k = 0; k < actual.length; k++) {
            String output = context + " output " + k;
            if (row.mode == Mode.STORAGE_COPY) compareBytes(output, actual[k], oracle[k], type, failures);
            else if (!oracle[k].dataType().isFPType()) compareExact(output, actual[k], oracle[k], failures);
            else compareWide(output, actual[k], oracle[k], expectedType, failures);
        }
    }

    /** cumprod in place: the FP8 result rounds into the caller's own buffer. */
    private static void checkInPlaceWiden(DataType type, List<String> failures) {
        String context = "cumprod in place " + type;
        int[] pool = finiteCodes(type);
        INDArray x = new Maker(type, Flavor.FP8, pool).data(16, 16);
        INDArray wide = new Maker(type, Flavor.WIDE, pool).data(16, 16);
        try {
            Nd4j.exec(op("cumprod").addInputs(x).addOutputs(x).callInplace(true).addIntegerArguments(0, 0, 1).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        INDArray oracle = Nd4j.exec(op("cumprod").addInputs(wide).addIntegerArguments(0, 0, 1).build())[0];
        compareWide(context, x, oracle, type, failures);
    }

    /**
     * Activations in place: input 0 is a VALUE input (OP_TRAIT_ACTIVATION), and an in-place call passes no output
     * (DefaultOpExecutioner.initOpContext), so the guard widens input 0 itself and rounds it back into the caller's
     * buffer once. relu is same-mode (an unwidened input 0 stays the FP8 output and throws); tanh and sigmoid_bp have
     * floating-only outputs (an unwidened input 0 resolves to a fresh HALF output and leaves the caller's buffer as
     * it was).
     */
    private static void checkInPlaceValueInput(DataType type, List<String> failures) {
        int[] pool = finiteCodes(type);
        for (String name : new String[] {"relu", "tanh", "sigmoid_bp"}) {
            String context = name + " in place " + type;
            int width = name.endsWith("_bp") ? 2 : 1;
            Maker fp8 = new Maker(type, Flavor.FP8, pool);
            Maker wide = new Maker(type, Flavor.WIDE, pool);
            INDArray[] fp8Inputs = new INDArray[width];
            INDArray[] wideInputs = new INDArray[width];
            for (int i = 0; i < width; i++) {
                fp8Inputs[i] = fp8.data(16, 16);
                wideInputs[i] = wide.data(16, 16);
            }
            try {
                Nd4j.exec(op(name).addInputs(fp8Inputs).addOutputs(fp8Inputs[0]).callInplace(true).build());
            } catch (RuntimeException e) {
                failures.add(context + ": threw " + firstLine(e));
                continue;
            }
            // The oracle is the same in-place call on the FLOAT32 operands. Engine admission can depend on the alias:
            // oneDNN's eltwise_backward declines x overlapping gradI (onednnPrimitives.cpp), so in-place sigmoid_bp runs
            // native while an out-of-place one may run oneDNN's own exp, a few FLOAT32 ULP away. The legalization's
            // contract is this computation rounded once, not another engine's.
            Nd4j.exec(op(name).addInputs(wideInputs).addOutputs(wideInputs[0]).callInplace(true).build());
            INDArray oracle = wideInputs[0];
            compareWide(context, fp8Inputs[0], oracle, type, failures);
        }
    }

    /** reverse in place: the byte view of the caller's buffer is both input and output. */
    private static void checkInPlaceStorage(DataType type, List<String> failures) {
        String context = "reverse in place " + type;
        INDArray x = new Maker(type, Flavor.FP8, allCodes()).data(16, 16);
        INDArray bytes = new Maker(type, Flavor.BYTES, allCodes()).data(16, 16);
        try {
            Nd4j.exec(op("reverse").addInputs(x).addOutputs(x).callInplace(true).addIntegerArguments(1).build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        INDArray oracle = Nd4j.exec(op("reverse").addInputs(bytes).addIntegerArguments(1).build())[0];
        compareBytes(context, x, oracle, type, failures);
    }

    /**
     * Non-DATA inputs of a storage copy keep the refusals a non-legalized call has. embedding_lookup's ids are an INDEX
     * input carried as FLOAT32, so FP8 ids meet its integer-ids REQUIRE (ADR-0128); a byte view passed that check and
     * gathered the codes' rows (e4m3 ids 3 and 7 are codes 68 and 78). tile's reps and pad's paddings admit only
     * integers, so an FP8 control never reaches either body. The INT64-ids embedding_lookup row in rows() is the data
     * side: every params code, NaNs included, gathers bit for bit.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void storageCopyControlInputsKeepNativeRefusals(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (DataType type : FP8) {
            Maker m = new Maker(type, Flavor.FP8, allCodes());
            // The refusal keeps the op's own text and names the caller's type and the input's role in the appended note.
            refuses(type + " embedding_lookup FP8 ids", op("embedding_lookup").addInputs(m.data(16, 16),
                    Nd4j.createFromArray(3.0f, 0.0f, 7.0f).castTo(type)).addIntegerArguments(0).build(),
                    " [input 1 is " + type + " (carried as FLOAT32 for input role INDEX)]", failures);
            refuses(type + " tile FP8 reps", op("tile").addInputs(m.data(16, 16),
                    Nd4j.createFromArray(2.0f, 1.0f).castTo(type)).build(), null, failures);
            refuses(type + " pad FP8 paddings", op("pad").addInputs(m.data(16, 16),
                    Nd4j.createFromArray(new float[][] {{1, 2}, {0, 3}}).castTo(type)).addIntegerArguments(0).build(),
                    null, failures);
        }
        report("FP8 storage-copy control refusals", failures);
    }

    /** The call must refuse cleanly; with {@code expected} non-null, some message in its cause chain must contain it. */
    private static void refuses(String context, DynamicCustomOp op, String expected, List<String> failures) {
        try {
            INDArray[] out = Nd4j.exec(op);
            failures.add(context + ": returned " + (out.length > 0 ? out[0].dataType() + " " + out[0].shapeInfoToString()
                    : "no output") + ", expected a clean refusal");
        } catch (RuntimeException e) {
            if (expected == null) return;
            for (Throwable t = e; t != null; t = t.getCause()) {
                if (t.getMessage() != null && t.getMessage().contains(expected)) return;
            }
            failures.add(context + ": refused with \"" + firstLine(e) + "\", expected a message naming \"" + expected
                    + "\"");
        }
    }

    private static INDArray[] run(Row row, Maker maker, String context, List<String> failures) {
        try {
            return Nd4j.exec(row.builder.build(maker));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return null;
        }
    }

    /**
     * A non-floating output of a WIDEN_COMPUTE call (top_k's indices, a BOOL result): the oracle's dtype and exactly its
     * values.
     */
    private static void compareExact(String context, INDArray actual, INDArray oracle, List<String> failures) {
        if (actual.dataType() != oracle.dataType()) {
            failures.add(context + ": output dtype " + actual.dataType() + ", oracle " + oracle.dataType());
            return;
        }
        if (!actual.equals(oracle)) failures.add(context + ": " + actual + ", oracle " + oracle);
    }

    /** A STORAGE_COPY output: the FP8 type, and exactly the bytes the UINT8 call produced. */
    private static void compareBytes(String context, INDArray actual, INDArray oracle, DataType type,
                                     List<String> failures) {
        if (actual.dataType() != type) {
            failures.add(context + ": output dtype " + actual.dataType() + ", expected " + type);
            return;
        }
        if (!Arrays.equals(actual.shape(), oracle.shape())) {
            failures.add(context + ": shape " + Arrays.toString(actual.shape()) + ", oracle " + Arrays.toString(oracle.shape()));
            return;
        }
        diffCodes(context, codesOf(actual), codesOf(oracle), failures);
    }

    /** A WIDEN_COMPUTE output: the expected dtype, and the FLOAT32 oracle rounded once into it. */
    private static void compareWide(String context, INDArray actual, INDArray oracle, DataType expectedType,
                                    List<String> failures) {
        if (actual.dataType() != expectedType) {
            failures.add(context + ": output dtype " + actual.dataType() + ", expected " + expectedType);
            return;
        }
        if (!Arrays.equals(actual.shape(), oracle.shape())) {
            failures.add(context + ": shape " + Arrays.toString(actual.shape()) + ", oracle " + Arrays.toString(oracle.shape()));
            return;
        }
        INDArray expected = oracle.castTo(expectedType);
        if (isFp8(expectedType)) {
            diffCodes(context, codesOf(actual), codesOf(expected), failures);
            return;
        }
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').reshape(actual.length()).toDoubleVector();
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').reshape(expected.length()).toDoubleVector();
        int mismatches = 0;
        for (int i = 0; i < a.length; i++) {
            boolean same = Double.isNaN(a[i]) ? Double.isNaN(e[i]) : a[i] == e[i];
            if (!same && mismatches++ < 8) failures.add(context + " [" + i + "]: " + a[i] + ", expected " + e[i]);
        }
        if (mismatches > 8) failures.add(context + ": " + mismatches + " mismatched values in total");
    }

    private static void diffCodes(String context, int[] actual, int[] expected, List<String> failures) {
        int mismatches = 0;
        for (int i = 0; i < actual.length; i++) {
            if (actual[i] != expected[i] && mismatches++ < 8)
                failures.add(String.format("%s [%d]: code 0x%02x, expected 0x%02x", context, i, actual[i], expected[i]));
        }
        if (mismatches > 8) failures.add(context + ": " + mismatches + " mismatched codes in total");
    }

    private static boolean isFp8(DataType type) {
        return type == DataType.FLOAT8 || type == DataType.FLOAT8_E5M2;
    }

    private static int[] allCodes() {
        int[] codes = new int[256];
        for (int i = 0; i < codes.length; i++) codes[i] = i;
        return codes;
    }

    /** The codes of an FP8 type whose values are finite, in code order (decoded by the native FromFp8 conversion). */
    private static int[] finiteCodes(DataType type) {
        byte[] bytes = new byte[256];
        for (int i = 0; i < bytes.length; i++) bytes[i] = (byte) i;
        float[] values = fromBytes(type, bytes).castTo(DataType.FLOAT).toFloatVector();
        List<Integer> finite = new ArrayList<>();
        for (int i = 0; i < values.length; i++) {
            if (!Float.isNaN(values[i]) && !Float.isInfinite(values[i])) finite.add(i);
        }
        int[] codes = new int[finite.size()];
        for (int i = 0; i < codes.length; i++) codes[i] = finite.get(i);
        return codes;
    }

    /** A vector of the given 1-byte type holding exactly these bytes, through a bit cast, never a conversion. */
    private static INDArray fromBytes(DataType type, byte[] bytes) {
        INDArray array = Nd4j.create(type, bytes.length);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(bytes), type, array));
        return array;
    }

    /** The byte codes of a 1-byte array (FP8 or UINT8) in C order, through a bit cast. */
    private static int[] codesOf(INDArray array) {
        INDArray flat = array.dup('c').reshape(array.length());
        INDArray bytes = Nd4j.create(DataType.INT8, array.length());
        Nd4j.exec(new BitCast(flat, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++) codes[i] &= 0xFF;
        return codes;
    }

    private static void report(String what, List<String> failures) {
        if (!failures.isEmpty()) {
            int shown = Math.min(failures.size(), 80);
            fail(failures.size() + " " + what + " failures (first " + shown + "):\n"
                    + String.join("\n", failures.subList(0, shown)));
        }
    }

    /**
     * The failure's first line, followed by its innermost cause: NativeOpExecutioner wraps a native failure in
     * "Op [x] execution failed" and appends the native error (lastErrorMessage) to the cause's message only.
     */
    private static String firstLine(RuntimeException e) {
        String message = String.valueOf(e.getMessage());
        String head = message.split("\n")[0];
        for (String line : message.split("\n")) {
            if (line.contains("Unexpected error") || line.contains("Exception")) {
                head = line.trim();
                break;
            }
        }
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        if (root == e) return head;
        return head + " <- " + String.valueOf(root.getMessage()).replace('\n', ' ').trim();
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
