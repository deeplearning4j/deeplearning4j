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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.PowBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.ConcatBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Max;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Min;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MinimumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RSubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SquaredDifferenceBpOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Gradient dtypes of the non-nn/ backward ops whose shape functions copied an operand's type into a floating-only
 * gradient output, so that an integer or boolean operand failed output validation: minimum_bp, maximum_bp,
 * squaredsubtract_bp, reversesubtract_bp, floordiv_bp, reversemod_bp, concat_bp, tile_to_shape_bp, standardize_bp and
 * Pow_bp.
 * Gradient dtypes widen only (native widened_gradient_operands.h): a gradient keeps its operand's type whenever that
 * type is floating; only a non-floating one takes the joined floating type of the op's value operands (x, y and dL/dz;
 * dL/dz alone for concat_bp and tile_to_shape_bp; the input and dL/dz for standardize_bp).
 * <ul>
 *   <li>{@link #javaMatchesNativeOverEveryTriple}: for every Java class, calculateOutputDataTypes equals the dtype the
 *   native shape function gives each output, for every triple of operand dtypes (operand 0 the first, operand 1 the
 *   second, every other operand the third). Shape functions only. Before the fix MinimumBp/MaximumBp typed dL/dy as
 *   x, RSubBpOp/FloorDivBpOp gave FLOAT or DOUBLE, SquaredDifferenceBpOp rejected x and y of different types and
 *   StandardizeBp rejected an integer input. PowBp returned its placeholders' types whatever the operands' types,
 *   and native Pow_bp typed each gradient as its operand, so an integer x or y was rejected.</li>
 *   <li>{@link #integerOperandsExecute}: every op runs on INT32 operands. Every gradient has the default floating type
 *   and equals, bit for bit, the same op on the operands cast to it.</li>
 *   <li>{@link #mixedFloatCallsKeepTheirTypes}: operand 0 HALF and every other value operand FLOAT. Gradient 0 stays
 *   HALF and the others FLOAT, as before the fix: a joined-type rule would have made them all FLOAT.</li>
 *   <li>{@link #extremaGradientsDecideAsTheForward}: minimum_bp/maximum_bp of a HALF x = 1 and a FLOAT
 *   y = 1 + 2^-12, which is above 1 in FLOAT and rounds to 1 in HALF. maximum decides in FLOAT and gives y, so
 *   maximum_bp gives all of dL/dz to y and none to x; minimum gives x, so minimum_bp gives all of it to x. With y = 1 in
 *   FLOAT (an exact tie) each takes half. Before the fix both gradients compared in dL/dx's type, HALF, and split every
 *   element 1/2 and 1/2.</li>
 *   <li>{@link #broadcastableForwardJavaMatchesNative}: BroadcastableOp (and BroadcastableBoolOp) is the dtype
 *   authority of every broadcastable forward, which the gradients above now share. For add, multiply, realdiv, maximum,
 *   minimum, equals and greater, over every pair of the 15 dtypes and three shape pairs (equal, y shorter, y longer),
 *   the native output dtype equals the Java class's. Before the fix a BOOL x made every non-comparison output BOOL
 *   natively, and Java Max/Min/EqualTo/GreaterThan rejected operands of different types.</li>
 *   <li>{@link #broadcastableBoolDecisions}: an explicit BOOL D-argument still gives BOOL and any other D-argument is
 *   ignored; a BOOL x with a FLOAT y gives FLOAT, and add(true, 0.5) executes to FLOAT 1.5; comparisons give BOOL for
 *   mixed pairs.</li>
 *   <li>{@link #assignInPlaceKeepsXType}: assign without a supplied output takes the pairwise join (in the sweep
 *   above); in place (z is x) it keeps x's type and stores y converted into it, in Java and executed. Before the fix
 *   Java gave x's type in both modes.</li>
 * </ul>
 *
 * <p>Expected before the fix: RED (integer operands rejected; Java and native disagreed). With it: GREEN on
 * nd4j-native and nd4j-cuda-12.9.
 */
@NativeTag
public class NonNnGradientDtypeTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.DOUBLE, DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
            DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.LONG, DataType.INT, DataType.SHORT, DataType.BYTE,
            DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64, DataType.BOOL};

    /** Builds the op's Java class over graph placeholders, one per operand. */
    private interface JavaOp {
        DynamicCustomOp build(SameDiff sd, SDVariable[] in);
    }

    private static final class Op {
        final String name;
        final long[][] shapes;
        /** The number of gradients: gradient i is operand i's. */
        final int gradients;
        /** Null for an op without a Java class, which then states its own I-arguments. */
        final JavaOp java;
        final long[] iArgs;

        Op(String name, long[][] shapes, int gradients, JavaOp java, long[] iArgs) {
            this.name = name;
            this.shapes = shapes;
            this.gradients = gradients;
            this.java = java;
            this.iArgs = iArgs;
        }
    }

    /** An op's Java instance and the arguments the native call takes from it. */
    private static final class Built {
        final DynamicCustomOp java;
        final long[] iArgs;
        final double[] tArgs;
        final boolean[] bArgs;

        Built(DynamicCustomOp java, long[] iArgs, double[] tArgs, boolean[] bArgs) {
            this.java = java;
            this.iArgs = iArgs;
            this.tArgs = tArgs;
            this.bArgs = bArgs;
        }
    }

    private static final long[][] BINARY = {{2, 3}, {2, 3}, {2, 3}};

    // The binary ops: x, y and dL/dz of one shape. concat_bp: two inputs [2, 3] and [2, 2] joined along axis 1, and
    // dL/dz [2, 5]. tile_to_shape_bp: x [1, 3] tiled to [2, 3]. standardize_bp: x and dL/dz [2, 3] over axis 1.
    private static List<Op> ops() {
        return Arrays.asList(
                new Op("minimum_bp", BINARY, 2, (sd, in) -> new MinimumBp(sd, in[0], in[1], in[2]), null),
                new Op("maximum_bp", BINARY, 2, (sd, in) -> new MaximumBp(sd, in[0], in[1], in[2]), null),
                new Op("squaredsubtract_bp", BINARY, 2, (sd, in) -> new SquaredDifferenceBpOp(sd, in), null),
                new Op("reversesubtract_bp", BINARY, 2, (sd, in) -> new RSubBpOp(sd, in[0], in[1], in[2]), null),
                new Op("floordiv_bp", BINARY, 2, (sd, in) -> new FloorDivBpOp(sd, in[0], in[1], in[2]), null),
                new Op("reversemod_bp", BINARY, 2, null, new long[0]),
                new Op("concat_bp", new long[][] {{2, 3}, {2, 2}, {2, 5}}, 2,
                        (sd, in) -> new ConcatBp(sd, 1, in[0], in[1], in[2]), null),
                new Op("tile_to_shape_bp", new long[][] {{1, 3}, {2, 3}}, 1, null, new long[] {2, 3}),
                new Op("standardize_bp", new long[][] {{2, 3}, {2, 3}}, 1,
                        (sd, in) -> new StandardizeBp(sd, in[0], in[1], 1), null),
                new Op("Pow_bp", BINARY, 2, (sd, in) -> new PowBp(sd, in[0], in[1], in[2]), null));
    }

    private static Built build(Op op) {
        if (op.java == null) return new Built(null, op.iArgs, new double[0], new boolean[0]);
        SameDiff sd = SameDiff.create();
        SDVariable[] in = new SDVariable[op.shapes.length];
        for (int i = 0; i < in.length; i++) in[i] = sd.placeHolder("in" + i, DataType.FLOAT, op.shapes[i]);
        DynamicCustomOp java = op.java.build(sd, in);
        return new Built(java, java.iArgs(), java.tArgs(), java.bArgs());
    }

    private static DynamicCustomOp nativeOp(String name, INDArray[] operands, Built built) {
        Double[] tArgs = new Double[built.tArgs.length];
        for (int i = 0; i < tArgs.length; i++) tArgs[i] = built.tArgs[i];
        return DynamicCustomOp.builder(name).addInputs(operands).addIntegerArguments(built.iArgs)
                .addFloatingPointArguments(tArgs).addBooleanArguments(built.bArgs).build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void javaMatchesNativeOverEveryTriple(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            if (op.java == null) continue;
            Built built = build(op);
            // One array per (operand position, dtype), reused by every triple.
            INDArray[][] arrays = new INDArray[op.shapes.length][TYPES.length];
            for (int i = 0; i < op.shapes.length; i++) {
                for (int t = 0; t < TYPES.length; t++) arrays[i][t] = Nd4j.create(TYPES[t], op.shapes[i]);
            }
            for (int a = 0; a < TYPES.length; a++) {
                for (int b = 0; b < TYPES.length; b++) {
                    for (int c = 0; c < TYPES.length; c++) checkTriple(op, built, arrays, a, b, c, failures);
                }
            }
        }
        report(failures, "Java/native output dtype disagreements");
    }

    private static void checkTriple(Op op, Built built, INDArray[][] arrays, int a, int b, int c,
                                    List<String> failures) {
        int n = op.shapes.length;
        INDArray[] operands = new INDArray[n];
        List<DataType> types = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            operands[i] = arrays[i][i == 0 ? a : i == 1 ? b : c];
            types.add(operands[i].dataType());
        }
        String context = op.name + " " + types;
        List<DataBuffer> nativeShapes;
        try {
            nativeShapes = Nd4j.getExecutioner().calculateOutputShape(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(context + ": native shape function threw " + firstLine(e));
            return;
        }
        List<DataType> javaTypes;
        try {
            javaTypes = built.java.calculateOutputDataTypes(types);
        } catch (RuntimeException e) {
            failures.add(context + ": Java calculateOutputDataTypes threw " + firstLine(e));
            return;
        }
        if (javaTypes.size() != nativeShapes.size()) {
            failures.add(context + ": Java has " + javaTypes.size() + " outputs, native " + nativeShapes.size());
            return;
        }
        for (int k = 0; k < javaTypes.size(); k++) {
            DataType nativeType = Shape.dataType(nativeShapes.get(k).asLong());
            if (javaTypes.get(k) != nativeType)
                failures.add(context + ": output " + k + " Java " + javaTypes.get(k) + ", native " + nativeType);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerOperandsExecute(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) checkIntegerCall(op, build(op), failures);
        report(failures, "integer-operand failures");
    }

    private static void checkIntegerCall(Op op, Built built, List<String> failures) {
        Nd4j.getRandom().setSeed(12345);
        DataType expected = Nd4j.defaultFloatingPointType();
        String context = op.name + " INT32 operands";
        int n = op.shapes.length;
        INDArray[] operands = new INDArray[n];
        INDArray[] oracleOperands = new INDArray[n];
        // Pow_bp's dL/dy is x^y * log(x): its operands are integers in [1, 4], where log(x) is finite. The oracle is the
        // same op computing in the same floating type, so its result is equal bit for bit, exact or not.
        double low = op.name.equals("Pow_bp") ? 1 : -2;
        for (int i = 0; i < n; i++) {
            // Integers in [-2, 1]: exact in every floating type here, and so is every result of these shapes.
            operands[i] = Nd4j.rand(DataType.FLOAT, op.shapes[i]).muli(4).addi(low).castTo(DataType.INT);
            oracleOperands[i] = operands[i].castTo(expected);
        }
        INDArray[] actual;
        INDArray[] oracle;
        try {
            actual = Nd4j.exec(nativeOp(op.name, operands, built));
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + firstLine(e));
            return;
        }
        try {
            oracle = Nd4j.exec(nativeOp(op.name, oracleOperands, built));
        } catch (RuntimeException e) {
            failures.add(context + " (oracle, " + expected + "): threw " + firstLine(e));
            return;
        }
        if (actual.length != op.gradients) {
            failures.add(context + ": " + actual.length + " outputs, expected " + op.gradients);
            return;
        }
        for (int k = 0; k < op.gradients; k++) {
            if (actual[k].dataType() != expected) {
                failures.add(context + ": gradient " + k + " is " + actual[k].dataType() + ", expected " + expected);
            } else if (!actual[k].equalsWithEps(oracle[k], 0.0)) {
                failures.add(context + ": gradient " + k + " differs from the op on operands cast to " + expected);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedFloatCallsKeepTheirTypes(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (Op op : ops()) {
            Built built = build(op);
            int n = op.shapes.length;
            INDArray[] operands = new INDArray[n];
            List<DataType> types = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                operands[i] = Nd4j.create(i == 0 ? DataType.HALF : DataType.FLOAT, op.shapes[i]);
                types.add(operands[i].dataType());
            }
            String context = op.name + " " + types;
            List<DataBuffer> nativeShapes;
            try {
                nativeShapes = Nd4j.getExecutioner().calculateOutputShape(nativeOp(op.name, operands, built));
            } catch (RuntimeException e) {
                failures.add(context + ": native shape function threw " + firstLine(e));
                continue;
            }
            List<DataType> javaTypes = built.java == null ? null : built.java.calculateOutputDataTypes(types);
            for (int k = 0; k < op.gradients; k++) {
                DataType expected = k == 0 ? DataType.HALF : DataType.FLOAT;
                DataType nativeType = Shape.dataType(nativeShapes.get(k).asLong());
                if (nativeType != expected)
                    failures.add(context + ": native gradient " + k + " is " + nativeType + ", expected " + expected);
                if (javaTypes != null && javaTypes.get(k) != expected)
                    failures.add(context + ": Java gradient " + k + " is " + javaTypes.get(k) + ", expected " + expected);
            }
        }
        report(failures, "mixed-precision dtype changes");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void extremaGradientsDecideAsTheForward(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        // 1 + 2^-12 is above 1 in FLOAT and rounds to 1 in HALF, whose spacing at 1 is 2^-10.
        double above = 1.0 + Math.pow(2, -12);
        checkExtremum("maximum", above, false, failures);
        checkExtremum("minimum", above, false, failures);
        checkExtremum("maximum", 1.0, true, failures);
        checkExtremum("minimum", 1.0, true, failures);
        report(failures, "extremum gradient decisions");
    }

    /**
     * The forward {@code name} and its gradient on HALF x = 1 and FLOAT y = {@code yValue} with dL/dz = 3. Unless
     * {@code tie}, y is above x in FLOAT: maximum chooses y and minimum chooses x, and the chosen operand's gradient is
     * all of dL/dz. On a tie each gradient is half of it.
     */
    private static void checkExtremum(String name, double yValue, boolean tie, List<String> failures) {
        long[] shape = {2, 3};
        INDArray x = Nd4j.create(DataType.HALF, shape).assign(1.0);
        INDArray y = Nd4j.create(DataType.FLOAT, shape).assign(yValue);
        INDArray eps = Nd4j.create(DataType.FLOAT, shape).assign(3.0);
        String context = name + " of HALF x = 1, FLOAT y = " + yValue;
        boolean xChosen = name.equals("minimum");

        INDArray z = Nd4j.exec(DynamicCustomOp.builder(name).addInputs(x, y).build())[0];
        INDArray chosen = tie || !xChosen ? y : x;
        if (!z.equalsWithEps(chosen.castTo(z.dataType()), 0.0))
            failures.add(context + ": the forward did not choose " + (tie ? "the tied value" : xChosen ? "x" : "y"));

        INDArray[] gradients;
        try {
            gradients = Nd4j.exec(DynamicCustomOp.builder(name + "_bp").addInputs(x, y, eps).build());
        } catch (RuntimeException e) {
            failures.add(context + ": " + name + "_bp threw " + firstLine(e));
            return;
        }
        double xShare = tie ? 0.5 : xChosen ? 1.0 : 0.0;
        INDArray expectedX = Nd4j.create(DataType.HALF, shape).assign(3.0 * xShare);
        INDArray expectedY = Nd4j.create(DataType.FLOAT, shape).assign(3.0 * (1.0 - xShare));
        if (gradients[0].dataType() != DataType.HALF || !gradients[0].equalsWithEps(expectedX, 0.0))
            failures.add(context + ": dL/dx is " + gradients[0] + " (" + gradients[0].dataType() + "), expected "
                    + (3.0 * xShare) + " (HALF)");
        if (gradients[1].dataType() != DataType.FLOAT || !gradients[1].equalsWithEps(expectedY, 0.0))
            failures.add(context + ": dL/dy is " + gradients[1] + " (" + gradients[1].dataType() + "), expected "
                    + (3.0 * (1.0 - xShare)) + " (FLOAT)");
    }

    /**
     * The broadcastable forwards whose Java class states the output dtype: arithmetic, extrema, comparisons and assign
     * without a supplied output.
     */
    private static List<DynamicCustomOp> broadcastableForwards() {
        return Arrays.asList(new AddOp(), new MulOp(), new RealDivOp(), new Max(), new Min(), new EqualTo(),
                new GreaterThan(), new Assign());
    }

    /** x and y shapes: equal, y shorter than x, y longer than x (BroadcastableOp orders the pair by length). */
    private static final long[][][] BROADCAST_SHAPES = {{{2, 3}, {2, 3}}, {{2, 3}, {3}}, {{3}, {2, 3}}};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void broadcastableForwardJavaMatchesNative(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        for (long[][] shapes : BROADCAST_SHAPES) {
            INDArray[][] arrays = new INDArray[2][TYPES.length];
            for (int i = 0; i < 2; i++) {
                for (int t = 0; t < TYPES.length; t++) arrays[i][t] = Nd4j.create(TYPES[t], shapes[i]);
            }
            for (DynamicCustomOp java : broadcastableForwards()) {
                for (int a = 0; a < TYPES.length; a++) {
                    for (int b = 0; b < TYPES.length; b++) {
                        String context = java.opName() + " " + TYPES[a] + Arrays.toString(shapes[0]) + ", " + TYPES[b]
                                + Arrays.toString(shapes[1]);
                        DataType nativeType = nativeForwardType(java.opName(), arrays[0][a], arrays[1][b], null,
                                context, failures);
                        if (nativeType == null) continue;
                        DataType javaType;
                        try {
                            javaType = java.calculateOutputDataTypes(Arrays.asList(TYPES[a], TYPES[b])).get(0);
                        } catch (RuntimeException e) {
                            failures.add(context + ": Java calculateOutputDataTypes threw " + firstLine(e));
                            continue;
                        }
                        if (javaType != nativeType)
                            failures.add(context + ": Java " + javaType + ", native " + nativeType);
                    }
                }
            }
        }
        report(failures, "broadcastable forward Java/native dtype disagreements");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void broadcastableBoolDecisions(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        long[] shape = {2, 3};
        INDArray boolX = Nd4j.create(DataType.BOOL, shape).assign(1.0);
        INDArray floatY = Nd4j.create(DataType.FLOAT, shape).assign(0.5);
        INDArray intX = Nd4j.create(DataType.INT, shape);
        INDArray intY = Nd4j.create(DataType.INT, shape);
        // An explicit BOOL D-argument asks for a BOOL output.
        expectForwardType("add", intX, intY, DataType.BOOL, DataType.BOOL, failures);
        // Any other D-argument does not retype a broadcastable output: the pairwise type stands.
        expectForwardType("add", intX, intY, DataType.FLOAT, DataType.INT, failures);
        // Without a D-argument a BOOL x does not decide the output: BOOL and FLOAT give FLOAT.
        expectForwardType("add", boolX, floatY, null, DataType.FLOAT, failures);
        expectForwardType("multiply", boolX, floatY, null, DataType.FLOAT, failures);
        expectForwardType("maximum", boolX, floatY, null, DataType.FLOAT, failures);
        // Comparisons give BOOL for operands of different types.
        expectForwardType("equals", Nd4j.create(DataType.HALF, shape), floatY, null, DataType.BOOL, failures);
        expectForwardType("greater", intX, floatY, null, DataType.BOOL, failures);
        // Executed: true + 0.5 is 1.5 in FLOAT, where a BOOL output stored true.
        try {
            INDArray sum = Nd4j.exec(DynamicCustomOp.builder("add").addInputs(boolX, floatY).build())[0];
            INDArray expected = Nd4j.create(DataType.FLOAT, shape).assign(1.5);
            if (sum.dataType() != DataType.FLOAT || !sum.equalsWithEps(expected, 0.0))
                failures.add("add(BOOL true, FLOAT 0.5) is " + sum + " (" + sum.dataType() + "), expected 1.5 (FLOAT)");
        } catch (RuntimeException e) {
            failures.add("add(BOOL true, FLOAT 0.5) threw " + firstLine(e));
        }
        report(failures, "broadcastable BOOL decisions");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void assignInPlaceKeepsXType(Nd4jBackend backend) {
        List<String> failures = new ArrayList<>();
        Assign inPlace = new Assign();
        inPlace.setInplaceCall(true);
        for (DataType x : TYPES) {
            for (DataType y : TYPES) {
                DataType javaType = inPlace.calculateOutputDataTypes(Arrays.asList(x, y)).get(0);
                if (javaType != x) failures.add("in-place assign " + x + " <- " + y + ": Java " + javaType);
            }
        }
        DataType[][] pairs = {{DataType.FLOAT, DataType.DOUBLE}, {DataType.INT, DataType.FLOAT},
                {DataType.HALF, DataType.FLOAT}, {DataType.BOOL, DataType.FLOAT}, {DataType.FLOAT8, DataType.FLOAT},
                {DataType.DOUBLE, DataType.INT}};
        long[] shape = {2, 3};
        for (DataType[] pair : pairs) {
            String context = "in-place assign " + pair[0] + " <- " + pair[1];
            INDArray x = Nd4j.create(pair[0], shape);
            INDArray y = Nd4j.create(DataType.FLOAT, shape).assign(1.5).castTo(pair[1]);
            INDArray expected = y.castTo(pair[0]);
            try {
                Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).addOutputs(x).build());
            } catch (RuntimeException e) {
                failures.add(context + ": threw " + firstLine(e));
                continue;
            }
            if (x.dataType() != pair[0] || !x.equalsWithEps(expected, 0.0))
                failures.add(context + ": x is " + x + " (" + x.dataType() + "), expected " + expected);
        }
        // Without a supplied output assign allocates the join: FLOAT x, DOUBLE y gives DOUBLE holding y.
        INDArray x = Nd4j.create(DataType.FLOAT, shape);
        INDArray y = Nd4j.create(DataType.DOUBLE, shape).assign(1.0 + Math.pow(2, -40));
        try {
            INDArray z = Nd4j.exec(DynamicCustomOp.builder("assign").addInputs(x, y).build())[0];
            if (z.dataType() != DataType.DOUBLE || !z.equalsWithEps(y, 0.0))
                failures.add("assign FLOAT <- DOUBLE: z is " + z.dataType() + ", expected DOUBLE holding y");
        } catch (RuntimeException e) {
            failures.add("assign FLOAT <- DOUBLE threw " + firstLine(e));
        }
        report(failures, "assign dtype decisions");
    }

    private static void expectForwardType(String name, INDArray x, INDArray y, DataType dArg, DataType expected,
                                          List<String> failures) {
        String context = name + " " + x.dataType() + ", " + y.dataType() + (dArg == null ? "" : " D-arg " + dArg);
        DataType nativeType = nativeForwardType(name, x, y, dArg, context, failures);
        if (nativeType != null && nativeType != expected)
            failures.add(context + ": native " + nativeType + ", expected " + expected);
    }

    /** The native shape function's output dtype for {@code name(x, y)}, or null (recorded) if it threw. */
    private static DataType nativeForwardType(String name, INDArray x, INDArray y, DataType dArg, String context,
                                              List<String> failures) {
        DynamicCustomOp op = DynamicCustomOp.builder(name).addInputs(x, y).build();
        if (dArg != null) op.addDArgument(dArg);
        try {
            return Shape.dataType(Nd4j.getExecutioner().calculateOutputShape(op).get(0).asLong());
        } catch (RuntimeException e) {
            failures.add(context + ": native shape function threw " + firstLine(e));
            return null;
        }
    }

    private static void report(List<String> failures, String what) {
        if (failures.isEmpty()) return;
        int shown = Math.min(failures.size(), 80);
        fail(failures.size() + " " + what + " (first " + shown + "):\n"
                + String.join("\n", failures.subList(0, shown)));
    }

    private static String firstLine(Throwable e) {
        Throwable root = e;
        while (root.getCause() != null && root.getCause() != root) root = root.getCause();
        String head = String.valueOf(e.getMessage()).split("\n")[0];
        return root == e ? head : head + " <- " + String.valueOf(root.getMessage()).split("\n")[0];
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
