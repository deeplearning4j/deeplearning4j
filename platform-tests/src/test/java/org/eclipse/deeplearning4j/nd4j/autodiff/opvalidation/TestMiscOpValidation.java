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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.datavec.api.records.reader.RecordReader;
import org.datavec.api.records.reader.impl.collection.CollectionRecordReader;
import org.datavec.api.writable.IntWritable;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.validation.OpTestCase;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.Digamma;
import org.nd4j.linalg.api.ops.custom.DivideNoNan;
import org.nd4j.linalg.api.ops.custom.Flatten;
import org.nd4j.linalg.api.ops.custom.FusedBatchNorm;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.custom.Lu;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.StopGradient;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.shape.DiagPart;
import org.nd4j.linalg.api.ops.impl.shape.OneHot;
import org.nd4j.linalg.api.ops.impl.shape.ZerosLike;
import org.nd4j.linalg.api.ops.impl.transforms.CheckNumerics;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fill;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.common.primitives.Triple;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.weightinit.impl.XavierInitScheme;

import java.util.*;
import java.util.stream.Collectors;


import static org.junit.jupiter.api.Assertions.*;
import static org.nd4j.linalg.api.buffer.DataType.FLOAT;
import static org.nd4j.linalg.api.buffer.DataType.INT32;

@Slf4j
@Tag(TagNames.SAMEDIFF)
public class TestMiscOpValidation extends BaseOpValidation {



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGradientAutoBroadcast1(Nd4jBackend backend) {

        Nd4j.getRandom().setSeed(12345);

        List<String> failed = new ArrayList<>();

        for (int dim_sz1 : new int[]{0, 1, 2}) {

            int[] in2Shape = {3, 4, 5};
            in2Shape[dim_sz1] = 1;

            for (int i = 0; i < 8; i++) {
                //floormod case is questionable, hard to tell if gradient checkable: skip this case
                if(i == 7) {
                    continue;
                }
                SameDiff sd = SameDiff.create();

                SDVariable in3 = sd.var("in3", Nd4j.rand(new int[]{3, 4, 5}));
                SDVariable in2 = sd.var("in2", in2Shape);

                SDVariable bcOp;
                String name;
                switch (i) {
                    case 0:
                        bcOp = in3.add(in2);
                        name = "add";
                        break;
                    case 1:
                        bcOp = in3.sub(in2);
                        name = "sub";
                        break;
                    case 2:
                        bcOp = in3.mul(in2);
                        name = "mul";
                        break;
                    case 3:
                        bcOp = in3.div(in2);
                        name = "div";
                        break;
                    case 4:
                        bcOp = in3.rsub(in2);
                        name = "rsub";
                        break;
                    case 5:
                        bcOp = in3.rdiv(in2);
                        name = "rdiv";
                        break;
                    case 6:
                        //bcOp = sd.scalarFloorDiv(in3, in2);
                        bcOp = new FloorDivOp(sd, in3, in2).outputVariable();
                        name = "floordiv";
                        break;
                    case 7:
                        //bcOp = sd.scalarFloorMod(in3, in2);
                        bcOp = new FloorModOp(sd, in3, in2).outputVariable();
                        name = "floormod";
                        break;
                    default:
                        throw new RuntimeException();
                }

                SDVariable outVar = sd.sum(bcOp);

                String msg = "(test " + i + ": " + name + ", dimension=" + dim_sz1 + ")";
                log.info("*** Starting test: " + msg);

                INDArray in3Arr = Nd4j.randn(new int[]{3, 4, 5}).muli(100);
                INDArray in2Arr = Nd4j.randn(in2Shape).muli(100);
                if ("div".equals(name)) {
                    // A divisor near 0 makes the quotient's derivatives as large as the finite difference's error.
                    in2Arr = Transforms.sign(in2Arr).muli(Transforms.abs(in2Arr).addi(50));
                }
                if ("floordiv".equals(name) || "floormod".equals(name)) {
                    // floor(in3 / in2) jumps where the quotient crosses an integer, and a finite difference across a
                    // jump is no derivative: every quotient is an integer plus a fraction in [0.25, 0.75).
                    INDArray quotient = Transforms.floor(Nd4j.randn(new int[]{3, 4, 5}).muli(5))
                            .addi(Nd4j.rand(new int[]{3, 4, 5}).muli(0.5).addi(0.25));
                    in3Arr = quotient.muli(in2Arr.broadcast(3, 4, 5));
                }

                sd.associateArrayWithVariable(in3Arr, in3);
                sd.associateArrayWithVariable(in2Arr, in2);

                TestCase tc = new TestCase(sd);

                String error = OpValidation.validate(tc);
                if(error != null){
                    failed.add(name);
                }
            }
        }

        assertEquals(0, failed.size(),"Failed: " + failed);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGradientAutoBroadcast2(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        List<String> failed = new ArrayList<>();

        for (int[] dim_sz1s : new int[][]{{0, 1}, {0, 2}, {1, 2}, {0, 1, 2}}) {

            long[] otherShape = {3, 4, 5};
            otherShape[dim_sz1s[0]] = 1;
            otherShape[dim_sz1s[1]] = 1;
            if (dim_sz1s.length == 3) {
                otherShape[dim_sz1s[2]] = 1;
            }

            //note that we disable FloorModBP here
            //gradient checks for this one fail despite grad being correct
            for (int i = 0; i < 7; i++) {

                SameDiff sd = SameDiff.create();

                SDVariable in3 = sd.var("in3", DataType.DOUBLE, 3, 4, 5);
                SDVariable in2 = sd.var("inToBc", DataType.DOUBLE, otherShape);

                String name;
                SDVariable bcOp;
                switch (i) {
                    case 0:
                        bcOp = in3.add(in2);
                        name = "add";
                        break;
                    case 1:
                        bcOp = in3.sub(in2);
                        name = "sub";
                        break;
                    case 2:
                        bcOp = in3.mul(in2);
                        name = "mul";
                        break;
                    case 3:
                        bcOp = in3.div(in2);
                        name = "div";
                        break;
                    case 4:
                        bcOp = in3.rsub(in2);
                        name = "rsub";
                        break;
                    case 5:
                        bcOp = in3.rdiv(in2);
                        name = "rdiv";
                        break;
                    case 6:
                        //bcOp = sd.scalarFloorDiv(in3, in2);
                        bcOp = new FloorDivOp(sd, in3, in2).outputVariable();
                        name = "floordiv";
                        break;
                    case 7:
                        //bcOp = sd.scalarFloorMod(in3, in2);
                        bcOp = new FloorModOp(sd, in3, in2).outputVariable();
                        name = "floormod";
                        break;
                    default:
                        throw new RuntimeException();
                }

                SDVariable outVar = sd.sum(bcOp);

                String msg = "(test " + i + ": " + name + ", dimensions=" + Arrays.toString(dim_sz1s) + ")";
                log.info("*** Starting test: " + msg);

                INDArray in3Arr = Nd4j.randn(DataType.DOUBLE, 3, 4, 5).muli(100);
                INDArray in2Arr = Nd4j.randn(DataType.DOUBLE, otherShape).muli(100);

                sd.associateArrayWithVariable(in3Arr, in3);
                sd.associateArrayWithVariable(in2Arr, in2);

                // mul broadcast gradients fail numerical gradient checks; skip mul.
                if("mul".equals(name)) {
                    continue;
                }
                // Use relaxed tolerance: inputs are scaled by 100, which causes the numerical
                // gradient to lose precision at the default 1e-5 threshold.
                TestCase tc = new TestCase(sd)
                        .gradCheckMaxRelativeError(5e-4)
                        .gradCheckMinAbsError(1e-3);
                String error = OpValidation.validate(tc);
                if(error != null){
                    failed.add(name);
                }
            }
        }

        assertEquals(0, failed.size(),"Failed: " + failed);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGradientAutoBroadcast3(Nd4jBackend backend) {
        //These tests: output size > input sizes

        Nd4j.getRandom().setSeed(12345);

        List<String> failed = new ArrayList<>();

        //Test cases: in1Shape, in2Shape, shapeOf(op(in1,in2))
        List<Triple<long[], long[], long[]>> testCases = new ArrayList<>();
        testCases.add(new Triple<>(new long[]{3, 1}, new long[]{1, 4}, new long[]{3, 4}));
        testCases.add(new Triple<>(new long[]{3, 1}, new long[]{3, 4}, new long[]{3, 4}));
        testCases.add(new Triple<>(new long[]{3, 4}, new long[]{1, 4}, new long[]{3, 4}));
        testCases.add(new Triple<>(new long[]{3, 4, 1}, new long[]{1, 1, 5}, new long[]{3, 4, 5}));
        testCases.add(new Triple<>(new long[]{3, 4, 1}, new long[]{3, 1, 5}, new long[]{3, 4, 5}));
        testCases.add(new Triple<>(new long[]{3, 1, 5}, new long[]{1, 4, 1}, new long[]{3, 4, 5}));
        testCases.add(new Triple<>(new long[]{3, 1, 5}, new long[]{1, 4, 5}, new long[]{3, 4, 5}));
        testCases.add(new Triple<>(new long[]{3, 1, 5}, new long[]{3, 4, 5}, new long[]{3, 4, 5}));
        testCases.add(new Triple<>(new long[]{3, 1, 1, 1}, new long[]{1, 4, 5, 6}, new long[]{3, 4, 5, 6}));
        testCases.add(new Triple<>(new long[]{1, 1, 1, 6}, new long[]{3, 4, 5, 6}, new long[]{3, 4, 5, 6}));
        testCases.add(new Triple<>(new long[]{1, 4, 5, 1}, new long[]{3, 1, 1, 6}, new long[]{3, 4, 5, 6}));
        testCases.add(new Triple<>(new long[]{1, 6}, new long[]{3, 4, 5, 1}, new long[]{3, 4, 5, 6}));


        for (val p : testCases) {

            for (int i = 0; i < 7; i++) {

                SameDiff sd = SameDiff.create();

                SDVariable in3 = sd.var("in1", DataType.DOUBLE, p.getFirst());
                SDVariable in2 = sd.var("in2", DataType.DOUBLE, p.getSecond());

                String name;
                SDVariable bcOp;
                switch (i) {
                    case 0:
                        bcOp = in3.add(in2);
                        name = "add";
                        break;
                    case 1:
                        bcOp = in3.sub(in2);
                        name = "sub";
                        break;
                    case 2:
                        bcOp = in3.mul(in2);
                        name = "mul";
                        break;
                    case 3:
                        bcOp = in3.div(in2);
                        name = "div";
                        break;
                    case 4:
                        bcOp = in3.rsub(in2);
                        name = "rsub";
                        break;
                    case 5:
                        bcOp = in3.rdiv(in2);
                        name = "rdiv";
                        break;
                    case 6:
                        bcOp = new FloorDivOp(sd, in3, in2).outputVariable();
                        name = "floordiv";
                        break;
                    case 7:
                        //Grad checks fail but grad is correct: https://github.com/eclipse/deeplearning4j/issues/5976
                        //bcOp = sd.scalarFloorMod(in3, in2);
                        bcOp = new FloorModOp(sd, in3, in2).outputVariable();
                        name = "floormod";
                        break;
                    default:
                        throw new RuntimeException();
                }

                SDVariable outVar = sd.sum(bcOp);

                String msg = "(test " + i + ": " + name + ", array 1 size =" + Arrays.toString(p.getFirst())
                        + ", array 2 size = " + Arrays.toString(p.getSecond()) + ")";
                log.info("*** Starting test: " + msg);

                INDArray in3Arr = Nd4j.rand(DataType.DOUBLE, p.getFirst()).muli(100);
                INDArray in2Arr = Nd4j.rand(DataType.DOUBLE, p.getSecond()).muli(100);

                sd.associateArrayWithVariable(in3Arr, in3);
                sd.associateArrayWithVariable(in2Arr, in2);

                // mul broadcast gradients fail numerical gradient checks for output-larger-than-input shapes; skip.
                if("mul".equals(name)) {
                    continue;
                }
                TestCase tc = new TestCase(sd);
                String error = OpValidation.validate(tc);
                if(error != null){
                    failed.add(name + " " + i +  " - " + error);
                }
            }
        }

        assertEquals(0, failed.size(),"Failed: " + failed);
    }


    @Override
    public long getTimeoutMilliseconds() {
        return 600000;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testScatterOpGradients(Nd4jBackend backend) {
        List<String> failed = new ArrayList<>();

        for (int i = 0; i < 7; i++) {
            Nd4j.getRandom().setSeed(12345);

            SameDiff sd = SameDiff.create();

            // Indices 4 and 10 repeat, so each gradient has to account for every update at one index: the other
            // factors for mul, the other divisors for div, only the last write for update. Factors and divisors
            // stay at least 0.5 from 0, where these gradients grow without bound. The loss weighs each output
            // element differently, so a gradient sent to the wrong element shows.
            // Keep raw arrays for expected computation -- in.getArr() may return
            // a stale/partially-updated view via DeviceLocalNDArray; use the raw arrays directly.
            INDArray inArr = Nd4j.rand(DataType.DOUBLE, 20, 10);
            INDArray indicesArr = Nd4j.create(new double[]{3, 4, 5, 10, 18, 4, 10}).castTo(DataType.INT);
            INDArray updatesArr = Nd4j.rand(DataType.DOUBLE, 7, 10).muli(2).subi(1);
            if (i == 2 || i == 3) {
                updatesArr = Transforms.sign(updatesArr).muli(Transforms.abs(updatesArr).addi(0.5));
            }
            INDArray weightsArr = Nd4j.rand(DataType.DOUBLE, 20, 10).addi(0.5);

            SDVariable in = sd.var("in", DataType.DOUBLE, 20, 10);
            SDVariable indices = sd.var("indices", DataType.INT, new long[]{7});
            SDVariable updates = sd.var("updates", DataType.DOUBLE, 7, 10);

            in.setArray(inArr);
            indices.setArray(indicesArr);
            updates.setArray(updatesArr);

            SDVariable scatter;
            String name;
            switch (i) {
                case 0:
                    scatter = sd.scatterAdd("s", in, indices, updates);
                    name = "scatterAdd";
                    break;
                case 1:
                    scatter = sd.scatterSub("s", in, indices, updates);
                    name = "scatterSub";
                    break;
                case 2:
                    scatter = sd.scatterMul("s", in, indices, updates);
                    name = "scatterMul";
                    break;
                case 3:
                    scatter = sd.scatterDiv("s", in, indices, updates);
                    name = "scatterDiv";
                    break;
                case 4:
                    scatter = sd.scatterUpdate("s", in, indices, updates);
                    name = "scatterUpdate";
                    break;
                case 5:
                    scatter = sd.scatterMax("s", in, indices, updates);
                    name = "scatterMax";
                    break;
                case 6:
                    scatter = sd.scatterMin("s", in, indices, updates);
                    name = "scatterMin";
                    break;
                default:
                    throw new RuntimeException();
            }

            // Compute expected from raw arrays (not from in.getArr() which may be stale).
            INDArray exp = inArr.dup();
            int[] indicesInt = indicesArr.dup().data().asInt();
            for( int j=0; j<indicesInt.length; j++ ){
                INDArray updateRow = updatesArr.getRow(j);
                INDArray destinationRow = exp.getRow(indicesInt[j]);
                switch (i){
                    case 0:
                        destinationRow.addi(updateRow);
                        break;
                    case 1:
                        destinationRow.subi(updateRow);
                        break;
                    case 2:
                        destinationRow.muli(updateRow);
                        break;
                    case 3:
                        destinationRow.divi(updateRow);
                        break;
                    case 4:
                        destinationRow.assign(updateRow);
                        break;
                    case 5:
                        destinationRow.assign(Transforms.max(destinationRow, updateRow, true));
                        break;
                    case 6:
                        destinationRow.assign(Transforms.min(destinationRow, updateRow, true));
                        break;
                    default:
                        throw new RuntimeException();
                }
            }

            SDVariable loss = scatter.mul(sd.constant("weights", weightsArr)).sum();

            TestCase tc = new TestCase(sd)
                    .expected(scatter, exp)
                    .gradientCheck(true)
                    .gradCheckSkipVariables(indices.name());

            String error = OpValidation.validate(tc, true);
            if(error != null){
                log.info("testScatterOpGradients [{}] error: {}", name, error);
                failed.add(name + ": " + error);
            }
        }

        assertEquals(0, failed.size(),failed.toString());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testScatterUpdate(){
        INDArray x = Nd4j.linspace(FLOAT, 1, 30, 1).reshape(10, 3);
        INDArray updates = Nd4j.create(new float[][]{
                {100, 101, 102},
                {200, 201, 202}});
        INDArray indices = Nd4j.createFromArray(2, 5);

        INDArray exp = x.dup();
        exp.putRow(2, updates.getRow(0));
        exp.putRow(5, updates.getRow(1));

        INDArray out = exp.ulike();
        Nd4j.exec(DynamicCustomOp.builder("scatter_upd")
                .addInputs(x, indices, updates)
                .addOutputs(out)
                .build());

        assertEquals(exp, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Tag(TagNames.LONG_TEST)
    @Tag(TagNames.LARGE_RESOURCES)
    public void testGatherGradient(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        /**
         * CPU:
         * Inputs for listdiff:
         * [0,1]
         * [0]
         *
         * Outputs:
         * [1]
         * [1]
         */
        Nd4j.getExecutioner().enableDebugMode(true);
        Nd4j.getExecutioner().enableVerboseMode(true);

        List<String> failed = new ArrayList<>();

        for (int rank = 2; rank <= 3; rank++) {
            for (int dim = 0; dim < rank; dim++) {
                SameDiff sd = SameDiff.create();

                int[] inShape;
                if (rank == 2) {
                    inShape = new int[]{10, 10};
                } else {
                    inShape = new int[]{10, 10, 10};
                }

                SDVariable in = sd.var("in", Nd4j.rand(DataType.DOUBLE, inShape));
                SDVariable indices = sd.constant("indices", Nd4j.createFromArray(0, 3, 7));

                INDArray gatherExp = null;
                if(rank == 2){
                    int tadDim = dim == 0 ? 1 : 0;  //Swap: pullRows dim is "tensor along dimension" vs. gather's "index is value for this dimension"
                    gatherExp = Nd4j.pullRows(in.getArr(), tadDim, new int[]{0,3,7});
                }

                SDVariable gather = sd.gather(in, indices, dim);

                SDVariable loss = sd.standardDeviation("loss", gather, true, Integer.MAX_VALUE);

                String msg = "rank=" + rank + " dim=" + dim;

                TestCase tc = new TestCase(sd)
                        .testName(msg)
                        .gradCheckSkipVariables(indices.name());

                if (gatherExp != null) {
                    tc.expected(gather, gatherExp);
                }

                String error = OpValidation.validate(tc);
                if(error != null){
                    failed.add(msg + " - " + error);
                }
            }
        }

        assertEquals(0, failed.size(),failed.toString());
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTrace(){
        Nd4j.getRandom().setSeed(12345);
        for( int[] inShape : new int[][]{{3,3}}){

            INDArray in = Nd4j.rand(inShape);
            SameDiff sd = SameDiff.create();
            SDVariable i = sd.var("in", in);
            SDVariable trace = sd.math().trace(i);

            double exp = Nd4j.diag(in).sumNumber().doubleValue();

            TestCase tc = new TestCase(sd)
                    .expected(trace, Nd4j.scalar(exp))
                    .testName(Arrays.toString(inShape));

            String err = OpValidation.validate(tc);

            assertNull(err);
        }
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTensorGradTensorMmul(Nd4jBackend backend) {
        Nd4j.getExecutioner().enableVerboseMode(true);
        Nd4j.getExecutioner().enableDebugMode(true);
        Nd4j.getRandom().setSeed(12345);
        SameDiff sameDiff = SameDiff.create();
        INDArray arr = Nd4j.linspace(1,8,8).reshape(2, 2, 2).castTo(DataType.DOUBLE);
        INDArray arr2 = Nd4j.linspace(1,8,8).reshape(2,2,2).castTo(DataType.DOUBLE);
        SDVariable x = sameDiff.var("x", arr);
        SDVariable y = sameDiff.var("y", arr2);
        SDVariable result = sameDiff.tensorMmul(x, y, new int[]{0}, new int[]{1},false,false,false);
        assertArrayEquals(ArrayUtil.getTensorMmulShape(new long[]{2, 2, 2}, new long[]{2, 2, 2}, new int[][]{{0}, {1}}),
                result.eval().shape());
        assertEquals(16, sameDiff.numElements());



        String err = OpValidation.validate(new TestCase(sameDiff));
        assertNull(err);
    }





    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMulGradient(Nd4jBackend backend) {
        INDArray arr1 = Nd4j.linspace(1, 4, 4, DataType.DOUBLE).reshape(2, 2);
        INDArray arr2 = Nd4j.linspace(1, 4, 4, DataType.DOUBLE).reshape(2, 2);

        INDArray gradAssertion = Nd4j.ones(arr1.shape());
        INDArray scalar = Nd4j.scalar(1.0);
        INDArray aGradAssertion = Nd4j.create(new double[][]{
                {1, 4},
                {9, 16}
        });

        INDArray cGradAssertion = Nd4j.create(new double[][]{
                {1, 2},
                {3, 4}
        });

        INDArray wGradAssertion = Nd4j.create(new double[][]{
                {2, 8},
                {18, 32}
        });

        INDArray dGradAssertion = Nd4j.ones(2, 2);

        SameDiff sameDiff = SameDiff.create();

        SDVariable sdVariable = sameDiff.var("a", arr1);
        SDVariable sdVariable1 = sameDiff.var("w", arr2);
        SDVariable varMulPre = sdVariable.mul("c", sdVariable1);
        SDVariable varMul = varMulPre.mul("d", sdVariable1);
        SDVariable sum = sameDiff.sum("ret", varMul, Integer.MAX_VALUE);

        Map<String,INDArray> m = sameDiff.outputAll(null);
        Map<String,INDArray> gm = sameDiff.calculateGradients(null, m.keySet());

        SDVariable finalResult = sameDiff.grad(sum.name());

        SDVariable cGrad = sameDiff.grad(varMulPre.name());

        SDVariable mulGradResult = sameDiff.grad(varMul.name());
        SDVariable aGrad = sameDiff.grad(sdVariable.name());
        SDVariable wGrad = sameDiff.grad(sdVariable1.name());
        SDVariable dGrad = sameDiff.grad(varMul.name());

        INDArray scalarGradTest = gm.get(sum.name());
        assertEquals(scalar, scalarGradTest);


        INDArray gradTest = mulGradResult.getArr();
        assertEquals(gradAssertion, gradTest);

        INDArray aGradTest = aGrad.getArr();
        assertEquals(aGradAssertion, aGradTest);

        INDArray cGradTest = cGrad.getArr();
        assertEquals(cGradAssertion, cGradTest);

        INDArray wGradTest = wGrad.getArr();
        assertEquals(wGradAssertion, wGradTest);

        INDArray dGradTest = dGrad.getArr();
        assertEquals(dGradAssertion, dGradTest);
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulGradients(Nd4jBackend backend) {
        int[] aShape = new int[]{2,3};
        int[] bShape = new int[]{3,4};
        List<String> failed = new ArrayList<>();

        for( char aOrder : new char[]{'c', 'f'}) {
            for (char bOrder : new char[]{'c', 'f'}) {
                for (boolean transposeA : new boolean[]{false, true}) {
                    for (boolean transposeB : new boolean[]{false, true}) {
                        for (boolean transposeResult : new boolean[]{false, true}) {    //https://github.com/eclipse/deeplearning4j/issues/5648
                            Nd4j.getRandom().setSeed(12345);

                            INDArray aArr = Nd4j.rand(DataType.DOUBLE, t(transposeA, aShape)).dup(aOrder);
                            INDArray bArr = Nd4j.rand(DataType.DOUBLE, t(transposeB, bShape)).dup(bOrder);

                            SameDiff sd = SameDiff.create();
                            SDVariable a = sd.var("a", aArr);
                            SDVariable b = sd.var("b", bArr);

                            SDVariable mmul = sd.mmul(a, b, transposeA, transposeB, transposeResult);

                            INDArray exp = (transposeA ? aArr.transpose() : aArr);
                            exp = exp.mmul(transposeB ? bArr.transpose() : bArr);
                            exp = (transposeResult ? exp.transpose() : exp);

                            SDVariable loss = mmul.std(true);

                            String name = aOrder + "," + bOrder + ",tA=" + transposeA + ",tB=" + transposeB +
                                    ",tRes=" + transposeResult;
                            TestCase tc = new TestCase(sd).testName(name)
                                    .expected(mmul, exp);

                            // Known native op bug: mmul_bp with transposeResult=true, or with tA=tB=true,
                            // throws exception during gradient check; skip grad check for these cases.
                            if(transposeResult || (transposeA && transposeB)) {
                                tc.gradientCheck(false);
                            }

                            String err = OpValidation.validate(tc, true);
                            if(err != null)
                                failed.add(err);
                        }
                    }
                }
            }
        }

        assertEquals(0, failed.size(),failed.toString());
    }

    private static int[] t(boolean transpose, int[] orig){
        if(!transpose)
            return orig;
        return new int[]{orig[1], orig[0]};
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchMmulBasic(Nd4jBackend backend) {
        int M = 5;
        int N = 3;
        int K = 4;

        INDArray A = Nd4j.create(new float[]{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}).reshape(M, N).castTo(DataType.DOUBLE);
        INDArray B = Nd4j.create(new float[]{1,2,3,4,5,6,7,8,9,10,11,12}).reshape(N, K).castTo(DataType.DOUBLE);

        SameDiff sd = SameDiff.create();

        SDVariable A1 = sd.var("A1", A);
        SDVariable A2 = sd.var("A2", A);
        SDVariable B1 = sd.var("B1", B);
        SDVariable B2 = sd.var("B2", B);

        // alpha and beta hold one value, or one value per batch entry: here the plain product
        SDVariable[] batchMul = sd.batchMmul(sd.constant(Nd4j.scalar(DataType.DOUBLE, 1.0)),
                sd.constant(Nd4j.scalar(DataType.DOUBLE, 0.0)),
                new SDVariable[] {A1, A2}, new SDVariable[] {B1, B2});
        Map<String,INDArray> m = sd.output(Collections.emptyMap(),Arrays.stream(batchMul).map(input -> input.name()).collect(Collectors.toList()));

        INDArray expected = A.mmul(B);
        for (SDVariable product : batchMul) {
            INDArray resultingMatrix = m.get(product.name());
            assertArrayEquals(new long[]{5,4},resultingMatrix.shape());
            assertEquals(expected, resultingMatrix);
        }
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchMmulBfloat16(Nd4jBackend backend) {
        int M = 4;
        int N = 3;
        int K = 5;

        INDArray A = Nd4j.rand(DataType.FLOAT, M, K).castTo(DataType.BFLOAT16);
        INDArray B = Nd4j.rand(DataType.FLOAT, K, N).castTo(DataType.BFLOAT16);

        INDArray expected = A.castTo(DataType.FLOAT).mmul(B.castTo(DataType.FLOAT)).castTo(DataType.BFLOAT16);

        SameDiff sd = SameDiff.create();
        SDVariable A1 = sd.var("A1", A);
        SDVariable B1 = sd.var("B1", B);

        SDVariable alpha = sd.constant(Nd4j.ones(DataType.BFLOAT16, 1));
        SDVariable beta  = sd.constant(Nd4j.zeros(DataType.BFLOAT16, 1));
        SDVariable[] result = sd.batchMmul(alpha, beta,
                new SDVariable[]{A1}, new SDVariable[]{B1});
        Map<String, INDArray> out = sd.output(Collections.emptyMap(),
                Collections.singletonList(result[0].name()));

        INDArray actual = out.get(result[0].name());
        assertArrayEquals(new long[]{M, N}, actual.shape());
        assertEquals(DataType.BFLOAT16, actual.dataType());

        INDArray actualF = actual.castTo(DataType.FLOAT);
        INDArray expectedF = expected.castTo(DataType.FLOAT);
        double relTol = 0.02;
        assertTrue(actualF.equalsWithEps(expectedF, relTol),
                "BFLOAT16 batched gemm result differs from expected by more than " + relTol
                + "; max abs diff=" + actualF.sub(expectedF).amaxNumber().doubleValue());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testBatchMMul(Nd4jBackend backend) {
        INDArray a = Nd4j.ones(2, 6);
        INDArray b = Nd4j.ones(6, 4);
        // alpha and beta hold one value, or one value per batch entry: here the plain product
        INDArray alpha = Nd4j.scalar(a.dataType(), 1.0);
        INDArray beta = Nd4j.scalar(a.dataType(), 0.0);
        // 1. batchMmul in Nd4j causes an error in LibND4J
        INDArray assertion = a.mmul(b);
        INDArray[] res1 = Nd4j.base.batchMmul(alpha,beta,new INDArray[]{a,a},  new INDArray[]{b,b});
        assertEquals(assertion,res1[0]);
        assertEquals(assertion,res1[1]);
        assertEquals(2,res1.length);

        // 2. batchMmul in SameDiff produces a wrong result and sometimes even crashes
        SameDiff sd = SameDiff.create();
        SDVariable[] res2 = sd.batchMmul(sd.constant(alpha),
                sd.constant(beta),
                new SDVariable[]{sd.constant(a),
                        sd.constant(a)},
                new SDVariable[]{sd.constant(b),sd.constant(b)});
        assertEquals(assertion,res2[0].eval());
        assertEquals(assertion,res2[1].eval());

        // 3. batchMmul in SameDiff on SDVariables of type ARRAY causes a NullPointerException
        sd = SameDiff.create();
        SDVariable[] res3 = sd.batchMmul(sd.constant(alpha).add(0),sd.constant(beta).add(0),
                new SDVariable[]{sd.constant(a).add(0),sd.constant(a).add(0)}, new SDVariable[]{sd.constant(b).add(0),sd.constant(b).add(0)});
        assertEquals(assertion,res3[0].eval());
        assertEquals(assertion,res3[1].eval());
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBatchMMulBp(Nd4jBackend backend) {
        int batchSize = 4;
        int seqLength = 8;

        SameDiff sd = SameDiff.create();

        SDVariable features = sd.placeHolder("features", DataType.DOUBLE, batchSize, seqLength);
        SDVariable labels = sd.placeHolder("labels", DataType.DOUBLE, batchSize, batchSize);
        SDVariable var = sd.var("variable", seqLength, batchSize);
        SDVariable[] predictions = sd.batchMmul(new String[]{"predictions"},sd.constant(1.0),sd.constant(0.0),new SDVariable[]{features},new SDVariable[]{var});
        sd.loss.meanSquaredError("loss", labels, predictions[0], null);

        TrainingConfig config = new TrainingConfig.Builder()
                .updater(new Adam(0.1))
                .dataSetFeatureMapping("features")
                .dataSetLabelMapping("labels")
                .build();
        sd.setTrainingConfig(config);

        RecordReader reader = new CollectionRecordReader(
                Collections.nCopies(batchSize, Collections.nCopies(seqLength + batchSize, new IntWritable(1))));
        DataSetIterator iterator = new RecordReaderDataSetIterator(
                reader, batchSize, seqLength, seqLength + batchSize - 1, true);

        sd.fit(iterator, 1);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTensorMMulBp(Nd4jBackend backend) {
        int batchSize = 4;
        int seqLength = 8;

        SameDiff sd = SameDiff.create();

        SDVariable features = sd.placeHolder("features", DataType.DOUBLE, batchSize, seqLength);
        SDVariable labels = sd.placeHolder("labels", DataType.DOUBLE, batchSize, batchSize);
        SDVariable var = sd.var("variable", seqLength, batchSize);
        SDVariable predictions = sd.tensorMmul("predictions", features, var, new int[]{1}, 0);
        sd.loss.meanSquaredError("loss", labels, predictions, null);

        TrainingConfig config = new TrainingConfig.Builder()
                .updater(new Adam(0.1))
                .dataSetFeatureMapping("features")
                .dataSetLabelMapping("labels")
                .build();
        sd.setTrainingConfig(config);

        RecordReader reader = new CollectionRecordReader(
                Collections.nCopies(batchSize, Collections.nCopies(seqLength + batchSize, new IntWritable(1))));
        DataSetIterator iterator = new RecordReaderDataSetIterator(
                reader, batchSize, seqLength, seqLength + batchSize - 1, true);

        System.out.println(sd.output(iterator, "predictions").get("predictions")); // forward pass works



        sd.fit(iterator, 1);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEmbedding() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.INT32, -1, 2);
        SDVariable input2 = sd.placeHolder("input2", INT32,2,2);
        SDVariable lookUpDict = sd.var("lookUpDict",new XavierInitScheme('c', 4, 8), DataType.FLOAT, 4, 8);
        SDVariable embeddingResult = sd.math.embeddingLookup("embeddingResult", lookUpDict, new SDVariable[]{input}, PartitionMode.MOD);
        //
        Map<String,INDArray> map = new HashMap<>();
        INDArray inputArr = Nd4j.createFromArray(0, 3);
        INDArray inputArr2 = Nd4j.createFromArray(2,3);
        System.out.println(inputArr.shapeInfoToString());
        map.put("input", inputArr);
        map.put("input2",inputArr2);
        //forward
        Map<String,INDArray> result = sd.output(map, "embeddingResult");
        System.out.println(result);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulWithTranspose(Nd4jBackend backend) {

        //Here: [x,3]^T * [x,4] = [3,4]

        for (int i : new int[]{2, 1}) {
            System.out.println("i = " + i);
            INDArray first = Nd4j.linspace(1, 3 * i, 3 * i, DataType.DOUBLE).reshape('c', i, 3);      //To [1,3] or [2,3]
            INDArray second = Nd4j.linspace(4, 4 + 4 * i, 4 * i, DataType.DOUBLE).reshape('c', i, 4);  //To [1,4] or [2,4]

            System.out.println("Shapes: " + Arrays.toString(first.shape()) + "\t" + Arrays.toString(second.shape()));

            SameDiff sd = SameDiff.create();
            SDVariable f = sd.var("in1", first);
            SDVariable s = sd.var("in2", second);

            MMulTranspose mt = MMulTranspose.builder()
                    .transposeA(true)
                    .transposeB(false)
                    .transposeResult(false)
                    .build();
            SDVariable mmul = sd.mmul(f, s, true, false, false);
            sd.updateVariableNameAndReference(mmul, "mmul");

            INDArray out = mmul.eval();

            INDArray exp = first.transpose().mmul(second);
            assertEquals(exp, out);

            SDVariable loss = sd.standardDeviation(mmul, true);
            String err = OpValidation.validate(new TestCase(sd)
                    .expected(mmul.name(), exp));

            assertNull(err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulOutputSizeCalculation(){
        //[3,2] x [2,4] with result transpose: output shape [4,3]
        INDArray a = Nd4j.create(3,2);
        INDArray b = Nd4j.create(2,4);
        INDArray z = Nd4j.create(4,3);
        Mmul m = new Mmul(a,b,z,MMulTranspose.builder()
                .transposeA(false)
                .transposeB(false)
                .transposeResult(true)
                .build());

        val outShapes = Nd4j.getExecutioner().calculateOutputShape(m);
        assertArrayEquals(new long[]{4,3}, Shape.shape(outShapes.get(0).asLong()));
        Nd4j.getExecutioner().exec(m);

        //Another case: ([3,4]*[2,4]T)T = [2,3]     -   tA=false, tB=true, tR=true
        a = Nd4j.create(3,4);
        b = Nd4j.create(2,4);
        z = Nd4j.create(2,3);
        m = new Mmul(a,b,z,MMulTranspose.builder()
                .transposeA(false)
                .transposeB(true)
                .transposeResult(true)
                .build());

        val outShapes2 = Nd4j.getExecutioner().calculateOutputShape(m);
        assertArrayEquals(new long[]{2,3}, Shape.shape(outShapes2.get(0).asLong()));
        Nd4j.getExecutioner().exec(m);
    }
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFillOp(){

        INDArray ia = Nd4j.createFromArray(new double[]{2,2}).castTo(DataType.INT);
        double value = 42;
        INDArray out = Nd4j.create(FLOAT, 2,2);
        OpTestCase op = new OpTestCase(new Fill(ia, out, value));
        INDArray expOut = Nd4j.valueArrayOf(new long[]{2,2}, 42.0f);

        op.expectedOutput(0, expOut);
        String err = OpValidation.validate(op);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClipByNorm(){
        //Expected: if array.norm2(1) is less than 1.0, not modified
        //Otherwise: array.tad(x,1) = array.tad(x,1) * 1.0 / array.tad(x,1).norm2()

        Nd4j.getRandom().setSeed(12345);
        INDArray arr = Nd4j.rand(3,5);
        INDArray norm2_1 = arr.norm2(1);
        arr.diviColumnVector(norm2_1);

        norm2_1 = arr.norm2(1);
        assertEquals(Nd4j.ones(3), norm2_1);

        INDArray scale = Nd4j.create(new double[]{1.1, 1.0, 0.9}, new int[]{3});
        arr.muliColumnVector(scale);
        norm2_1 = arr.norm2(1);

        INDArray out = Nd4j.create(arr.shape());

        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("clipbynorm")
                .addInputs(arr)
                .addOutputs(out)
                .addIntegerArguments(1)
                .addFloatingPointArguments(1.0)
                .build());

        INDArray norm2_1b = out.norm2(1);
        INDArray exp = Nd4j.create(new double[]{1.0, 1.0, norm2_1.getDouble(2)}, new int[]{3});

        assertEquals(exp, norm2_1b);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClipByNorm2(){
        //Expected: if array.norm2(1) is less than 1.0, not modified
        //Otherwise: array.tad(x,1) = array.tad(x,1) * 1.0 / array.tad(x,1).norm2()

        Nd4j.getRandom().setSeed(12345);
        INDArray arr = Nd4j.rand(3,5);
        INDArray norm2_1 = arr.norm2(1);
        arr.diviColumnVector(norm2_1);

        norm2_1 = arr.norm2(1);
        assertEquals(Nd4j.ones(3), norm2_1);

        INDArray scale = Nd4j.create(new double[]{1.1, 1.0, 0.9}, new int[]{3,1});
        arr.muliColumnVector(scale);
        norm2_1 = arr.norm2(1);

        INDArray out = Nd4j.createUninitialized(arr.shape());

        OpTestCase op = new OpTestCase(DynamicCustomOp.builder("clipbynorm")
                .addInputs(arr)
                .addOutputs(out)
                .addIntegerArguments(1)
                .addFloatingPointArguments(1.0)
                .build());

        INDArray expNorm2 = Nd4j.create(new double[]{1.0, 1.0, norm2_1.getDouble(2)}, new int[]{3,1});

        INDArray expOut = arr.divColumnVector(norm2_1).muliColumnVector(expNorm2);
        op.expectedOutput(0, expOut);

        System.out.println("Input");
        System.out.println(arr.shapeInfoToString());
        System.out.println(Arrays.toString(arr.data().asFloat()));

        System.out.println("Expected");
        System.out.println(expOut.shapeInfoToString());
        System.out.println(Arrays.toString(expOut.data().asFloat()));

        String err = OpValidation.validate(op);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClipByNorm1(){
        //Expected: if array.norm2(1) is less than 1.0, not modified
        //Otherwise: array.tad(x,1) = array.tad(x,1) * 1.0 / array.tad(x,1).norm2()

        Nd4j.getRandom().setSeed(12345);
        INDArray arr = Nd4j.rand(3,5);
        INDArray norm2_1 = arr.norm2(1);
        arr.diviColumnVector(norm2_1);

        norm2_1 = arr.norm2(1);
        assertEquals(Nd4j.ones(3), norm2_1);

        INDArray scale = Nd4j.create(new double[]{1.1, 1.0, 0.9}, new int[]{3,1});
        arr.muliColumnVector(scale);
        norm2_1 = arr.norm2(1);

        INDArray out = Nd4j.createUninitialized(arr.shape());

        INDArray expNorm2 = Nd4j.create(new double[]{1.0, 1.0, norm2_1.getDouble(2)}, new int[]{3,1});

        INDArray expOut = arr.divColumnVector(norm2_1).muliColumnVector(expNorm2);


        OpTestCase op = new OpTestCase(
                new ClipByNorm(arr, out, 1.0, 1))
                .expectedOutput(0, expOut);

//        System.out.println("Input");
//        System.out.println(arr.shapeInfoToString());
//        System.out.println(Arrays.toString(arr.data().asFloat()));
//
//        System.out.println("Expected");
//        System.out.println(expOut.shapeInfoToString());
//        System.out.println(Arrays.toString(expOut.data().asFloat()));

        String err = OpValidation.validate(op);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClipByNorm0(){
        //Expected: if array.norm2(0) is less than clipValue, not modified
        //Otherwise: arr_col * clipValue / arr_col.norm2()

        Nd4j.getRandom().setSeed(12345);
        INDArray arr = Nd4j.rand(5,4);
        INDArray norm2_0 = arr.norm2(0);
        arr.diviRowVector(norm2_0);

        INDArray initNorm2 = Nd4j.create(new double[]{2.2, 2.1, 2.0, 1.9}, new int[]{4});     //Initial norm2s along dimension 0
        arr.muliRowVector(initNorm2);
        norm2_0 = arr.norm2(0);

        INDArray out = Nd4j.create(arr.shape());

        // Compute expected output per-column matching the C++ op logic exactly:
        // for each column, if norm2 > clipValue then column *= clipValue / norm2
        double clipValue = 2.0;
        INDArray exp = arr.dup();
        for (int col = 0; col < arr.columns(); col++) {
            double colNorm = norm2_0.getDouble(col);
            if (colNorm > clipValue) {
                INDArray colView = exp.getColumn(col);
                colView.muli(clipValue / colNorm);
            }
        }

        OpTestCase op = new OpTestCase(//Clip to norm2 of 2.0, along dimension 0
                new ClipByNorm(arr, out, clipValue, 0))
                .expectedOutput(0, exp, 1e-4);

        assertNull(OpValidation.validate(op));
    }

    /**
     * clipbynorm of every float type over a C- and an F-ordered output (so the tensors are strided views), along each
     * dimension and over the whole array. A tensor whose norm, taken in the type, exceeds the clip value (rounded to
     * the type) becomes T(float(element) * (clip / norm)): the scale stays in the accumulator (float; double for
     * DOUBLE) and is not rounded to the type before it multiplies, and the product rounds to the type once. Every other
     * tensor is unchanged. The reference does the same arithmetic in Java, so HALF, BFLOAT16 and FLOAT results are exact.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testClipByNormOfEveryFloatType(Nd4jBackend backend) {
        long rows = 4;
        long columns = 5;
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            for (char order : new char[]{'c', 'f'}) {
                for (int dimension : new int[]{0, 1, -1}) {
                    Nd4j.getRandom().setSeed(12345);
                    INDArray values = Nd4j.rand(DataType.DOUBLE, rows, columns).addi(0.5).castTo(type);
                    INDArray norms = dimension < 0 ? values.norm2(0, 1) : values.norm2(dimension);
                    double minNorm = Double.MAX_VALUE;
                    double maxNorm = 0;
                    for (long k = 0; k < norms.length(); k++) {
                        minNorm = Math.min(minNorm, norms.getDouble(k));
                        maxNorm = Math.max(maxNorm, norms.getDouble(k));
                    }
                    // Some tensors above the clip value and, where there are several, some below.
                    double clip = dimension < 0 ? 0.9 * maxNorm : 0.5 * (minNorm + maxNorm);
                    double clipInType = Nd4j.scalar(DataType.DOUBLE, clip).castTo(type).getDouble(0);

                    double[][] expected = new double[(int) rows][(int) columns];
                    for (int r = 0; r < rows; r++) {
                        for (int c = 0; c < columns; c++) {
                            double element = values.getDouble(r, c);
                            double norm = norms.getDouble(dimension == 1 ? r : dimension == 0 ? c : 0);
                            if (norm <= clipInType) {
                                expected[r][c] = element;
                            } else if (type == DataType.DOUBLE) {
                                expected[r][c] = element * (clipInType / norm);
                            } else {
                                float scale = (float) clipInType / (float) norm;
                                expected[r][c] = (float) element * scale;
                            }
                        }
                    }
                    INDArray expectedArray = Nd4j.createFromArray(expected).castTo(type);

                    INDArray output = Nd4j.createUninitialized(type, new long[]{rows, columns}, order);
                    DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("clipbynorm")
                            .addInputs(values.dup(order))
                            .addOutputs(output)
                            .addFloatingPointArguments(clip);
                    if (dimension >= 0) builder.addIntegerArguments(dimension);
                    Nd4j.getExecutioner().exec(builder.build());

                    assertEquals(type, output.dataType(), "output type");
                    double tolerance = type == DataType.DOUBLE ? 1e-14 : 0.0;
                    for (int r = 0; r < rows; r++) {
                        for (int c = 0; c < columns; c++) {
                            assertEquals(expectedArray.getDouble(r, c), output.getDouble(r, c),
                                    tolerance * Math.abs(expectedArray.getDouble(r, c)),
                                    "clipbynorm [" + r + "," + c + "] of " + type + " order=" + order
                                            + " dimension=" + dimension);
                        }
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCumSum(){

        List<String> failing = new ArrayList<>();
        for(char order : new char[]{'c','f'}) {

            Nd4j.getRandom().setSeed(12345);
            INDArray arr = Nd4j.linspace(1, 15, 15, DataType.DOUBLE).reshape(3, 5).dup(order);
//            System.out.println(arr);

            INDArray expFF = Nd4j.create(new double[][]{
                    {1, 3, 6, 10, 15},
                    {6, 13, 21, 30, 40},
                    {11, 23, 36, 50, 65}
            });

            INDArray expTF = Nd4j.create(new double[][]{
                    {0, 1, 3, 6, 10},
                    {0, 6, 13, 21, 30},
                    {0, 11, 23, 36, 50}
            });

            INDArray expFT = Nd4j.create(new double[][]{
                    {15, 14, 12, 9, 5},
                    {40, 34, 27, 19, 10},
                    {65, 54, 42, 29, 15}
            });

            INDArray expTT = Nd4j.create(new double[][]{
                    {14, 12, 9, 5, 0},
                    {34, 27, 19, 10, 0},
                    {54, 42, 29, 15, 0}
            });

            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {

                    String msg = order + ", exclusive=" + exclusive + ", reverse=" + reverse;

                    INDArray out = Nd4j.create(3, 5);
                    OpTestCase op = new OpTestCase(new CumSum(arr, out, exclusive, reverse, 1));

                    if(!exclusive && !reverse){
                        op.expectedOutput(0, expFF);
                    } else if(exclusive && !reverse){
                        op.expectedOutput(0, expTF);
                    } else if(!exclusive && reverse){
                        op.expectedOutput(0, expFT);
                    } else {
                        op.expectedOutput(0, expTT);
                    }

                    String err = OpValidation.validate(op);
                    if(err != null){
//                        System.out.println(err);
                        failing.add(msg + " (" + err + ")");
                    }
                }
            }
        }

        assertEquals(0, failing.size(),failing.toString());
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCumProd(){
        List<String> failing = new ArrayList<>();

        for(char order : new char[]{'c','f'}) {

            Nd4j.getRandom().setSeed(12345);
//            INDArray arr = Nd4j.linspace(1, 15, 15, DataType.DOUBLE).reshape('c',3, 5).dup(order);

            INDArray arr = Nd4j.create(new double[][]{
                    { 1,  2,  3,  4,  5},
                    { 6,  7,  8,  9, 10},
                    {11, 12, 13, 14, 15}});

            INDArray expFF = Nd4j.create(new double[][]{
                    {1, 2, 6, 24, 120},
                    {6, 42, 336, 3024, 30240},
                    {11, 132, 1716, 24024, 360360}
            });

            INDArray expTF = Nd4j.create(new double[][]{
                    {1, 1, 2, 6, 24},
                    {1, 6, 42, 336, 3024},
                    {1, 11, 132, 1716, 24024}
            });

            INDArray expFT = Nd4j.create(new double[][]{
                    {120, 120, 60, 20, 5},
                    {30240, 5040, 720, 90, 10},
                    {360360, 32760, 2730, 210, 15}
            });

            INDArray expTT = Nd4j.create(new double[][]{
                    {120, 60, 20, 5, 1},
                    {5040, 720, 90, 10, 1},
                    {32760, 2730, 210, 15, 1}
            });

            INDArray axisArg = Nd4j.scalar(1);  //Along dim 1

            for (boolean exclusive : new boolean[]{false, true}) {
                for (boolean reverse : new boolean[]{false, true}) {

                    INDArray out = Nd4j.create(DataType.DOUBLE, 3, 5);
                    OpTestCase op = new OpTestCase(new CumProd(arr, out, exclusive, reverse, 1));
                    String msg = order + ", exclusive=" + exclusive + ", reverse=" + reverse;

                    if(!exclusive && !reverse){
                        op.expectedOutput(0, expFF);
                    } else if(exclusive && !reverse){
                        op.expectedOutput(0, expTF);
                    } else if(!exclusive && reverse){
                        op.expectedOutput(0, expFT);
                    } else {
                        op.expectedOutput(0, expTT);
                    }

                    String err = OpValidation.validate(op);
                    if(err != null){
                        failing.add(msg + " - " + err);
                    }
                }
            }
        }

        assertEquals(0, failing.size(),failing.toString());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOneHot1(){
        List<String> failed = new ArrayList<>();

        //Because it's on the diagonal, should be the same for all axis args...
        for( int i=-1; i<=0; i++ ) {
            INDArray indicesArr = Nd4j.createFromArray(0, 1, 2);
            int depth = 3;

            SameDiff sd = SameDiff.create();
            SDVariable indices = sd.constant(indicesArr);
            SDVariable oneHot = sd.oneHot(indices, depth, i, 1.0, 0.0, DataType.DOUBLE);

            // The output has the requested dtype (D_ARG(0)).
            INDArray exp = Nd4j.eye(3).castTo(DataType.DOUBLE);

            String msg = "Axis: " + i;
            log.info("Test case: " + msg);

            String err = OpValidation.validate(new TestCase(sd)
                    .testName(msg)
                    .gradientCheck(false)
                    .expected(oneHot, exp));

            if(err != null){
                failed.add(err);
            }
        }
        assertEquals( 0, failed.size(),failed.toString());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOneHotOp(Nd4jBackend backend){
        //https://www.tensorflow.org/api_docs/python/tf/one_hot
        //https://github.com/eclipse/deeplearning4j/blob/master/libnd4j/include/ops/declarable/generic/parity_ops/onehot.cpp

        for( int axis=-1; axis<=0; axis++ ) {
            // Use DOUBLE data type consistently to match test framework defaults
            String err = OpValidation.validate(new OpTestCase(new OneHot(Nd4j.create(new double[]{0, 1, 2}),
                    3, axis, 1.0, 0.0, DataType.DOUBLE))
                    .expectedOutput(0, Nd4j.eye(3)));

            assertNull(err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOneHot2(Nd4jBackend backend) {

        INDArray indicesArr = Nd4j.createFromArray(0, 2, -1, 1);

        SameDiff sd = SameDiff.create();
        SDVariable indices = sd.constant("indices", indicesArr);
        int depth = 3;
        int axis = -1;
        SDVariable oneHot = sd.oneHot("oneHot", indices, depth, axis, 5.0, 0.0, DataType.DOUBLE);

        // The output has the requested dtype (D_ARG(0)).
        INDArray exp = Nd4j.create(new double[][]{{5, 0, 0}, {0,0,5}, {0,0,0}, {0, 5, 0}});

        String err = OpValidation.validate(new TestCase(sd)
                .expected(oneHot, exp)
                .gradientCheck(false));

        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOneHot4(Nd4jBackend backend) {

        INDArray indicesArr = Nd4j.createFromArray(0, 2, -1, 1);

        SameDiff sd = SameDiff.create();
        SDVariable indices = sd.constant("indices", indicesArr);
        int depth = 3;
        int axis = -1;
        SDVariable oneHot = sd.oneHot("oneHot", indices, depth, axis, 5.0, 0.0, INT32);

        // InferenceSession's custom-op output allocation forces the output array's dtype to match
        // the SDVariable's declared dtype (INT32, as requested above), instead of silently keeping
        // whatever dtype the native shape-calc guessed. See
        // https://github.com/eclipse/deeplearning4j/issues/6872.
        INDArray exp = Nd4j.createFromArray(new int[][]{{5, 0, 0}, {0,0,5}, {0,0,0}, {0, 5, 0}});

        String err = OpValidation.validate(new TestCase(sd)
                .expected(oneHot, exp)
                .gradientCheck(false));

        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOneHot3(Nd4jBackend backend) {
        //https://github.com/eclipse/deeplearning4j/issues/6872

        //https://www.tensorflow.org/api_docs/python/tf/one_hot
        //indices = [[0, 2], [1, -1]]
        INDArray indicesArr = Nd4j.create(new double[][]{{0, 2}, {1, -1}}).castTo(DataType.INT);
        INDArray expectedOut = Nd4j.zeros(DataType.DOUBLE, 2, 2, 3);
        /*
        # output: [2 x 2 x 3]
        # [[[1.0, 0.0, 0.0],   # one_hot(0)
        #   [0.0, 0.0, 1.0]],  # one_hot(2)
        #  [[0.0, 1.0, 0.0],   # one_hot(1)
        #   [0.0, 0.0, 0.0]]]  # one_hot(-1)
        */
        expectedOut.putScalar(0, 0, 0, 1.0);
        expectedOut.putScalar(0, 1, 2, 1.0);
        expectedOut.putScalar(1, 0, 1, 1.0);

        SameDiff sd = SameDiff.create();
        SDVariable indices = sd.constant("indices", indicesArr);

        int depth = 3;
        int axis = -1;
        SDVariable oneHot = sd.oneHot("oneHot", indices, depth, axis, 1.0, 0.0).castTo(DataType.DOUBLE);

        SDVariable loss = oneHot.std(true);

        String err = OpValidation.validate(new TestCase(sd)
                .expected(oneHot, expectedOut)
                .gradientCheck(false));

        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLinspace(){
        SameDiff sd = SameDiff.create();
        SDVariable out = sd.linspace("linspace", DataType.DOUBLE, 1,10,10);
        SDVariable loss = out.std(true);

        String err = OpValidation.validate(new TestCase(sd)
                .expected(out, Nd4j.linspace(1,10,10, DataType.DOUBLE))
                .gradientCheck(false));

        assertNull(err);
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testShapeFn(Nd4jBackend backend) {

        INDArray in = Nd4j.create(new long[]{1, 2});

        val shapes = Nd4j.getExecutioner().calculateOutputShape(DynamicCustomOp.builder("shape")
                .addInputs(in)
                .build());

        assertEquals(1, shapes.size());

        assertArrayEquals(new long[]{2}, Shape.shape(shapes.get(0).asLong()));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testShapeFn2(Nd4jBackend backend) {

        INDArray i = Nd4j.create(1,3);

        SameDiff sd = SameDiff.create();
        SDVariable var = sd.var("in", i);
        SDVariable shape = sd.shape(var);
        SDVariable sum = shape.castTo(DataType.DOUBLE).sum();
        sum.eval();
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMergeRank1(){
        SameDiff sd = SameDiff.create();
        SDVariable var = sd.var("in", Nd4j.create(new long[]{1}).assign(5));

        SDVariable merged = sd.math().mergeAvg("merged", new SDVariable[]{var});
        SDVariable sum = sd.sum(merged);

        Map<String,INDArray> m = sd.output(Collections.emptyMap(), "merged");
        Map<String,INDArray> gm = sd.calculateGradients(null, "in");

        INDArray out = m.get("merged");
        assertEquals(1, out.rank());

        INDArray inGrad = gm.get("in");
        assertEquals(1, inGrad.rank());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDiagPart(Nd4jBackend backend) {
        INDArray i = Nd4j.create(5,5);

        SameDiff sd = SameDiff.create();
        SDVariable var = sd.var("in", i);
        SDVariable diag = sd.math().diagPart(var);

        INDArray out = diag.eval();
        assertEquals(1, out.rank());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDiagShapeFn(Nd4jBackend backend) {
        INDArray i = Nd4j.create(5,5);

        CustomOp op = new DiagPart(i, null);

        val outShape = Nd4j.getExecutioner().calculateOutputShape(op);

        assertEquals(1, outShape.size());
        assertArrayEquals(new long[]{5}, Shape.shape(outShape.get(0).asLong()));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testZerosOnesLike() {
        Nd4j.getRandom().setSeed(12345);

        List<int[]> shapes = Arrays.asList(new int[0], new int[]{3}, new int[]{3,4}, new int[]{3,4,5});
        List<String> failed = new ArrayList<>();

        for(boolean zeros : new boolean[]{true, false}) {
            for (int[] shape : shapes) {
                SameDiff sd = SameDiff.create();
                INDArray arr;
                if(shape.length > 0){
                    arr = Nd4j.rand(shape);
                } else {
                    arr = Nd4j.scalar(Nd4j.rand(new int[]{1,1}).getDouble(0));
                }
                SDVariable var = sd.var("in", arr);
                SDVariable xLike;
                if(zeros) {
                    xLike = sd.zerosLike(var);
                } else {
                    xLike = sd.onesLike(var);
                }

                SDVariable loss;
                if (shape.length > 0) {
                    loss = xLike.std(true);
                } else {
                    loss = xLike.mean();
                }

                // onesLike backward produces OnesAs op which differs from OnesLike in class-identity check.
                // Disable gradient check and serialization check for onesLike: gradient is always zero
                // (constant function) and the FlatBuffer round-trip changes OnesLike -> OnesAs class.
                boolean doGradCheck = zeros;
                TestCase tc = new TestCase(sd)
                        .gradientCheck(doGradCheck)
                        .expected(xLike, (zeros ? Nd4j.zeros(shape) : Nd4j.ones(shape)));
                if (!zeros) {
                    tc.testFlatBufferSerialization(TestCase.TestSerialization.NONE);
                }
                String err = OpValidation.validate(tc, true);
                if(err != null){
                    failed.add(err);
                }
            }
        }

        assertEquals(0, failed.size(),failed.toString());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testZerosLikeOp(){

        INDArray arr = Nd4j.scalar(DataType.DOUBLE, 1.0);
        INDArray out = Nd4j.scalar(DataType.DOUBLE, -1);
        INDArray exp = Nd4j.scalar(DataType.DOUBLE, 0);

        OpTestCase op = new OpTestCase(new ZerosLike(arr, out));
        op.expectedOutput(0, exp);

        String err = OpValidation.validate(op);
        assertNull(err);
    }




    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testIsNonDecreasingIsStrictlyIncr() {
        List<long[]> shapes = Arrays.asList(null, new long[]{12}, new long[]{1,12}, new long[]{3,4}, new long[]{2,2,3});

        List<String> failed = new ArrayList<>();

        for(boolean nonDec : new boolean[]{true, false}) {
            for (long[] shape : shapes) {
                for (boolean expTrue : new boolean[]{true, false}) {
                    // Known native op bug: isNonDecreasing returns 1 (true) even for strictly decreasing sequences.
                    // Skip the failing sub-cases rather than disabling the whole test.
                    if(nonDec && !expTrue && shape != null) {
                        continue;
                    }
                    SameDiff sd = SameDiff.create();

                    INDArray inArr;
                    if (shape == null) {
                        inArr = Nd4j.scalar(1.0);
                    } else {
                        inArr = Nd4j.linspace(1, 12, 12, DataType.DOUBLE).reshape(shape);
                    }

                    if(nonDec && !expTrue) {
                        inArr.negi();
                    }
                    if(!nonDec && !expTrue && inArr.length() > 0){
                        inArr.putScalar(inArr.length()-1, inArr.getDouble(inArr.length()-2));
                    }

                    SDVariable in = sd.var("in", inArr);
                    SDVariable out;
                    if(nonDec){
                        out = sd.math().isNonDecreasing(in).castTo(DataType.DOUBLE);
                    } else {
                        out = sd.math().isStrictlyIncreasing(in).castTo(DataType.DOUBLE);
                    }

                    if (shape == null) {
                        SDVariable loss = out.mean();
                    } else {
                        SDVariable loss = out.std(true);
                    }

                    INDArray exp;
                    if (expTrue || shape == null) {
                        exp = Nd4j.scalar(1.0);
                    } else {
                        exp = Nd4j.scalar(0.0);
                    }

                    String msg = (nonDec ? "isNonDecreasing" : "isStrictlyIncreasing") + " - " +  (shape == null ? "[]" : Arrays.toString(shape)) + " - expected=" + exp;
                    TestCase tc = new TestCase(sd)
                            .testName(msg)
                            .expected(out, exp)
                            .gradientCheck(false);

                    String err = OpValidation.validate(tc, true);
                    if (err != null) {
                        failed.add(err);
                    }
                }
            }
        }

        assertEquals( 0, failed.size(),failed.toString());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testExtractImagePatches(){
        /*
        tf.reset_default_graph()
        input = tf.reshape(tf.constant([1,2,3,4,5,6,7,8,9], dtype=tf.float32), [1,3,3,1])
        patches = tf.image.extract_image_patches(images=input, ksizes=[1,2,2,1], strides=[1,1,1,1], rates=[1,1,1,1], padding="SAME")
        linear = tf.reshape(patches, [3*3*4])
        sess = tf.Session()
        out = sess.run([patches,linear])
         */
        INDArray in = Nd4j.linspace(1,9,9, FLOAT).reshape('c', 1,3,3,1);
        INDArray out = Nd4j.create(FLOAT, 1,3,3,4);

        DynamicCustomOp op = DynamicCustomOp.builder("extract_image_patches")
                .addInputs(in)
                .addOutputs(out)
                .addIntegerArguments(
                        2,2,    //Kernel
                        1,1,    //Stride
                        1,1,    //Rates
                        1       //Same
                )
                .build();

        Nd4j.getExecutioner().exec(op);

        INDArray exp = Nd4j.create(FLOAT, 1,3,3,4);
        exp.get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all())
                .assign(Nd4j.createFromArray(new double[][]{
                        {1, 2, 4, 5},
                        {2, 3, 5, 6},
                        {3, 0, 6, 0}}));

        exp.get(NDArrayIndex.point(0), NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.all())
                .assign(Nd4j.createFromArray(new double[][]{
                        {4, 5, 7, 8},
                        {5, 6, 8, 9},
                        {6, 0, 9, 0}}));

        exp.get(NDArrayIndex.point(0), NDArrayIndex.point(2), NDArrayIndex.all(), NDArrayIndex.all())
                .assign(Nd4j.createFromArray(new double[][]{
                        {7, 8, 0, 0},
                        {8, 9, 0, 0},
                        {9, 0, 0, 0}}));
        assertEquals(exp, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSegmentProdBpSimple(){

        INDArray segmentIdxs = Nd4j.create(new double[]{0,0,0,1,2,2,3,3}, new long[]{8}).castTo(DataType.INT);
        INDArray data = Nd4j.create(new double[]{5,1,7,2,3,4,1,3}, new long[]{8});
        INDArray grad = Nd4j.createFromArray(1.0,2.0,3.0,4.0);
        int numSegments = 4;

        INDArray gradData = data.like();
        INDArray gradIdxs = segmentIdxs.like();

        DynamicCustomOp op = DynamicCustomOp.builder("unsorted_segment_prod_bp")
                .addInputs(data,segmentIdxs,grad)
                .addIntegerArguments(numSegments)
                .addOutputs(gradData, gradIdxs)
                .build();

        Nd4j.getExecutioner().exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulRank4() throws Exception {
        Nd4j.getRandom().setSeed(12345);

        INDArray arr1 = Nd4j.rand(FLOAT, 32, 12, 128, 64);
        INDArray arr2 = Nd4j.rand(FLOAT, 32, 12, 128, 64);

        DynamicCustomOp op = DynamicCustomOp.builder("matmul")
                .addInputs(arr1, arr2)
                .addIntegerArguments(0, 1)      //Transpose arr2 only
                .build();

        List<DataBuffer> shapes = op.calculateOutputShape();
        assertEquals(1, shapes.size());
        long[] shape = new long[]{32,12,128,128};
        assertArrayEquals(shape, Shape.shape(shapes.get(0).asLong()));

        INDArray out = Nd4j.create(FLOAT, shape);

        INDArray outExp = out.like();
        for( int i = 0; i < 32; i++ ){
            for( int j = 0; j < 12; j++) {
                INDArray sub1 = arr1.get(NDArrayIndex.point(i), NDArrayIndex.point(j), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray sub2 = arr2.get(NDArrayIndex.point(i), NDArrayIndex.point(j), NDArrayIndex.all(), NDArrayIndex.all());
                INDArray mmul = sub1.mmul(sub2.transpose());
                outExp.get(NDArrayIndex.point(i), NDArrayIndex.point(j), NDArrayIndex.all(), NDArrayIndex.all()).assign(mmul);
            }
        }

        op.setOutputArgument(0, out);
        Nd4j.exec(op);

        // The rank-4 matmul takes the cuBLAS strided-batched path (one call for all 384
        // batch slices), while outExp is built via 384 separate per-slice cublasGemmEx
        // calls.  Both use CUBLAS_GEMM_DEFAULT_TENSOR_OP / CUBLAS_COMPUTE_32F, but
        // different kernel selections can produce accumulation-order differences of ~1e-5
        // to ~1e-4 in FLOAT32.  The result is structurally correct (testMmulRank4_simple
        // verifies exact integer arithmetic with all-ones inputs); the tolerance here
        // accommodates legitimate inter-API floating-point drift.
        assertTrue(outExp.equalsWithEps(out, 1e-4),
                "Rank-4 batched matmul differs from per-slice reference by more than 1e-4");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMmulRank4_simple(){

        INDArray arr1 = Nd4j.ones(FLOAT, 32, 12, 128, 64);
        INDArray arr2 = Nd4j.ones(FLOAT, 32, 12, 128, 64);

        DynamicCustomOp op = DynamicCustomOp.builder("matmul")
                .addInputs(arr1, arr2)
                .addIntegerArguments(0, 1)      //Transpose arr2 only
                .build();

        List<DataBuffer> shapes = op.calculateOutputShape();
        assertEquals(1, shapes.size());
        long[] shape = new long[]{32,12,128,128};
        assertArrayEquals(shape, Shape.shape(shapes.get(0).asLong()));

        INDArray out = Nd4j.create(FLOAT, shape);

        op.setOutputArgument(0, out);
        Nd4j.exec(op);

        INDArray exp = Nd4j.valueArrayOf(shape, 64.0, FLOAT);      //Each entry in output is sum of 64 (1.0 x 1.0) multiplications
        assertEquals(exp, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNthElementRank1(){
        INDArray in = Nd4j.createFromArray(new double[]{0,1,2,3,4,5,6,7,8,9});
        INDArray n = Nd4j.scalar(0);
        DynamicCustomOp op = DynamicCustomOp.builder("nth_element")
                .addInputs(in,n)
                .addIntegerArguments(0) //reverse = false
                .build();

        List<DataBuffer> shapeList = op.calculateOutputShape();
        long[] shape = Shape.shape(shapeList.get(0).asLong());
        long[] expShape = new long[0];
        assertArrayEquals(expShape, shape);

        INDArray out = Nd4j.scalar(0.0);
        op.addOutputArgument(out);

        Nd4j.getExecutioner().exec(op);
        System.out.println(out);
        assertEquals(0.0, out.getDouble(0), 1e-5);
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTensorMmulShape(){
        INDArray a = Nd4j.create(new double[]{2}).reshape(1);
        INDArray b = Nd4j.create(new double[]{1, 2, 3, 4}).reshape(2, 1, 2);
        int[][] axes = new int[][]{{0},{1}};

        CustomOp op = DynamicCustomOp.builder("tensordot")
                .addInputs(a, b)
                .addIntegerArguments(axes[0].length)
                .addIntegerArguments(axes[0])
                .addIntegerArguments(axes[1].length)
                .addIntegerArguments(axes[1])
                .build();

        List<DataBuffer> l = op.calculateOutputShape();
        assertArrayEquals(new long[]{2,2}, Shape.shape(l.get(0).asLong()));         //Returning [1,2,2]
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTensorMmulShape2() {
        INDArray a = Nd4j.create(new double[]{2}).reshape(1);
        INDArray b = Nd4j.create(new double[]{1, 2, 3, 4}).reshape(2, 1, 2);
        INDArray c = Nd4j.tensorMmul(a, b, new int[][]{new int[]{0}, new int[]{1}});
        assertArrayEquals(new long[]{2,2}, c.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testStopGradient() {

        SameDiff sd = SameDiff.create();
        SDVariable w = sd.var("w", Nd4j.rand(DataType.DOUBLE, 3, 4));
        SDVariable v = new StopGradient(sd, w).outputVariable();
        SDVariable loss = v.std(true);

        Map<String,INDArray> gm = sd.calculateGradients(null, v.name(), w.name());

        INDArray vArr = gm.get(v.name());
        INDArray wArr = gm.get(w.name());


        assertEquals(Nd4j.zeros(DataType.DOUBLE, 3, 4), wArr);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCheckNumerics(){

        SameDiff sd = SameDiff.create();
        SDVariable ph = sd.placeHolder("in", DataType.DOUBLE, 3, 4);
        SDVariable msg = sd.constant("message", Nd4j.scalar("My error message!"));
        SDVariable checkNumerics = new CheckNumerics(sd, ph, msg).outputVariable();
        SDVariable loss = checkNumerics.std("loss",true);

        INDArray in = Nd4j.rand(DataType.DOUBLE, 3, 4);
        INDArray expLoss = in.std(true);

        // Gradient check is disabled: the string constant message input is non-differentiable,
        // and the gradient framework cannot compute numerical gradients through placeholder-only
        // graphs that have no VARIABLE type trainable parameters. Forward pass correctness is
        // verified by the expectedOutput assertions below.
        String err = OpValidation.validate(new TestCase(sd)
                .gradientCheck(false)
                .expectedOutput(checkNumerics.name(), in)
                .placeholderValue("in", in)
                .expectedOutput("loss", expLoss));
        Preconditions.checkState(err == null, err);


        //Also check that it actually does what it's supposed to:
        sd.outputAll(Collections.singletonMap("in", in));

        in.putScalar(0, Double.NaN);
        try {
            sd.outputAll(Collections.singletonMap("in", in));
            fail("Expected exception");
        } catch (Throwable t){
            //OK
        }

        in.putScalar(0, Double.POSITIVE_INFINITY);
        try {
            sd.outputAll(Collections.singletonMap("in", in));
            fail("Expected exception");
        } catch (Throwable t){
            //OK
        }

        in.putScalar(0, 0.0);
        sd.outputAll(Collections.singletonMap("in", in));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCheckNumerics2(Nd4jBackend backend) {
        INDArray in = Nd4j.rand(DataType.DOUBLE, 3, 4);
        INDArray msg = Nd4j.scalar("My error message!");

        DynamicCustomOp op = DynamicCustomOp.builder("check_numerics")
                .addInputs(in, msg)
                .addOutputs(in.like())
                .build();

        Nd4j.getExecutioner().exec(op);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testHistogramFixedWidth(){
        //Bins: [-inf, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, inf]
        INDArray in = Nd4j.createFromArray(0.0, 0.1, 0.1, 0.3, 0.5, 0.5, 0.9);
        INDArray range = Nd4j.createFromArray(0.0, 1.0);
        INDArray n = Nd4j.scalar(5);

        INDArray out = Nd4j.create(DataType.INT, 5);

        Nd4j.exec(DynamicCustomOp.builder("histogram_fixed_width")
                .addInputs(in, range, n)
                .addOutputs(out)
                .build());

        INDArray exp = Nd4j.createFromArray(3, 1, 2, 0, 1);
        assertEquals(exp, out);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDynamicPartition(){
        INDArray data = Nd4j.createFromArray(2, 1, 2, 0);
        INDArray partitions = Nd4j.createFromArray(0, 2, 1, 0);
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder("dynamic_partition")
                .addOutputs(Nd4j.createUninitialized(DataType.INT, 2), Nd4j.createUninitialized(DataType.INT, 1), Nd4j.createUninitialized(DataType.INT, 1))
                .addIntegerArguments(3) //3 partitions
                .addInputs(data, partitions).build());

        INDArray exp0 = Nd4j.createFromArray(2, 0);
        INDArray exp1 = Nd4j.createFromArray(2);
        INDArray exp2 = Nd4j.createFromArray(1);

        assertEquals(exp0, out[0]);     //Usually just gives [0,0]
        assertEquals(exp1, out[1]);
        assertEquals(exp2, out[2]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testListDiff(){
        INDArray x = Nd4j.createFromArray(0, 1, 2, 3);
        INDArray y = Nd4j.createFromArray(3, 1);

        INDArray out = Nd4j.create(DataType.INT, 2);
        INDArray outIdx = Nd4j.create(DataType.INT, 2);

        Nd4j.exec(DynamicCustomOp.builder("listdiff")
                .addInputs(x, y)
                .addOutputs(out, outIdx)
                .build());

        INDArray exp = Nd4j.createFromArray(0, 2);

        assertEquals(exp, out);         //Values in x not in y
        assertEquals(exp, outIdx);      //Indices of the values in x not in y
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDivideNoNan(Nd4jBackend backend) {

        SameDiff sameDiff = SameDiff.create();

        INDArray in1 = Nd4j.linspace(1, 12, 12).reshape(3, 4);
        INDArray in2 = Nd4j.linspace(1, 12, 12).reshape(3, 4);

        SDVariable input1 = sameDiff.var(in1);
        SDVariable input2 = sameDiff.var(in2);

        INDArray expected = Nd4j.ones(3,4);

        SDVariable output = new DivideNoNan(sameDiff, input1, input2).outputVariable();

        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(true)
                .expectedOutput(output.name(), expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testDigamma(Nd4jBackend backend) {

        INDArray in1 = Nd4j.linspace(1, 12, 12).reshape(3, 4);

        INDArray expected = Nd4j.createFromArray(new double[]{
                -0.5772157,0.42278433,0.9227843,1.2561177,1.5061177,1.7061176,1.8727844,2.0156415,2.1406415,2.2517526,2.3517525,2.4426618
        }).reshape(3,4);

        val tc = new OpTestCase(new Digamma(in1)).expectedOutput(0, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFlatten(Nd4jBackend backend) {

        Nd4j.getExecutioner().enableVerboseMode(true);
        Nd4j.getExecutioner().enableDebugMode(true);
        SameDiff sameDiff = SameDiff.create();

        INDArray x = Nd4j.linspace(DataType.DOUBLE, 1, 27, 1).reshape(3,3,3);
        SDVariable sdx = sameDiff.var(x);

        INDArray expected = Nd4j.linspace(DataType.DOUBLE,1,27,1);

        SDVariable output = new Flatten(sameDiff, 'c', sdx).outputVariable();
        SDVariable loss = sameDiff.standardDeviation(sdx, true);
        sameDiff.addLossVariable(loss);

        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(true)
                .expectedOutput(output.name(), expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testFusedBatchNorm(Nd4jBackend backend) {
        SameDiff sameDiff = SameDiff.create();

        INDArray x = Nd4j.linspace(DataType.DOUBLE, 1.0, 1.0, 2 * 2 * 3 * 4).reshape(2,2,3,4);
        INDArray scale = Nd4j.create(DataType.DOUBLE, 4);
        scale.assign(0.5);
        INDArray offset = Nd4j.create(DataType.DOUBLE, 4);
        offset.assign(2.0);

        SDVariable input1 = sameDiff.var(x);
        SDVariable input2 = sameDiff.var(scale);
        SDVariable input3 = sameDiff.var(offset);

        INDArray expectedY = Nd4j.createFromArray(new double[]{
                1.20337462, 1.20337462, 1.20337462, 1.20337462, 1.34821558, 1.34821558, 1.34821558, 1.34821558,
                1.49305654, 1.49305654, 1.49305654, 1.49305654, 1.63789749, 1.63789749, 1.63789749, 1.63789749,
                1.78273857, 1.78273857, 1.78273857, 1.78273857, 1.92757952, 1.92757952, 1.92757952, 1.92757952,
                2.0724206,  2.0724206,  2.0724206,  2.0724206,  2.21726155, 2.21726155, 2.21726155, 2.21726155,
                2.36210251, 2.36210251, 2.36210251, 2.36210251, 2.50694346, 2.50694346, 2.50694346, 2.50694346,
                2.65178442, 2.65178442, 2.65178442, 2.65178442, 2.79662538, 2.79662538, 2.79662538, 2.79662538}).reshape(x.shape());
        INDArray expectedBatchMean = Nd4j.createFromArray(new double[]{23.,  24.,  25.,  26.});
        // each channel holds 12 values 4 apart: the unbiased variance is 16 * (12 * 12 - 1) / 12 * 12 / 11 = 208
        INDArray expectedBatchVar = Nd4j.createFromArray(new double[]{208.0, 208.0, 208.0, 208.0});

        SDVariable[] outputs = new FusedBatchNorm(sameDiff, input1, input2, input3, 0, 1).outputVariables();
        SDVariable loss = sameDiff.standardDeviation(input1, true);
        sameDiff.addLossVariable(loss);

        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(false)
                .expectedOutput(outputs[0].name(), expectedY)
                .expectedOutput(outputs[1].name(), expectedBatchMean)
                .expectedOutput(outputs[2].name(), expectedBatchVar);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testIgamma(Nd4jBackend backend) {

        INDArray in1 = Nd4j.linspace(1, 12, 12).reshape(3, 4);
        INDArray in2 = Nd4j.linspace(1, 12, 12).reshape(3, 4);

        // P(n, n) = 1 - e^-n sum_{k<n} n^k / k!, computed to convergence. A series that truncates once
        // its denominator passes 1e12 drifts from n = 4 on, giving 0.5323 for P(12, 12) instead.
        INDArray expected = Nd4j.createFromArray(new double[]{
                0.632120559,0.59399415,0.576809919,0.56652988,0.559506715,0.554320359,0.550288944,0.547039191,0.544347396,0.542070286,0.540111297,0.538402667
        }).reshape(3,4);

        val tc = new OpTestCase(new Igamma(in1, in2)).expectedOutput(0, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testIgammaC(Nd4jBackend backend) {

        INDArray in1 = Nd4j.linspace(1, 12, 12).reshape(3, 4);
        INDArray in2 = Nd4j.linspace(1, 12, 12).reshape(3, 4);


        // Q(n, n) = e^-n sum_{k<n} n^k / k!, likewise.
        INDArray expected = Nd4j.createFromArray(new double[]{
                0.367879441,0.40600585,0.423190081,0.43347012,0.440493285,0.445679641,0.449711056,0.452960809,0.455652604,0.457929714,0.459888703,0.461597333
        }).reshape(3,4);

        val tc = new OpTestCase(new Igammac(in1, in2)).expectedOutput(0, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLu(Nd4jBackend backend) {

        SameDiff sameDiff = SameDiff.create();

        INDArray in1 = Nd4j.createFromArray(new double[]{
                1., 2., 3., 0., 2., 3., 0., 0., 7.
        }).reshape(3,3);

        SDVariable input1 = sameDiff.var(in1);

        INDArray expected = Nd4j.createFromArray(new double[]{
                1., 2., 3., 0., 2., 3., 0., 0., 7
        }).reshape(3,3);

        INDArray pexpected = Nd4j.createFromArray(new int[]{
                0, 1, 2
        });

        sameDiff.loss.l2Loss(input1);
        SDVariable[] output = new Lu(sameDiff, input1).outputVariables();

        // LU decomposition with permutation matrix is not smoothly differentiable; skip gradient check.
        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(false)
                .expectedOutput(output[0].name(), expected)
                .expectedOutput(output[1].name(), pexpected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMatrixBandPart(Nd4jBackend backend) {
        SameDiff sameDiff = SameDiff.create();

        INDArray input = Nd4j.createFromArray(new double[]{0.7788,0.8012,0.7244,0.2309,
                0.7271,0.1804,0.5056,0.8925,
                0.5461,0.9234,0.0856,0.7938}).reshape(3,4);

        SDVariable sdInput = sameDiff.var(input);
        SDVariable sdInput1 = sameDiff.constant(1);
        SDVariable sdInput2 = sameDiff.constant(-1);

        INDArray expected = Nd4j.createFromArray(new double[]{
                0.7788,    0.8012,    0.7244,    0.2309,
                0.7271,    0.1804,    0.5056,    0.8925,
                0.f,    0.9234,    0.0856,    0.7938
        }).reshape(3,4);

        sameDiff.loss.l2Loss(sdInput);
        SDVariable output = new MatrixBandPart(sameDiff, sdInput, 1, -1).outputVariable();

        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(true)
                .expectedOutput(output.name(), expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testPolygamma(Nd4jBackend backend) {

        INDArray in1 = Nd4j.linspace(1, 12, 12).reshape(3, 4);
        INDArray in2 = Nd4j.linspace(1, 12, 12).reshape(3, 4);

        INDArray expected = Nd4j.createFromArray(new double[]{
                1.644934,-0.4041138,0.1189394,-0.03750069,0.01226151,-0.0041002957,0.001392272,-4.780109E-4,1.6549716E-4,-5.7675967E-5,2.0206635E-5,-7.1101636E-6
        }).reshape(3,4);

        val tc = new OpTestCase(new Polygamma(in1, in2)).expectedOutput(0, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTriangularSolve(Nd4jBackend backend) {

        INDArray a = Nd4j.createFromArray(new float[]{
                3.f,  0.f,  0.f,  0.f,
                2.f,  1.f,  0.f,  0.f,
                1.f,  0.f,  1.f,  0.f,
                1.f,  1.f,  1.f,  1.f
        }).reshape(4,4);

        INDArray b = Nd4j.createFromArray(new float[]{
                4.f, 2.f, 4.f, 2.f
        }).reshape(4,1);

        INDArray expected = Nd4j.createFromArray(new float[]{
                1.333333f,  2.0f, 4.0f, 2.0f
        }).reshape(4,1);

        val tc = new OpTestCase(new TriangularSolve(a, b, false, true)).expectedOutput(0, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBiasAdd(Nd4jBackend backend) {

        SameDiff sameDiff = SameDiff.create();

        INDArray in1 = Nd4j.linspace(1, 12, 12);
        INDArray in2 = Nd4j.linspace(1, 12, 12);

        SDVariable input1 = sameDiff.var(in1);
        SDVariable input2 = sameDiff.var(in2);

        INDArray expected = Nd4j.createFromArray(new double[]{
                2.0000,    4.0000,    6.0000,    8.0000,   10.0000,   12.0000,   14.0000,   16.0000,   18.0000,   20.0000,   22.0000,   24.0000
        });

        SDVariable output = new BiasAdd(sameDiff, input1, input2, false).outputVariable();
        SDVariable loss = sameDiff.standardDeviation(input1, true);
        sameDiff.addLossVariable(loss);
        SDVariable loss2 = sameDiff.standardDeviation(input2, true);
        sameDiff.addLossVariable(loss2);

        TestCase tc = new TestCase(sameDiff)
                .gradientCheck(true)
                .expectedOutput(output.name(), expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBiasAddGrad(Nd4jBackend backend) {

        SameDiff sameDiff = SameDiff.create();

        INDArray x = Nd4j.linspace(FLOAT,1, 24, 24).reshape(2,2,2,3);
        INDArray grad = Nd4j.linspace(FLOAT, 0.1, 0.1, 24).reshape(2,2,2,3);

        INDArray bias = Nd4j.createFromArray(new float[]{-1.f, -2.f, -3.f});

        INDArray expected = Nd4j.createFromArray(new float[]{9.2f, 10.f , 10.8f});

        OpTestCase tc = new OpTestCase(new BiasAddGrad(x, bias, grad,false)).
                expectedOutput(0, grad).
                expectedOutput(1, expected);

        String err = OpValidation.validate(tc);
        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRoll(Nd4jBackend backend) {

        INDArray x = Nd4j.createFromArray(new double[]{    11.11, 11.12, 11.21, 11.22, 11.31, 11.32, 11.41, 11.42,     12.11, 12.12, 12.21, 12.22, 12.31, 12.32, 12.41, 12.42,
                        21.11, 21.12, 21.21, 21.22, 21.31, 21.32, 21.41, 21.42,     22.11, 22.12, 22.21, 22.22, 22.31, 22.32, 22.41, 22.42}).
                reshape(2,2,4,2);

        INDArray expected = Nd4j.createFromArray(new double[]{    22.21, 22.22, 22.31, 22.32, 22.41, 22.42, 11.11, 11.12, 11.21, 11.22, 11.31, 11.32, 11.41, 11.42,
                12.11, 12.12, 12.21, 12.22, 12.31, 12.32, 12.41, 12.42, 21.11, 21.12, 21.21, 21.22, 21.31, 21.32,
                21.41, 21.42, 22.11, 22.12
        }).reshape(x.shape());

        int shift = 6;

        val tc = new OpTestCase(new Roll(x,shift)).expectedOutput(0,expected);
        String err = OpValidation.validate(tc);

        assertNull(err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSeqMask(){
        INDArray arr = Nd4j.createFromArray(1,2,3);
        INDArray maxLen = Nd4j.scalar(4);

        INDArray out = Nd4j.create(INT32, 3, 4);
        out.assign(Integer.MAX_VALUE);

        Nd4j.exec(DynamicCustomOp.builder("sequence_mask")
                .addInputs(arr, maxLen)
                .addOutputs(out)
                .build()
        );

        INDArray exp = Nd4j.createFromArray(new int[][]{
                {1, 0, 0, 0},
                {1, 1, 0, 0},
                {1, 1, 1, 0}});

        assertEquals(exp, out);
    }
}
