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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.io.IOUtils;

import org.junit.jupiter.api.Tag;

import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.resources.Resources;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.graph.FlatConfiguration;
import org.nd4j.graph.FlatGraph;
import org.nd4j.graph.FlatNode;
import org.nd4j.graph.FlatProperties;
import org.nd4j.graph.FlatVariable;
import org.nd4j.graph.IntPair;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.shape.ExpandDims;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.config.AMSGrad;
import org.nd4j.linalg.learning.config.AdaDelta;
import org.nd4j.linalg.learning.config.AdaGrad;
import org.nd4j.linalg.learning.config.AdaMax;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.learning.config.IUpdater;
import org.nd4j.linalg.learning.config.Nadam;
import org.nd4j.linalg.learning.config.Nesterovs;
import org.nd4j.linalg.learning.config.NoOp;
import org.nd4j.linalg.learning.config.RmsProp;
import org.nd4j.linalg.learning.config.Sgd;
import org.nd4j.linalg.learning.regularization.L1Regularization;
import org.nd4j.linalg.learning.regularization.L2Regularization;
import org.nd4j.linalg.learning.regularization.WeightDecay;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

@Slf4j
@Tag(TagNames.FILE_IO)
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.SMOKE)
@NativeTag
public class FlatBufferSerdeTest extends BaseNd4jTestWithBackends {

    @TempDir Path testDir;


    @Override
    public char ordering(){
        return 'c';
    }



    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEnum(Nd4jBackend backend) throws Exception {
        // Round-trip test: build a graph with enum-configured ops (LSTM with enums), save, load, verify
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("in", DataType.FLOAT, -1, 4);
        SDVariable w = sd.var("w", Nd4j.rand(DataType.FLOAT, 4, 3));
        SDVariable mmul = in.mmul(w);

        File f = File.createTempFile("test_enum_roundtrip", ".fb");
        f.deleteOnExit();
        sd.asFlatFile(f);

        SameDiff loaded = SameDiff.fromFlatFile(f);
        assertNotNull(loaded);
        assertNotNull(loaded.getVariable("w"));
        assertNotNull(loaded.getVariable("in"));
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")

    public void testLateConfigureWithSameDiff(Nd4jBackend backend) {
        int numLabelClasses = 6;
        int numFeatrues = 100 * 6;
        int numUnits = numLabelClasses * 1;
        int timeSteps = 100;

        SameDiff sameDiff = SameDiff.create();

        SDVariable input = sameDiff.placeHolder("input", DataType.FLOAT, -1, timeSteps, numFeatrues);
        SDVariable label = sameDiff.placeHolder("label", DataType.FLOAT, -1, 100, numLabelClasses);
        // SDVariable label2 = sameDiff.reshape(label, -1, numLabelClasses);

        LSTMLayerConfig lstmLayerConfig = LSTMLayerConfig.builder().lstmdataformat(LSTMDataFormat.NTS).directionMode(LSTMDirectionMode.FWD).gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH).outAct(LSTMActivations.TANH).retFullSequence(true).retLastC(true).retLastH(true).build();

        LSTMLayerWeights lstmLayerWeights = LSTMLayerWeights.builder().weights(sameDiff.var("weights", Nd4j.rand(DataType.FLOAT, numFeatrues, 4 * numUnits)))
                .rWeights(sameDiff.var("rWeights", Nd4j.rand(DataType.FLOAT, numUnits, 4 * numUnits))).peepholeWeights(sameDiff.var("inputPeepholeWeights", Nd4j.rand(DataType.FLOAT, 3 * numUnits)))
                .build();

        SDVariable[] outputs = sameDiff.rnn.lstmLayer(new String[] { "out", "lstm2", "lstm3" }, input, lstmLayerWeights, lstmLayerConfig);
        SDVariable out = outputs[0];
        sameDiff.loss.softmaxCrossEntropy("loss", label, out, sameDiff.var(Nd4j.create(100)));
        sameDiff.setLossVariables("loss");
        sameDiff.save(new File("tmp-bert-input.fb"),true);

        SameDiff sd2 = SameDiff.load(new File("tmp-bert-input.fb"),true);
        assertNotNull(sd2);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSequence(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();
        INDArray[] inputs = new INDArray[]{Nd4j.ones(1),Nd4j.ones(2)};
        sd.createSequence("input",inputs);
        ByteBuffer byteBuffer = sd.asFlatBuffers(true);
        SameDiff sameDiff = SameDiff.fromFlatBuffers(byteBuffer);
        assertEquals(sd,sameDiff);
    }




    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testBasic(Nd4jBackend backend) throws Exception {
        SameDiff sd = SameDiff.create();
        INDArray arr = Nd4j.linspace(1,12,12).reshape(3,4);
        SDVariable in = sd.placeHolder("in", arr.dataType(), arr.shape() );
        SDVariable tanh = sd.math().tanh(in);
        tanh.markAsLoss();

        ByteBuffer bb = sd.asFlatBuffers(true);

        File f = Files.createTempFile(testDir,"some-file","bin").toFile();
        f.delete();

        try(FileChannel fc = new FileOutputStream(f, false).getChannel()){
            fc.write(bb);
        }

        byte[] bytes;
        try(InputStream is = new BufferedInputStream(new FileInputStream(f))){
            bytes = IOUtils.toByteArray(is);
        }
        ByteBuffer bbIn = ByteBuffer.wrap(bytes);

        FlatGraph fg = FlatGraph.getRootAsFlatGraph(bbIn);

        int numNodes = fg.nodesLength();
        int numVars = fg.variablesLength();
        List<FlatNode> nodes = new ArrayList<>(numNodes);
        for( int i=0; i<numNodes; i++ ){
            nodes.add(fg.nodes(i));
        }
        List<FlatVariable> vars = new ArrayList<>(numVars);
        for( int i=0; i<numVars; i++ ){
            vars.add(fg.variables(i));
        }

        FlatConfiguration conf = fg.configuration();

        int numOutputs = fg.outputsLength();
        List<IntPair> outputs = new ArrayList<>(numOutputs);
        for( int i = 0; i < numOutputs; i++) {
            outputs.add(fg.outputs(i));
        }

        assertEquals(2, numVars);
        assertEquals(1, numNodes);

        //Check placeholders:
        assertEquals(1, fg.placeholdersLength());
        assertEquals("in", fg.placeholders(0));

        //Check loss variables:
        assertEquals(sd.getLossVariables().size(), fg.lossVariablesLength());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSimple(Nd4jBackend backend) throws Exception {
        for( int i = 0; i < 10; i++ ) {
            for(boolean execFirst : new boolean[]{false, true}) {
                log.info("Starting test: i={}, execFirst={}", i, execFirst);
                SameDiff sd = SameDiff.create();
                INDArray arr = Nd4j.linspace(1, 12, 12).reshape(3, 4);
                SDVariable in = sd.placeHolder("in", arr.dataType(), arr.shape());
                SDVariable x;
                switch (i) {
                    case 0:
                        //Custom op
                        x = sd.cumsum("out", in, false, false, 1);
                        break;
                    case 1:
                        //Transform
                        x = sd.math().tanh(in);
                        break;
                    case 2:
                    case 3:
                        //Reduction
                        x = sd.mean("x", in, i == 2, 1);
                        break;
                    case 4:
                        //Transform
                        x = sd.math().square(in);
                        break;
                    case 5:
                    case 6:
                        //Index reduction
                        x = sd.argmax("x", in, i == 5, 1);
                        break;
                    case 7:
                        //Scalar:
                        x = in.add(10);
                        break;
                    case 8:
                        //Reduce 3:
                        SDVariable y = sd.var("in2", Nd4j.linspace(1,12,12).muli(0.1).addi(0.5).reshape(3,4));
                        x = sd.math().cosineSimilarity(in, y);
                        break;
                    case 9:
                        //Reduce 3 (along dim)
                        SDVariable z = sd.var("in2", Nd4j.linspace(1,12,12).muli(0.1).addi(0.5).reshape(3,4));
                        x = sd.math().cosineSimilarity(in, z, 1);
                        break;
                    default:
                        throw new RuntimeException();
                }
                if(x.dataType().isFPType()) {
                    //Can't mark argmax as loss, because it's not FP
                    x.markAsLoss();
                }

                if(execFirst){
                    sd.output(Collections.singletonMap("in", arr), Collections.singletonList(x.name()));
                }

                File f = Files.createTempFile(testDir,"some-file","fb").toFile();
                f.delete();
                sd.asFlatFile(f);

                SameDiff restored = SameDiff.fromFlatFile(f);

                List<SDVariable> varsOrig = sd.variables();
                List<SDVariable> varsRestored = restored.variables();
                assertEquals(varsOrig.size(), varsRestored.size());
                for (int j = 0; j < varsOrig.size(); j++) {
                    assertEquals(varsOrig.get(j).name(), varsRestored.get(j).name());
                }

                DifferentialFunction[] fOrig = sd.ops();
                DifferentialFunction[] fRestored = restored.ops();
                assertEquals(fOrig.length, fRestored.length);

                for (int j = 0; j < sd.ops().length; j++) {
                    assertEquals(fOrig[j].getClass(), fRestored[j].getClass());
                }

                assertEquals(sd.getLossVariables(), restored.getLossVariables());


                Map<String,INDArray> m = sd.output(Collections.singletonMap("in", arr), Collections.singletonList(x.name()));
                INDArray outOrig = m.get(x.name());
                Map<String,INDArray> m2 = restored.output(Collections.singletonMap("in", arr), Collections.singletonList(x.name()));
                INDArray outRestored = m2.get(x.name());

                assertEquals(outOrig, outRestored,String.valueOf(i));


                //Check placeholders
                Map<String,SDVariable> vBefore = sd.variableMap();
                Map<String,SDVariable> vAfter = restored.variableMap();
                assertEquals(vBefore.keySet(), vAfter.keySet());
                for(String s : vBefore.keySet()){
                    assertEquals(vBefore.get(s).isPlaceHolder(), vAfter.get(s).isPlaceHolder(),s);
                    assertEquals(vBefore.get(s).isConstant(), vAfter.get(s).isConstant(),s);
                }


                //Check save methods
                for(boolean withUpdaterState : new boolean[]{false, true}) {

                    File f2 = Files.createTempFile(testDir,"some-file-2","fb").toFile();
                    sd.save(f2, withUpdaterState);
                    SameDiff r2 = SameDiff.load(f2, withUpdaterState);
                    assertEquals(varsOrig.size(), r2.variables().size());
                    assertEquals(fOrig.length, r2.ops().length);
                    assertEquals(sd.getLossVariables(), r2.getLossVariables());

                    //Save via stream:
                    File f3 = Files.createTempFile(testDir,"some-file-3","fb").toFile();
                    try(OutputStream os = new BufferedOutputStream(new FileOutputStream(f3))) {
                        sd.save(os, withUpdaterState);
                    }

                    //Load via stream:
                    try(InputStream is = new BufferedInputStream(new FileInputStream(f3))) {
                        SameDiff r3 = SameDiff.load(is, withUpdaterState);
                        assertEquals(varsOrig.size(), r3.variables().size());
                        assertEquals(fOrig.length, r3.ops().length);
                        assertEquals(sd.getLossVariables(), r3.getLossVariables());
                    }
                }
            }
        }
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Tag(TagNames.LONG_TEST)
    public void testTrainingSerde(Nd4jBackend backend) throws Exception {

        //Ensure 2 things:
        //1. Training config is serialized/deserialized correctly
        //2. Updater state

        for(IUpdater u : new IUpdater[] {
                new AdaDelta(), new AdaGrad(2e-3), new Adam(2e-3), new AdaMax(2e-3),
                new AMSGrad(2e-3), new Nadam(2e-3),
                new Nesterovs(2e-3), new NoOp(),
                new RmsProp(2e-3), new Sgd(2e-3)}) {

            log.info("Testing: {}", u.getClass().getName());

            SameDiff sd = SameDiff.create();
            SDVariable in = sd.placeHolder("in", DataType.DOUBLE, -1, 4);
            SDVariable label = sd.placeHolder("label", DataType.DOUBLE, -1, 3);
            SDVariable w = sd.var("w", Nd4j.rand(DataType.DOUBLE, 4, 3));
            SDVariable b = sd.var("b", Nd4j.rand(DataType.DOUBLE, 1, 3));

            SDVariable mmul = in.mmul(w).add(b);
            SDVariable softmax = sd.nn().softmax(mmul, 0);
            //SDVariable loss = sd.loss().logLoss("loss", label, softmax);

            sd.setTrainingConfig(TrainingConfig.builder()
                    .updater(u)
                    .regularization(new L1Regularization(1e-2), new L2Regularization(1e-2), new WeightDecay(1e-2, true))
                    .dataSetFeatureMapping("in")
                    .dataSetLabelMapping("label")
                    .build());

            INDArray inArr = Nd4j.rand(DataType.DOUBLE, 3, 4);
            INDArray labelArr = Nd4j.rand(DataType.DOUBLE, 3, 3);

            DataSet ds = new DataSet(inArr, labelArr);

            for (int i = 0; i < 10; i++) {
                sd.fit(ds);
            }


            File dir = testDir.toFile();
            File f = new File(dir, "samediff.bin");
            sd.asFlatFile(f);

            SameDiff sd2 = SameDiff.fromFlatFile(f);
            assertNotNull(sd2.getTrainingConfig());
            assertNotNull(sd2.getUpdaterMap());
            assertTrue(sd2.isInitializedTraining());

            assertEquals(sd.getTrainingConfig(), sd2.getTrainingConfig());
            assertEquals(sd.getTrainingConfig().toJson(), sd2.getTrainingConfig().toJson());
            Map<String, GradientUpdater> m1 = sd.getUpdaterMap();
            Map<String, GradientUpdater> m2 = sd2.getUpdaterMap();
            assertEquals(m1.keySet(), m2.keySet());
            for(String s : m1.keySet()) {
                GradientUpdater g1 = m1.get(s);
                GradientUpdater g2 = m2.get(s);
                assertEquals(g1.getState(), g2.getState());
                assertEquals(g1.getConfig(), g2.getConfig());
            }


            //Check training post deserialization
            for( int i = 0; i < 3; i++) {
                sd.fit(ds);
                sd2.fit(ds);
            }

            for(SDVariable v : sd.variables()) {
                if(v.isPlaceHolder() || v.getVariableType() == VariableType.ARRAY)
                    continue;

                SDVariable v2 = sd2.getVariable(v.name());

                INDArray a1 = v.getArr();
                INDArray a2 = v2.getArr();

                assertTrue(a1.equalsWithEps(a2,1e-3));
            }
        }
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void einsumDupRetainsStringArguments(Nd4jBackend backend) throws Exception {
        SameDiff sd = createEinsumRoundTripGraph();

        INDArray left = Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(2, 3);
        INDArray right = Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(4, 3);
        INDArray expected = left.mmul(right.transpose());

        SameDiff duplicated = sd.dup();
        assertEinsumRoundTrip(duplicated, left, right, expected);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void einsumSdzRoundTripRetainsStringArguments(Nd4jBackend backend) throws Exception {
        SameDiff sd = createEinsumRoundTripGraph();

        INDArray left = Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(2, 3);
        INDArray right = Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(4, 3);
        INDArray expected = left.mmul(right.transpose());

        File tempFile = File.createTempFile("einsum-roundtrip", ".sdz");
        tempFile.deleteOnExit();

        SDZSerializer.save(sd, tempFile, false, Collections.emptyMap());
        SameDiff loaded = SDZSerializer.load(tempFile, false);
        assertEinsumRoundTrip(loaded, left, right, expected);
    }

    private SameDiff createEinsumRoundTripGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable left = sd.placeHolder("left", DataType.FLOAT, 2, 3);
        SDVariable right = sd.placeHolder("right", DataType.FLOAT, 4, 3);
        sd.linalg().einsum("scores", new SDVariable[]{left, right}, "ik,jk->ij");
        return sd;
    }

    private void assertEinsumRoundTrip(SameDiff sameDiff, INDArray left, INDArray right, INDArray expected) {
        DifferentialFunction op = sameDiff.getVariableOutputOp("scores");
        assertInstanceOf(Einsum.class, op);
        assertArrayEquals(new String[]{"ik,jk->ij"}, ((CustomOp) op).sArgs());

        Map<String, INDArray> outputs = sameDiff.output(Map.of("left", left, "right", right), "scores");
        assertTrue(expected.equalsWithEps(outputs.get("scores"), 1e-5),
                "Round-tripped einsum output differed from the expected matrix product");
    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void pooling3DSerialization(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();

        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 28, 28);
        SDVariable o = sd.cnn.maxPooling3d("pool", x, Pooling3DConfig.builder().build());

        ByteBuffer bbSerialized = sd.asFlatBuffers(true);

        SameDiff deserialized;
        try{
            deserialized = SameDiff.fromFlatBuffers(bbSerialized);
        } catch (IOException e){
            throw new RuntimeException("IOException deserializing from FlatBuffers", e);
        }
        assertEquals(
                sd.getVariableOutputOp("pool").getClass(),
                deserialized.getVariableOutputOp("pool").getClass());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void logSumExpSerialization(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();

        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2, 3);
        sd.math().logSumExp("loss", x);

        SameDiff deserialized = SameDiff.fromFlatBuffers(sd.asFlatBuffers(true));
        assertEquals("reduce_logsumexp", deserialized.getVariableOutputOp("loss").opName());

        INDArray input = Nd4j.linspace(0.1, 0.6, 6, DataType.DOUBLE).reshape('c', 2, 3);
        INDArray expected = Nd4j.scalar(Math.log(Transforms.exp(input.dup(), false).sumNumber().doubleValue()));
        INDArray actual = deserialized.output(Collections.singletonMap("x", input), "loss").get("loss");
        assertTrue(expected.equalsWithEps(actual, 1e-12),
                "Round-tripped logsumexp output differed from the original graph");
    }

    /**
     * NativeTransformSameOp addresses a legacy TRANSFORM_SAME kernel by its native number, with the kernel's
     * extraParams in extraArgs: ClipByValue 19 clips to [extraArgs[0], extraArgs[1]]. A round trip must restore the
     * class by its recorded op name (FlatBuffersMapper.legacyOpClass), the number (setNativeOpNum) and the
     * extraArgs, so the loaded graph runs the same kernel with the same bounds.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void nativeTransformSameOpRoundTripKeepsItsNumberAndExtraArgs(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
        new NativeTransformSameOp(sd, x, new Object[]{-0.5, 0.25}, 19).outputVariable().rename("clipped");
        INDArray input = Nd4j.createFromArray(new float[][]{{-2f, -0.5f, 0f}, {0.125f, 0.25f, 3f}});
        INDArray expected = Nd4j.createFromArray(new float[][]{{-0.5f, -0.5f, 0f}, {0.125f, 0.25f, 0.25f}});
        assertEquals(expected, sd.output(Collections.singletonMap("x", input), "clipped").get("clipped"),
                "the native ClipByValue kernel did not clip to its extraArgs");

        SameDiff deserialized = SameDiff.fromFlatBuffers(sd.asFlatBuffers(true));
        DifferentialFunction op = deserialized.getVariableOutputOp("clipped");
        assertEquals(NativeTransformSameOp.class, op.getClass());
        NativeTransformSameOp loaded = (NativeTransformSameOp) op;
        assertEquals(19, loaded.opNum());
        assertArrayEquals(new Object[]{-0.5, 0.25}, loaded.extraArgs());
        assertEquals(expected, deserialized.output(Collections.singletonMap("x", input), "clipped").get("clipped"),
                "the round-tripped NativeTransformSameOp ran a different kernel or bounds");
    }

    /**
     * DynamicStitch serializes its index variables by name under "indices". Restoring that key into the
     * SDVariable[] field (instead of through the op's own property handling) fails to load the graph.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void dynamicStitchSerialization(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();
        SDVariable i0 = sd.constant("i0", Nd4j.createFromArray(0, 2));
        SDVariable i1 = sd.constant("i1", Nd4j.createFromArray(1, 3));
        SDVariable d0 = sd.constant("d0", Nd4j.createFromArray(10.0, 30.0));
        SDVariable d1 = sd.constant("d1", Nd4j.createFromArray(20.0, 40.0));
        sd.dynamicStitch("stitched", new SDVariable[]{i0, i1}, d0, d1);

        SameDiff deserialized = SameDiff.fromFlatBuffers(sd.asFlatBuffers(true));
        DifferentialFunction op = deserialized.getVariableOutputOp("stitched");
        assertEquals("dynamic_stitch", op.opName());
        assertArrayEquals(new String[]{"i0", "i1"}, (String[]) op.propertiesForFunction().get("indices"));

        INDArray actual = deserialized.output(Collections.emptyMap(), "stitched").get("stitched");
        assertEquals(Nd4j.createFromArray(10.0, 20.0, 30.0, 40.0), actual);
    }

    /**
     * ExternalErrorsFunction serializes its output variable by name under "out". Restoring that key into
     * the SDVariable field (instead of through the op's own property handling) fails to load the graph.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void externalErrorsFunctionSerialization(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();
        SDVariable var = sd.var("var", Nd4j.linspace(1, 12, 12, DataType.DOUBLE).reshape(3, 4));
        SDVariable out = var.mul("out", 0.5);
        ExternalErrorsFunction fn = SameDiffUtils.externalErrors(sd, null, out);
        String outputName = fn.outputVariables()[0].name();

        SameDiff deserialized = SameDiff.fromFlatBuffers(sd.asFlatBuffers(true));
        DifferentialFunction op = deserialized.getOpById(fn.getOwnName());
        assertTrue(op instanceof ExternalErrorsFunction, "Expected ExternalErrorsFunction, got " + op.getClass());
        assertEquals(outputName, op.outputVariables()[0].name());
    }

    /**
     * ExpandDims serializes its own axis under "axis", a name DynamicCustomOp also declares as a List field.
     * The saved property must be the op's own long axis -- files written that way (a saved bge model) must
     * load -- never the inherited field's value, and loading decodes it through the op's own handling.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void expandDimsAxisPropertySerialization(Nd4jBackend backend) throws IOException {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.linspace(1, 6, 6, DataType.FLOAT).reshape(2, 3));
        sd.expandDims("expanded", x, 1);
        String opName = sd.getVariableOutputOp("expanded").getOwnName();

        ByteBuffer serialized = sd.asFlatBuffers(true);
        FlatGraph fg = FlatGraph.getRootAsFlatGraph(serialized.duplicate());
        Map<String, Object> saved = null;
        for (int i = 0; i < fg.nodesLength(); i++) {
            FlatNode node = fg.nodes(i);
            if (!opName.equals(node.name())) continue;
            List<FlatProperties> properties = new ArrayList<>();
            for (int p = 0; p < node.propertiesLength(); p++) properties.add(node.properties(p));
            saved = FlatBuffersMapper.mapFlatPropertiesToFunctionProperties(properties);
        }
        assertNotNull(saved, "no serialized node for " + opName);
        assertEquals(1L, saved.get("axis"), "ExpandDims must save its own axis, not the inherited axis field");

        SameDiff deserialized = SameDiff.fromFlatBuffers(serialized);
        DifferentialFunction op = deserialized.getVariableOutputOp("expanded");
        assertInstanceOf(ExpandDims.class, op);
        assertEquals(1L, op.propertiesForFunction().get("axis"));
        INDArray actual = deserialized.output(Collections.emptyMap(), "expanded").get("expanded");
        assertArrayEquals(new long[]{2, 1, 3}, actual.shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void pooling3DSerialization2(Nd4jBackend backend){
        SameDiff sd = SameDiff.create();

        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 28, 28);
        SDVariable o = sd.cnn.avgPooling3d("pool", x, Pooling3DConfig.builder().build());

        ByteBuffer bbSerialized = sd.asFlatBuffers(true);

        SameDiff deserialized;
        try{
            deserialized = SameDiff.fromFlatBuffers(bbSerialized);
        } catch (IOException e){
            throw new RuntimeException("IOException deserializing from FlatBuffers", e);
        }
        assertEquals(
                sd.getVariableOutputOp("pool").getClass(),
                deserialized.getVariableOutputOp("pool").getClass());
    }

    /**
     * Verify that multiple empty/scalar constants get unique DataBuffers after
     * SDZ serialization round-trip. Previously, the deserializer returned a shared
     * singleton from Nd4j.empty()/NDArrayFactory.empty(), causing all constants
     * to share the same DataBuffer. Closing one would close all of them.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Tag(TagNames.SAMEDIFF)
    public void testEmptyConstantsGetUniqueDataBuffers(Nd4jBackend backend) throws Exception {
        SameDiff sd = SameDiff.create();

        // Create a graph with multiple empty/scalar constants — simulates the
        // SmolDocling decoder which has 60+ small metadata constants (axes, reshape dims)
        int numConstants = 10;
        SDVariable[] constants = new SDVariable[numConstants];
        for (int i = 0; i < numConstants; i++) {
            INDArray emptyArr = Nd4j.create(DataType.FLOAT, new long[0]);
            constants[i] = sd.constant("const_" + i, emptyArr);
        }

        // Add a trivial op so the graph is valid
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 1, 10);
        SDVariable output = input.add("output", constants[0].castTo(DataType.FLOAT));

        // Save to SDZ
        File tempFile = testDir.resolve("test_empty_constants.sdz").toFile();
        SDZSerializer.save(sd, tempFile, false, null);

        // Load back
        SameDiff loaded = SDZSerializer.load(tempFile, false);

        // Verify each constant has its own DataBuffer (not shared)
        IdentityHashMap<DataBuffer, String> seenBuffers = new IdentityHashMap<>();
        int closedCount = 0;

        for (int i = 0; i < numConstants; i++) {
            String name = "const_" + i;
            SDVariable var = loaded.getVariable(name);
            assertNotNull(var, "Variable " + name + " not found after load");
            assertEquals(VariableType.CONSTANT, var.getVariableType(),
                    name + " should be CONSTANT type");

            INDArray arr = var.getArr();
            assertNotNull(arr, name + " array should not be null");
            assertNotNull(arr.data(), name + " DataBuffer should not be null");
            assertFalse(arr.data().wasClosed(),
                    name + " DataBuffer should NOT be closed after deserialization");

            // Check uniqueness — no two constants should share the same DataBuffer instance
            String prevOwner = seenBuffers.put(arr.data(), name);
            assertNull(prevOwner,
                    name + " shares DataBuffer with " + prevOwner +
                    " — each constant must have its own DataBuffer to prevent" +
                    " cascade closure (array id=" + arr.getId() + ")");
        }

        // Verify that closing one constant's DataBuffer does NOT affect others.
        // Constants are marked non-closeable, so we need to un-protect first.
        INDArray first = loaded.getVariable("const_0").getArr();
        first.data().setConstant(false);
        first.setCloseable(true);
        first.data().close();
        assertTrue(first.data().wasClosed(), "const_0 DataBuffer should be closed after explicit close");

        for (int i = 1; i < numConstants; i++) {
            INDArray arr = loaded.getVariable("const_" + i).getArr();
            assertFalse(arr.data().wasClosed(),
                    "const_" + i + " DataBuffer should NOT be closed when const_0 is closed" +
                    " — constants must not share DataBuffers");
        }
    }

    /**
     * An empty constant marks an absent optional input, such as the attention bias the ONNX
     * importer gives GroupQueryAttention. It must reload as an empty array: a 0.0 scalar is a real
     * input to anything that checks for one. The optimized model cache saves a graph that was
     * itself loaded from SDZ, so reload twice.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Tag(TagNames.SAMEDIFF)
    public void testEmptyConstantsSurviveSdzRoundTrips(Nd4jBackend backend) throws Exception {
        Map<String, INDArray> empties = new LinkedHashMap<>();
        empties.put("empty_float", Nd4j.empty(DataType.FLOAT));
        empties.put("empty_float_again", Nd4j.empty(DataType.FLOAT));
        empties.put("empty_half", Nd4j.empty(DataType.HALF));
        empties.put("empty_long", Nd4j.empty(DataType.LONG));
        empties.put("empty_vector", Nd4j.create(DataType.FLOAT, 0));
        empties.put("empty_matrix", Nd4j.create(DataType.FLOAT, 2, 0));

        File saved = testDir.resolve("empty_constants.sdz").toFile();
        File resaved = testDir.resolve("empty_constants_again.sdz").toFile();
        try (SameDiff sd = SameDiff.create()) {
            for (Map.Entry<String, INDArray> empty : empties.entrySet()) {
                sd.constant(empty.getKey(), empty.getValue());
            }
            sd.placeHolder("input", DataType.FLOAT, 2).add("output", sd.constant("one", Nd4j.scalar(1.0f)));
            SDZSerializer.save(sd, saved, false, null);
        }
        try (SameDiff loaded = SDZSerializer.load(saved, false)) {
            assertEmptyConstants(loaded, empties, "after an SDZ reload");
            SDZSerializer.save(loaded, resaved, false, null);
        }
        try (SameDiff loadedTwice = SDZSerializer.load(resaved, false)) {
            assertEmptyConstants(loadedTwice, empties, "after two SDZ reloads");
        }
    }

    private static void assertEmptyConstants(SameDiff sd, Map<String, INDArray> expected, String where) {
        Set<INDArray> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Map.Entry<String, INDArray> empty : expected.entrySet()) {
            String name = empty.getKey();
            SDVariable var = sd.getVariable(name);
            assertNotNull(var, where + ": " + name + " is missing");
            assertEquals(VariableType.CONSTANT, var.getVariableType(), where + ": variable type of " + name);
            INDArray arr = var.getArr();
            assertNotNull(arr, where + ": array of " + name);
            assertTrue(arr.isEmpty(), where + ": " + name + " loaded as " + arr.shapeInfoToString() + ", not as an empty array");
            assertArrayEquals(empty.getValue().shape(), arr.shape(), where + ": shape of " + name);
            assertEquals(empty.getValue().dataType(), arr.dataType(), where + ": data type of " + name);
            assertTrue(seen.add(arr), where + ": " + name + " shares its array with another constant");
        }
    }
}
