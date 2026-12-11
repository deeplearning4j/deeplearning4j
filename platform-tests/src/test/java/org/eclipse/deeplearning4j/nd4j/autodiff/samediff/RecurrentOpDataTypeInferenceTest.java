/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMCellConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.RnnDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.GRUWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * SameDiff infers the data type of an op's outputs from the op class ({@code calculateOutputDataTypes}) when the op is
 * added to a graph, before any array exists. {@code DifferentialFunction} throws for a class that does not implement it,
 * so a recurrent op without it could not be added to a graph at all ({@code lstmCell}'s {@code LSTMCell} and
 * {@code sruCell}'s {@code SRUCell} were such classes). One case per recurrent op class: the op is built in a graph of
 * placeholders of the type under test, and every output must have the type the native op gives it - the type of its
 * floating inputs, and for a mixture of floating types the type-promotion join of them, as
 * {@code RecurrentValueInputDataTypeTest} shows the native ops compute it.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class RecurrentOpDataTypeInferenceTest extends BaseNd4jTestWithBackends {

    private static final long B = 2, F = 3, U = 2, T = 4;

    private static final DataType[] FLOATING = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    private static SDVariable ph(SameDiff sd, String name, DataType type, long... shape) {
        return sd.placeHolder(name, type, shape);
    }

    /** The inferred types of the op's outputs, which every op class must give for the graph's inputs. */
    private static void assertOutputs(SDVariable[] outputs, int count, DataType expected, String op) {
        assertNotNull(outputs, op + ": no outputs");
        assertEquals(count, outputs.length, op + ": number of outputs");
        for (int i = 0; i < outputs.length; i++)
            assertEquals(expected, outputs[i].dataType(), op + ": data type of output " + i);
    }

    // ------------------------------------------------------------------------------------------------------------
    // the cells: eight, four and six value inputs, each admitting any type; the outputs have the join of the floating
    // types among them

    private static SDVariable[] lstmCell(SameDiff sd, DataType x, DataType state, DataType weights) {
        LSTMCellConfiguration config = LSTMCellConfiguration.builder()
                .xt(ph(sd, "xt", x, B, F))
                .ht_1(ph(sd, "ht_1", state, B, U))
                .ct_1(ph(sd, "ct_1", state, B, U))
                .Wx(ph(sd, "Wx", weights, F, 4 * U))
                .Wh(ph(sd, "Wh", weights, U, 4 * U))
                .Wc(ph(sd, "Wc", weights, 3 * U))
                .Wp(ph(sd, "Wp", weights, U, U))
                .b(ph(sd, "b", weights, 4 * U))
                .forgetBias(1.0)
                .build();
        return new LSTMCell(sd, config).outputVariables();
    }

    private static SDVariable[] sruCell(SameDiff sd, DataType x, DataType state, DataType weights) {
        SRUWeights w = SRUWeights.builder().weights(ph(sd, "w", weights, F, 3 * F)).bias(ph(sd, "b", weights, 2 * F))
                .build();
        return new SRUCell(sd, ph(sd, "x", x, B, F), ph(sd, "cLast", state, B, F), w).outputVariables();
    }

    private static SDVariable[] gruCell(SameDiff sd, DataType x, DataType state, DataType weights) {
        GRUWeights w = GRUWeights.builder()
                .ruWeight(ph(sd, "ruWeight", weights, F + U, 2 * U))
                .cWeight(ph(sd, "cWeight", weights, F + U, U))
                .ruBias(ph(sd, "ruBias", weights, 2 * U))
                .cBias(ph(sd, "cBias", weights, U))
                .build();
        return new GRUCell(sd, ph(sd, "x", x, B, F), ph(sd, "hLast", state, B, U), w).outputVariables();
    }

    private static SDVariable[] lstmBlockCell(SameDiff sd, DataType x, DataType state, DataType weights) {
        LSTMWeights w = LSTMWeights.builder().weights(ph(sd, "W", weights, F + U, 4 * U))
                .inputPeepholeWeights(ph(sd, "Wci", weights, U)).forgetPeepholeWeights(ph(sd, "Wcf", weights, U))
                .outputPeepholeWeights(ph(sd, "Wco", weights, U)).bias(ph(sd, "b", weights, 4 * U)).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(false).forgetBias(1.0).clippingCellValue(0.0)
                .build();
        return new LSTMBlockCell(sd, ph(sd, "x", x, B, F), ph(sd, "cLast", state, B, U),
                ph(sd, "yLast", state, B, U), w, config).outputVariables();
    }

    // ------------------------------------------------------------------------------------------------------------
    // the sequence ops

    private static SDVariable[] lstmBlock(SameDiff sd, DataType x, DataType state, DataType weights) {
        LSTMWeights w = LSTMWeights.builder().weights(ph(sd, "W", weights, F + U, 4 * U))
                .inputPeepholeWeights(ph(sd, "Wci", weights, U)).forgetPeepholeWeights(ph(sd, "Wcf", weights, U))
                .outputPeepholeWeights(ph(sd, "Wco", weights, U)).bias(ph(sd, "b", weights, 4 * U)).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(false).forgetBias(1.0).clippingCellValue(0.0)
                .dataFormat(RnnDataFormat.TNS).build();
        // the maximum sequence length is an index: it keeps its integer type and takes no part in the output type
        return new LSTMBlock(sd, ph(sd, "maxTSLength", DataType.INT64), ph(sd, "x", x, T, B, F),
                ph(sd, "cLast", state, B, U), ph(sd, "yLast", state, B, U), w, config).outputVariables();
    }

    private static SDVariable[] gru(SameDiff sd, DataType x, DataType state, DataType weights) {
        return new GRU(sd, ph(sd, "x", x, T, B, F), ph(sd, "hLast", state, B, U), ph(sd, "Wx", weights, F, 3 * U),
                ph(sd, "Wh", weights, U, 3 * U), ph(sd, "b", weights, 3 * U)).outputVariables();
    }

    private static SDVariable[] sru(SameDiff sd, DataType x, DataType state, DataType weights) {
        SRUWeights w = SRUWeights.builder().weights(ph(sd, "w", weights, 3 * F, F)).bias(ph(sd, "b", weights, 2 * F))
                .build();
        return new SRU(sd, ph(sd, "x", x, B, F, T), ph(sd, "c0", state, B, F), null, w).outputVariables();
    }

    private static SDVariable[] staticRnn(SameDiff sd, DataType x, DataType state, DataType weights) {
        return new StaticRnn(sd, ph(sd, "x", x, T, B, F), ph(sd, "wx", weights, F, U), ph(sd, "wh", weights, U, U),
                ph(sd, "bias", weights, 2 * U), ph(sd, "h0", state, B, U)).outputVariables();
    }

    private static SDVariable[] dynamicRnn(SameDiff sd, DataType x, DataType state, DataType weights) {
        return new DynamicRnn(sd, ph(sd, "x", x, T, B, F), ph(sd, "wx", weights, F, U), ph(sd, "wh", weights, U, U),
                ph(sd, "bias", weights, 2 * U), ph(sd, "h0", state, B, U), true).outputVariables();
    }

    private static SDVariable[] lstmLayer(SameDiff sd, DataType x, DataType state, DataType weights) {
        LSTMLayerWeights w = LSTMLayerWeights.builder().weights(ph(sd, "Wx", weights, F, 4 * U))
                .rWeights(ph(sd, "Wr", weights, U, 4 * U)).bias(ph(sd, "b", weights, 4 * U)).build();
        LSTMLayerConfig config = LSTMLayerConfig.builder().lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD).gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH).outAct(LSTMActivations.TANH).retFullSequence(true).retLastH(true)
                .retLastC(true).cellClip(0).build();
        return new LSTMLayer(sd, ph(sd, "x", x, T, B, F), null, null, null, w, config).outputVariables();
    }

    // ------------------------------------------------------------------------------------------------------------
    // the backward ops: one gradient per differentiable forward input, of the type of the input it belongs to

    private static SDVariable[] gruBp(SameDiff sd, DataType x, DataType state, DataType weights) {
        return new GRUBp(sd, ph(sd, "x", x, T, B, F), ph(sd, "hI", state, B, U), ph(sd, "Wx", weights, F, 3 * U),
                ph(sd, "Wh", weights, U, 3 * U), ph(sd, "b", weights, 3 * U), ph(sd, "dLdh", x, T, B, U))
                .outputVariables();
    }

    private static SDVariable[] sruBp(SameDiff sd, DataType x, DataType state, DataType weights) {
        return new SRUBp(sd, ph(sd, "x", x, B, F, T), ph(sd, "w", weights, 3 * F, F), ph(sd, "b", weights, 2 * F),
                ph(sd, "c0", state, B, F), ph(sd, "c", x, B, F, T), ph(sd, "inGradCt", x, B, F),
                ph(sd, "inGradH", x, B, F, T)).outputVariables();
    }

    /** lstmLayer_bp with a bias and no sequence lengths, initial state or peepholes: dLdx, dLdWx, dLdWr and dLdb. */
    private static SDVariable[] lstmLayerBp(SameDiff sd, DataType x, DataType state, DataType weights) {
        LSTMLayerWeights w = LSTMLayerWeights.builder().weights(ph(sd, "Wx", weights, F, 4 * U))
                .rWeights(ph(sd, "Wr", weights, U, 4 * U)).bias(ph(sd, "b", weights, 4 * U)).build();
        LSTMLayerConfig config = LSTMLayerConfig.builder().lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(LSTMDirectionMode.FWD).gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH).outAct(LSTMActivations.TANH).retFullSequence(true).retLastH(true)
                .retLastC(true).cellClip(0).build();
        return new LSTMLayerBp(sd, ph(sd, "x", x, T, B, F), null, null, null, w, config, ph(sd, "dLdh", x, T, B, U),
                ph(sd, "dLdhL", x, B, U), ph(sd, "dLdcL", x, B, U)).outputVariables();
    }

    @FunctionalInterface
    private interface Build {
        SDVariable[] build(SameDiff sd, DataType x, DataType state, DataType weights);
    }

    /** How the op's native shape function types its outputs when its floating inputs differ in type. */
    private enum Rule {
        /** The type-promotion join of the floating value inputs (every cell, static_rnn, dynamic_rnn, sru, gru, lstmBlock). */
        JOIN_OF_FLOATING_INPUTS,
        /** The type of the input x alone (lstmLayer). */
        TYPE_OF_X,
        /** A gradient op: the type of the forward input it belongs to, which the mixed case does not vary. */
        GRADIENT
    }

    private static final class OpCase {
        final String name;
        final Build build;
        final int outputs;
        final Rule rule;

        OpCase(String name, Build build, int outputs, Rule rule) {
            this.name = name;
            this.build = build;
            this.outputs = outputs;
            this.rule = rule;
        }
    }

    private static List<OpCase> opCases() {
        return Arrays.asList(
                new OpCase("lstmCell (LSTMCell)", RecurrentOpDataTypeInferenceTest::lstmCell, 2,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("sruCell (SRUCell)", RecurrentOpDataTypeInferenceTest::sruCell, 2,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("gruCell (GRUCell)", RecurrentOpDataTypeInferenceTest::gruCell, 4,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("lstmBlockCell (LSTMBlockCell)", RecurrentOpDataTypeInferenceTest::lstmBlockCell, 7,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("lstmBlock (LSTMBlock)", RecurrentOpDataTypeInferenceTest::lstmBlock, 7,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("gru (GRU)", RecurrentOpDataTypeInferenceTest::gru, 1, Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("sru (SRU)", RecurrentOpDataTypeInferenceTest::sru, 2, Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("static_rnn (StaticRnn)", RecurrentOpDataTypeInferenceTest::staticRnn, 2,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("dynamic_rnn (DynamicRnn)", RecurrentOpDataTypeInferenceTest::dynamicRnn, 2,
                        Rule.JOIN_OF_FLOATING_INPUTS),
                new OpCase("lstmLayer (LSTMLayer)", RecurrentOpDataTypeInferenceTest::lstmLayer, 3, Rule.TYPE_OF_X),
                new OpCase("gru_bp (GRUBp)", RecurrentOpDataTypeInferenceTest::gruBp, 5, Rule.GRADIENT),
                new OpCase("sru_bp (SRUBp)", RecurrentOpDataTypeInferenceTest::sruBp, 4, Rule.GRADIENT),
                new OpCase("lstmLayer_bp (LSTMLayerBp)", RecurrentOpDataTypeInferenceTest::lstmLayerBp, 4,
                        Rule.GRADIENT));
    }

    private static Stream<Arguments> cases() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend -> cases.stream().map(c -> Arguments.of(backend, c.name, c)));
    }

    private static Stream<Arguments> mixedTypeCases() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend -> cases.stream().filter(c -> c.rule != Rule.GRADIENT)
                .map(c -> Arguments.of(backend, c.name, c)));
    }

    /** Every op class: each output of an op built from inputs of one floating type has that type. */
    @ParameterizedTest(name = "{1}")
    @MethodSource("cases")
    void everyRecurrentOpInfersItsOutputTypes(Nd4jBackend backend, String name, OpCase c) {
        for (DataType type : FLOATING) {
            SameDiff sd = SameDiff.create();
            assertOutputs(c.build.build(sd, type, type, type), c.outputs, type, name + " with " + type + " inputs");
        }
    }

    /**
     * The forward ops with a floating state and weights of a type of their own: native converts each value input to one
     * type, so the outputs have the type-promotion join of the floating types among the inputs - never the narrower
     * one. {@code lstmLayer} is the one op keyed on its input x alone: native's shape function gives its outputs the
     * type of x, whatever the weights are.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("mixedTypeCases")
    void mixedFloatingInputsTypeTheOutputsAsNativeDoes(Nd4jBackend backend, String name, OpCase c) {
        boolean keyedOnX = c.rule == Rule.TYPE_OF_X;
        // x HALF, state and weights FLOAT: the join is FLOAT; keyed on x it stays HALF
        SameDiff first = SameDiff.create();
        assertOutputs(c.build.build(first, DataType.HALF, DataType.FLOAT, DataType.FLOAT), c.outputs,
                keyedOnX ? DataType.HALF : DataType.FLOAT, name + " with a HALF x beside FLOAT state and weights");
        // x FLOAT, state and weights DOUBLE: the join is DOUBLE; keyed on x it stays FLOAT
        SameDiff second = SameDiff.create();
        assertOutputs(c.build.build(second, DataType.FLOAT, DataType.DOUBLE, DataType.DOUBLE), c.outputs,
                keyedOnX ? DataType.FLOAT : DataType.DOUBLE, name + " with a FLOAT x beside DOUBLE state and weights");
    }

    /**
     * No floating input at all: native's value-input stage (value_input_stage.h) uses
     * {@code Environment::defaultFloatDataType()} (synced with {@link Nd4j#defaultFloatingPointType()}), while
     * {@code lstmLayer}'s own shape function ({@code lstmLayer.cpp}: {@code if (isR(x)) type = x; else type = FLOAT32})
     * declares FLOAT32. The gradient cases key on their forward input's type and stay out of this assertion's scope.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("mixedTypeCases")
    void noFloatingInputTypesTheOutputsAsNativeDoes(Nd4jBackend backend, String name, OpCase c) {
        SameDiff sd = SameDiff.create();
        DataType expected = c.rule == Rule.TYPE_OF_X ? DataType.FLOAT : Nd4j.defaultFloatingPointType();
        assertOutputs(c.build.build(sd, DataType.INT32, DataType.INT64, DataType.INT64), c.outputs, expected,
                name + " with no floating input");
    }
}
