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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.LegacyOpIdentity;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.BaseOp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.factory.Nd4j;

/**
 * A legacy op (TRANSFORM_*, SCALAR*, PAIRWISE*, BROADCAST*, REDUCE*, INDEX_REDUCE, STATS, RANDOM) that a dynamic-shape
 * plan runs is a plan slot whose op is a {@code LegacyOp} wrapper, and every wrapper carries one descriptor,
 * {@code "LegacyOp"}. The native op-timing tracker names a row after the descriptor the op declares, so every legacy
 * op of a plan used to land in one row called {@code LegacyOp}: a decode run that spends its time in a legacy
 * softmax-adjacent transform or reduce showed as one opaque line (op-timing/TRITON_*.csv: {@code LegacyOp}, 121 calls a
 * run) with no way to tell which op ran.
 *
 * <p>{@code DeclarableOp::execute} now takes a legacy wrapper's timing identity from the census one:
 * {@code <FAMILY>_<opNumber>_<Functor>} (graph/kernelspec/OpCoverageLedger.h {@code legacyOpTimingIdentity}), the
 * family, op number and functor spelling of loops/legacy_ops.h's own op lists that
 * {@code nativeCoverageIdentities} enumerates for the coverage census. That is also the spelling a platform helper's
 * legacy row carries ahead of its {@code _ENGINE_<X>} suffix, so one legacy op reads the same in the timing export and
 * in the census.
 *
 * <p>Each probe is one single-op graph, so nothing is fused or folded and the only legacy op the plan runs is the one
 * named. Its family and op number are read from the Java op through {@link LegacyOpIdentity#classify}, the
 * classification the plan compiler stamps on the slot, so the expected row is built from the same wire identity the
 * native side resolves the wrapper from; only the family spelling and the functor name are stated here.
 */
@Isolated("Toggles the process-wide native op-timing tracker singleton")
public class LegacyOpTimingNameTest {

    /** The one descriptor name every legacy wrapper declares (ops/declarable/impl/LegacyOp.cpp). */
    private static final String WRAPPER_DESCRIPTOR_NAME = "LegacyOp";

    private static final long ROWS = 4;
    private static final long COLS = 8;

    @FunctionalInterface
    private interface LegacyOpBuilder {
        BaseOp build(SameDiff sd, SDVariable input);
    }

    /** One legacy op under test: the op, the wire family its Java class classifies to, and its native spelling. */
    private static final class Probe {
        final String name;
        final int wireFamily;
        final String family;
        final String functor;
        final LegacyOpBuilder builder;

        Probe(String name, int wireFamily, String family, String functor, LegacyOpBuilder builder) {
            this.name = name;
            this.wireFamily = wireFamily;
            this.family = family;
            this.functor = functor;
            this.builder = builder;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /** A single-op graph over a [ROWS, COLS] FLOAT placeholder, and the legacy identity its op classifies to. */
    private static final class ProbeGraph {
        final Probe probe;
        final SameDiff sd = SameDiff.create();
        final String output;
        final LegacyOpIdentity.Identity identity;

        ProbeGraph(Probe probe) {
            this.probe = probe;
            SDVariable input = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
            BaseOp op = probe.builder.build(sd, input);
            this.output = op.outputVariable().name();
            this.identity = LegacyOpIdentity.classify(op);
        }

        /** The row the op's timing must be filed under: {@code <FAMILY>_<opNumber>_<Functor>}. */
        String expectedRow() {
            return probe.family + "_" + identity.legacyOpNum + "_" + probe.functor;
        }

        void run() {
            sd.output(Collections.singletonMap("x", Nd4j.ones(DataType.FLOAT, ROWS, COLS)), output);
        }
    }

    static Stream<Probe> probes() {
        return Stream.of(
                new Probe("TRANSFORM_STRICT exp", DynamicShapeSlot.LEGACY_TRANSFORM_STRICT, "TRANSFORM_STRICT", "Exp",
                        (sd, x) -> new Exp(sd, x)),
                new Probe("TRANSFORM_SAME abs", DynamicShapeSlot.LEGACY_TRANSFORM_SAME, "TRANSFORM_SAME", "Abs",
                        (sd, x) -> new Abs(sd, x)),
                new Probe("TRANSFORM_BOOL isNaN", DynamicShapeSlot.LEGACY_TRANSFORM_BOOL, "TRANSFORM_BOOL", "IsNan",
                        (sd, x) -> new IsNaN(sd, x)),
                new Probe("SCALAR add", DynamicShapeSlot.LEGACY_SCALAR, "SCALAR", "Add",
                        (sd, x) -> new ScalarAdd(sd, x, 2.0)),
                new Probe("REDUCE_SAME sum", DynamicShapeSlot.LEGACY_REDUCE_SAME, "REDUCE_SAME", "Sum",
                        (sd, x) -> new Sum(sd, x, false, new long[] {1})),
                new Probe("REDUCE_FLOAT mean", DynamicShapeSlot.LEGACY_REDUCE_FLOAT, "REDUCE_FLOAT", "Mean",
                        (sd, x) -> new Mean(sd, x, false, new long[] {1})));
    }

    private static boolean hasRow(List<HelperEngineTiming.Row> rows, String name) {
        for (HelperEngineTiming.Row row : rows)
            if (row.name.equals(name) && row.calls > 0) return true;
        return false;
    }

    /**
     * The op is filed under its own census-spelled row ({@code TRANSFORM_STRICT_<n>_Exp}, {@code SCALAR_<n>_Add},
     * {@code REDUCE_SAME_<n>_Sum}, ...) and no row is named after the wrapper's shared descriptor.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("probes")
    public void legacyOpIsTimedUnderItsFamilyOpNumberAndFunctor(Probe probe) {
        ProbeGraph graph = new ProbeGraph(probe);
        assertTrue(graph.identity.isLegacy(), probe + ": the op is not classified as a legacy op");
        assertEquals(probe.wireFamily, graph.identity.legacyOpType,
                probe + ": the Java op classifies to another legacy family than the one the row is expected under");

        List<HelperEngineTiming.Row> rows = HelperEngineTiming.capture(probe.name, graph::run);

        assertFalse(hasRow(rows, WRAPPER_DESCRIPTOR_NAME),
                probe + ": the legacy op is timed under the wrapper's shared descriptor name, which hides which op ran: "
                        + rows);
        assertTrue(hasRow(rows, graph.expectedRow()),
                probe + ": no op-timing row " + graph.expectedRow() + " was recorded: " + rows);
    }

    /**
     * Two different legacy ops of one plan run are two rows. Under the shared descriptor name they were one bucket
     * keyed by the one hash every wrapper declares, whatever op each slot ran.
     */
    @Test
    public void differentLegacyOpsAreSeparateTimingRows() {
        List<Probe> chosen = Stream.of("TRANSFORM_STRICT exp", "TRANSFORM_SAME abs", "REDUCE_SAME sum")
                .map(name -> probes().filter(probe -> probe.name.equals(name)).findFirst().get())
                .collect(Collectors.toList());
        List<ProbeGraph> graphs = new ArrayList<>();
        for (Probe probe : chosen) graphs.add(new ProbeGraph(probe));

        List<HelperEngineTiming.Row> rows = HelperEngineTiming.capture("separate-legacy-rows", () -> {
            for (ProbeGraph graph : graphs) graph.run();
        });

        assertFalse(hasRow(rows, WRAPPER_DESCRIPTOR_NAME), "legacy ops are timed under the wrapper's descriptor name: " + rows);
        for (ProbeGraph graph : graphs)
            assertTrue(hasRow(rows, graph.expectedRow()),
                    "no op-timing row " + graph.expectedRow() + " for " + graph.probe + ": " + rows);
    }
}
