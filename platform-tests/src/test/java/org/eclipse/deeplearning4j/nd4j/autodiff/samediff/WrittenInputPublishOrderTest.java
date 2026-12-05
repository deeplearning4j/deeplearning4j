/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0141 "Written inputs land before outputs", witnessed without the lanes' hardware: the catalog's
 * {@code publish_order} section renders, for {@code kernelspec::wholeSpacePublishOrder} (WrittenInputPublishOrder.h, the
 * one function MlxGraphBackend's copy-back and StableHloGraphLowering's module results / TpuEagerExecutor's downloads take
 * their order from) and for every registered whole-space lane under its own registered traits, the order an aliased
 * gated_delta_rule stateIn / stateOut pair lands in and the value it leaves, at commit flag 0 and 1:
 * {@code PUBLISH_ORDER <lane> flag=<0|1> order=<first>,<second> final=<F|L> native=F verdict=<MATCH|MISMATCH>}.
 *
 * <p>Pinned here:
 * <ul>
 *   <li>the function under the trait lands the written input first and leaves native's F at both flags;</li>
 *   <li>the function without it is the counterexample: outputs first leaves L at flag 0;</li>
 *   <li>a lane that declares the trait (MLX, and StableHLO where the artifact registers it) lands stateOut LAST at both
 *       flags; the MLX lane is required on an artifact whose catalog carries it.</li>
 * </ul>
 * And, across slots ({@code PUBLISH_ORDER_CROSS_SLOT <lane> order=.. final=F|L native=F verdict=..}: a view of an input
 * in an earlier slot, a later slot writing that input in place):
 * <ul>
 *   <li>the function by last writer lands the earlier view first and leaves native's F, under either trait value;</li>
 *   <li>the kind-global order with the trait is the counterexample: written inputs first leaves the view's stale L;</li>
 *   <li>every registered whole-space lane lands by last writer and leaves F.</li>
 * </ul>
 * Runs on every artifact (nd4j-native here: the MLX lane is compiled in, HAVE_MLX).
 */
class WrittenInputPublishOrderTest {

    private static final String[] TRAIT_LANES = {"mlx", "stablehlo"};

    @Test
    void aliasedStateOutLandsLastUnderTheTrait() {
        Map<String, String> lines = new HashMap<>();
        for (String line : KernelSpecContract.catalogSectionReport("publish_order").split("\n")) {
            if (!line.startsWith("PUBLISH_ORDER ")) continue;
            String[] fields = line.split(" ");
            lines.put(fields[1] + " " + fields[2], line);
        }
        for (String flag : new String[]{"flag=0", "flag=1"}) {
            String first = lines.get("function:first " + flag);
            assertNotNull(first, "no PUBLISH_ORDER line for the function with the trait at " + flag);
            assertTrue(first.contains("order=WRITTEN_INPUT,OUTPUT") && first.contains("verdict=MATCH"), first);
        }
        String lastAtZero = lines.get("function:last flag=0");
        assertNotNull(lastAtZero, "no PUBLISH_ORDER line for the function without the trait at flag 0");
        assertTrue(lastAtZero.contains("order=OUTPUT,WRITTEN_INPUT") && lastAtZero.contains("final=L")
                && lastAtZero.contains("verdict=MISMATCH"), "outputs first must be the flag-0 counterexample: " + lastAtZero);

        if (LaneUnderTest.MLX.available()) {
            assertNotNull(lines.get("mlx flag=0"), "the MLX lane is available but renders no PUBLISH_ORDER line");
        }
        int witnessed = 0;
        for (String lane : TRAIT_LANES) {
            for (String flag : new String[]{"flag=0", "flag=1"}) {
                String line = lines.get(lane + " " + flag);
                if (line == null) continue;
                ++witnessed;
                assertTrue(line.contains("order=WRITTEN_INPUT,OUTPUT"), lane + " must land the written input first: " + line);
                assertTrue(line.contains("final=F") && line.contains("verdict=MATCH"),
                        lane + " must leave native's final state in an aliased stateIn / stateOut: " + line);
            }
        }
        if (LaneUnderTest.MLX.available()) assertTrue(witnessed >= 2, "the MLX lane's two flags were not witnessed");
        assertEquals(0, witnessed % 2, "a trait lane rendered one flag only");
    }

    @Test
    void crossSlotViewOfAWrittenInputLandsByLastWriter() {
        Map<String, String> lines = new HashMap<>();
        for (String line : KernelSpecContract.catalogSectionReport("publish_order").split("\n")) {
            if (!line.startsWith("PUBLISH_ORDER_CROSS_SLOT ")) continue;
            lines.put(line.split(" ")[1], line);
        }
        for (String byWriter : new String[]{"function:writer:first", "function:writer:last"}) {
            String line = lines.get(byWriter);
            assertNotNull(line, "no PUBLISH_ORDER_CROSS_SLOT line for " + byWriter);
            assertTrue(line.contains("order=OUTPUT,WRITTEN_INPUT") && line.contains("final=F")
                    && line.contains("verdict=MATCH"),
                    "by last writer the earlier view lands before the later write, whatever the trait: " + line);
        }
        String byKind = lines.get("function:kind:first");
        assertNotNull(byKind, "no PUBLISH_ORDER_CROSS_SLOT line for the kind-global order");
        assertTrue(byKind.contains("order=WRITTEN_INPUT,OUTPUT") && byKind.contains("final=L")
                && byKind.contains("verdict=MISMATCH"),
                "written inputs first by kind must be the cross-slot counterexample: " + byKind);

        if (LaneUnderTest.MLX.available()) {
            assertNotNull(lines.get("mlx"), "the MLX lane is available but renders no PUBLISH_ORDER_CROSS_SLOT line");
        }
        for (Map.Entry<String, String> entry : lines.entrySet()) {
            if (entry.getKey().startsWith("function:")) continue;
            assertTrue(entry.getValue().contains("final=F") && entry.getValue().contains("verdict=MATCH"),
                    entry.getKey() + " must land a view of an input before a later write of it: " + entry.getValue());
        }
    }
}
