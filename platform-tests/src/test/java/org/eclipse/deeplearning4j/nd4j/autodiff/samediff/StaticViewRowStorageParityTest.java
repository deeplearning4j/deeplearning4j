/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity of the contraction rows whose operand and result presentation resolves through the
 * vendor lanes' central {@code VIEW/RESHAPE/1}, {@code VIEW/PERMUTE/1} and
 * {@code VIEW/BROADCAST/1} regions ({@code RowDispatchTemplates.h}'s
 * {@code admitWholeMatmulPresentation} and {@code wholeMatmulInput}).
 *
 * <p>The OpenVINO lane and the oneDNN Graph lane publish those regions through
 * {@code staticViewRegionMapping} with the element types of their one vendor storage table
 * ({@code openVinoStorageElements()}; {@code oneDnnGraphStorage}). A contraction over a stored
 * type that table spells is presented by the vendor's own Reshape / Transpose / Broadcast; any
 * other type takes the indexed OFFSET / TAKE presentation. Both presentations must produce the
 * helpers-off native result, so the sweep names every numeric storage type: the cells a lane takes
 * become cases, the cells it declines run native and are not cases.
 *
 * <p>Every case is a {@link KernelSpecLaneRowParityTest#laneRowParity} run ({@link
 * KernelSpecLaneRowParityTest#primitiveConformanceCases}): the same Case construction, lane forcing,
 * admission audit and oracle comparison as the complete row matrix. A lane the build does not
 * provide resolves to that method's own named skip.
 */
class StaticViewRowStorageParityTest {

    /** The MATMUL-category rows that present their operands through the static view regions. */
    private static final List<String> PRESENTING_ROWS = Arrays.asList("matmul", "batched_gemm", "xw_plus_b");

    /** Every numeric storage type the contraction rows declare (BOOL is not a contraction operand). */
    private static final Set<DataType> PRESENTED_STORAGES = new HashSet<>(Arrays.asList(
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64));

    static Stream<Object[]> presentationCases() {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        for (String row : PRESENTING_ROWS) rowDtypes.put(row, PRESENTED_STORAGES);
        Set<LaneUnderTest> lanes = new TreeSet<>(Arrays.asList(LaneUnderTest.OPENVINO, LaneUnderTest.ONEDNN_GRAPH));
        List<Object[]> cases = KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, lanes)
                .collect(Collectors.toCollection(ArrayList::new));
        // A build whose census names neither vendor lane has nothing to prove here; a
        // parameterized test with no invocation would fail instead of skipping.
        if (cases.isEmpty())
            cases.add(new Object[] {"no OPENVINO / ONEDNN_GRAPH cell for " + PRESENTING_ROWS, (Runnable) () ->
                    assumeTrue(false, "this build's census holds no vendor-lane cell for " + PRESENTING_ROWS)});
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("presentationCases")
    @Tag("fast")
    void presentationRowMatchesNative(String label, Runnable parity) {
        parity.run();
    }
}
