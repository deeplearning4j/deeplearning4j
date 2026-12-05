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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.OptionalDouble;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Reads the contraction facts the native catalog inventory states ({@code libnd4j/include/graph/kernelspec/ContractionUlpBounds.h},
 * ADR-0184 decision 5). Who orders each K fold comes from registrations, never from a per-engine table:
 * {@code ENGINE_CONTRACTION_ORDER <laneEngine> <FRAMEWORK|TARGET|VENDOR>} for every registered lane and
 * {@code NATIVE_CONTRACTION_ORDER <dtype> <FRAMEWORK|TARGET|VENDOR>} for every dtype, native's own GEMM order read
 * live. Two results owe each other their bits only when both orders are FRAMEWORK ({@link #oweBits}). Every other
 * pair is held to the residual its registrant declares on the running artifact
 * ({@code CONTRACTION_ULP_RESIDUAL <registrant> <dtype> <figure|UNMEASURED> <source>}, {@link #residualUlp}), capped
 * by the worst-case envelope {@code CONTRACTION_ULP_CEILING} states at the corpus K and recomputed at the call's own K
 * ({@link MatmulContractionBound}); an UNMEASURED registrant is held to the envelope alone ({@link #boundUlp}).
 *
 * <p>{@code CONTRACTION_HELPER_ENGINE <deviceProfileEngine> <engine>} carries the spelling of an eager vendor (the
 * string a {@link KernelCatalogComparison.DelegationCatalogRow} carries), read by {@link #helperEngine}.
 */
public final class ContractionUlp {
    private ContractionUlp() {
    }

    private static final Pattern ENGINE_ORDER =
            Pattern.compile("^ENGINE_CONTRACTION_ORDER (\\S+) (FRAMEWORK|TARGET|VENDOR)$", Pattern.MULTILINE);
    private static final Pattern NATIVE_ORDER =
            Pattern.compile("^NATIVE_CONTRACTION_ORDER (\\S+) (FRAMEWORK|TARGET|VENDOR)$", Pattern.MULTILINE);
    private static final Pattern CEILING =
            Pattern.compile("^CONTRACTION_ULP_CEILING (\\S+) (\\d+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern HELPER_ENGINE =
            Pattern.compile("^CONTRACTION_HELPER_ENGINE (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern HELPER_ENGINE_LANE =
            Pattern.compile("^HELPER_ENGINE_LANE (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern RESIDUAL =
            Pattern.compile("^CONTRACTION_ULP_RESIDUAL (\\S+) (\\S+) (\\S+) (.+)$", Pattern.MULTILINE);
    private static final String UNMEASURED = "UNMEASURED";

    // ---- the report ----------------------------------------------------------------------------------

    /** The live catalog inventory every declared fact is read from. */
    public static String inventoryReport() {
        String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        if (inventory == null || inventory.isEmpty() || inventory.startsWith("CATALOG_INVENTORY_ERROR")) {
            fail("kernelSpecCatalogInventoryReport() returned nothing usable: " + inventory);
        }
        return inventory;
    }

    /** A floating dtype the contraction envelope is stated for (ContractionUlpBounds.h contractionOutputTypes()). */
    public static boolean hasDeclaredDtype(DataType dtype) {
        return dtype == DataType.HALF || dtype == DataType.BFLOAT16 || dtype == DataType.FLOAT
                || dtype == DataType.DOUBLE;
    }

    /**
     * The output dtype's unit in the last place at magnitude 1 (its machine epsilon: 2^-52 DOUBLE, 2^-23 FLOAT,
     * 2^-10 HALF, 2^-7 BFLOAT16): the unit a declared figure is stated in
     * (ContractionUlpBounds.h contractionUlpUnit()). Twice {@link MatmulContractionBound#unitRoundoff}.
     */
    public static double unit(DataType dtype) {
        if (!hasDeclaredDtype(dtype)) {
            throw new IllegalArgumentException("a contraction ULP is declared for HALF, BFLOAT16, FLOAT and DOUBLE, "
                    + "not " + dtype);
        }
        return 2.0 * MatmulContractionBound.unitRoundoff(dtype);
    }

    /** Who orders a contraction's K fold, as the native inventory reports it (ContractionUlpBounds.h ContractionOrder). */
    public enum Order { FRAMEWORK, TARGET, VENDOR }

    /** The order of the lane registered as {@code engine}; FAILS when the inventory carries no line for it. */
    public static Order laneOrder(String engine, String report) {
        final Matcher m = ENGINE_ORDER.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(engine)) return Order.valueOf(m.group(2));
        }
        throw new AssertionError("the catalog inventory carries no ENGINE_CONTRACTION_ORDER line for the lane '" + engine
                + "' (KernelSpecConsistency.cpp prints one per registered lane, from its own tensor table)");
    }

    /** The order of native's own GEMM for an output of {@code type}; FAILS when the inventory carries no line for it. */
    public static Order nativeOrder(DataType type, String report) {
        final Matcher m = NATIVE_ORDER.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(type.name())) return Order.valueOf(m.group(2));
        }
        throw new AssertionError("the catalog inventory carries no NATIVE_CONTRACTION_ORDER line for " + type);
    }

    /** Whether two folds owe each other their bits: only when both are the framework's own. */
    public static boolean oweBits(Order left, Order right) {
        return left == Order.FRAMEWORK && right == Order.FRAMEWORK;
    }

    /**
     * The table's engine for an eager vendor named by its {@code DeviceProfile::engine} string ({@code oneDNN},
     * {@code acl}, {@code cudnn_delegation_eager}, ...), or {@code null} when {@code report} carries no alias for
     * it. The aliases are declared natively; this reader keeps no vendor table of its own.
     */
    public static String helperEngine(String deviceProfileEngine, String report) {
        Matcher m = HELPER_ENGINE.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(deviceProfileEngine)) return m.group(2);
        }
        return null;
    }

    /**
     * The order of the engine a comparison names: a registered lane's own {@code ENGINE_CONTRACTION_ORDER}; for a
     * helper engine whose helpers execute a lane eagerly ({@code HELPER_ENGINE_LANE <helperEngine> <lane>}, the
     * relation its helpers registered: the MLIR helpers run the CPU-MLIR lane), that lane's order; or
     * {@link Order#VENDOR} for an eager vendor helper's engine (the target of a {@code CONTRACTION_HELPER_ENGINE}
     * line). FAILS when the report states none of them for {@code engine}.
     */
    public static Order engineOrder(String engine, String report) {
        final Matcher lane = ENGINE_ORDER.matcher(report);
        while (lane.find()) {
            if (lane.group(1).equals(engine)) return Order.valueOf(lane.group(2));
        }
        final Matcher laneBacked = HELPER_ENGINE_LANE.matcher(report);
        while (laneBacked.find()) {
            if (laneBacked.group(1).equals(engine)) return laneOrder(laneBacked.group(2), report);
        }
        final Matcher helper = HELPER_ENGINE.matcher(report);
        while (helper.find()) {
            if (helper.group(2).equals(engine)) return Order.VENDOR;
        }
        throw new AssertionError("the catalog inventory states no contraction order for '" + engine
                + "': neither an ENGINE_CONTRACTION_ORDER lane, a HELPER_ENGINE_LANE lane-backed helper engine, nor a "
                + "CONTRACTION_HELPER_ENGINE vendor helper engine");
    }

    /** Every eager vendor ({@code DeviceProfile::engine} spelling) the report aliases to the helper engine {@code engine}. */
    public static List<String> helperVendors(String engine, String report) {
        final List<String> vendors = new ArrayList<>();
        final Matcher m = HELPER_ENGINE.matcher(report);
        while (m.find()) {
            if (m.group(2).equals(engine) && !vendors.contains(m.group(1))) vendors.add(m.group(1));
        }
        return vendors;
    }

    /**
     * Who orders the fold a contraction measured on {@code engine} comes from, the key a residual is declared under
     * (ADR-0184 decision 5, user ruling 2026-11-19): a registered lane's own name; for a lane-backed helper engine
     * ({@code HELPER_ENGINE_LANE}), its lane; for an eager vendor helper engine, the one vendor aliased to it. Returns
     * {@code null} when several vendors share the helper engine (the CUDA helper engine stands for cuDNN and
     * cuSOLVER): one figure is never attributed to two vendors. FAILS when the report states nothing for {@code engine}.
     */
    public static String registrant(String engine, String report) {
        final Matcher lane = ENGINE_ORDER.matcher(report);
        while (lane.find()) {
            if (lane.group(1).equals(engine)) return engine;
        }
        final Matcher laneBacked = HELPER_ENGINE_LANE.matcher(report);
        while (laneBacked.find()) {
            if (laneBacked.group(1).equals(engine)) return laneBacked.group(2);
        }
        final List<String> vendors = helperVendors(engine, report);
        if (vendors.size() == 1) return vendors.get(0);
        if (vendors.size() > 1) return null;
        throw new AssertionError("the catalog inventory names no registrant for '" + engine + "': neither an "
                + "ENGINE_CONTRACTION_ORDER lane, a HELPER_ENGINE_LANE lane-backed helper engine, nor a "
                + "CONTRACTION_HELPER_ENGINE vendor helper engine");
    }

    /**
     * The residual {@code registrant} declares for its contraction at {@code dtype} on the running artifact
     * ({@code CONTRACTION_ULP_RESIDUAL}; ContractionUlpBounds.h contractionResidualUlp): the measured figure, or empty
     * where the row is UNMEASURED. FAILS when the inventory carries no row for the key: every registrant declares one.
     */
    public static OptionalDouble residualUlp(String registrant, DataType dtype, String report) {
        final Matcher m = RESIDUAL.matcher(report);
        while (m.find()) {
            if (!m.group(1).equals(registrant) || !m.group(2).equals(dtype.name())) continue;
            return UNMEASURED.equals(m.group(3)) ? OptionalDouble.empty()
                    : OptionalDouble.of(Double.parseDouble(m.group(3)));
        }
        throw new AssertionError("the catalog inventory carries no CONTRACTION_ULP_RESIDUAL line for '" + registrant
                + "' at " + dtype + " (impl/ContractTemplates.cpp declares one per registrant and dtype, MEASURED or "
                + "UNMEASURED)");
    }

    /**
     * The bound a comparison of {@code registrant}'s contraction against native's is held to, in the unit a declared
     * figure is stated in: the declared residual capped by {@code ceiling} (the worst-case envelope at the call's own
     * K), or {@code ceiling} alone where the row is UNMEASURED (ContractionUlpBounds.h contractionBoundUlp).
     */
    public static double boundUlp(String registrant, DataType dtype, double ceiling, String report) {
        final OptionalDouble declared = residualUlp(registrant, dtype, report);
        return declared.isPresent() ? Math.min(declared.getAsDouble(), ceiling) : ceiling;
    }

    /** The K at which the report states the worst-case ceiling of {@code dtype} (the measurement corpus's largest). */
    public static long ceilingK(DataType dtype, String report) {
        Matcher m = CEILING.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(dtype.name())) return Long.parseLong(m.group(2));
        }
        throw new AssertionError("the catalog inventory carries no CONTRACTION_ULP_CEILING line for " + dtype
                + ": the native library predates the contraction envelope (ContractionUlpBounds.h)");
    }

    /**
     * The worst-case reassociation envelope {@code (2 gamma_K + 4 u) / unit} of {@code dtype}, in the unit a
     * declared figure is stated in, at {@link #ceilingK}: the number no declaration may exceed.
     */
    public static double ceilingUlp(DataType dtype, String report) {
        Matcher m = CEILING.matcher(report);
        while (m.find()) {
            if (m.group(1).equals(dtype.name())) return Double.parseDouble(m.group(3));
        }
        throw new AssertionError("the catalog inventory carries no CONTRACTION_ULP_CEILING line for " + dtype
                + ": the native library predates the contraction envelope (ContractionUlpBounds.h)");
    }
}
