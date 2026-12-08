/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source-boundary regressions for the MLX lane's device class authority (ADR 0185 decision 5a), not a claim of MLX
 * runtime coverage: they read the lane's sources, so they run on every host.
 */
@Tag("source-lint")
@Isolated
class MlxDeviceClassSourceContractTest {

    private static String source(String name) throws Exception {
        return Files.readString(Path.of("..", "libnd4j", "include", "graph", "cpu", name));
    }

    /** {@code text} without its line comments, so a sentence that names an expression is not read as the expression. */
    private static String code(String text) {
        StringBuilder out = new StringBuilder();
        for (String line : text.split("\n", -1)) {
            int comment = line.indexOf("//");
            out.append(comment >= 0 ? line.substring(0, comment) : line).append('\n');
        }
        return out.toString();
    }

    /**
     * The class an MLX slot is admitted for is the class of its device profile. A profile that restricts neither
     * engine nor device ({@code DeviceProfile::unrestricted}, a host lane or an offline sample, which withholds
     * nothing) states no class: its {@code hostMemory} is false only because nothing set it, so it takes the class of
     * the process's MLX device, the class the lane's tables are built for. Reading {@code hostMemory} alone would
     * admit such a profile on a CPU-class process for the GPU class, which declines a loop longer than the unroll
     * bound whose body does not print as a device kernel (an integer division, for one) that the CPU class runs in
     * host stages.
     *
     * <p>One helper decides it, and both the admission ({@code MlxExprLane::bindTypes}) and the emission probe's
     * stream take the class from it.
     */
    @Test
    void aProfileThatNamesNoDeviceIsAdmittedForTheProcessClass() throws Exception {
        String lane = code(source("MlxKernelExprLane.cpp"));

        Matcher helper = Pattern.compile(
                "bool profileIsHostClass\\(const kernelspec::DeviceProfile& (\\w+)\\)\\s*\\{\\s*return ([^;]+);\\s*\\}")
                .matcher(lane);
        assertTrue(helper.find(), "the lane has no profileIsHostClass helper");
        String device = helper.group(1);
        assertEquals(device + ".unrestricted() ? mlxregion::processDeviceIsHost() : " + device + ".hostMemory",
                helper.group(2).trim().replaceAll("\\s+", " "),
                "an unrestricted profile takes the process's class, any other its own hostMemory");
        assertFalse(helper.find(), "the lane has more than one class helper");

        assertTrue(lane.contains("hostClass = profileIsHostClass(types.device);"),
                "bindTypes takes the admitted class from the helper");
        assertTrue(lane.contains("MLX's emission probe is retired: MlxExprLane may not declare probeEmission"),
                "the retired emission probe stays statically absent under ADR-0202 CWU-4.2");
        assertFalse(lane.contains("probe.slot.device.hostMemory"), "no probe reads hostMemory directly");

        // The field's own default is the process's class and bindTypes' assignment is the helper's: no statement
        // sets the class from a profile's hostMemory directly.
        Matcher assigned = Pattern.compile("\\bhostClass\\s*=(?!=)\\s*([^;]+);").matcher(lane);
        List<String> values = new ArrayList<>();
        while (assigned.find()) values.add(assigned.group(1).trim());
        assertEquals(List.of("mlxregion::processDeviceIsHost()", "profileIsHostClass(types.device)"), values,
                "every assignment of MlxExprLane::hostClass");
    }

    /** Whether {@code code} defines {@code signature} as a function that returns {@code expression}. */
    private static boolean answers(String code, String signature, String expression) {
        return Pattern.compile(Pattern.quote(signature) + "\\s*\\{\\s*return " + Pattern.quote(expression) + ";\\s*\\}")
                .matcher(code).find();
    }

    /**
     * MLX's default device is a process-global the lane never changes, and the lane reads it in one place. The
     * class, the ordinal and the default stream ({@code processDeviceIsHost}, {@code processDeviceOrdinal},
     * {@code processDefaultStream}) answer from that one read, made once and kept, so they always describe one
     * device; a second reader would disagree with them as soon as the global changed.
     */
    @Test
    void theMlxDefaultDeviceIsReadInOnePlace() throws Exception {
        List<Path> laneFiles;
        try (Stream<Path> files = Files.list(Path.of("..", "libnd4j", "include", "graph", "cpu"))) {
            laneFiles = files.filter(file -> file.getFileName().toString().startsWith("Mlx")).sorted()
                    .collect(Collectors.toList());
        }
        assertTrue(laneFiles.size() >= 3, "the MLX lane's sources were not found: " + laneFiles);

        Pattern call = Pattern.compile("\\bdefault_device\\s*\\(");
        Map<String, Integer> readers = new TreeMap<>();
        for (Path file : laneFiles) {
            Matcher calls = call.matcher(code(Files.readString(file)));
            int count = 0;
            while (calls.find()) count++;
            if (count > 0) readers.put(file.getFileName().toString(), count);
        }
        assertEquals(Map.of("MlxKernelRegion.cpp", 1), readers,
                "the files of the MLX lane that call mx::default_device()");

        String region = code(source("MlxKernelRegion.cpp"));
        assertTrue(Pattern.compile("static const mx::Device \\w+ = mx::default_device\\(\\);").matcher(region).find(),
                "the one read is made once, on first use, and kept");
        assertTrue(answers(region, "bool processDeviceIsHost()", "processDevice().type == mx::Device::cpu"),
                "the class answers from the one read");
        assertTrue(answers(region, "int processDeviceOrdinal()", "processDevice().index"),
                "the ordinal answers from the one read");
        assertTrue(answers(region, "mx::Stream processDefaultStream()", "mx::default_stream(processDevice())"),
                "the default stream answers from the one read");

        assertTrue(code(source("MlxGraphBackend.cpp")).contains("int ordinal = mlxregion::processDeviceOrdinal();"),
                "the backend's current-device ordinal comes from the one read");
        assertTrue(code(source("MlxKernelExprLane.cpp")).contains(
                "MLX's emission probe is retired: MlxExprLane may not declare probeEmission"),
                "no emission probe remains to open a second default stream");
    }
}
