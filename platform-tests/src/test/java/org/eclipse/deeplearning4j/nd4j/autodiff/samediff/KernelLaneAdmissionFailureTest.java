package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.factory.Nd4j;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exercises the actual native GraphBackendResolver, not source-text assertions.
 * Backends are contract doubles: each selected lane fails emit/JIT/load/partition
 * at the compileSegment boundary. This proves the universal terminal boundary,
 * not real-driver fault injection or backend numerical qualification.
 */
public class KernelLaneAdmissionFailureTest {
    private static Path driver;
    private static String backend;

    @BeforeAll
    static void prepareNativeContractFixture() throws Exception {
        Path project = Paths.get("").toAbsolutePath();
        driver = project.resolve("src/test/resources/dsp/kernel_lane_admission_driver.py");
        String runtime = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        backend = runtime.contains("vulkan") ? "vulkan" : runtime.contains("cuda") ? "cuda" : "cpu";
        invoke("--prepare");
    }

    @ParameterizedTest
    @ValueSource(strings = {"TRITON", "NVRTC", "PTX", "VULKAN", "ONEDNN"})
    void admittedFailureIsTerminalAndPendingOrDeclinedIsNotFailure(String lane) throws Exception {
        String output = invoke("--lane", lane);
        assertTrue(output.contains("PASS lane=" + lane), output);
    }

    private static String invoke(String... args) throws IOException, InterruptedException {
        String[] command = new String[5 + args.length];
        command[0] = "python3";
        command[1] = driver.toString();
        command[2] = "--backend";
        command[3] = backend;
        command[4] = "--strict";
        System.arraycopy(args, 0, command, 5, args.length);
        Path log = Files.createTempFile("admission-invariant-", ".log");
        Process process = new ProcessBuilder(command).redirectErrorStream(true)
                .redirectOutput(log.toFile()).start();
        boolean finished = process.waitFor(180, TimeUnit.SECONDS);
        if (!finished) process.destroyForcibly();
        assertTrue(finished, "native admission fixture timed out");
        String output = new String(Files.readAllBytes(log), StandardCharsets.UTF_8);
        assertEquals(0, process.exitValue(), output);
        return output;
    }
}
