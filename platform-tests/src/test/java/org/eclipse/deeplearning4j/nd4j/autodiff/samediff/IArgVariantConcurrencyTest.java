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
 * Resolves iArg variants (ADR-0184, IArgVariants.h) against the backend's real KernelSpec catalog from eight threads,
 * in a native fixture linked to the backend library (no new JNI surface): every (row, selector) interns one row that
 * all threads receive, distinct keys are distinct rows, a call that names no variant resolves to none, and a variant
 * the family builds malformed (or whose build throws) fails every resolution with one message naming the row, the
 * selector and the defect. Each phase runs in its own process, so its first resolutions race from an empty table.
 * Behaviour of the resolved rows is covered by BlockDecodeKernelSpecLaneParityTest and ActivationMulRowParityTest.
 */
public class IArgVariantConcurrencyTest {
    private static final long PREPARE_TIMEOUT_SECONDS = 600;
    private static final long PHASE_TIMEOUT_SECONDS = 180;

    private static Path driver;
    private static String backend;

    @BeforeAll
    static void prepareNativeFixture() throws Exception {
        Path project = Paths.get("").toAbsolutePath();
        driver = project.resolve("src/test/resources/dsp/iarg_variant_concurrency_driver.py");
        String runtime = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        backend = runtime.contains("vulkan") ? "vulkan" : runtime.contains("cuda") ? "cuda" : "cpu";
        invoke(PREPARE_TIMEOUT_SECONDS, "--prepare");
    }

    @ParameterizedTest
    @ValueSource(strings = {"catalog", "malformed", "declarations"})
    void iArgVariantResolution(String phase) throws Exception {
        String output = invoke(PHASE_TIMEOUT_SECONDS, "--phase", phase);
        assertTrue(output.contains("PASS iarg-variant-concurrency phase=" + phase), output);
    }

    private static String invoke(long timeoutSeconds, String... args) throws IOException, InterruptedException {
        String[] command = new String[4 + args.length];
        command[0] = "python3";
        command[1] = driver.toString();
        command[2] = "--backend";
        command[3] = backend;
        System.arraycopy(args, 0, command, 4, args.length);
        Path log = Files.createTempFile("iarg-variant-concurrency-", ".log");
        try {
            Process process = new ProcessBuilder(command).redirectErrorStream(true)
                    .redirectOutput(log.toFile()).start();
            boolean finished = process.waitFor(timeoutSeconds, TimeUnit.SECONDS);
            if (!finished) process.destroyForcibly();
            String output = new String(Files.readAllBytes(log), StandardCharsets.UTF_8);
            assertTrue(finished, "iArg variant fixture timed out: " + output);
            assertEquals(0, process.exitValue(), output);
            return output;
        } finally {
            Files.deleteIfExists(log);
        }
    }
}
