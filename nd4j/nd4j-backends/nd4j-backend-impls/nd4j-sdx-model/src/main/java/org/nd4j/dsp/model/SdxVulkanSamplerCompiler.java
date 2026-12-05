/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Properties;

/**
 * Adds explicitly configured scalar decode sampler artifacts to an existing Vulkan
 * TargetCompiler. This is NOT another compiler: NativeOps invokes the production
 * Vulkan recorder, MLIR compiler and VulkanSpirvDiskCache v4 writer. No SPIR-V or
 * cache metadata is synthesized here. No native backend dependency is introduced.
 *
 * <p>Only the listed C-order [1,V] dtype/history/filter/mask/stop configurations
 * are generated. The upstream compiler still owns graph coverage. Qualification
 * uses a cold pipeline cache and the same explicit directory with JIT forbidden.</p>
 */
public final class SdxVulkanSamplerCompiler implements SdxModelCompiler.TargetCompiler {
    // v5: every sampler stage (sampling_penalties, typical_p_filter, xtc_filter,
    // token_sample) is recorded from the central KernelSpec dispatch; the decode
    // session binds one fixed-capacity INT64 history buffer padded with -1.
    private static final String ABI = "vulkan-sampler-recorder-v5";
    /**
     * Fixed prompt-history capacity of the decode-session penalty stage
     * (libnd4j kernelspec/TokenSamplerContract.h kDecodeSamplerHistoryCapacity).
     * The recorded stage modules cover every history length up to it.
     */
    public static final int MAX_SESSION_HISTORY = 1 << 20;
    /** vulkanDecodeTokenSamplerStep's fixed double-value ABI length. */
    private static final int SESSION_VALUE_COUNT = 10;
    private final SdxModelCompiler.TargetCompiler graphCompiler;
    private final List<Spec> specs;
    private final String configurationDigest;

    public SdxVulkanSamplerCompiler(SdxModelCompiler.TargetCompiler graphCompiler,
                                    Path configuration) throws IOException {
        this.graphCompiler = Objects.requireNonNull(graphCompiler, "graphCompiler");
        byte[] bytes = readConfiguration(configuration);
        this.configurationDigest = digest(bytes);
        this.specs = loadSpecs(bytes);
    }

    public static List<Spec> loadSpecs(Path configuration) throws IOException {
        return loadSpecs(readConfiguration(configuration));
    }

    private static byte[] readConfiguration(Path configuration) throws IOException {
        if (!Files.isRegularFile(configuration) || Files.size(configuration) > 1024 * 1024L)
            throw new IOException("Sampler configuration is missing or exceeds 1 MiB");
        return Files.readAllBytes(configuration);
    }

    private static List<Spec> loadSpecs(byte[] bytes) throws IOException {
        Properties properties = new Properties();
        try (InputStream input = new java.io.ByteArrayInputStream(bytes)) {
            properties.load(input);
        }
        int count = Integer.parseInt(properties.getProperty("count", "0"));
        if (count <= 0 || count > 1024) throw new IOException("Sampler count must be 1..1024");
        List<Spec> configured = new ArrayList<>();
        for (int i = 0; i < count; ++i) configured.add(Spec.parse(properties, "sampler." + i + "."));
        return Collections.unmodifiableList(configured);
    }

    @Override public String id() { return graphCompiler.id() + "+" + ABI; }
    @Override public String version() { return graphCompiler.version(); }
    @Override public boolean requiresIsolatedSourceSnapshot() {
        return graphCompiler.requiresIsolatedSourceSnapshot();
    }
    @Override public String cacheKeyMaterial(Path source, SdxTargetProfile target,
                                             SdxModelCompiler.CompileOptions options) throws IOException {
        requireVulkan(target);
        VulkanNativeOps ops = nativeOps();
        // The capabilities the generated SPIR-V actually bakes (normalized API band,
        // feature flags, limits), read from the generating device: the artifacts are
        // valid for exactly the devices whose caps reproduce them, and the bundle
        // .meta targetCaps plus the runtime compatibility check enforce that.
        String targetKey = liveTargetKey(ops);
        return graphCompiler.cacheKeyMaterial(source, target, options)
                + "\nsamplerAbi=" + ABI + "\nsamplerConfiguration=" + configurationDigest
                + "\nsamplerTarget=" + targetKey + "\nsamplerNativeBuild="
                + digest(ops.buildInfo().getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }
    @Override public Path compile(SdxModelCompiler.CompilationContext context) throws Exception {
        requireVulkan(context.target());
        Path artifacts = graphCompiler.compile(context);
        if (artifacts == null || !Files.isDirectory(artifacts))
            throw new IOException("Upstream Vulkan compiler must produce its graph artifact directory");
        // Sampler assets must not make an empty/stale upstream compiler output
        // appear valid. Reuse the framework's admission gate before decorating.
        SdxModelCompiler.validateVulkanDirectory(artifacts);
        // Prepared-artifact adapters may return caller-owned inputs. Never modify them.
        Path output = context.suggestedOutput().toAbsolutePath().normalize();
        if (!artifacts.toAbsolutePath().normalize().equals(output)) {
            copyArtifacts(artifacts, output);
        }
        generate(output, specs);
        qualify(output, specs);
        return output;
    }

    private static void requireVulkan(SdxTargetProfile target) throws IOException {
        if (target != SdxTargetProfile.ANDROID_ARM64_VULKAN)
            throw new IOException("Sampler recorder generation requires the Vulkan target");
    }

    private static void copyArtifacts(Path source, Path output) throws IOException {
        Files.createDirectories(output);
        try (java.util.stream.Stream<Path> paths = Files.walk(source)) {
            for (Path path : (Iterable<Path>) paths::iterator) {
                if (Files.isSymbolicLink(path)) throw new IOException("Symlink in Vulkan artifact: " + path);
                Path destination = output.resolve(source.relativize(path));
                if (Files.isDirectory(path)) Files.createDirectories(destination);
                else Files.copy(path, destination);
            }
        }
    }

    /** Generate sampler-only assets; not a complete model/provider artifact. */
    public static void generate(Path directory, List<Spec> specs) throws IOException {
        Objects.requireNonNull(specs, "specs");
        if (specs.isEmpty()) throw new IOException("No sampler configurations");
        Files.createDirectories(directory);
        VulkanNativeOps ops = nativeOps();
        boolean savedPreference = ops.vulkanGetBufferAddressPreference();
        try {
            for (Spec spec : specs) {
                ops.vulkanSetBufferAddressPreference(spec.physicalAddresses);
                // Retire lookup entries before each generation spec so even a previously
                // warm in-memory pipeline must export through the explicit bundle writer.
                ops.invalidateTritonCache();
                exercise(directory, spec, true);
            }
        } finally {
            ops.vulkanSetBufferAddressPreference(savedPreference);
        }
    }

    /** Cold precompiled-only execution. A missing artifact is fatal, even on a warm process. */
    public static void qualify(Path directory, List<Spec> specs) throws IOException {
        Objects.requireNonNull(specs, "specs");
        if (specs.isEmpty()) throw new IOException("No sampler configurations");
        VulkanNativeOps ops = nativeOps();
        boolean savedPreference = ops.vulkanGetBufferAddressPreference();
        try {
            for (Spec spec : specs) {
                ops.vulkanSetBufferAddressPreference(spec.physicalAddresses);
                ops.invalidateTritonCache();
                ops.resetVulkanPipelineCompileCount();
                exercise(directory, spec, false);
                // -1 = this binary has no MLIR/SPIR-V compiler at all (a precompiled-only
                // runtime), so nothing can have been lowered; any positive count is a JIT.
                if (ops.getVulkanSpirvCompileCount() > 0)
                    throw new IOException("Precompiled-only sampler invoked the MLIR/SPIR-V compiler");
                if (ops.getVulkanPipelineCompileCount() <= 0)
                    throw new IOException("Cold sampler qualification created no Vulkan pipelines");
            }
        } finally {
            ops.vulkanSetBufferAddressPreference(savedPreference);
        }
    }

    private static VulkanNativeOps nativeOps() throws IOException {
        // Initialize the selected backend before resolving its generated NativeOps implementation.
        Nd4j.getBackend();
        NativeOpsHolder holder = NativeOpsHolder.getInstance();
        if (!holder.isVulkanBackend())
            throw new IOException("Sampler generation/qualification needs the installed Vulkan backend, not "
                    + holder.getDeviceNativeOps().getClass().getName());
        VulkanNativeOps ops = holder.getVulkanNativeOps();
        // An empty target key means no live Vulkan device on this thread.
        liveTargetKey(ops);
        return ops;
    }

    private static String liveTargetKey(VulkanNativeOps ops) throws IOException {
        String targetKey = ops.vulkanTokenSamplerTargetKey(Nd4j.getAffinityManager().getDeviceForCurrentThread());
        if (targetKey == null || targetKey.isEmpty())
            throw new IOException("Sampler generation/qualification found no live Vulkan device for this thread");
        return targetKey;
    }

    private static void exercise(Path directory, Spec spec, boolean allowCompilation) throws IOException {
        VulkanNativeOps ops = nativeOps();
        if (spec.physicalAddresses && !ops.vulkanHasBufferDeviceAddress(
                Nd4j.getAffinityManager().getDeviceForCurrentThread()))
            throw new IOException("Configured physical addressing needs bufferDeviceAddress on this device");
        // Independent exact-output probe: one configured non-stop token is the
        // only candidate. No stochastic draw can pick a different column.
        int probe = spec.probeToken();
        double sentinel = spec.dtype == DataType.HALF ? -65504.0
                : spec.dtype == DataType.BFLOAT16 ? -Float.intBitsToFloat(0x7f7f0000)
                : Double.NEGATIVE_INFINITY;
        double[] values = new double[spec.vocab];
        Arrays.fill(values, sentinel);
        values[probe] = 10.0;
        long[] historyIds = new long[Math.max(1, spec.historyLength)];
        Arrays.fill(historyIds, 0L);
        try (INDArray logits = Nd4j.create(spec.dtype, new long[]{1, spec.vocab}, 'c');
             INDArray history = Nd4j.create(DataType.LONG, new long[]{1, historyIds.length}, 'c');
             BytePointer path = new BytePointer(directory.toAbsolutePath().normalize().toString())) {
            // Typed host fixture initialization, NOT castTo/assign/other eager ops:
            // those would compile unrelated shaders after the cold counters reset.
            logits.data().put(values);
            history.data().put(historyIds);
            if (spec.session) {
                Pointer sampler = ops.vulkanCreateDecodeTokenSampler(path, allowCompilation);
                check(ops, sampler != null && !sampler.isNull(), "create sampler");
                try {
                    long[] integers = spec.integers.clone();
                    // Exercise both suppression states using the SAME recorded params buffer.
                    // The probe is not a stop id; it survives either state.
                    for (int step = 0; step < 2; ++step) {
                        integers[2] = spec.integers[2] == Long.MAX_VALUE
                                ? spec.integers[2] : spec.integers[2] + step;
                        integers[4] = step == 0 ? 0 : spec.integers[3];
                        double[] knobs = spec.values.clone();
                        if (step > 0) {
                            // Change VALUES, never stage presence, while keeping the exact
                            // singleton reference. This must not invoke any new compiler.
                            for (int i : new int[]{0, 1, 2, 6, 7}) {
                                if (knobs[i] > 0 && ((i != 1 && i != 6) || knobs[i] < 1)) {
                                    double changed = knobs[i] * 0.9;
                                    if (changed > 0) knobs[i] = changed;
                                }
                            }
                        }
                        try (DoublePointer floats = new DoublePointer(knobs);
                             LongPointer ints = new LongPointer(integers)) {
                            // Optional history (null = none): the typed VulkanNativeOps overload resolves the
                            // wrapper to the sd::NDArray* the native sd::Pointer parameter expects.
                            long token = ops.vulkanDecodeTokenSamplerStep(sampler,
                                    logits.getOrCreateOpaqueNDArray(),
                                    spec.historyLength == 0 ? null : history.getOrCreateOpaqueNDArray(),
                                    floats, knobs.length, ints, integers.length, step);
                            check(ops, token == probe, "decode sampler exact token (expected " + probe + ", got " + token + ")");
                        }
                    }
                } finally {
                    ops.vulkanDeleteDecodeTokenSampler(sampler);
                }
            }
            if (spec.stages) {
                int[] bits = new int[(int) ((spec.vocab + 31L) / 32L)];
                Arrays.fill(bits, -1);
                if (spec.mask) {
                    int blocked = (probe + 1) % spec.vocab;
                    bits[blocked >>> 5] &= ~(1 << (blocked & 31));
                    // A strictly greater blocked logit proves mask binding, not just shape admission.
                    logits.data().put(blocked, 1000.0);
                }
                try (INDArray mask = Nd4j.create(DataType.INT, new long[]{bits.length}, 'c')) {
                    mask.data().put(bits);
                    // Stop tails change eager stage shapes; generate the open/closed variants
                    // that a configured minNewTokens policy will actually reach.
                    stageChain(ops, path, spec, logits, history, spec.mask ? mask : null, true, allowCompilation);
                    if (spec.integers[3] > 0 && spec.integers.length > 6)
                        stageChain(ops, path, spec, logits, history, spec.mask ? mask : null, false, allowCompilation);
                }
            }
        }
    }

    private static void stageChain(VulkanNativeOps ops, BytePointer path, Spec spec, INDArray logits,
                                   INDArray history, INDArray mask, boolean suppression,
                                   boolean allowCompilation) throws IOException {
        List<INDArray> owned = new ArrayList<>();
        INDArray input = logits;
        INDArray stageMask = mask;
        long[] tail = suppression && spec.integers[3] > 0 && spec.integers.length > 6
                ? Arrays.copyOfRange(spec.integers, 3, spec.integers.length) : new long[0];
        try {
            boolean stochastic = spec.integers[0] != 1;
            for (int stage = 1; stage <= 3; ++stage) {
                double[] args;
                INDArray stageHistory = history;
                if (!stochastic) continue;
                if (stage == 1) {
                    boolean penalties = spec.historyLength > 0 &&
                            (spec.values[3] != 1 || spec.values[4] != 0 || spec.values[5] != 0);
                    if (!penalties && spec.values[2] <= 0) continue;
                    if (!penalties) {
                        stageHistory = Nd4j.create(DataType.LONG, new long[]{1, 1}, 'c');
                        stageHistory.data().put(new long[]{-1});
                        owned.add(stageHistory);
                    }
                    args = new double[]{penalties ? spec.values[3] : 1,
                            penalties ? spec.values[4] : 0, penalties ? spec.values[5] : 0, spec.values[2]};
                } else if (stage == 2) {
                    if (!(spec.values[6] > 0 && spec.values[6] < 1)) continue;
                    args = new double[]{spec.values[6]};
                } else {
                    if (spec.values[7] <= 0) continue;
                    args = new double[]{spec.values[7], spec.values[8]};
                }
                INDArray filtered = Nd4j.create(spec.dtype, new long[]{1, spec.vocab}, 'c');
                owned.add(filtered);
                long[] base = stage == 3 ? new long[]{spec.integers[2]} : new long[0];
                executeStage(ops, path, stage, input, stageHistory, stageMask, filtered,
                        args, concat(base, tail), allowCompilation);
                input = filtered;
                stageMask = null;
                tail = new long[0];
            }
            INDArray token = Nd4j.create(DataType.LONG, new long[]{1}, 'c');
            owned.add(token);
            executeStage(ops, path, 0, input, null, stageMask, token,
                    new double[]{stochastic ? spec.values[0] : 0, stochastic ? spec.values[1] : 0},
                    concat(new long[]{stochastic ? spec.integers[1] : 0, spec.integers[2]}, tail), allowCompilation);
            check(ops, token.getLong(0) == spec.probeToken(), "eager sampler exact token");
        } finally {
            for (int i = owned.size() - 1; i >= 0; --i) owned.get(i).close();
        }
    }

    private static void executeStage(VulkanNativeOps ops, BytePointer path, int stage, INDArray input,
                                     INDArray history, INDArray mask, INDArray output, double[] tArgs,
                                     long[] iArgs, boolean allowCompilation) throws IOException {
        try (DoublePointer floats = new DoublePointer(tArgs); LongPointer ints = new LongPointer(iArgs)) {
            // history/mask are optional (null = absent); the typed VulkanNativeOps overload resolves
            // each wrapper to its sd::NDArray* (the wrapper address is NOT the array).
            boolean ok = ops.vulkanExecuteTokenSamplerStage(stage, input.getOrCreateOpaqueNDArray(),
                    history == null ? null : history.getOrCreateOpaqueNDArray(),
                    mask == null ? null : mask.getOrCreateOpaqueNDArray(), output.getOrCreateOpaqueNDArray(),
                    floats, tArgs.length, ints, iArgs.length, path, allowCompilation);
            check(ops, ok, "sampler stage " + stage);
        }
    }

    private static long[] concat(long[] base, long[] tail) {
        long[] combined = Arrays.copyOf(base, base.length + tail.length);
        System.arraycopy(tail, 0, combined, base.length, tail.length);
        return combined;
    }
    private static void check(VulkanNativeOps ops, boolean ok, String operation) throws IOException {
        if (!ok || ops.lastErrorCode() != 0) {
            String reason = ops.lastErrorMessage();
            ops.clearLastError();
            throw new IOException(operation + " failed: " + reason);
        }
    }
    private static String digest(byte[] bytes) {
        try {
            byte[] hash = MessageDigest.getInstance("SHA-256").digest(bytes);
            StringBuilder result = new StringBuilder();
            for (byte b : hash) result.append(String.format(java.util.Locale.ROOT, "%02x", b & 255));
            return result.toString();
        } catch (NoSuchAlgorithmException impossible) { throw new IllegalStateException(impossible); }
    }

    /** Explicit finite scalar [1,V] deployment contract; numeric knobs remain runtime parameters. */
    public static final class Spec {
        public final DataType dtype;
        public final int vocab, historyLength;
        public final boolean session, stages, mask, physicalAddresses;
        private final double[] values;
        private final long[] integers;

        public Spec(DataType dtype, int vocab, int historyLength, boolean session, boolean stages,
                    boolean mask, boolean physicalAddresses, double[] values, long[] integers) {
            this.dtype = Objects.requireNonNull(dtype, "dtype");
            this.vocab = vocab; this.historyLength = historyLength;
            this.session = session; this.stages = stages; this.mask = mask;
            this.physicalAddresses = physicalAddresses;
            this.values = values.clone(); this.integers = integers.clone();
            if (!(dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF || dtype == DataType.BFLOAT16)
                    || vocab < 2 || historyLength < 0 || (!session && !stages) || (mask && !stages)
                    || values.length != SESSION_VALUE_COUNT || integers.length < 6 || integers[5] != integers.length - 6
                    || (session && historyLength > MAX_SESSION_HISTORY)
                    || !(integers[0] == 1 || integers[0] == 2) || integers[1] < 0 || integers[2] <= 0
                    || integers[3] < 0 || integers[4] < 0 || historyLength > Integer.MAX_VALUE - 1
                    || integers[1] > Integer.MAX_VALUE || integers[3] > Integer.MAX_VALUE
                    || integers[4] > Integer.MAX_VALUE || values[3] <= 0
                    || values[1] < 0 || values[1] > 1 || values[2] < 0 || values[2] > 1
                    || values[6] < 0 || values[6] > 1 || values[7] < 0 || values[7] > 1
                    || values[8] < 0 || values[8] > 1)
                throw new IllegalArgumentException("Invalid configured scalar Vulkan sampler contract");
            for (double value : values) if (!Double.isFinite(value))
                throw new IllegalArgumentException("Sampler numeric configuration must be finite");
            probeToken();
        }
        private int probeToken() {
            if (integers[3] == 0) return 0;  // Stops without a floor never suppress the row.
            for (int token = 0; token < vocab; ++token) {
                boolean stopped = false;
                for (int i = 6; i < integers.length; ++i) if (integers[i] == token) stopped = true;
                if (!stopped) return token;
            }
            throw new IllegalArgumentException("Sampler qualification requires a non-stop candidate; all-stop policies are terminal");
        }
        private static boolean flag(Properties p, String key, boolean defaultValue) {
            String text = p.getProperty(key, Boolean.toString(defaultValue));
            if (!"true".equals(text) && !"false".equals(text))
                throw new IllegalArgumentException(key + " must be true or false");
            return Boolean.parseBoolean(text);
        }
        static Spec parse(Properties p, String prefix) {
            java.util.function.Function<String, String> required = key -> {
                String value = p.getProperty(prefix + key);
                if (value == null) throw new IllegalArgumentException("Missing " + prefix + key);
                return value;
            };
            String stopText = p.getProperty(prefix + "stopIds", "").trim();
            long[] stops = stopText.isEmpty() ? new long[0] : Arrays.stream(stopText.split(","))
                    .map(String::trim).mapToLong(Long::parseLong).toArray();
            long[] integers = concat(new long[]{Long.parseLong(p.getProperty(prefix + "strategy", "1")),
                    Long.parseLong(p.getProperty(prefix + "topK", "0")),
                    Long.parseLong(p.getProperty(prefix + "seed", "123")),
                    Long.parseLong(p.getProperty(prefix + "minNewTokens", "0")), 0, stops.length}, stops);
            String[] names = {"temperature", "topP", "minP", "repPenalty", "freqPenalty", "presPenalty",
                    "typicalP", "xtcProbability", "xtcThreshold", "lengthPenalty"};
            String[] defaults = {"0", "0", "0", "1", "0", "0", "1", "0", "0.1", "1"};
            double[] values = new double[10];
            for (int i = 0; i < 10; ++i) values[i] = Double.parseDouble(p.getProperty(prefix + names[i], defaults[i]));
            return new Spec(DataType.valueOf(required.apply("dtype")), Integer.parseInt(required.apply("vocab")),
                    Integer.parseInt(p.getProperty(prefix + "historyLength", "0")),
                    flag(p, prefix + "session", true), flag(p, prefix + "stages", false),
                    flag(p, prefix + "mask", false), flag(p, prefix + "physicalAddresses", false), values, integers);
        }
    }
}
