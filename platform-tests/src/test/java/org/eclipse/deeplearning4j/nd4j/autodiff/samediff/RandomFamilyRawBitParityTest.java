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
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bytedeco.javacpp.indexer.HalfIndexer;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.PhiloxReference;
import org.eclipse.deeplearning4j.nd4j.linalg.rng.CounterSamplingMirror;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HalfPrecisionRounding;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.api.ops.random.impl.DropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOutInverted;
import org.nd4j.linalg.api.ops.random.impl.ProbablisticMerge;
import org.nd4j.linalg.api.ops.random.impl.CustomAlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.random.compat.RandomStandardNormal;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.api.ops.random.custom.RandomBernoulli;
import org.nd4j.linalg.api.ops.random.custom.RandomGamma;
import org.nd4j.linalg.api.ops.random.custom.RandomPoisson;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.math.BigDecimal;
import java.math.MathContext;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit parity / determinism gate for the RANDOM-FAMILY batch: {@code distribution_uniform},
 * {@code distribution_gaussian}, {@code distribution_bernoulli}, {@code distribution_truncated},
 * {@code distribution_binomial}, {@code distribution_gamma}, {@code distribution_poisson} and
 * {@code token_sample}, plus the modern {@code randomuniform}/{@code random_normal}/
 * {@code random_bernoulli} declarable-op family.
 *
 * <p>Current gates also include independent Philox/storage-rounding oracles at large odd sizes,
 * same-dtype native RandomOp sampler references, and same-plan reseed/replay. Every execution
 * must audit the actual RNG slot as compiled by its selected backend and not native-handled;
 * plan membership alone is not compiled-lane support. Missing compiler/dtype support is a
 * production gap, not a successful parity case. On Vulkan,
 * eager and replay share a compiler and are NOT independent mathematical oracles; the Java
 * Philox oracle and recorded native vectors are required alongside the eager comparison.
 *
 * <p>RNG programs derive from the shared KernelSpec contract (ADR-0126/ADR-0141).
 * Native supply, compiled neighboring operations, and log messages do not establish that
 * an RNG program compiled. Each single-op graph below requires exactly one matching audit
 * entry with {@code wasCompiled=true}, {@code isNativeHandled=false}, and a segment owner
 * matching the audit's {@code compiledByBackend}. Capability gaps must fail honestly.
 *
 * <h2>Oracle</h2>
 * Golden raw-bit vectors below were computed by an independent Python re-implementation of:
 * <ul>
 *   <li>{@code RandomGenerator::philoxBlock} (RandomGenerator.h:376-397) — same multipliers
 *       (0xD2511F53, 0xCD9E8D57), same Weyl deltas (0x9E3779B9, 0xBB67AE85) added to the key's
 *       two local copies before every round but the first, same 10-round word wiring.</li>
 *   <li>{@code RandomGenerator::relativeT<float>}/{@code <double>} (RandomGenerator.h:108-123)
 *       and the ranged overload (RandomGenerator.h:211-216).</li>
 *   <li>{@code UniformDistribution::op} / {@code BernoulliDistribution::op} (random_ops.h:89-121).</li>
 *   <li>{@code GaussianDistribution} / {@code TruncatedNormalDistribution::sample()}
 *       (special_random_ops.h, the paired-radius Box-Muller construction shared verbatim by
 *       CPU/CUDA/Vulkan per that file's own doc comment).</li>
 * </ul>
 * Seed-to-state derivation is confirmed identical across all three Java bindings
 * ({@code CpuNativeRandom}/{@code CudaNativeRandom}/{@code VulkanNativeRandom}.setSeed, all three
 * calling {@code nativeOps.setRandomGeneratorStates(ptr, seed, seed ^ 0xdeadbeefL)}):
 * {@code rootState = seed}, {@code nodeState = seed ^ 0xdeadbeefL}. The same seed therefore
 * produces bit-identical draws on every backend, which is why this one test class (run three
 * times, once per {@code -Dbackend.artifactId}) is a sound bit-exact gate without any
 * cross-process state sharing.
 *
 * <p><b>Precision scope, stated honestly rather than silently narrowed:</b>
 * <ul>
 *   <li>{@code distribution_uniform} / {@code distribution_bernoulli}: bit-exact golden for BOTH
 *       FLOAT and DOUBLE. Neither row has a transcendental function — {@code relativeT}'s bit
 *       trick and the final affine scale are exact/correctly-rounded IEEE-754 operations with no
 *       library-dependent rounding, so a from-scratch Python re-implementation is a legitimate
 *       bit-exact oracle for both widths.</li>
 *   <li>{@code distribution_binomial}: bit-exact golden for BOTH FLOAT and DOUBLE, same reasoning
 *       as uniform/bernoulli -- the per-trial draw is a plain {@code relativeT<T>(idx) < trialProb}
 *       comparison (special_random_ops.h's {@code BinomialDistribution::specialOp}, opNumber 8,
 *       the {@code y == z} / scalar-probability path {@code sd.random().binomial(trials, p, ...)}
 *       actually takes), no transcendental function anywhere in the formula. The FLOAT oracle
 *       rounds {@code p} to float32 once before comparing, matching {@code T trialProb = prob}'s
 *       narrowing in the native extraArguments array exactly.</li>
 *   <li>{@code distribution_gaussian} / {@code distribution_truncated}: bit-exact golden for
 *       DOUBLE only (computed via Python's {@code math} module, which on Linux is backed by the
 *       same glibc {@code libm} entry points the native {@code double} instantiation calls, so
 *       {@code sqrt}/{@code log}/{@code cos}/{@code sin} are expected to agree to the bit).
 *       FLOAT/HALF/BFLOAT16 compare raw bits against a direct native sampler of that same dtype,
 *       never a double-computed or FLOAT-narrowed oracle. Native storage and intermediate
 *       rounding remain part of the contract.</li>
 *   <li>{@code distribution_truncated}'s redraw-exhaustion path ({@code kMaxRedraws} = 32,
 *       special_random_ops.h) is NOT separately exercised, by explicit choice rather than
 *       oversight: a draw lands outside +-2 sigma with probability ~0.0455 per attempt, so
 *       exhausting all 32 redraws for one element has probability ~0.0455^32 (&lt; 1e-42) --
 *       forcing it is not a matter of picking a different {@code mean}/{@code stddev}, because
 *       the accept test compares the drawn VALUE against {@code mean +/- 2|stddev|}, which is an
 *       affine rescaling of the same standard-normal accept ratio regardless of scale, so no
 *       choice of extra args changes the per-attempt rejection probability. Reaching the snap-to-
 *       mean branch deterministically would require either seeding the RNG to a counter range
 *       known in advance to misbehave (fragile, and this suite deliberately avoids coupling tests
 *       to specific seed/counter trivia beyond SEED_A/SEED_B) or adding a test-only hook to force
 *       rejection, which this suite does not add ("no workarounds" also covers not threading a
 *       debug-only short-circuit into production RNG code for a test's convenience). This is
 *       intentional non-coverage, not a silent gap.</li>
 *   <li>{@code distribution_truncated}/{@code distribution_gaussian}'s 64-bit {@code middle} path
 *       (the high word of {@code middle = total / 2} becomes nonzero only once the output has more
 *       than 2^33 elements, since {@code middle} is half of {@code total}) hits the exact same
 *       ~16 GiB-per-array memory ceiling documented for {@link #hugeFlatIndexUniform()} below, one
 *       size bucket higher. No separate opt-in test for it exists; the existing
 *       {@code hugeFlatIndexUniform()} opt-in pattern already proves the general approach works
 *       for this family's size-dependent index arithmetic. Extending it to Gaussian/Truncated
 *       specifically is not covered, and is not silently assumed to behave the same
 *       as the already-covered Uniform case.</li>
 *   <li>HALF / BFLOAT16 small-vector tests check determinism; independent storage-rounded
 *       uniform/Bernoulli/binomial oracles and direct same-dtype native sampler comparisons
 *       below supply correctness gates. A FLOAT oracle narrowed afterward would miss native
 *       intermediate storage boundaries and is not used.</li>
 *   <li>{@code distribution_gamma} / {@code distribution_poisson} / {@code token_sample}:
 *       small-vector determinism supplements native sampler parity below. {@code CounterSampling}'s rejection-based
 *       Knuth/PTRS/boost branches are additionally exercised by direct native comparisons;
 *       Gamma's high-word boost draw has an independent Java mirror. Token sampling has a
 *       direct eager-versus-compiled custom-op comparison, not a log-only placement claim.</li>
 * </ul>
 *
 * <h2>Two parallel op families share this row space -- both are covered, unequally</h2>
 * There are actually TWO independent Java-reachable native op families here, not one:
 * <ul>
 *   <li>The legacy opNum-style family ({@code org.nd4j.linalg.api.ops.random.impl.*}:
 *       {@code UniformDistribution}/{@code GaussianDistribution}/{@code BernoulliDistribution}/
 *       {@code TruncatedNormalDistribution}/{@code GammaDistribution}/{@code PoissonDistribution},
 *       opNames {@code distribution_*}), reached exclusively through {@code SDRandom}'s
 *       convenience methods ({@code sd.random().uniform/normal/normalTruncated/gamma/poisson/
 *       bernoulli(...)} -- confirmed by reading every one of those nine methods' bodies). This is
 *       the family the golden vectors above cover.</li>
 *   <li>A separate, modern declarable-op family with its OWN {@code CUSTOM_OP_IMPL} registrations
 *       ({@code libnd4j/include/ops/declarable/generic/random/{normal,uniform,bernoulli}.cpp},
 *       opNames {@code random_normal}/{@code randomuniform}/{@code random_bernoulli} -- note
 *       {@code randomuniform} has NO underscore, unlike its two siblings; a literal grep for
 *       {@code "random_uniform"} (the previous version of this javadoc's claim) returns zero
 *       matches for exactly that reason, not because the op is unreachable. All three carry
 *       {@code OP_TRAIT_STATEFUL}. {@code SDRandom} never constructs these; they have their own
 *       Java wrapper classes instead: {@link RandomStandardNormal} ({@code random_normal},
 *       mean/stddev hardcoded to 0/1 via {@code addTArgument(0.0, 1.0)} in every constructor),
 *       {@link RandomBernoulli} ({@code random_bernoulli}), and
 *       {@link DistributionUniform} ({@code randomuniform}).
 *       {@code DistributionUniform} IS a real, exercised Java caller -- {@link
 *       #testModernRandomUniformRawBitParity(DataType)} below uses it directly, not a raw-string
 *       op builder. Its FLOAT/DOUBLE path is bit-exact golden, not determinism-only, because
 *       {@code uniform.cpp}'s {@code fillRandomUniform_} dispatches real-typed outputs through
 *       {@code RandomLauncher::fillUniform}, which calls {@code NativeOpExecutioner::execRandom}
 *       with {@code random::UniformDistribution} -- the SAME native kernel enum the legacy
 *       {@code distribution_uniform} op (opNumber 0) uses -- confirmed by reading both call
 *       chains directly; the two ops are bit-identical for the same seed/bounds/size, so this test
 *       reuses the existing {@code UNIFORM_*_BITS} golden arrays instead of deriving new ones.</li>
 * </ul>
 * {@link #testModernRandomNormalDeterminism()} and {@link #testModernRandomBernoulliDeterminism()}
 * cover the modern ops' FLOAT shape-function default with native sampler raw-bit parity,
 * determinism, and mandatory compiled-slot proof. They are not independent formula oracles.
 *
 * <h2>"Helpers OFF" is a documented no-op for this family</h2>
 * {@code Environment.allowHelpers(false)} is still called in {@link #setUp()} for parity with
 * ADR-0141's "oracle = native op with helpers OFF" convention, but it has no effect here: a
 * repository-wide grep of {@code libnd4j/include/ops/declarable/platform} found no
 * {@code PLATFORM_IMPL}/{@code PLATFORM_CHECK} for any of {@code distribution_uniform},
 * {@code distribution_gaussian}, {@code distribution_bernoulli}, {@code distribution_truncated},
 * {@code distribution_binomial},
 * {@code distribution_gamma}, {@code distribution_poisson} or {@code token_sample} — no
 * oneDNN/ACL/cuDNN/Accelerate helper exists for this op family on any backend. The oracle for
 * this family is simply "the native op," full stop.
 *
 * <h2>The {@code idx > 2^32} size case: not run, exact reason below</h2>
 * The native Philox counter's low word IS the destination element's own flat linear index
 * ({@code UniformDistribution::op(idx, ...)}, {@code RandomGenerator::philoxBlock}'s
 * {@code w0 = index & 0xFFFFFFFF}), so making {@code idx} exceed 2^32 requires the output array
 * to actually contain more than 2^32 = 4294967296 elements — there is no smaller way to reach
 * that counter value through this op family's current index arithmetic (Gaussian's {@code e +
 * middle} and TruncatedNormal's rejection-loop {@code 2*k*stride + e} offsets stay far below
 * 2^32 for any array size that would itself fit in memory). At FLOAT (4 bytes/element), such an
 * array needs at least {@code 4294967296 * 4 = 17179869184} bytes ≈ 16.0 GiB for the output
 * buffer ALONE, before the DSP plan, any input placeholders, or (for CUDA/Vulkan) the CUDA/Vulkan
 * context's own reserved memory. That exceeds the smaller of this project's two documented dev
 * GPUs (RTX 3070 Ti, 8 GB) outright and leaves the 24 GB RTX 4090 with no room for anything else
 * in the same process; on CPU, Surefire's default test JVM heap (no {@code -Xmx} override is
 * configured for this class in {@code platform-tests/pom.xml}) is far smaller still and would
 * throw {@code OutOfMemoryError} before the op even runs. {@link #hugeFlatIndexUniform()} below
 * exists as a real, runnable test for a machine that actually has the memory, but it is skipped
 * by default (opt in via {@code -Dnd4j.test.allowHugeRngAllocation=true}) rather than silently
 * omitted, per this exact arithmetic.
 *
 * <p><b>Run (repeat once per backend):</b>
 * <pre>
 *   cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dtest=RandomFamilyRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-native 2&gt;&amp;1 | tee /tmp/random-family-native.log
 *   cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dtest=RandomFamilyRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 2&gt;&amp;1 | tee /tmp/random-family-cuda.log
 *   cd platform-tests &amp;&amp; /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dtest=RandomFamilyRawBitParityTest \
 *       -Dbackend.artifactId=nd4j-vulkan 2&gt;&amp;1 | tee /tmp/random-family-vulkan.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Random family (uniform/gaussian/bernoulli/truncated/gamma/poisson/token_sample) raw-bit parity")
public class RandomFamilyRawBitParityTest {

    private static final long SEED_A = 42L;
    private static final long SEED_B = 12345L;

    // ───────────────────────── distribution_uniform: size=8, from=-2.0, to=3.0 ─────────────────────────
    // The recorded vectors are RandomGenerator::relativeT(index, from, to) = from + t * (to - from)
    // with every operation rounded, as every build computes it: CPU host code is compiled with
    // -ffp-contract=off, CUDA kernels with nvcc --fmad=false, and every compiled lane declares
    // NativeFmaPolicy SEPARATE (ADR-0141), so no backend contracts that product into its sum.
    private static final double UNIFORM_FROM = -2.0;
    private static final double UNIFORM_TO = 3.0;
    private static final int UNIFORM_SIZE = 8;
    private static final int[] UNIFORM_SEED_A_F32_BITS = {
            0x3f6f3ff8, 0x3f943e9a, 0xbc730c80, 0xbfe76aea, 0xbf8b9445, 0x4029ffec, 0x40216578, 0xbfd1b6eb};
    private static final long[] UNIFORM_SEED_A_F64_BITS = {
            0xbfff45ed61a10c05L, 0x3fed32e5e9650fa4L, 0x3fd847f44d3f0cf0L, 0xbfd2aaabec73b584L,
            0x4005029f4ee746baL, 0xbff8f09ad0b58007L, 0x3ffb300d3bf8595eL, 0xbfe479776f746dbcL};
    private static final int[] UNIFORM_SEED_B_F32_BITS = {
            0xbfe95693, 0xbfa8ebe4, 0x3f37c7c4, 0xbf33e626, 0xbff804e0, 0x4037660e, 0x3f48d1cc, 0xbdda3550};
    private static final long[] UNIFORM_SEED_B_F64_BITS = {
            0xbffe47bc1f1d2ad3L, 0xbff4d5cca0451d7fL, 0x400558acc9fdbe3eL, 0x3ff54c24b8c4c19cL,
            0x3feca4d97b41fec8L, 0x3ff12c48f18dd984L, 0x3ff4313b520c8d18L, 0x3ff968700e9e4b90L};

    // ───────────────────────── distribution_bernoulli: size=8, prob=0.5 ─────────────────────────
    private static final double BERNOULLI_PROB = 0.5;
    private static final int BERNOULLI_SIZE = 8;
    private static final int[] BERNOULLI_SEED_A_F32_BITS = {
            0x0, 0x0, 0x3f800000, 0x3f800000, 0x3f800000, 0x0, 0x0, 0x3f800000};
    private static final long[] BERNOULLI_SEED_A_F64_BITS = {
            0x3ff0000000000000L, 0x0L, 0x3ff0000000000000L, 0x3ff0000000000000L,
            0x0L, 0x3ff0000000000000L, 0x0L, 0x3ff0000000000000L};
    private static final int[] BERNOULLI_SEED_B_F32_BITS = {
            0x3f800000, 0x3f800000, 0x0, 0x3f800000, 0x3f800000, 0x0, 0x0, 0x3f800000};
    private static final long[] BERNOULLI_SEED_B_F64_BITS = {
            0x3ff0000000000000L, 0x3ff0000000000000L, 0x0L, 0x0L, 0x0L, 0x0L, 0x0L, 0x0L};

    // ───────────────────────── distribution_gaussian: size=7, mean=1.5, stddev=2.0 (DOUBLE only) ────────
    private static final double GAUSSIAN_MEAN = 1.5;
    private static final double GAUSSIAN_STDDEV = 2.0;
    private static final int GAUSSIAN_SIZE = 7;
    private static final long[] GAUSSIAN_SEED_A_F64_BITS = {
            0x401bdf40a3227046L, 0x400a2431fa771890L, 0x3ff583adab496557L, 0x3ff1869c6670f3edL,
            0xbff4665bb9aea530L, 0x4004c25578cbeaacL, 0xbfedd623e2d3f5ecL};
    private static final long[] GAUSSIAN_SEED_B_F64_BITS = {
            0xc00afb787e59649cL, 0xbff7b953a15f58dcL, 0x3ff12d3db2131bccL, 0x3ff22b729475f444L,
            0xbff23e745b19c7a0L, 0xbff1e591290ade54L, 0x3fec9b5f103be419L};

    // ───────────────────────── distribution_truncated: size=7, mean=0.0, stddev=1.0 (DOUBLE only) ──────
    // This is the direct regression gate for TruncatedNormalDistribution's Vulkan lowering
    // (VulkanOpLowerings.cpp), re-derived independently from
    // special_random_ops.h's TruncatedNormalDistribution::sample() rather than trusting that lowering.
    private static final double TRUNCATED_MEAN = 0.0;
    private static final double TRUNCATED_STDDEV = 1.0;
    private static final int TRUNCATED_SIZE = 7;
    private static final long[] TRUNCATED_SEED_A_F64_BITS = {
            0xbfec386e570e8286L, 0x3fec4863f4ee3121L, 0xbfb3e292a5b4d54aL, 0xbfc9e58e663c304cL,
            0xbff6332ddcd75298L, 0x3fe184aaf197d559L, 0xbff37588f8b4fd7bL};
    private static final long[] TRUNCATED_SEED_B_F64_BITS = {
            0xbfe77c03d84c0168L, 0xbff7dca9d0afac6eL, 0xbfcb4b0937b390cfL, 0xbfc75235ae282eefL,
            0xbff51f3a2d8ce3d0L, 0xbff4f2c894856f2aL, 0xbfd364a0efc41be7L};

    // ───────────────────────── distribution_binomial: size=8, trials=20, prob=0.35 ─────────────────
    // special_random_ops.h's BinomialDistribution::specialOp, opNumber 8, the scalar-probability
    // (y == z) path sd.random().binomial(trials, p, dtype, size) actually exercises: trialProb is
    // the SAME extraArguments[1] for every trial and every element, index = e*trials + (t-1). The
    // golden vectors were produced by a from-scratch Python oracle
    // that first self-verified by reproducing UNIFORM_SEED_A_F32_BITS/UNIFORM_SEED_A_F64_BITS above
    // bit-for-bit from the same philox_block/relative_float/relative_double implementation, so this
    // is not a fresh, untested oracle -- it is the same one, re-used for a new formula.
    private static final int BINOMIAL_TRIALS = 20;
    private static final double BINOMIAL_PROB = 0.35;
    private static final int BINOMIAL_SIZE = 8;
    private static final int[] BINOMIAL_SEED_A_F32_BITS = {
            0x40e00000, 0x40a00000, 0x40c00000, 0x40e00000, 0x41100000, 0x41300000, 0x41200000, 0x40800000};
    private static final long[] BINOMIAL_SEED_A_F64_BITS = {
            0x4022000000000000L, 0x4020000000000000L, 0x4010000000000000L, 0x4008000000000000L,
            0x4000000000000000L, 0x401c000000000000L, 0x401c000000000000L, 0x4024000000000000L};
    private static final int[] BINOMIAL_SEED_B_F32_BITS = {
            0x41000000, 0x41200000, 0x40a00000, 0x40a00000, 0x40e00000, 0x41300000, 0x41200000, 0x41300000};
    private static final long[] BINOMIAL_SEED_B_F64_BITS = {
            0x4018000000000000L, 0x4018000000000000L, 0x4014000000000000L, 0x401c000000000000L,
            0x4024000000000000L, 0x401c000000000000L, 0x4018000000000000L, 0x4020000000000000L};

    /**
     * Whether the active backend evaluates log/sin/cos with a device math library (CUDA libdevice, Vulkan
     * GLSL.std.450) rather than glibc, so a Box-Muller element is one of the device formula's candidates
     * (DEVICE_LOG_ULPS/DEVICE_TRIG_ULPS) instead of the CPU record. Products and sums round separately
     * on every backend either way (see UNIFORM_FROM).
     */
    private static boolean nativeIsDevice() {
        String backend = NativeOpsHolder.getInstance().getDeviceNativeOps()
                .getClass().getName().toLowerCase(Locale.ROOT);
        return backend.contains("cuda") || backend.contains("vulkan");
    }

    /** relativeT(index, from, to) for FLOAT storage: product and sum rounded separately (see UNIFORM_FROM). */
    private static float nativeAffine(float unit, float span, float from) {
        return from + unit * span;
    }

    /** relativeT(index, from, to) for DOUBLE storage: product and sum rounded separately (see UNIFORM_FROM). */
    private static double nativeAffine(double unit, double span, double from) {
        return from + unit * span;
    }

    /** Asserts the recorded rounded-formula vector, then the active backend's own form, element by element. */
    private static void assertUniformAgainstRecord(int[] recordedF32, long[] recordedF64, long root, long node,
            INDArray actual, String context) {
        if (actual.dataType() == DataType.FLOAT) {
            float from = (float) UNIFORM_FROM;
            float span = (float) UNIFORM_TO - from;
            for (int i = 0; i < UNIFORM_SIZE; i++) {
                float unit = PhiloxReference.uniformFloat(root, node, i);
                assertEquals(recordedF32[i], Float.floatToRawIntBits(from + unit * span),
                        context + " recorded vector element " + i);
                assertEquals(Float.floatToRawIntBits(nativeAffine(unit, span, from)),
                        Float.floatToRawIntBits(actual.getFloat(i)), context + " element " + i);
            }
        } else {
            double span = UNIFORM_TO - UNIFORM_FROM;
            for (int i = 0; i < UNIFORM_SIZE; i++) {
                double unit = PhiloxReference.uniformDouble(root, node, i);
                assertEquals(recordedF64[i], Double.doubleToRawLongBits(UNIFORM_FROM + unit * span),
                        context + " recorded vector element " + i);
                assertEquals(Double.doubleToRawLongBits(nativeAffine(unit, span, UNIFORM_FROM)),
                        Double.doubleToRawLongBits(actual.getDouble(i)), context + " element " + i);
            }
        }
    }

    // Maximum ulp error of the math library's double log and sin/cos against the exact value: glibc
    // (x86_64 libm-test-ulps) log 1, sin/cos 1; CUDA libdevice ("Mathematical Functions" in the CUDA
    // C++ Programming Guide) log 1, sin/cos 2. sqrt is correctly rounded in both. A library result
    // within B ulps of the exact value lies within B representable steps of its correct rounding.
    // libdevice cos(2 pi r1) for GAUSSIAN seed 42 pair 0 is one step above glibc's, so the
    // CPU-recorded vectors are the device's formula, not its bits.
    private static final int CPU_LOG_ULPS = 1;
    private static final int CPU_TRIG_ULPS = 1;
    private static final int DEVICE_LOG_ULPS = 1;
    private static final int DEVICE_TRIG_ULPS = 2;
    // TruncatedNormalDistribution::kMaxRedraws (special_random_ops.h).
    private static final int TRUNCATED_MAX_REDRAWS = 32;
    // Working precision of the exact log/sin/cos references: 80 digits absorb the series'
    // cancellation and results down to 1e-17 with room to spare before rounding to a double.
    private static final MathContext REFERENCE_PRECISION = new MathContext(80);
    private static final BigDecimal REFERENCE_TERM_FLOOR = new BigDecimal("1e-90");
    private static final BigDecimal LN2 =
            new BigDecimal("0.69314718055994530941723212145817656807550013436025525412068000949339362196969471560586");

    /** {@code x} and its {@code steps} representable neighbours on each side. */
    private static double[] neighbours(double x, int steps) {
        double[] out = new double[2 * steps + 1];
        out[steps] = x;
        for (int k = 1; k <= steps; k++) {
            out[steps - k] = Math.nextDown(out[steps - k + 1]);
            out[steps + k] = Math.nextUp(out[steps + k - 1]);
        }
        return out;
    }

    /** log(x) for finite x &gt; 0, rounded once to the nearest double. */
    private static double correctlyRoundedLog(double x) {
        int exponent = Math.getExponent(x);
        double mantissa = Math.scalb(x, -exponent);
        if (mantissa > Math.sqrt(2.0)) {
            mantissa /= 2.0;
            exponent++;
        }
        // log(m) = 2 atanh((m - 1) / (m + 1)) with |z| < 0.18 for m in [sqrt(1/2), sqrt(2)].
        BigDecimal m = new BigDecimal(mantissa);
        BigDecimal z = m.subtract(BigDecimal.ONE).divide(m.add(BigDecimal.ONE), REFERENCE_PRECISION);
        BigDecimal z2 = z.multiply(z, REFERENCE_PRECISION);
        BigDecimal sum = BigDecimal.ZERO;
        BigDecimal power = z;
        for (long k = 1; power.abs().compareTo(REFERENCE_TERM_FLOOR) > 0; k += 2) {
            sum = sum.add(power.divide(BigDecimal.valueOf(k), REFERENCE_PRECISION), REFERENCE_PRECISION);
            power = power.multiply(z2, REFERENCE_PRECISION);
        }
        BigDecimal log = sum.multiply(BigDecimal.valueOf(2))
                .add(LN2.multiply(BigDecimal.valueOf(exponent)), REFERENCE_PRECISION);
        return Double.parseDouble(log.toString());
    }

    /** sin(x) or cos(x) for |x| &lt;= 2 pi, rounded once to the nearest double. */
    private static double correctlyRoundedTrig(double x, boolean sin) {
        BigDecimal a = new BigDecimal(x);
        BigDecimal a2 = a.multiply(a, REFERENCE_PRECISION);
        BigDecimal sum = BigDecimal.ZERO;
        BigDecimal term = sin ? a : BigDecimal.ONE;
        for (long n = sin ? 1 : 0; term.abs().compareTo(REFERENCE_TERM_FLOOR) > 0; n += 2) {
            sum = sum.add(term, REFERENCE_PRECISION);
            term = term.multiply(a2, REFERENCE_PRECISION)
                    .divide(BigDecimal.valueOf((n + 1) * (n + 2)), REFERENCE_PRECISION).negate();
        }
        return Double.parseDouble(sum.toString());
    }

    /** relativeT(index, 1e-5, 1): the Box-Muller draw, fused on contracting backends. */
    private static double boxMullerDraw(long root, long node, long index, boolean contract) {
        double epsilon = 1e-5;
        double t = PhiloxReference.uniformDouble(root, node, index);
        return contract ? Math.fma(t, 1.0 - epsilon, epsilon) : epsilon + t * (1.0 - epsilon);
    }

    /**
     * (sqrt(-2 log r0) * trig(2 pi r1)) * stddev + mean (special_random_ops.h) for every log and
     * trig result a math library within {@code logUlps}/{@code trigUlps} of the exact value may
     * return, fused into one fma on contracting backends. Every other rounding is exact.
     */
    private static double[] boxMuller(double r0, double r1, boolean sinBranch, double stddev, double mean,
            boolean contract, int logUlps, int trigUlps) {
        double angle = (2.0 * 3.14159265358979323846) * r1;
        double[] logs = neighbours(correctlyRoundedLog(r0), logUlps);
        double[] trigs = neighbours(correctlyRoundedTrig(angle, sinBranch), trigUlps);
        double[] out = new double[logs.length * trigs.length];
        int k = 0;
        for (double l : logs) {
            for (double t : trigs) {
                double scaled = StrictMath.sqrt(-2.0 * l) * t;
                out[k++] = contract ? Math.fma(scaled, stddev, mean) : scaled * stddev + mean;
            }
        }
        return out;
    }

    /** GaussianDistribution's element i of n: pair i (cos) or pair i - middle (sin). */
    private static double[] gaussianCandidates(long root, long node, int i, int n, boolean contract, int logUlps,
            int trigUlps) {
        int middle = n % 2 + n / 2;
        boolean sinBranch = i >= middle;
        int pair = sinBranch ? i - middle : i;
        return boxMuller(boxMullerDraw(root, node, pair, contract), boxMullerDraw(root, node, pair + middle, contract),
                sinBranch, GAUSSIAN_STDDEV, GAUSSIAN_MEAN, contract, logUlps, trigUlps);
    }

    /**
     * TruncatedNormalDistribution::sample's element e of n: the Gaussian draw, then fresh cos-branch
     * redraws k at counters 2k * stride + e and that + stride while the value is outside mean +- 2|stddev|,
     * the mean once kMaxRedraws are spent. A redraw's counters do not depend on the rejected value, so
     * each redraw contributes its accepted candidates, and the next redraw runs if any candidate is rejected.
     */
    private static List<Double> truncatedCandidates(long root, long node, int e, int n, boolean contract,
            int logUlps, int trigUlps) {
        int middle = n % 2 + n / 2;
        boolean sinBranch = e >= middle;
        int pair = sinBranch ? e - middle : e;
        int stride = 2 * middle;
        double ds = Math.abs(TRUNCATED_STDDEV) * 2.0;
        List<Double> out = new ArrayList<>();
        double[] draws = boxMuller(boxMullerDraw(root, node, pair, contract),
                boxMullerDraw(root, node, pair + middle, contract), sinBranch, TRUNCATED_STDDEV, TRUNCATED_MEAN,
                contract, logUlps, trigUlps);
        for (int redraw = 1; ; redraw++) {
            boolean rejected = false;
            for (double value : draws) {
                if (value > TRUNCATED_MEAN + ds || value < TRUNCATED_MEAN - ds) {
                    rejected = true;
                } else {
                    out.add(value);
                }
            }
            if (!rejected) return out;
            if (redraw > TRUNCATED_MAX_REDRAWS) {
                out.add(TRUNCATED_MEAN);
                return out;
            }
            long base = 2L * redraw * stride + e;
            draws = boxMuller(boxMullerDraw(root, node, base, contract), boxMullerDraw(root, node, base + stride, contract),
                    false, TRUNCATED_STDDEV, TRUNCATED_MEAN, contract, logUlps, trigUlps);
        }
    }

    private static boolean containsBits(List<Double> candidates, long bits) {
        for (double candidate : candidates) {
            if (Double.doubleToRawLongBits(candidate) == bits) return true;
        }
        return false;
    }

    /**
     * Asserts each recorded element is a value glibc's CPU formula produces; then that each element of
     * {@code actual} is the recorded one on the CPU, and a value the device formula produces on a
     * device backend (its own log/sin/cos; products and sums still rounded separately).
     */
    private static void assertBoxMullerAgainstRecord(long[] recorded, List<List<Double>> cpu,
            List<List<Double>> device, INDArray actual, String context) {
        boolean deviceMath = nativeIsDevice();
        for (int i = 0; i < recorded.length; i++) {
            assertTrue(containsBits(cpu.get(i), recorded[i]), context + " recorded vector element " + i
                    + ": raw bits " + Long.toHexString(recorded[i]) + " are not the CPU formula's");
            long bits = Double.doubleToRawLongBits(actual.getDouble(i));
            if (!deviceMath) {
                assertEquals(recorded[i], bits, context + " element " + i);
            } else {
                assertTrue(containsBits(device.get(i), bits), context + " element " + i + ": raw bits "
                        + Long.toHexString(bits) + " are not the device formula's; CPU value "
                        + Long.toHexString(recorded[i]));
            }
        }
    }

    private static void assertGaussianAgainstRecord(long[] recorded, long root, long node, INDArray actual,
            String context) {
        List<List<Double>> cpu = new ArrayList<>();
        List<List<Double>> device = new ArrayList<>();
        for (int i = 0; i < GAUSSIAN_SIZE; i++) {
            cpu.add(Arrays.stream(gaussianCandidates(root, node, i, GAUSSIAN_SIZE, false, CPU_LOG_ULPS,
                    CPU_TRIG_ULPS)).boxed().collect(Collectors.toList()));
            device.add(Arrays.stream(gaussianCandidates(root, node, i, GAUSSIAN_SIZE, false, DEVICE_LOG_ULPS,
                    DEVICE_TRIG_ULPS)).boxed().collect(Collectors.toList()));
        }
        assertBoxMullerAgainstRecord(recorded, cpu, device, actual, context);
    }

    private static void assertTruncatedAgainstRecord(long[] recorded, long root, long node, INDArray actual,
            String context) {
        List<List<Double>> cpu = new ArrayList<>();
        List<List<Double>> device = new ArrayList<>();
        for (int i = 0; i < TRUNCATED_SIZE; i++) {
            cpu.add(truncatedCandidates(root, node, i, TRUNCATED_SIZE, false, CPU_LOG_ULPS, CPU_TRIG_ULPS));
            device.add(truncatedCandidates(root, node, i, TRUNCATED_SIZE, false, DEVICE_LOG_ULPS, DEVICE_TRIG_ULPS));
        }
        assertBoxMullerAgainstRecord(recorded, cpu, device, actual, context);
    }

    // Only graphs without a lexical try-with-resources owner are registered here.
    // Graph-owned output arrays are not closed separately (they can alias replay storage).
    private final List<SameDiff> ownedGraphs = new ArrayList<>();

    private SameDiff ownedGraph() {
        SameDiff sd = SameDiff.create();
        ownedGraphs.add(sd);
        return sd;
    }

    private void closeOwnedGraphs() {
        RuntimeException failure = null;
        for (int i = ownedGraphs.size() - 1; i >= 0; i--) {
            try {
                ownedGraphs.get(i).close();
            } catch (RuntimeException e) {
                if (failure == null) failure = e;
                else failure.addSuppressed(e);
            }
        }
        ownedGraphs.clear();
        if (failure != null) throw failure;
    }

    private boolean previousHelpers;
    private boolean previousDsp;
    private String previousDspProperty;

    @BeforeEach
    public void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousDspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        // Direct RandomOp references use the artifact-native implementation.
        Nd4j.getEnvironment().allowHelpers(false);
        log.info("Active backend: {}", Nd4j.getExecutioner().type());
    }

    // Triton's compile scope is a "should compile" decision separate from what the lane can
    // compile (ADR-0136 C.7, TritonCompileScope.cpp): a CONSTANT_GENERATION row, which every RNG
    // op here is, stays native-ordered inside a Triton segment unless its category is asked for.
    // A case that selects Triton to hold its RNG emitter to the native oracle asks for it the way
    // every lane case does (LaneUnderTest#applyEnvironment); the scope is the process's, so it is
    // restored after the test.
    private static Runnable restoreTritonScope;

    private static void forceTriton(SameDiff graph) {
        graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
        if (restoreTritonScope == null) restoreTritonScope = LaneUnderTest.TRITON.applyEnvironment();
    }

    @AfterEach
    void restoreEnvironment() {
        try {
            closeOwnedGraphs();
        } finally {
            if (restoreTritonScope != null) {
                restoreTritonScope.run();
                restoreTritonScope = null;
            }
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            if (previousDspProperty == null) System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
            else System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, previousDspProperty);
        }
    }

    // Pure Java primitive rounding, independent of the emitted RNG program.
    private static float storage(float value, DataType dtype) {
        if (dtype == DataType.HALF) return HalfIndexer.toFloat(HalfPrecisionRounding.halfBits(value) & 0xffff);
        if (dtype == DataType.BFLOAT16)
            return Float.intBitsToFloat((HalfPrecisionRounding.bfloat16Bits(value) & 0xffff) << 16);
        return value;
    }

    // MLIR CPU JIT is an explicit-opt-in compiler tier on native CPU, never an implicit
    // candidate (NativeDynamicShapePlan_segments.cpp's getGraphBackendCandidates(): "MLIR CPU
    // backends are not an implicit third compiler tier ... Keep MLIR available only through an
    // explicit priority request until it has a dedicated execution mode"). CpuRandomProgram.cpp
    // fully implements every RNG family through the shared kernelspec::RandomGenerationContract
    // (the single-draw MAP for UNIFORM/BERNOULLI/DROPOUT/ALPHA_DROPOUT/EXPONENTIAL, the
    // rejection/paired SCHEDULE for GAUSSIAN/LOG_NORMAL/TRUNCATED_NORMAL/BINOMIAL/POISSON/GAMMA/
    // CHOICE/PROBABLISTIC_MERGE), which is exactly why KernelLaneCoverageTest's static probe
    // reports these rows as cpu_mlir EMIT. But unlike Triton (unconditionally in the candidate
    // catalog) and Vulkan (its own unconditional backend), nothing selects MLIR CPU JIT without
    // being asked, so the coverage probe and the runtime disagree: structurally
    // mappable but never actually selected. Force it the same way every other
    // MlirCpu*ParityTest in this package does (see MlirCpuReshapeTransposeParityTest): a warm-up
    // execute, request the backend (skips cleanly if this native artifact lacks MLIR support),
    // override every segment, invalidate the cache, then recompile by re-executing.
    private static final String MLIR_CPU = "MLIR CPU JIT";

    private static boolean isNativeCpuBackend() {
        String nativeOpsClass = NativeOpsHolder.getInstance().getDeviceNativeOps().getClass().getName()
                .toLowerCase(Locale.ROOT);
        if (nativeOpsClass.contains("vulkan")) return false;
        String backend = Nd4j.getBackend().getClass().getSimpleName();
        return !backend.contains("Cuda") && !backend.contains("Cublas");
    }

    private static void overrideSegmentsToMlirCpu(SameDiff sd, String context) {
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " (warm-up before MLIR CPU JIT override)");
        DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, MLIR_CPU);
            handle.invalidateSegmentCache(segment);
        }
    }

    // DSP runs a segment's compiled kernel only after its lifecycle warm-ups: the plan warm-up
    // runs slot-by-slot and compiles at its end, the resegmented segment warms up once more for
    // pointer stability, and capture is the first execution of the compiled kernel (the one that
    // records compiledByBackend); later executions replay. TritonLayoutRowParityTest drives the
    // same lifecycle with the same bound.
    private static final int MAX_LIFECYCLE_EXECUTIONS = 8;

    private static boolean allSegmentsCompiled(SameDiff sd) {
        DspHandle handle = sd.dsp();
        if (!handle.isCompiled() || handle.numSegments() == 0) return false;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            if (backend == null || backend.isEmpty()) return false;
        }
        return true;
    }

    /** Warm-up, the MLIR CPU JIT override on native CPU in AUTO (it must follow a real
     *  execution, since resegmentForFreeze drops an override set before the plan's first
     *  freeze), then executions until every segment ran its compiled kernel. The shared
     *  generator is restored to its entry state before each execution, so the returned first
     *  compiled result draws exactly what a fresh setSeed would.
     *
     *  <p>DSP applies a segment's effects exactly once per invocation: the call that first warms
     *  up a segment (executionCount 0) also compiles it and publishes compiledByBackend, but
     *  defers running the compiled artifact to the NEXT call rather than executing it a second
     *  time in the same invocation (NativeDynamicShapePlan_segments.cpp's
     *  executeSegmentWithSpecificBackend / invocationSatisfiedByWarmup). So
     *  {@code allSegmentsCompiled(sd)} can already be true immediately after the call that only
     *  warmed up — it is NOT proof that call's output came from the compiled kernel. Only a call
     *  made when every segment was ALREADY compiled on entry is guaranteed to have actually
     *  dispatched through the compiled backend — see
     *  {@link DspPlanCompilation#executeUntilLaneExecuted}, the shared implementation of this
     *  settle loop. {@code requireCompiled} runs first so a backend without native DSP plan
     *  compilation is skipped here rather than failing closed in the settle loop below. */
    private static INDArray executeUntilCompiled(SameDiff sd, SDVariable out, Map<String, INDArray> placeholders,
                                                 String context) {
        long root = Nd4j.getRandom().rootState();
        long node = Nd4j.getRandom().nodeState();
        sd.outputSingle(placeholders, out.name());
        if (isNativeCpuBackend() && sd.getGraphExecutionMode() == GraphExecutionMode.AUTO) {
            overrideSegmentsToMlirCpu(sd, context);
        }
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        return DspPlanCompilation.executeUntilLaneExecuted(handle,
                () -> Nd4j.getRandom().setStates(root, node),
                () -> sd.outputSingle(placeholders, out.name()),
                MAX_LIFECYCLE_EXECUTIONS, context);
    }

    static void assertRngCompiled(SameDiff sd, String opName, String context) {
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        assertTrue(handle.numSegments() > 0, context + ": missing compiled RNG segment");
        boolean vulkan = NativeOpsHolder.getInstance().getDeviceNativeOps().getClass().getName()
                .toLowerCase(Locale.ROOT).contains("vulkan");
        int operations = 0;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertTrue(backend != null && !backend.isEmpty(), context + ": no selected compiler");
            if (vulkan) assertTrue(backend.toLowerCase(Locale.ROOT).contains("vulkan"), context + ": " + backend);
            String json = handle.segmentCompilationAudit(segment);
            assertTrue(json != null && !json.isEmpty(), context + ": missing compilation audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(backend, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertEquals(opName, op.get("opName").getAsString(), context + ": wrong audited slot: " + op);
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": " + backend + " native supply is not RNG compilation: " + op);
                operations++;
            }
        }
        assertEquals(1, operations, context + ": single RNG op must be audited exactly once");
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": RNG execution failed");
    }

    private static INDArray runRng(SameDiff sd, SDVariable out) {
        return runRng(sd, out, null);
    }

    /** One audited compiled draw of {@code out}. With no {@code lane} the op must be compiled by
     *  whichever backend the plan selected; with a forced {@code lane} it is held to that lane's
     *  coverage verdict for its row instead ({@link #assertHeldToCoverage}). */
    private static INDArray runRng(SameDiff sd, SDVariable out, LaneUnderTest lane) {
        DifferentialFunction op = sd.getVariableOutputOp(out.name());
        String opName = op.opName();
        String context = opName + " dtype=" + out.dataType() + (lane != null ? " (" + lane.name() + "-forced)" : "");
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        INDArray result = executeCompiled(sd, out, context);
        assertEquals(out.dataType(), result.dataType(), context + ": output dtype (compiled)");
        if (lane == null) {
            assertRngCompiled(sd, opName, context);
        } else {
            assertHeldToCoverage(lane, sd, opName, coverageRow(op), out.dataType(), context);
        }
        return result;
    }

    // The audited execution: the steady-state execution after the first compiled one, both
    // drawing from the generator state at entry, so the two must agree bit for bit. Every
    // lifecycle execution draws from (and advances) the shared generator like any native RNG op;
    // left in place, that advance would shift the audited draw relative to the native oracle,
    // which reseeds from scratch. Only native CPU in AUTO forces the opt-in MLIR CPU JIT tier: a
    // caller that set another mode (runRngOnTriton's TRITON) owns backend selection.
    static INDArray executeCompiled(SameDiff sd, SDVariable out, Map<String, INDArray> placeholders,
                                    String context) {
        long root = Nd4j.getRandom().rootState();
        long node = Nd4j.getRandom().nodeState();
        INDArray first = executeUntilCompiled(sd, out, placeholders, context);
        if (!allSegmentsCompiled(sd)) return first;
        long[] firstBits = rawBitSignature(first, first.dataType());
        Nd4j.getRandom().setStates(root, node);
        INDArray steady = sd.outputSingle(placeholders, out.name());
        assertDeterministic(firstBits, rawBitSignature(steady, steady.dataType()),
                context + ": first compiled vs steady-state execution");
        return steady;
    }

    private static INDArray executeCompiled(SameDiff sd, SDVariable out, String context) {
        return executeCompiled(sd, out, Collections.emptyMap(), context);
    }

    private static INDArray runWithNativeOracle(SameDiff sd, SDVariable out, long seed) {
        return runWithNativeOracle(sd, out, seed, null);
    }

    /** {@link #runRng(SameDiff, SDVariable, LaneUnderTest)}'s draw, bit-compared against the native
     *  oracle. */
    private static INDArray runWithNativeOracle(SameDiff sd, SDVariable out, long seed, LaneUnderTest lane) {
        Nd4j.getRandom().setSeed(seed);
        INDArray result = runRng(sd, out, lane);
        String opName = sd.getVariableOutputOp(out.name()).opName();
        try (INDArray expected = Nd4j.createUninitialized(result.dataType(), result.shape())) {
            Nd4j.getRandom().setSeed(seed);
            if ("randomuniform".equals(opName) || "random_normal".equals(opName)
                    || "random_bernoulli".equals(opName)) {
                // Exercise the identical modern custom op, not an assumed
                // equivalent legacy kernel or another compiler graph.
                try (INDArray shape = Nd4j.createFromArray(result.shape())) {
                    switch (opName) {
                        case "randomuniform":
                            Nd4j.exec(new DistributionUniform(shape, expected, UNIFORM_FROM, UNIFORM_TO,
                                    expected.dataType()));
                            break;
                        case "random_normal":
                            Nd4j.exec(new RandomStandardNormal(shape, expected));
                            break;
                        case "random_bernoulli":
                            Nd4j.exec(new RandomBernoulli(shape, expected, BERNOULLI_PROB));
                            break;
                        default: throw new IllegalArgumentException(opName);
                    }
                }
            } else {
                RandomOp nativeOp;
                switch (opName) {
                    case "distribution_uniform":
                        nativeOp = new UniformDistribution(expected, UNIFORM_FROM, UNIFORM_TO);
                        break;
                    case "distribution_bernoulli":
                        nativeOp = new BernoulliDistribution(expected, BERNOULLI_PROB);
                        break;
                    case "distribution_binomial":
                        nativeOp = new BinomialDistribution(expected, BINOMIAL_TRIALS, BINOMIAL_PROB);
                        break;
                    case "distribution_gaussian":
                        nativeOp = new GaussianDistribution(expected, GAUSSIAN_MEAN, GAUSSIAN_STDDEV);
                        break;
                    case "distribution_lognormal":
                        nativeOp = new LogNormalDistribution(expected, GAUSSIAN_MEAN, GAUSSIAN_STDDEV);
                        break;
                    case "distribution_truncated":
                        nativeOp = new TruncatedNormalDistribution(expected, TRUNCATED_MEAN, TRUNCATED_STDDEV);
                        break;
                    case "distribution_gamma":
                        nativeOp = new GammaDistribution(expected, 2.0, 1.5);
                        break;
                    case "distribution_poisson":
                        nativeOp = new PoissonDistribution(expected, 4.0);
                        break;
                    default:
                        throw new IllegalArgumentException("No native oracle for " + opName);
                }
                Nd4j.getExecutioner().exec(nativeOp);
            }
            assertDeterministic(rawBitSignature(expected, expected.dataType()),
                    rawBitSignature(result, result.dataType()), "same-dtype native oracle " + opName + " seed=" + seed);
        }
        return result;
    }

    @ParameterizedTest(name = "independent affine/compare oracle {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void testStorageRoundedIndependentOracleAndReplay(DataType dtype) {
        final double from = -0.8123;
        final double to = 1.2134;
        final double probability = 0.5001;
        for (int size : new int[]{7, 4097, 1_048_583}) {
            for (boolean bernoulli : new boolean[]{false, true}) {
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable out = bernoulli ? sd.random().bernoulli(probability, dtype, size)
                            : sd.random().uniform(from, to, dtype, size);
                    for (long seed : new long[]{SEED_A, SEED_B, SEED_A}) {
                        Nd4j.getRandom().setSeed(seed);
                        long root = Nd4j.getRandom().rootState();
                        long node = Nd4j.getRandom().nodeState();
                        INDArray actual = runRng(sd, out);
                        assertEquals(dtype, actual.dataType());
                        String context = "independent oracle " + dtype + " n=" + size + " seed=" + seed;
                        if (dtype == DataType.DOUBLE) {
                            double[] values = actual.data().asDouble();
                            for (int i = 0; i < size; i++) {
                                double unit = PhiloxReference.uniformDouble(root, node, i);
                                double expected = bernoulli ? (probability >= unit ? 1 : 0) : nativeAffine(unit, to - from, from);
                                assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(values[i]),
                                        context + " i=" + i);
                            }
                        } else {
                            float[] values = actual.data().asFloat();
                            float low = storage((float) from, dtype);
                            float high = storage((float) to, dtype);
                            float p = storage((float) probability, dtype);
                            for (int i = 0; i < size; i++) {
                                float unit = PhiloxReference.uniformFloat(root, node, i);
                                // RandomGenerator.h:307-317 specializes the RANGED HALF/BFLOAT16
                                // overload: its unit stays f32; span/product/sum round to storage.
                                // The single-index overload (Bernoulli/binomial) rounds the unit.
                                // FLOAT has no storage barrier, so it takes the backend's own affine form.
                                float expected = bernoulli ? (p >= storage(unit, dtype) ? 1 : 0)
                                        : dtype == DataType.FLOAT ? nativeAffine(unit, high - low, low)
                                        : storage(low + storage(unit * storage(high - low, dtype), dtype), dtype);
                                assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(values[i]),
                                        context + " i=" + i);
                            }
                        }
                        assertRngCompiled(sd, bernoulli ? "distribution_bernoulli" : "distribution_uniform", context);
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "native sampler oracle {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void testNativeSamplerOracleAndReplay(DataType dtype) {
        // Direct RandomOp dispatch is the native oracle on CPU/CUDA; it does not
        // execute another SameDiff graph or force an execution mode. On Vulkan
        // eager and replay share the compiler, so the independent Java affine
        // oracle above and recorded Gaussian vectors remain essential too.
        for (int family = 0; family < 10; family++) {
            for (int size : new int[]{7, 4097}) {
                try (SameDiff sd = SameDiff.create(); INDArray expected = Nd4j.createUninitialized(dtype, size)) {
                    SDVariable out;
                    RandomOp nativeOp;
                    if (family == 0) {
                        out = sd.random().normal(0.321, 1.125, dtype, size);
                        nativeOp = new GaussianDistribution(expected, 0.321, 1.125);
                    } else if (family == 1) {
                        out = sd.random().normalTruncated(-0.73, 1.125, dtype, size);
                        nativeOp = new TruncatedNormalDistribution(expected, -0.73, 1.125);
                    } else if (family == 2) {
                        out = sd.random().poisson(37.25, dtype, size); // PTRS, not only Knuth.
                        nativeOp = new PoissonDistribution(expected, 37.25);
                    } else if (family == 3) {
                        out = sd.random().gamma(0.3713, 1.7531, dtype, size); // alpha<1 boost + non-dyadic storage parameters.
                        nativeOp = new GammaDistribution(expected, 0.3713, 1.7531);
                    } else if (family == 4) {
                        out = sd.random().gamma(3.171, 2.271, dtype, size); // no boost.
                        nativeOp = new GammaDistribution(expected, 3.171, 2.271);
                    } else if (family == 5) {
                        out = sd.random().gamma(0.3713, 0.0, dtype, size); // native invalid-rate NaN.
                        nativeOp = new GammaDistribution(expected, 0.3713, 0.0);
                    } else if (family == 6) {
                        out = sd.random().poisson(Double.NaN, dtype, size); // IEEE scalar metadata must parse and return zero.
                        nativeOp = new PoissonDistribution(expected, Double.NaN);
                    } else if (family == 7) {
                        out = sd.random().logNormal(-0.3713, 1.7531, dtype, size);
                        nativeOp = new LogNormalDistribution(expected, -0.3713, 1.7531);
                    } else if (family == 8) {
                        // exp(11.5 +- 1) straddles 65504: sd_exp<float16> caps HALF at 65504, never inf.
                        out = sd.random().logNormal(11.5, 0.25, dtype, size);
                        nativeOp = new LogNormalDistribution(expected, 11.5, 0.25);
                    } else {
                        // A NaN mean stays NaN through sd_exp in every storage type, HALF included.
                        out = sd.random().logNormal(Double.NaN, 1.7531, dtype, size);
                        nativeOp = new LogNormalDistribution(expected, Double.NaN, 1.7531);
                    }
                    for (long seed : new long[]{SEED_A, SEED_B, SEED_A}) {
                        Nd4j.getRandom().setSeed(seed);
                        Nd4j.getExecutioner().exec(nativeOp);
                        long[] oracle = rawBitSignature(expected, dtype);
                        if (family == 8 && dtype == DataType.HALF) {
                            assertTrue(expected.maxNumber().doubleValue() == 65504.0,
                                    "native HALF lognormal should reach the 65504 cap, n=" + size + " seed=" + seed);
                        }
                        if (family == 9) {
                            assertTrue(Double.isNaN(expected.getDouble(0)),
                                    "native lognormal with a NaN mean should be NaN, dtype=" + dtype);
                        }
                        Nd4j.getRandom().setSeed(seed);
                        INDArray actual = runRng(sd, out);
                        assertDeterministic(oracle, rawBitSignature(actual, dtype),
                                "native oracle family=" + family + " dtype=" + dtype + " n=" + size + " seed=" + seed);
                        assertRngCompiled(sd, nativeOp.opName(), "native oracle family=" + family);
                    }
                }
            }
        }
    }

    @ParameterizedTest(name = "native sequential RNG advance and replay {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void testNativeSequentialAdvanceAndReplay(DataType dtype) {
        assertNativeSequentialAdvanceAndReplay(dtype, 0); // an empty output draws nothing: state unchanged (ADR-0126)
        assertNativeSequentialAdvanceAndReplay(dtype, 257); // odd pair, masked final GPU block
    }

    // Independent state oracle: RandomGenerator::rewindH operates on two
    // uint32 words, then XORs the length. rewindH(0) is NOT identity, so an
    // empty output must skip the call (ADR-0126). Native-vs-compiled comparison
    // alone could miss both paths making the same wrong empty-output advance.
    static long rewindNode(long node, long steps) {
        int low = (int) node;
        int high = (int) (node >>> 32) ^ low;
        int nextLow = Integer.rotateLeft(low, 26) ^ high ^ (high << 9);
        int nextHigh = Integer.rotateLeft(high, 13);
        return (Integer.toUnsignedLong(nextLow) | (Integer.toUnsignedLong(nextHigh) << 32))
                ^ (steps ^ 0xdeadbeefL);
    }

    private static void assertNativeSequentialAdvanceAndReplay(DataType dtype, int size) {
        final int repeats = size == 0 ? 24 : 6; // exercise the ordinary capture-to-replay lifecycle
        for (int family = 0; family < 9; family++) {
            try (SameDiff sd = SameDiff.create(); INDArray expected = Nd4j.createUninitialized(dtype, size)) {
                SDVariable out;
                RandomOp nativeOp;
                switch (family) {
                    case 0:
                        out = sd.random().normal(-0.3713, 1.7531, dtype, size);
                        nativeOp = new GaussianDistribution(expected, -0.3713, 1.7531);
                        break;
                    case 1:
                        out = sd.random().normalTruncated(-0.3713, 1.7531, dtype, size);
                        nativeOp = new TruncatedNormalDistribution(expected, -0.3713, 1.7531);
                        break;
                    case 2:
                        out = new LogNormalDistribution(sd, -0.3713, 1.7531, dtype, size).outputVariable();
                        nativeOp = new LogNormalDistribution(expected, -0.3713, 1.7531);
                        break;
                    case 3:
                        out = sd.random().binomial(17, 0.3713, dtype, size);
                        nativeOp = new BinomialDistribution(expected, 17, 0.3713);
                        break;
                    case 4:
                        out = sd.random().poisson(3.713, dtype, size);
                        nativeOp = new PoissonDistribution(expected, 3.713);
                        break;
                    case 5:
                        out = sd.random().poisson(37.13, dtype, size);
                        nativeOp = new PoissonDistribution(expected, 37.13);
                        break;
                    case 6:
                        out = sd.random().gamma(0.3713, 1.7531, dtype, size);
                        nativeOp = new GammaDistribution(expected, 0.3713, 1.7531);
                        break;
                    case 7:
                        out = sd.random().uniform(-0.3713, 1.7531, dtype, size);
                        nativeOp = new UniformDistribution(expected, -0.3713, 1.7531);
                        break;
                    default:
                        out = sd.random().bernoulli(0.3713, dtype, size);
                        nativeOp = new BernoulliDistribution(expected, 0.3713);
                        break;
                }
                long[][] bits = new long[repeats][];
                long[] root = new long[repeats];
                long[] node = new long[repeats];
                Nd4j.getRandom().setSeed(SEED_A);
                long oracleRoot = Nd4j.getRandom().rootState();
                long oracleNode = Nd4j.getRandom().nodeState();
                for (int i = 0; i < repeats; i++) {
                    if (size > 0) oracleNode = rewindNode(oracleNode, size);
                    Nd4j.getExecutioner().exec(nativeOp);
                    bits[i] = rawBitSignature(expected, dtype);
                    root[i] = Nd4j.getRandom().rootState();
                    node[i] = Nd4j.getRandom().nodeState();
                    String context = "native sequential family=" + family + " dtype=" + dtype
                            + " size=" + size + " repeat=" + i;
                    assertEquals(oracleRoot, root[i], context + " root must not advance");
                    assertEquals(oracleNode, node[i], context
                            + (size == 0 ? " an empty output leaves the generator unchanged" : " exactly one rewindH(length)"));
                }
                Nd4j.getRandom().setSeed(SEED_A);
                for (int i = 0; i < repeats; i++) {
                    INDArray actual = runRng(sd, out);
                    String context = "sequential family=" + family + " dtype=" + dtype + " size=" + size + " repeat=" + i;
                    assertTrue(Arrays.equals(expected.shape(), actual.shape()), context + " shape");
                    assertDeterministic(bits[i], rawBitSignature(actual, dtype), context);
                    assertEquals(root[i], Nd4j.getRandom().rootState(), context + " root advancement");
                    assertEquals(node[i], Nd4j.getRandom().nodeState(), context + " relative advancement");
                    assertRngCompiled(sd, nativeOp.opName(), context);
                }
                String backend = NativeOpsHolder.getInstance().getDeviceNativeOps()
                        .getClass().getName().toLowerCase(Locale.ROOT);
                if (size == 0 && (backend.contains("vulkan") || backend.contains("cuda"))) {
                    String context = "empty lifecycle family=" + family + " dtype=" + dtype;
                    assertTrue(sd.dsp().totalGraphReplays() > 0, context + " must execute real graph replay");
                    assertEquals(0, sd.dsp().lastExecSegmentsSlotBySlot(), context + " cannot be native supply");
                    assertTrue(sd.dsp().lastExecSegmentsReplayed() > 0, context + " warmed replay missing");
                }
            }
        }
    }

    @ParameterizedTest(name = "binomial storage-count oracle {0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    void testBinomialIndependentDrawOrderAndStorageCount(DataType dtype) {
        final int trials = 513; // BF16 rounds the argument to 512; success itself accumulates in int32.
        final int size = 257;
        final double p = 0.875;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable out = sd.random().binomial(trials, p, dtype, size);
            Nd4j.getRandom().setSeed(SEED_B);
            long root = Nd4j.getRandom().rootState();
            long node = Nd4j.getRandom().nodeState();
            INDArray actual = runRng(sd, out);
            int nativeTrials = dtype == DataType.DOUBLE ? trials : (int) storage(trials, dtype);
            for (int e = 0; e < size; e++) {
                int count = 0;
                for (int t = 0; t < nativeTrials; t++) {
                    long counter = (long) e * nativeTrials + t;
                    boolean success = dtype == DataType.DOUBLE
                            ? PhiloxReference.uniformDouble(root, node, counter) < p
                            : storage(PhiloxReference.uniformFloat(root, node, counter), dtype) < storage((float) p, dtype);
                    if (success) count++;
                }
                assertEquals(Float.floatToRawIntBits(storage(count, dtype)), Float.floatToRawIntBits(actual.getFloat(e)),
                        "binomial draw/order/count " + dtype + " e=" + e);
            }
            assertRngCompiled(sd, "distribution_binomial", "binomial draw/order/count " + dtype);
        }
    }

    @Test
    void testGammaBoostCounterHighWordWithoutHugeFlatIndex() {
        // Alpha<1 ALWAYS consumes draw 48*n+e. An odd 89,478,487-element
        // BF16 output (~171 MiB) therefore crosses 2^32 without a 16-GiB
        // flat-index allocation or depending on an unlikely rejection path.
        final long length = (1L << 32) / 48 + 2;
        assertTrue(48 * length > (1L << 32));
        try (SameDiff sd = SameDiff.create()) {
            SDVariable out = sd.random().gamma(0.375, 1.75, DataType.BFLOAT16, length);
            Nd4j.getRandom().setSeed(SEED_B);
            CounterSamplingMirror oracle = CounterSamplingMirror.of(Nd4j.getRandom(), DataType.BFLOAT16);
            INDArray actual = runRng(sd, out);
            assertEquals(length, actual.length());
            for (int i = 0; i < 32; i++) {
                long position = i < 16 ? i : length - (i - 15);
                float expected = storage((float) oracle.gamma(position, length, 0.375, 1.75).value,
                        DataType.BFLOAT16);
                assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual.getFloat(position)),
                        "independent Gamma high-word boost oracle e=" + position);
            }
            assertRngCompiled(sd, "distribution_gamma", "Gamma boost counter above 2^32");
        }
    }

    private static boolean isBitExactDtype(DataType dt) {
        return dt == DataType.FLOAT || dt == DataType.DOUBLE;
    }

    /** Actual storage bits, including low-precision NaN payloads and integer token ids.
     *  Only owned contiguous copies are closed; the graph's output may alias replay storage. */
    static long[] rawBitSignature(INDArray array, DataType dt) {
        assertEquals(dt, array.dataType(), "raw-bit signature dtype");
        int length = Math.toIntExact(array.length());
        long[] out = new long[length];
        if (length == 0) return out; // empty arrays have no storage buffer to inspect
        try (INDArray dense = array.dup('c')) {
            ByteBuffer bytes = dense.data().asNio();
            int width = dt.width();
            for (int i = 0; i < length; i++) {
                int offset = Math.multiplyExact(i, width);
                switch (width) {
                    case 1: out[i] = bytes.get(offset) & 0xffL; break;
                    case 2: out[i] = bytes.getShort(offset) & 0xffffL; break;
                    case 4: out[i] = bytes.getInt(offset) & 0xffffffffL; break;
                    case 8: out[i] = bytes.getLong(offset); break;
                    default: throw new IllegalArgumentException("Unsupported signature storage width " + width);
                }
            }
        }
        return out;
    }

    static void assertDeterministic(long[] first, long[] second, String context) {
        assertEquals(first.length, second.length, context + ": element count mismatch");
        for (int i = 0; i < first.length; i++) {
            assertEquals(first[i], second[i],
                    context + ": element " + i + " raw bits differ");
        }
    }

    private static void assertOpRanInPlan(SameDiff sd, String opName, String context) {
        assertRngCompiled(sd, opName, context);
    }

    // ───────────────────── Triton-forced RNG lane coverage (CUDA only) ───────────────────────
    // Triton is multi-backend, not CUDA-only: NativeOps#isTritonAvailable() (wired to each
    // backend's own legacy/<backend>/NativeOps_dsp*.cpp isTritonAvailable()) is the one source of
    // truth for whether this JVM's native artifact actually has a working Triton JIT, exactly
    // the same check DspBatchedModulePreloadTest and TestLLMBenchmarkSuite already use. A
    // hardcoded "backend class name contains Cuda" check is wrong on its face (it would wrongly
    // skip a CPU or Vulkan build that does have Triton support compiled in, which is exactly the
    // kind of skip-hides-a-gap case that must not exist) and is replaced here rather than kept
    // as a second, divergent definition of "is Triton available."

    private static void assumeTritonBackendAvailable() {
        boolean available;
        try {
            available = Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            available = false;
        }
        assumeTrue(available, "Triton backend is not available on " + DspPlanCompilation.backendName());
    }

    /** Stronger than assertRngCompiled's generic "some backend compiled it": every compiled
     *  segment's audited backend name must itself contain {@code requiredSubstring}
     *  (case-insensitive), the same style of check assertRngCompiled already applies for
     *  Vulkan ({@code backend.toLowerCase().contains("vulkan")}). TritonGraphBackend::name()
     *  returns the literal "Triton GPU", so "triton" is the substring every Triton-compiled
     *  segment's audit must contain. */
    private static void assertSegmentsCompiledByBackendSubstring(SameDiff sd, String requiredSubstring,
            String context) {
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, context + ": missing compiled RNG segment");
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertTrue(backend != null && backend.toLowerCase(Locale.ROOT).contains(requiredSubstring),
                    context + ": expected a backend containing '" + requiredSubstring + "', got " + backend);
        }
    }

    private static INDArray runRngOnTriton(SameDiff sd, SDVariable out) {
        assumeTritonBackendAvailable();
        forceTriton(sd);
        INDArray result = runRng(sd, out);
        String opName = sd.getVariableOutputOp(out.name()).opName();
        assertSegmentsCompiledByBackendSubstring(sd, "triton",
                opName + " dtype=" + out.dataType() + " (Triton-forced)");
        return result;
    }

    private static INDArray runWithNativeOracleOnTriton(SameDiff sd, SDVariable out, long seed) {
        assumeTritonBackendAvailable();
        forceTriton(sd);
        INDArray result = runWithNativeOracle(sd, out, seed);
        String opName = sd.getVariableOutputOp(out.name()).opName();
        assertSegmentsCompiledByBackendSubstring(sd, "triton",
                opName + " dtype=" + out.dataType() + " seed=" + seed + " (Triton-forced)");
        return result;
    }

    // ───────────────────── NVRTC/PTX-forced RNG lane coverage (CUDA only) ─────────────────────
    // ADR-0126/ADR-0141: whether NVRTC or PTX emits a RandomGenerationContract.h row is the
    // central dispatcher's decision alone; neither lane binds a RANDOM row itself. These helpers
    // force GraphExecutionMode.NVRTC_JIT/PTX_JIT and hold the op to that lane's live coverage
    // verdict for its KernelSpec row at the output dtype (LaneUnderTest#coverageVerdict): EMIT
    // must compile in the lane, SUPPLY must run native inside the lane's plan, DECLINE must not be
    // compiled by the lane. Every caller still bit-compares the result with the native oracle.
    private static void assumeCudaJitBackendAvailable(String which) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA " + which + " JIT backend");
    }

    /** loops/legacy_ops.h RANDOM_OPS, indexed by legacy opNum. */
    private static final String[] LEGACY_RANDOM_FUNCTORS = {
            "UniformDistribution", "DropOut", "DropOutInverted", "ProbablisticMerge", "Linspace", "Choice",
            "GaussianDistribution", "BernoulliDistribution", "BinomialDistribution", "BinomialDistributionEx",
            "LogNormalDistribution", "TruncatedNormalDistribution", "AlphaDropOut", "ExponentialDistribution",
            "ExponentialDistributionInv", "PoissonDistribution", "GammaDistribution"};

    /** The KernelSpec row a coverage verdict is keyed by: {@code "random/<functor>"} for a legacy
     *  RANDOM op (KernelSpecOpTable.cpp legacyRandomRow), the op's own name for a custom op. */
    private static String coverageRow(DifferentialFunction op) {
        return op instanceof BaseRandomOp ? "random/" + LEGACY_RANDOM_FUNCTORS[op.opNum()] : op.opName();
    }

    /** Holds {@code opName} in the plan {@code sd} just executed to {@code lane}'s live coverage
     *  verdict for {@code row} at {@code dtype}. */
    private static void assertHeldToCoverage(LaneUnderTest lane, SameDiff sd, String opName, String row,
                                             DataType dtype, String context) {
        String verdict = lane.coverageVerdict(row, dtype);
        lane.assertCoverageVerdict(sd.dsp(), opName, verdict, null, Collections.emptyList(),
                DspDiagnostics.getJsonReport(), lane.coverageContext(context, row, dtype, verdict));
    }

    private static INDArray runRngOnNvrtc(SameDiff sd, SDVariable out) {
        assumeCudaJitBackendAvailable("NVRTC");
        sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
        return runRng(sd, out, LaneUnderTest.NVRTC);
    }

    private static INDArray runRngOnPtx(SameDiff sd, SDVariable out) {
        assumeCudaJitBackendAvailable("PTX");
        sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
        return runRng(sd, out, LaneUnderTest.PTX);
    }

    private static INDArray runWithNativeOracleOnNvrtc(SameDiff sd, SDVariable out, long seed) {
        assumeCudaJitBackendAvailable("NVRTC");
        sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
        return runWithNativeOracle(sd, out, seed, LaneUnderTest.NVRTC);
    }

    private static INDArray runWithNativeOracleOnPtx(SameDiff sd, SDVariable out, long seed) {
        assumeCudaJitBackendAvailable("PTX");
        sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
        return runWithNativeOracle(sd, out, seed, LaneUnderTest.PTX);
    }

    /** Builds a zero-TArg, two-tensor-input randomuniform: inputs are [shape, min, max], min/max
     *  carrying the output's exact storage dtype, matching the native op's own
     *  {@code boundsFromTArgs = (min==nullptr && max==nullptr) || numT()>=2} rule
     *  (uniform.cpp) and DynamicShapePlanCompiler's {@code integerBoundsFromTensors} gate
     *  (numTArgs==0 && dataInputs==2, describeRandomGenerationMap's tensor-bound branch,
     *  RandomGenerationContract.cpp:475). Only this tensor-bound
     *  path can express bounds a double TArg cannot represent exactly, e.g. INT64's full range. */
    private static SDVariable tensorBoundRandomUniform(SameDiff sd, SDVariable shape, DataType dtype,
            long min, long max) {
        SDVariable minT = sd.constant(Nd4j.createFromArray(new long[]{min}).castTo(dtype));
        SDVariable maxT = sd.constant(Nd4j.createFromArray(new long[]{max}).castTo(dtype));
        DynamicCustomOp op = new DynamicCustomOp("randomuniform", sd, new SDVariable[]{shape, minT, maxT}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                return Collections.singletonList(dtype);
            }
        };
        op.addIArgument(dtype.toInt());
        return op.outputVariable();
    }

    /** Same-dtype native oracle for {@link #tensorBoundRandomUniform}, executed directly (no
     *  SameDiff graph / DSP), writing into {@code expected}. */
    private static void nativeTensorBoundRandomUniform(long[] shape, DataType dtype, long min, long max,
            INDArray expected) {
        try (INDArray shapeArr = Nd4j.createFromArray(shape);
             INDArray minArr = Nd4j.createFromArray(new long[]{min}).castTo(dtype);
             INDArray maxArr = Nd4j.createFromArray(new long[]{max}).castTo(dtype)) {
            Nd4j.exec(new DynamicCustomOp("randomuniform", new INDArray[]{shapeArr, minArr, maxArr},
                    new INDArray[]{expected}, null, Collections.singletonList((long) dtype.toInt())));
        }
    }

    // ───────────────────────────────── distribution_uniform ─────────────────────────────────

    @ParameterizedTest(name = "uniform dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_uniform raw-bit parity / determinism")
    void testUniformRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype, UNIFORM_SIZE);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_uniform", "uniform dtype=" + dtype + " seed=" + seed);

            if (isBitExactDtype(dtype)) {
                Nd4j.getRandom().setSeed(seed);
                assertUniformAgainstRecord(seed == SEED_A ? UNIFORM_SEED_A_F32_BITS : UNIFORM_SEED_B_F32_BITS,
                        seed == SEED_A ? UNIFORM_SEED_A_F64_BITS : UNIFORM_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), resultFirst,
                        "uniform " + dtype + " seed=" + seed);
            } else {
                SameDiff sdSecond = ownedGraph();
                Nd4j.getRandom().setSeed(seed);
                SDVariable outSecond = sdSecond.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype, UNIFORM_SIZE);
                INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
                assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                        "uniform " + dtype + " seed=" + seed);
            }
        }
    }

    // ───────────────────────── randomuniform (modern declarable op, via DistributionUniform) ─────
    // Bit-exact, not determinism-only: uniform.cpp's fillRandomUniform_ dispatches real-typed
    // outputs through RandomLauncher::fillUniform -> NativeOpExecutioner::execRandom with
    // random::UniformDistribution -- the SAME native kernel enum the legacy distribution_uniform
    // op (opNumber 0) uses. Same seed/bounds/size therefore means bit-identical output, so this
    // reuses the UNIFORM_*_BITS golden arrays rather than deriving new ones.

    @ParameterizedTest(name = "modern randomuniform dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("randomuniform (modern declarable op, DistributionUniform) raw-bit parity")
    void testModernRandomUniformRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new DistributionUniform(sd, shape, UNIFORM_FROM, UNIFORM_TO, dtype).outputVariable();
            INDArray result = runWithNativeOracle(sd, out, seed);
            assertOpRanInPlan(sd, "randomuniform", "modern randomuniform dtype=" + dtype + " seed=" + seed);

            Nd4j.getRandom().setSeed(seed);
            assertUniformAgainstRecord(seed == SEED_A ? UNIFORM_SEED_A_F32_BITS : UNIFORM_SEED_B_F32_BITS,
                    seed == SEED_A ? UNIFORM_SEED_A_F64_BITS : UNIFORM_SEED_B_F64_BITS,
                    Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                    "modern randomuniform " + dtype + " seed=" + seed);
        }
    }

    // ───────────────────── randomuniform (modern declarable op) — integer storage widths ────────
    // helpers::fillRandomUniform_ dispatches over SD_NUMERIC_TYPES, so native CPU/CUDA always
    // supported every integer width here. The GPU lowerings (VulkanOpLowerings.cpp /
    // VulkanSegmentRecorder.cpp) admit every integer width into the
    // CUSTOM_UNIFORM_RANDOM carrier (the recorder's integerUniform gate, the lowering's matching
    // integerUniform gate, the module-text drawType derivation, and the narrowIntegerRecipe
    // dtype-mask bridge all cover 8/16/32/64-bit). This oracle is the same native same-dtype
    // DistributionUniform reference already used above for FLOAT/DOUBLE, generalized to every
    // integer width RandomGenerator.h::scaleUnitIntoIntegerRange supports. Bounds [0, 100] sit
    // inside every admitted signed and unsigned width (INT8's range alone is [-128, 127]), so the
    // same two TArgs exercise the shared emitIntegerRandomUniform span/scale/offset program
    // identically across the whole matrix without per-width special-casing in the test itself.
    @ParameterizedTest(name = "modern randomuniform integer dtype={0}")
    @EnumSource(value = DataType.class,
            // EnumSource resolves enum constants only; INT8/INT16/INT32/INT64/UINT8 are static aliases of these.
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform (modern declarable op, DistributionUniform) integer raw-bit parity")
    void testModernRandomUniformIntegerRawBitParity(DataType dtype) {
        final double min = 0.0;
        final double max = 100.0;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new DistributionUniform(sd, shape, min, max, dtype).outputVariable();
            INDArray result = runRng(sd, out);
            assertOpRanInPlan(sd, "randomuniform",
                    "modern randomuniform integer dtype=" + dtype + " seed=" + seed);

            try (INDArray nativeShape = Nd4j.createFromArray(result.shape());
                 INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                Nd4j.exec(new DistributionUniform(nativeShape, expected, min, max, dtype));
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i),
                            "modern randomuniform integer " + dtype + " seed=" + seed + " element " + i);
                }
            }
        }
    }

    // The central range graphs must subtract at storage width before treating
    // the span as unsigned. These spans exceed INT8's positive range; equal and
    // fractional TArgs also exercise the shared bound-bit conversion. Reversed
    // bounds are not reachable: DistributionUniform requires min <= max.
    @ParameterizedTest(name = "modern randomuniform signed span dtype={0}")
    @EnumSource(value = DataType.class, names = {"BYTE", "SHORT", "INT", "LONG"})
    @DisplayName("randomuniform signed/equal/fractional bounds match native raw bits")
    void testModernRandomUniformSignedSpanRawBitParity(DataType dtype) {
        double[][] bounds = {{-127.0, 126.0}, {-17.0, -17.0}, {-100.75, 100.75}};
        for (double[] range : bounds) {
            for (long seed : new long[]{SEED_A, SEED_B}) {
                SameDiff sd = ownedGraph();
                SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
                Nd4j.getRandom().setSeed(seed);
                SDVariable out = new DistributionUniform(sd, shape, range[0], range[1], dtype).outputVariable();
                INDArray result = runRng(sd, out);
                assertOpRanInPlan(sd, "randomuniform",
                        "signed span dtype=" + dtype + " from=" + range[0] + " to=" + range[1]);
                try (INDArray nativeShape = Nd4j.createFromArray(result.shape());
                     INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                    Nd4j.getRandom().setSeed(seed);
                    Nd4j.exec(new DistributionUniform(nativeShape, expected, range[0], range[1], dtype));
                    for (int i = 0; i < UNIFORM_SIZE; i++) {
                        assertEquals(expected.getLong(i), result.getLong(i),
                                "signed span " + dtype + " from=" + range[0] + " to=" + range[1]
                                        + " seed=" + seed + " element=" + i);
                    }
                }
            }
        }
    }

    // ── seed-IArg reapplication (ADR-0126) ─────────────────────────────────────
    // applySeedArgument (ops/declarable/helpers/random.h) resets the generator to
    // (seed, seed ^ 0xdeadbeef) immediately before the draw, on EVERY execution of a seeded op,
    // not only the first. That is a materially different claim from the seed loop above, which
    // only ever calls Nd4j.getRandom().setSeed(seed) once, before the graph is even built --
    // it never exercises a nonzero seed IArg on the op itself, so it cannot distinguish "the
    // context generator happened to start clean" from "the op re-seeds on every call". This test
    // sets randomuniform's own seed IArg (IArg 1, only read when numIArgs > 1 -- uniform.cpp:62)
    // and deliberately perturbs the context generator between repeated executions of the SAME
    // compiled plan: the seed IArg must still force identical raw bits every time, through
    // whichever of eager/frozen/replay phase DSP auto-compile has reached by that call (the same
    // repeated-outputSingle loop testTritonTokenSampleRawBitParity below uses to cross all three).
    // The seed ordinal itself comes from the one shared DSL row (KernelSpec::randomSeedArgument,
    // kernelspec::describeRandomSeedArgument -- RandomGenerationContract.h), consumed here via
    // MlirCpuGraphBackend.cpp::executeSegment, the CPU-MLIR lane's one consumer of that row.
    @ParameterizedTest(name = "randomuniform seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("randomuniform seed IArg (IArg 1) resets the generator before every execution, not only the first")
    void testModernRandomUniformSeedArgumentReappliedEveryExecution(DataType dtype) {
        SameDiff sd = ownedGraph();
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
        DistributionUniform op = new DistributionUniform(sd, shape, UNIFORM_FROM, UNIFORM_TO, dtype);
        op.addIArgument((int) SEED_A);
        SDVariable out = op.outputVariable();
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        try (INDArray nativeShape = Nd4j.createFromArray(new long[]{UNIFORM_SIZE});
             INDArray expected = Nd4j.createUninitialized(dtype, UNIFORM_SIZE)) {
            DistributionUniform nativeOp = new DistributionUniform(nativeShape, expected, UNIFORM_FROM, UNIFORM_TO, dtype);
            nativeOp.addIArgument((int) SEED_A);
            // An unrelated prior context-generator state: the oracle call below must only pass
            // because the seed IArg itself resets the generator, not because it happened to
            // start clean.
            Nd4j.getRandom().setSeed(999L);
            Nd4j.exec(nativeOp);
            long[] expectedBits = rawBitSignature(expected, dtype);

            // Drive the plan to its compiled kernel once, before the loop below, so every loop
            // execution is audited as compiled. The lifecycle executions change nothing the loop
            // depends on: the seed IArg itself resets the generator to (SEED_A,
            // SEED_A^0xdeadbeef) before every execution's draw (ADR-0126, applySeedArgument).
            executeUntilCompiled(sd, out, Collections.emptyMap(), "randomuniform seed-reapply warm-up dtype=" + dtype);

            for (int execution = 0; execution < 8; execution++) {
                // Perturb the context generator between calls: without the seed IArg override,
                // this alone would change the draw. The seed IArg must win every time regardless.
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = sd.outputSingle(Collections.emptyMap(), out.name());
                String context = "randomuniform seed-reapply dtype=" + dtype + " execution=" + execution;
                assertRngCompiled(sd, "randomuniform", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
            }
        }
    }

    // ───────────────────── random_gamma (modern declarable op) ───────────────────────────────
    // helpers/random_samplers.h's sampleGamma is NOT legacy random_ops.h::CounterSampling's
    // GammaDistribution: modern draws streamUniform(element*65536 + drawCursor++, masked wrap),
    // boosts the final draw with sd_pow(u, 1/alpha) (not exp(log(u)/alpha)), maps
    // !(alpha>0)||!(beta>0) uniformly to NaN (legacy splits !(beta>0)->NaN vs !(alpha>0)->0), and
    // broadcasts alpha/beta by true modulo cycling (i % parameters), not an exact-length match.
    // RandomGenerationContract.cpp::describeRandomGenerationSchedule compiles this row
    // (RandomScheduleBuilder::modernDraw, the modern-branch handling of the POISSON/GAMMA case):
    // modern Poisson/Gamma element-stream, parameter-broadcast, and seed schedule. Every lane
    // reaching describeRandomGenerationSchedule generically -- CPU-MLIR, Vulkan, and Triton's
    // buildTritonRandomModule (the shared RandomGenerationScheduleLane<V> interpreter, not a
    // per-op special case) -- compiles it. This test encodes that target behavior exactly.
    @ParameterizedTest(name = "modern random_gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_gamma (modern declarable op, helpers/random_samplers.h) raw-bit parity")
    void testModernRandomGammaRawBitParity(DataType dtype) {
        final int outputSize = 8;
        // 3 alpha/beta values cycle (i % parameters) across 8 outputs: a non-divisible broadcast,
        // which only the modern modulo rule (not legacy's exact-length requirement) permits.
        // Index 1 (alpha<=0, beta>0) and index 2 (beta<=0) probe the modern invalid-domain split.
        double[] alphaValues = {2.0, 0.0, 3.0};
        double[] betaValues = {1.5, 3.0, -0.5};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRng(sd, out);
            assertOpRanInPlan(sd, "random_gamma", "modern random_gamma dtype=" + dtype + " seed=" + seed);

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % alphaValues.length;
                    if (!(alphaValues[p] > 0) || !(betaValues[p] > 0)) {
                        assertTrue(Double.isNaN(expected.getDouble(i)),
                                "native oracle invalid-domain element " + i + " should be NaN");
                        assertTrue(Double.isNaN(result.getDouble(i)),
                                "compiled invalid-domain element " + i + " should be NaN, dtype=" + dtype
                                        + " seed=" + seed);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i),
                            "modern random_gamma " + dtype + " seed=" + seed + " element " + i + " native="
                                    + Arrays.toString(expected.toDoubleVector()) + " compiled="
                                    + Arrays.toString(result.toDoubleVector()));
                }
            }
        }
    }

    // ── non-trailing broadcast (alpha [2,3] vs beta [2,1]) ───────────────────────────────────
    // helpers/impl/random.cpp::randomParameter (shared by the CPU and CUDA fillRandomGamma_/
    // fillRandomPoisson_ instantiations) resolves a genuine shape mismatch -- e.g. alpha [2,3]
    // against beta [2,1] -- by MATERIALIZING beta to the broadcast shape [2,3] first:
    //   if (shape::equalsSoft(values->shapeInfo(), shapeInfo)) parameter->assign(values);
    //   else { ...; parameter->applyTrueBroadcast(BroadcastOpsTuple::Assign(), cast, parameter); }
    // (randomParameter, libnd4j/include/ops/declarable/helpers/impl/random.cpp:29-40). Only
    // AFTER that materialization does it index with flat modulo (cpu/random.cpp:58,
    // cuda/random.cu:58-59: "p = i % parameters" against the MATERIALIZED array's own length,
    // 6, not beta's raw length, 2). So for full output flat position i (output shape
    // [4,2,3] here), native reads beta[(i % 6) / 3][0] -- beta's row, broadcasting across every
    // column.
    //
    // RandomGenerationContract.cpp's parameter() lambda derives paramShape -- the broadcast of
    // every parameter tensor's own shape, i.e. the trailing suffix of outputShape the op's own
    // DECLARE_SHAPE_FN appends -- and resolves each tensor's read via the DSL's existing
    // broadcast-read helpers (kernelExprRead/kernelExprPosition), the same numpy-style coordinate
    // mapping applyTrueBroadcast uses natively. describeRandomGenerationSchedule's signature
    // (RandomGenerationContract.h:256) carries per-tensor shapes (std::vector<std::vector<int64_t>>
    // inputShapes) and the output shape, not only flat lengths. A lambda that
    // instead read each parameter tensor with a flat "position % inputLengths[tensor(i)]" --
    // beta's own RAW length (2), not the broadcast-materialized length (6) -- would only agree
    // with native when every parameter tensor already shared the exact same raw shape (the
    // testModernRandomGammaBroadcastTensorParametersRawBitParity case above, alpha and beta both
    // [2,3]); this test asserts real bit-for-bit parity for the non-trailing-broadcast case.
    @ParameterizedTest(name = "modern random_gamma broadcast non-trailing [2,3] vs [2,1] dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("random_gamma (modern declarable op): alpha [2,3] vs beta [2,1] singleton-dim broadcast")
    void testModernRandomGammaNonTrailingBroadcastRawBitParity(DataType dtype) {
        double[][] alphaValues = {{2.0, 1.5, 3.0}, {0.5, 4.0, 2.5}};
        double[][] betaValues = {{1.5}, {2.0}};
        long[] expectedShape = {4, 2, 3};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{4}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRng(sd, out);
            String context = "non-trailing-broadcast random_gamma dtype=" + dtype + " seed=" + seed;
            assertOpRanInPlan(sd, "random_gamma", context);
            assertEquals(Arrays.toString(expectedShape), Arrays.toString(result.shape()),
                    context + ": output shape must be explicit-shape ++ broadcast(alpha,beta).shape");

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{4})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                assertDeterministic(rawBitSignature(expected, dtype), rawBitSignature(result, dtype), context);
            }
        }
    }

    // ── seed-IArg reapplication (ADR-0126) ─────────────────────────────────────
    // See testModernRandomUniformSeedArgumentReappliedEveryExecution above for the full design
    // note. random_gamma's seed IArg is IArg 0, applied unconditionally whenever any IArgs are
    // present at all (gamma.cpp:45: "if (block.getIArguments()->size())"), unlike randomuniform's
    // "> 1" gate -- RandomGamma's own int... seeds constructor already appends it directly.
    @ParameterizedTest(name = "random_gamma seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_gamma seed IArg (IArg 0) resets the generator before every execution, not only the first")
    void testModernRandomGammaSeedArgumentReappliedEveryExecution(DataType dtype) {
        final int outputSize = 8;
        double[] alphaValues = {2.0, 1.5, 3.0};
        double[] betaValues = {1.5, 3.0, 0.8};
        SameDiff sd = ownedGraph();
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
        SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
        SDVariable out = new RandomGamma(sd, shape, alpha, beta, (int) SEED_A).outputVariable();
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
             INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            // Same lifecycle reasoning as testModernRandomUniformSeedArgumentReappliedEveryExecution
            // above: random_gamma's seed IArg resets the generator before every draw.
            executeUntilCompiled(sd, out, Collections.emptyMap(), "random_gamma seed-reapply warm-up dtype=" + dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = sd.outputSingle(Collections.emptyMap(), out.name());
                String context = "random_gamma seed-reapply dtype=" + dtype + " execution=" + execution;
                assertRngCompiled(sd, "random_gamma", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
            }
        }
    }

    // ── broadcast: genuinely tensor-shaped (rank-2) alpha/beta, non-scalar explicit shape ────
    // Every random_gamma test above uses a rank-1 alpha/beta that is shorter than the output
    // (a "vector cycling" broadcast) or a bare scalar-sized shape. This test instead makes BOTH
    // operands non-scalar: alpha/beta are [2,3] tensors and the explicit output shape is itself
    // [4] (not a single-element shape), so the two concatenate per random_gamma's own
    // DECLARE_SHAPE_FN (gamma.cpp): shape.push_back for every rank of the alpha/beta broadcast
    // shape onto the explicit shape vector, i.e. output = shape ++ broadcast(alpha.shape,
    // beta.shape) = [4,2,3] (24 elements). helpers/cpu/random.cpp::fillRandomGamma_ (and the CUDA
    // twin) then index the broadcast parameter for FULL flat output element i as
    // alphaBuf[i % parameters] with parameters = alphas->lengthOf() = 6 -- the same flat-modulo
    // rule RandomGenerationContract.cpp::describeRandomGenerationSchedule applies
    // (position % inputLengths[tensor(i)]) for the compiled lanes. Because alpha/beta's length
    // (6) equals the trailing-dims block size exactly, i % 6 recovers the trailing [2,3]
    // coordinate for every one of the 24 output elements (full coverage, not a partial prefix
    // like the vector-cycling test above). All alpha/beta values are strictly positive (no
    // invalid-domain NaN elements), so the whole array can be compared bit-for-bit -- NaN
    // payload bits are not portable across implementations, which is why the invalid-domain
    // tests above compare by value instead. HALF/BFLOAT16 are included specifically because this
    // exercises the fixed CpuRandomProgram.cpp castStorage-before-store gap: compute stayed at
    // FLOAT/DOUBLE width end to end and was stored raw into a narrower HALF/BFLOAT16 buffer
    // without a final narrowing cast, corrupting every narrow-dtype element.
    @ParameterizedTest(name = "modern random_gamma broadcast tensor alpha/beta dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("random_gamma (modern declarable op) raw-bit parity: [2,3] tensor alpha/beta broadcast over shape [4]")
    void testModernRandomGammaBroadcastTensorParametersRawBitParity(DataType dtype) {
        double[][] alphaValues = {{2.0, 1.5, 3.0}, {0.5, 4.0, 2.5}};
        double[][] betaValues = {{1.5, 3.0, 0.8}, {2.0, 1.0, 2.2}};
        long[] expectedShape = {4, 2, 3};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{4}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRng(sd, out);
            String context = "broadcast random_gamma dtype=" + dtype + " seed=" + seed;
            assertOpRanInPlan(sd, "random_gamma", context);
            assertEquals(Arrays.toString(expectedShape), Arrays.toString(result.shape()),
                    context + ": output shape must be explicit-shape ++ broadcast(alpha,beta).shape");

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{4})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                assertDeterministic(rawBitSignature(expected, dtype), rawBitSignature(result, dtype), context);
            }
        }
    }

    // ──────────────────── random_poisson (modern declarable op) ──────────────────────────────
    // Same shared-gap history as testModernRandomGammaRawBitParity above: modern
    // helpers/random_samplers.h::samplePoisson draws via the element*65536+cursor stream and its
    // PTRS branch calls sd_lgamma directly (not legacy's hand-stabilized poissonLogBound series),
    // and splits invalid domains as lambda==0 -> 0, lambda<0 or NaN -> NaN (legacy instead maps
    // ANY !(lambda>0) to 0). Now compiles on every lane reaching describeRandomGenerationSchedule
    // generically, Triton included -- see testModernRandomGammaRawBitParity's comment above.
    @ParameterizedTest(name = "modern random_poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_poisson (modern declarable op, helpers/random_samplers.h) raw-bit parity")
    void testModernRandomPoissonRawBitParity(DataType dtype) {
        final int outputSize = 8;
        // 3 rate values cycle (i % parameters) across 8 outputs (non-divisible broadcast).
        // rateValues[1]=0 probes modern's lambda==0 -> 0; rateValues[2]<0 probes lambda<0 -> NaN,
        // both of which diverge from legacy CounterSampling's blanket !(lambda>0) -> 0 rule.
        double[] rateValues = {4.0, 0.0, -3.0};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomPoisson(sd, shape, rate).outputVariable();
            INDArray result = runRng(sd, out);
            assertOpRanInPlan(sd, "random_poisson", "modern random_poisson dtype=" + dtype + " seed=" + seed);

            try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % rateValues.length;
                    if (rateValues[p] < 0) {
                        assertTrue(Double.isNaN(expected.getDouble(i)),
                                "native oracle lambda<0 element " + i + " should be NaN");
                        assertTrue(Double.isNaN(result.getDouble(i)),
                                "compiled lambda<0 element " + i + " should be NaN, dtype=" + dtype
                                        + " seed=" + seed);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i),
                            "modern random_poisson " + dtype + " seed=" + seed + " element " + i + " native="
                                    + Arrays.toString(expected.toDoubleVector()) + " compiled="
                                    + Arrays.toString(result.toDoubleVector()));
                }
            }
        }
    }

    // ── seed-IArg reapplication (ADR-0126) ─────────────────────────────────────
    // See testModernRandomUniformSeedArgumentReappliedEveryExecution above for the full design
    // note. random_poisson's seed IArg is IArg 0, applied unconditionally whenever any IArgs
    // are present (poisson.cpp:37: "if (block.getIArguments()->size())"), exactly like
    // random_gamma above -- RandomPoisson's own int... seeds constructor appends it directly.
    @ParameterizedTest(name = "random_poisson seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_poisson seed IArg (IArg 0) resets the generator before every execution, not only the first")
    void testModernRandomPoissonSeedArgumentReappliedEveryExecution(DataType dtype) {
        final int outputSize = 8;
        double[] rateValues = {4.0, 2.5, 6.0};
        SameDiff sd = ownedGraph();
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
        SDVariable out = new RandomPoisson(sd, shape, rate, (int) SEED_A).outputVariable();
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);

        try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            // Same lifecycle reasoning as testModernRandomUniformSeedArgumentReappliedEveryExecution
            // above: random_poisson's seed IArg resets the generator before every draw.
            executeUntilCompiled(sd, out, Collections.emptyMap(), "random_poisson seed-reapply warm-up dtype=" + dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = sd.outputSingle(Collections.emptyMap(), out.name());
                String context = "random_poisson seed-reapply dtype=" + dtype + " execution=" + execution;
                assertRngCompiled(sd, "random_poisson", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
            }
        }
    }

    // ── broadcast: genuinely tensor-shaped (rank-2) rate, non-scalar explicit shape ──────────
    // Same non-scalar-both-operands case as testModernRandomGammaBroadcastTensorParametersRawBitParity
    // above, for random_poisson: rate is a [2,3] tensor and the explicit shape is [4], so per
    // random_poisson's own DECLARE_SHAPE_FN (poisson.cpp) the output shape is
    // shape ++ lambda.shape = [4,2,3] (24 elements), and helpers/cpu/random.cpp::fillRandomPoisson_
    // indexes the full flat output element i as lambdaBuf[i % parameters] with
    // parameters = lambdas->lengthOf() = 6, giving full (not partial-prefix) broadcast coverage
    // since 6 equals the trailing [2,3] block size exactly. All rate values are strictly
    // positive (no lambda<=0 invalid-domain elements), so the whole array is compared bit-for-bit
    // rather than by value -- see the comment on the gamma broadcast test above for why. HALF/
    // BFLOAT16 are included for the same castStorage-before-store regression coverage reason.
    @ParameterizedTest(name = "modern random_poisson broadcast tensor rate dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("random_poisson (modern declarable op) raw-bit parity: [2,3] tensor rate broadcast over shape [4]")
    void testModernRandomPoissonBroadcastTensorParametersRawBitParity(DataType dtype) {
        double[][] rateValues = {{4.0, 2.5, 6.0}, {1.5, 5.0, 3.5}};
        long[] expectedShape = {4, 2, 3};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{4}));
            SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomPoisson(sd, shape, rate).outputVariable();
            INDArray result = runRng(sd, out);
            String context = "broadcast random_poisson dtype=" + dtype + " seed=" + seed;
            assertOpRanInPlan(sd, "random_poisson", context);
            assertEquals(Arrays.toString(expectedShape), Arrays.toString(result.shape()),
                    context + ": output shape must be explicit-shape ++ lambda.shape");

            try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{4})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr))[0];
                assertDeterministic(rawBitSignature(expected, dtype), rawBitSignature(result, dtype), context);
            }
        }
    }

    // ───────────────────────────────── distribution_binomial ─────────────────────────────────

    @ParameterizedTest(name = "binomial dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_binomial raw-bit parity / determinism")
    void testBinomialRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, BINOMIAL_SIZE);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_binomial", "binomial dtype=" + dtype + " seed=" + seed);

            if (isBitExactDtype(dtype)) {
                if (dtype == DataType.FLOAT) {
                    int[] expected = seed == SEED_A ? BINOMIAL_SEED_A_F32_BITS : BINOMIAL_SEED_B_F32_BITS;
                    for (int i = 0; i < BINOMIAL_SIZE; i++) {
                        assertEquals(expected[i], Float.floatToRawIntBits(resultFirst.getFloat(i)),
                                "binomial FLOAT seed=" + seed + " element " + i);
                    }
                } else {
                    long[] expected = seed == SEED_A ? BINOMIAL_SEED_A_F64_BITS : BINOMIAL_SEED_B_F64_BITS;
                    for (int i = 0; i < BINOMIAL_SIZE; i++) {
                        assertEquals(expected[i], Double.doubleToRawLongBits(resultFirst.getDouble(i)),
                                "binomial DOUBLE seed=" + seed + " element " + i);
                    }
                }
            } else {
                SameDiff sdSecond = ownedGraph();
                Nd4j.getRandom().setSeed(seed);
                SDVariable outSecond =
                        sdSecond.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, BINOMIAL_SIZE);
                INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
                assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                        "binomial " + dtype + " seed=" + seed);
            }
        }
    }

    // ───────────────────────────────── distribution_bernoulli ─────────────────────────────────

    @ParameterizedTest(name = "bernoulli dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_bernoulli raw-bit parity / determinism")
    void testBernoulliRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().bernoulli(BERNOULLI_PROB, dtype, BERNOULLI_SIZE);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_bernoulli", "bernoulli dtype=" + dtype + " seed=" + seed);

            if (isBitExactDtype(dtype)) {
                if (dtype == DataType.FLOAT) {
                    int[] expected = seed == SEED_A ? BERNOULLI_SEED_A_F32_BITS : BERNOULLI_SEED_B_F32_BITS;
                    for (int i = 0; i < BERNOULLI_SIZE; i++) {
                        assertEquals(expected[i], Float.floatToRawIntBits(resultFirst.getFloat(i)),
                                "bernoulli FLOAT seed=" + seed + " element " + i);
                    }
                } else {
                    long[] expected = seed == SEED_A ? BERNOULLI_SEED_A_F64_BITS : BERNOULLI_SEED_B_F64_BITS;
                    for (int i = 0; i < BERNOULLI_SIZE; i++) {
                        assertEquals(expected[i], Double.doubleToRawLongBits(resultFirst.getDouble(i)),
                                "bernoulli DOUBLE seed=" + seed + " element " + i);
                    }
                }
            } else {
                SameDiff sdSecond = ownedGraph();
                Nd4j.getRandom().setSeed(seed);
                SDVariable outSecond = sdSecond.random().bernoulli(BERNOULLI_PROB, dtype, BERNOULLI_SIZE);
                INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
                assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                        "bernoulli " + dtype + " seed=" + seed);
            }
        }
    }

    // ───────────────────────────────── distribution_gaussian ─────────────────────────────────

    @ParameterizedTest(name = "gaussian dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gaussian raw-bit parity (DOUBLE) / determinism (others)")
    void testGaussianRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_gaussian", "gaussian dtype=" + dtype + " seed=" + seed);

            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertGaussianAgainstRecord(seed == SEED_A ? GAUSSIAN_SEED_A_F64_BITS : GAUSSIAN_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), resultFirst,
                        "gaussian DOUBLE seed=" + seed);
            } else {
                SameDiff sdSecond = ownedGraph();
                Nd4j.getRandom().setSeed(seed);
                SDVariable outSecond = sdSecond.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
                INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
                assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                        "gaussian " + dtype + " seed=" + seed);
            }
        }
    }

    // ───────────────────────────────── distribution_truncated ─────────────────────────────────

    @ParameterizedTest(name = "truncated dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_truncated raw-bit parity (DOUBLE) / determinism (others) -- Vulkan-fix regression gate")
    void testTruncatedRawBitParity(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, TRUNCATED_SIZE);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_truncated", "truncated dtype=" + dtype + " seed=" + seed);

            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertTruncatedAgainstRecord(seed == SEED_A ? TRUNCATED_SEED_A_F64_BITS : TRUNCATED_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), resultFirst,
                        "truncated DOUBLE seed=" + seed);
            } else {
                SameDiff sdSecond = ownedGraph();
                Nd4j.getRandom().setSeed(seed);
                SDVariable outSecond =
                        sdSecond.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, TRUNCATED_SIZE);
                INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
                assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                        "truncated " + dtype + " seed=" + seed);
            }
        }
    }

    // ───────────────────────────────── distribution_gamma (native parity + determinism) ───────

    @ParameterizedTest(name = "gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gamma same-dtype native parity and determinism")
    void testGammaDeterminism(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_gamma", "gamma dtype=" + dtype + " seed=" + seed);

            SameDiff sdSecond = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "gamma " + dtype + " seed=" + seed);
        }
    }

    // ───────────────────────────────── distribution_poisson (native parity + determinism) ─────

    @ParameterizedTest(name = "poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_poisson same-dtype native parity and determinism")
    void testPoissonDeterminism(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().poisson(4.0, dtype, 16);
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "distribution_poisson", "poisson dtype=" + dtype + " seed=" + seed);

            SameDiff sdSecond = ownedGraph();
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().poisson(4.0, dtype, 16);
            INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "poisson " + dtype + " seed=" + seed);
        }
    }

    // ───────────────────────────────── token_sample (native parity + compiled-slot proof) ─────────────

    /** Positive seeds are constructor arguments, not mutable generator state. Compare
     *  direct custom-op dispatch with the actual compiled token-sampling slot over replay. */
    @ParameterizedTest(name = "token_sample dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("token_sample native parity, compiled-slot proof and determinism")
    void testTokenSampleDeterminism(DataType dtype) {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            try (INDArray logitsFirst = Nd4j.linspace(-3.0, 3.0, 32, dtype);
                 INDArray sampledFirst = Nd4j.exec(new TokenSample(logitsFirst, 1.0, 8, 0.9, seed))[0];
                 INDArray logitsSecond = Nd4j.linspace(-3.0, 3.0, 32, dtype);
                 INDArray sampledSecond = Nd4j.exec(new TokenSample(logitsSecond, 1.0, 8, 0.9, seed))[0];
                 SameDiff sd = SameDiff.create()) {
                String context = "token_sample dtype=" + dtype + " seed=" + seed;
                assertDeterministic(rawBitSignature(sampledFirst, sampledFirst.dataType()),
                        rawBitSignature(sampledSecond, sampledSecond.dataType()), context);
                SDVariable logits = sd.placeHolder("logits", dtype, logitsFirst.shape());
                SDVariable out = new TokenSample(sd, logits, 1.0, 8, 0.9, seed).outputVariable();
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                // token_sample's seed is a constructor IArg, not a draw from the shared
                // Nd4j.getRandom() generator (see the method javadoc above), so the lifecycle
                // executions carry none of runRng's stream-shift risk. The plan is driven to its
                // compiled kernel (with the MLIR CPU JIT override on native CPU) exactly once
                // before the replay loop below -- never inside it -- so every replay iteration's
                // assertRngCompiled sees the same compiled plan.
                executeUntilCompiled(sd, out, Map.of("logits", logitsFirst), context);
                for (int replay = 0; replay < 8; replay++) {
                    INDArray actual = sd.outputSingle(Map.of("logits", logitsFirst), out.name());
                    assertEquals(sampledFirst.dataType(), actual.dataType(), context + ": token dtype");
                    assertTrue(Arrays.equals(sampledFirst.shape(), actual.shape()), context + ": token shape");
                    assertDeterministic(rawBitSignature(sampledFirst, sampledFirst.dataType()),
                            rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                    assertRngCompiled(sd, "token_sample", context + " replay=" + replay);
                }
            }
        }
    }

    // CPU-MLIR token sampler feature parity.
    // The existing testTokenSampleDeterminism and executeUntilCompiled harness supply the
    // native oracle, opt-in MLIR CPU JIT placement and proof of an actual compiled invocation.
    // These tests never force a graph execution mode or adjust production execution order.
    private static void assertCpuTokenSampler312Audit(SameDiff sd, int expectedSamplers, boolean multiSlot,
                                                       String context) {
        DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context);
        int samplers = 0;
        int compiledOperations = 0;
        boolean samplerWithSibling = false;
        for (int segment = 0; segment < handle.numSegments(); segment++) {
            String backend = handle.segmentCompiledBackend(segment);
            assertEquals(MLIR_CPU, backend, context + ": segment owner");
            String json = handle.segmentCompilationAudit(segment);
            assertTrue(json != null && !json.isEmpty(), context + ": missing audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertEquals(backend, audit.get("compiledByBackend").getAsString(), context + ": " + json);
            int operations = 0;
            int segmentSamplers = 0;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": native supply is not compiled parity: " + op);
                operations++;
                if ("token_sample".equals(op.get("opName").getAsString())) segmentSamplers++;
            }
            samplers += segmentSamplers;
            compiledOperations += operations;
            samplerWithSibling |= segmentSamplers > 0 && operations > 1;
        }
        assertEquals(expectedSamplers, samplers, context + ": every sampler audited exactly once");
        if (multiSlot) {
            // A stateful draw is its own ordered dispatch on every lane (kernelspec::planDispatchRange,
            // RowDispatchRange.cpp: "a stateful draw needs its own ordered dispatch"), so one kernel
            // never holds two dispatches' RUNTIME_STATE operands: a sampler is never fused with a
            // sibling slot or with another sampler. The siblings compile around it in the same plan,
            // and the draws stay ordered by the generator checks the caller makes on every replay.
            assertFalse(samplerWithSibling, context + ": a sampler must be its own dispatch, never fused with a sibling");
            assertTrue(compiledOperations > samplers,
                    context + ": the samplers' sibling slots must compile in the same plan");
        }
        assertEquals(0, handle.lastExecSegmentsFailed(), context + ": segment failures");
    }

    private static TokenSample cpuTokenSampler312Native(INDArray logits, INDArray mask, double temperature,
                                                        int topK, double topP, long seed, int minTokens,
                                                        int generated, long[] suppressed) {
        TokenSample op = new TokenSample(logits, temperature, topK, topP, seed);
        if (mask != null) op.withTokenMask(mask);
        return op.withStopTokenSuppression(minTokens, generated, suppressed);
    }

    // Check the complete persistent RNG state after EVERY call, not just tokens. In particular,
    // a batched call advances once, not once per output row. Comparing the next draw as well
    // catches a stream that happens to land in the same token bucket on the first call.
    private static void cpuTokenSampler312SingleCase(DataType dtype, long seed, boolean greedy,
                                                      int policy, int rank) {
        final int vocab = 65;
        final int rows = rank == 1 ? 1 : 3;
        final int seqLen = rank == 3 ? 2 : 1;
        long[] allIds = new long[vocab + 2];
        for (int id = 0; id < vocab; id++) allIds[id] = id;
        allIds[vocab] = -1;
        allIds[vocab + 1] = vocab;
        long[] suppressed = policy == 0 ? new long[0] : policy == 2 ? allIds :
                new long[]{-1, 0, 2, 31, 32, 64, 65, 0}; // boundaries, duplicates, out-of-range
        int generated = policy == 3 ? 3 : 0; // closed policy gate versus minNewTokens=3
        int minTokens = policy == 4 ? 0 : 3;
        double temperature = greedy ? 0.0 : policy == 4 ? 0.0 : 0.7;
        int topK = greedy ? 0 : 7;
        double topP = greedy ? 0.0 : 0.8;
        long[] shape = rank == 1 ? new long[]{vocab} : rank == 2 ? new long[]{rows, vocab} :
                new long[]{rows, seqLen, vocab};
        String context = "CPU token_sample dtype=" + dtype + " seed=" + seed + " greedy=" + greedy
                + " policy=" + policy + " rank=" + rank;
        try (INDArray flat = Nd4j.linspace(-3.0, 3.0, rows * seqLen * vocab, dtype);
             INDArray dense = flat.reshape(shape);
             INDArray backing = Nd4j.linspace(-3.0, 3.0, 2 * (rows * seqLen * vocab + 1), dtype);
             INDArray stepped = backing.get(NDArrayIndex.interval(1, 2, 2 * rows * seqLen * vocab + 1));
             INDArray logits = policy == 3 ? stepped.reshape(shape) : dense.dup(policy == 1 ? 'f' : 'c');
             INDArray maskBacking = Nd4j.createFromArray(99, -2, 99, -1, 99, -1, 99);
             INDArray mask = maskBacking.get(NDArrayIndex.interval(1, 2, 6));
             SameDiff sd = SameDiff.create()) {
            // Shared, packed allow mask excludes id 0 too; rank-3 samples ONLY the last position.
            INDArray activeMask = policy == 1 || policy == 2 ? mask : null;
            long[] inputBits = rawBitSignature(logits, dtype);
            SDVariable input = sd.placeHolder("ts312_logits", dtype, shape);
            TokenSample op;
            Map<String, INDArray> placeholders;
            if (activeMask != null) {
                SDVariable maskInput = sd.placeHolder("ts312_mask", DataType.INT32, mask.shape());
                op = new TokenSample(sd, input, maskInput, temperature, topK, topP, seed);
                placeholders = Map.of("ts312_logits", logits, "ts312_mask", mask);
            } else {
                op = new TokenSample(sd, input, temperature, topK, topP, seed);
                placeholders = Map.of("ts312_logits", logits);
            }
            op.withStopTokenSuppression(minTokens, generated, suppressed);
            SDVariable out = op.outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Nd4j.getRandom().setSeed(SEED_B);
            executeUntilCompiled(sd, out, placeholders, context);
            for (int replay = 0; replay < 8; replay++) {
                long root = Nd4j.getRandom().rootState();
                long node = Nd4j.getRandom().nodeState();
                try (INDArray nativeOut = Nd4j.exec(cpuTokenSampler312Native(logits, activeMask, temperature,
                        topK, topP, seed, minTokens, generated, suppressed))[0]) {
                    long expectedRoot = Nd4j.getRandom().rootState();
                    long expectedNode = Nd4j.getRandom().nodeState();
                    Nd4j.getRandom().setStates(root, node);
                    INDArray actual = sd.outputSingle(placeholders, out.name());
                    assertEquals(nativeOut.dataType(), actual.dataType(), context + ": output dtype");
                    assertTrue(Arrays.equals(nativeOut.shape(), actual.shape()), context + ": output shape");
                    assertDeterministic(rawBitSignature(nativeOut, nativeOut.dataType()),
                            rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                    assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": native post-call root");
                    assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": native post-call node");
                    if (seed > 0 || greedy) {
                        assertEquals(root, expectedRoot, context + ": no root consumption");
                        assertEquals(node, expectedNode, context + ": no node consumption");
                    } else {
                        assertTrue(node != expectedNode, context + ": CONTEXT_ROOT must advance even if all suppressed");
                    }
                    if (policy == 2) {
                        for (long token : actual.toLongVector()) assertEquals(vocab, token, context + ": no candidate");
                    }
                    assertCpuTokenSampler312Audit(sd, 1, false, context);
                    assertDeterministic(inputBits, rawBitSignature(logits, dtype), context + ": read-only logits");
                }
            }
        }
    }

    @ParameterizedTest(name = "CPU token_sample CONTEXT_ROOT dtype={0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void testCpuTokenSampler312ContextRoot(DataType dtype) {
        assumeTrue(isNativeCpuBackend(), "CPU-MLIR test; select -Dbackend.artifactId=nd4j-native");
        for (long seed : new long[]{0L, -7L}) {
            for (boolean greedy : new boolean[]{false, true}) {
                cpuTokenSampler312SingleCase(dtype, seed, greedy, 0, 3);
            }
        }
    }

    @ParameterizedTest(name = "CPU token_sample suppression dtype={0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void testCpuTokenSampler312SuppressedIds(DataType dtype) {
        assumeTrue(isNativeCpuBackend(), "CPU-MLIR test; select -Dbackend.artifactId=nd4j-native");
        for (int policy = 1; policy <= 4; policy++) {
            for (boolean greedy : new boolean[]{false, true}) {
                long seed = policy % 2 == 0 ? 0L : SEED_A;
                cpuTokenSampler312SingleCase(dtype, seed, greedy, policy, policy == 3 ? 1 : policy == 4 ? 2 : 3);
            }
        }
    }

    @ParameterizedTest(name = "CPU token_sample multi-slot dtype={0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void testCpuTokenSampler312MultiSlot(DataType dtype) {
        assumeTrue(isNativeCpuBackend(), "CPU-MLIR test; select -Dbackend.artifactId=nd4j-native");
        for (long seed : new long[]{0L, SEED_A}) {
            String context = "CPU token_sample multi-slot dtype=" + dtype + " seed=" + seed;
            long[] suppressed = {0, 31, 32, 64, 65, -1};
            try (INDArray flat = Nd4j.linspace(-3.0, 3.0, 3 * 65, dtype);
                 INDArray logits = flat.reshape(3, 65);
                 SameDiff sd = SameDiff.create()) {
                SDVariable input = sd.placeHolder("ts312_input", dtype, logits.shape());
                SDVariable transformed = input.add("ts312_producer", 0.25);
                TokenSample firstOp = new TokenSample(sd, transformed, 0.7, 7, 0.8, seed);
                firstOp.withStopTokenSuppression(3, 0, suppressed);
                SDVariable first = firstOp.outputVariable();
                // The second sampler depends on the first through a normal CAST slot. Both
                // CONTEXT_ROOT calls must observe the same live generator, advanced in order.
                SDVariable second = new TokenSample(sd, first.castTo(dtype), 0.9, 2, 0.8, seed).outputVariable();
                SDVariable out = first.add("ts312_consumer", second);
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> placeholders = Map.of("ts312_input", logits);
                Nd4j.getRandom().setSeed(SEED_B);
                executeUntilCompiled(sd, out, placeholders, context);
                for (int replay = 0; replay < 8; replay++) {
                    long root = Nd4j.getRandom().rootState();
                    long node = Nd4j.getRandom().nodeState();
                    try (INDArray nativeLogits = logits.add(0.25);
                         INDArray nativeFirst = Nd4j.exec(cpuTokenSampler312Native(nativeLogits, null, 0.7,
                                 7, 0.8, seed, 3, 0, suppressed))[0];
                         INDArray nativeSecondLogits = nativeFirst.castTo(dtype);
                         INDArray nativeSecond = Nd4j.exec(new TokenSample(nativeSecondLogits, 0.9, 2, 0.8, seed))[0];
                         INDArray expected = nativeFirst.add(nativeSecond)) {
                        long expectedRoot = Nd4j.getRandom().rootState();
                        long expectedNode = Nd4j.getRandom().nodeState();
                        Nd4j.getRandom().setStates(root, node);
                        INDArray actual = sd.outputSingle(placeholders, out.name());
                        assertEquals(expected.dataType(), actual.dataType(), context + ": output dtype");
                        assertTrue(Arrays.equals(expected.shape(), actual.shape()), context + ": output shape");
                        assertDeterministic(rawBitSignature(expected, expected.dataType()),
                                rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                        assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": two-call native root");
                        assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": two-call native advance");
                        assertCpuTokenSampler312Audit(sd, 2, true, context);
                    }
                }
            }
        }
    }

    // ───────────── dropout / alpha_dropout (LOCAL_ROOT_SEED stream) ─────────────────
    // helpers/cpu/dropout.cpp's dropoutStream() / helpers/cuda/dropout.cu's baseRng: a nonzero
    // seed IArg builds a throwaway RandomGenerator(DROPOUT_ROOT_SEED, seed) and leaves the
    // persistent context generator completely untouched (no rewindH/advance at all); seed == 0
    // still reads/advances the persistent generator's node (its root is replaced by
    // DROPOUT_ROOT_SEED for the draw itself, but the persistent generator's OWN root is never
    // touched either way). KernelSpec's randomStreamRootSeed/randomLocalStreamSeedArgument
    // fields and kernelspec::describeRandomStreamSource() are the one shared, row-driven
    // selector every lane (MlirCpuGraphBackend.cpp, TritonGraphBackend_kernel.cu, and Vulkan's
    // RNG emitters once registered) must consume -- see RandomGenerationContract.h for the full
    // design note. This runs against whichever backend/classifier Maven selected
    // (-Dbackend.artifactId=nd4j-vulkan -Ptest-vulkan included) via the default
    // GraphExecutionMode; see testDropoutFamilyTritonLocalRootSeedStream below for the explicit
    // Triton-mode variant.
    private static Stream<Arguments> dropoutFamilySeeds() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, 0L),
                Arguments.of(DataType.FLOAT, SEED_A),
                Arguments.of(DataType.DOUBLE, 0L),
                Arguments.of(DataType.DOUBLE, SEED_A));
    }

    @ParameterizedTest(name = "dropout LOCAL_ROOT_SEED stream dtype={0} seed={1}")
    @MethodSource("dropoutFamilySeeds")
    @DisplayName("dropout native parity, compiled-slot proof, and persistent-generator isolation for a nonzero seed")
    void testDropoutLocalRootSeedStream(DataType dtype, long seed) {
        final int size = 32;
        final double keepProbability = 0.6;
        // For seed == 0, dropout reads/advances the REAL persistent generator, so the native
        // oracle and the compiled replay only agree if that generator is in the exact same
        // state before each call -- hence one shared contextSeed used before BOTH calls below
        // (not two different literals: that trick only works for a nonzero seed, where
        // LOCAL_ROOT_SEED ignores context state entirely, which is exactly what the isolation
        // assertions below prove directly instead).
        final long contextSeed = 999L;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
            Nd4j.getRandom().setSeed(contextSeed);
            INDArray nativeOut = Nd4j.exec(new CustomDropOut(new INDArray[]{nativeInput}, true, seed, keepProbability))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            SDVariable input = sd.placeHolder("input", dtype, size);
            SDVariable out = new CustomDropOut(sd, input, true, (int) seed, keepProbability).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(contextSeed);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
                String context = "dropout LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + seed;
                // For seed == 0 every lifecycle execution reads/advances the real persistent
                // generator exactly like native dropout does; executeCompiled restores the
                // pre-execution state before each one, so the audited execution (and the
                // postNode isolation check below) sees only the single advance the native
                // oracle above, which drew from a freshly reseeded generator, saw.
                Map<String, INDArray> placeholders = Map.of("input", compiledInput);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "dropout", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);

                long postRoot = Nd4j.getRandom().rootState();
                long postNode = Nd4j.getRandom().nodeState();
                assertEquals(preRoot, postRoot, context + ": persistent generator root must never change");
                if (seed != 0L) {
                    assertEquals(preNode, postNode, context
                            + ": a nonzero seed must leave the persistent generator's node untouched, exactly like native");
                }
            }
        }
    }

    @ParameterizedTest(name = "alpha_dropout LOCAL_ROOT_SEED stream dtype={0} seed={1}")
    @MethodSource("dropoutFamilySeeds")
    @DisplayName("alpha_dropout native parity, compiled-slot proof, and persistent-generator isolation for a nonzero seed")
    void testAlphaDropoutLocalRootSeedStream(DataType dtype, long seed) {
        final int size = 32;
        final double keepProbability = 0.6;
        final double alpha = 1.5;
        final double beta = 0.3;
        final double alphaPrime = -0.9;
        // Same reasoning as testDropoutLocalRootSeedStream above: one shared contextSeed used
        // before both the native oracle and the compiled replay, since seed == 0 reads the real
        // persistent generator and must see identical state at each call to be comparable.
        final long contextSeed = 999L;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
            Nd4j.getRandom().setSeed(contextSeed);
            INDArray nativeOut = Nd4j.exec(
                    new CustomAlphaDropOut(new INDArray[]{nativeInput}, keepProbability, alpha, beta, alphaPrime, seed))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            SDVariable input = sd.placeHolder("input", dtype, size);
            SDVariable out = new CustomAlphaDropOut(sd, input, keepProbability, alpha, beta, alphaPrime, seed).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(contextSeed);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
                String context = "alpha_dropout LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + seed;
                // Same generator-restore reasoning as testDropoutLocalRootSeedStream above.
                Map<String, INDArray> placeholders = Map.of("input", compiledInput);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "alpha_dropout", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);

                long postRoot = Nd4j.getRandom().rootState();
                long postNode = Nd4j.getRandom().nodeState();
                assertEquals(preRoot, postRoot, context + ": persistent generator root must never change");
                if (seed != 0L) {
                    assertEquals(preNode, postNode, context
                            + ": a nonzero seed must leave the persistent generator's node untouched, exactly like native");
                }
            }
        }
    }

    // Triton-mode variant, nonzero seed only (the branch with no device-lease acquire/advance at
    // all -- see TritonGraphBackend_kernel.cu's RandomUse setup). Vulkan's equivalent coverage is
    // the same CPU-authored test methods above, run with -Dbackend.artifactId=nd4j-vulkan
    // -Ptest-vulkan (assertRngCompiled already branches on the Vulkan backend name).
    @Test
    @DisplayName("dropout/alpha_dropout LOCAL_ROOT_SEED stream under GraphExecutionMode.TRITON (nonzero seed)")
    void testDropoutFamilyTritonLocalRootSeedStream() {
        assumeTritonBackendAvailable();
        final int size = 32;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new CustomDropOut(new INDArray[]{nativeInput}, true, SEED_A, 0.6))[0];
            long[] expectedBits = rawBitSignature(nativeOut, DataType.FLOAT);

            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, size);
            SDVariable out = new CustomDropOut(sd, input, true, (int) SEED_A, 0.6).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
                String context = "dropout TRITON LOCAL_ROOT_SEED seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of("input", compiledInput);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "dropout", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, DataType.FLOAT), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    // ───────────── fused_bias_dropout_residual (KernelSpec::stochasticBiasSum, LOCAL_ROOT_SEED) ─────
    // helpers/cpu/fused_llm_ops.cpp's fusedBiasDropoutResidual_ / helpers/cuda/fused_llm_ops.cu's
    // kernel: out = dropout(x + bias) + residual, bias broadcast along the last axis, drawn from the
    // SAME DROPOUT_ROOT_SEED local stream as dropout/alpha_dropout above (KernelSpecOpTable.cpp's
    // randomLocalRootSeedStream(DROPOUT_ROOT_SEED, 0) for this row) and the SAME keep-test
    // (dropoutKeep) at the element's own logical C-order index. The row is TERNARY_ELEMENTWISE, never
    // CONSTANT_GENERATION/RNG, and only its training-and-p>0 call draws a mask
    // (kernelspec::describeStochasticBiasSumProgram's applyDropout) -- that call is exercised
    // first, below; the central dispatcher plans it as a RANDOM_GENERATION row
    // (RowDispatchSelect.cpp:825, describeRandomRowLocal) for every lane. The plain call (no
    // dropout stage, training=false or p==0 -- the common production/inference case) binds a
    // different, ordinary per-element MAP program (kernelspec::metaArgumentBodyRow(row) via the
    // shared kernelExprMapRowOf resolver in MetaOpTable.h) and is exercised separately in the
    // "INFERENCE call" section further below, on AUTO/default, Triton, NVRTC and PTX.
    private static Stream<Arguments> fusedBiasDropoutResidualSeeds() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, 0L),
                Arguments.of(DataType.FLOAT, SEED_A),
                Arguments.of(DataType.DOUBLE, 0L),
                Arguments.of(DataType.DOUBLE, SEED_A));
    }

    private static final int FUSED_BIAS_BATCH = 4;
    private static final int FUSED_BIAS_FEATURES = 8;
    private static final double FUSED_BIAS_DROPOUT_PROB = 0.4; // keepProbability = 1 - p = 0.6

    /** A literal (non-random) FLOAT-derived operand at {@code dtype}, cast once so HALF/BFLOAT16
     *  storage rounding is applied the same way the framework rounds any other literal input --
     *  never built by sampling a backend-specific random path. */
    private static INDArray fusedBiasOperand(double from, double to, DataType dtype, long... shape) {
        long total = 1;
        for (long d : shape) total *= d;
        try (INDArray base = Nd4j.linspace(from, to, total, DataType.FLOAT).reshape(shape)) {
            return dtype == DataType.FLOAT ? base.dup() : base.castTo(dtype);
        }
    }

    @ParameterizedTest(name = "fused_bias_dropout_residual LOCAL_ROOT_SEED stream dtype={0} seed={1}")
    @MethodSource("fusedBiasDropoutResidualSeeds")
    @DisplayName("fused_bias_dropout_residual native parity, compiled-slot proof, and persistent-generator isolation")
    void testFusedBiasDropoutResidualLocalRootSeedStream(DataType dtype, long seed) {
        // Same contextSeed-before-both-calls reasoning as testDropoutLocalRootSeedStream above:
        // seed == 0 reads/advances the REAL persistent generator, so the native oracle and the
        // compiled replay only agree if that generator is in the exact same state before each call.
        final long contextSeed = 999L;
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(contextSeed);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, FUSED_BIAS_DROPOUT_PROB, seed, true))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    FUSED_BIAS_DROPOUT_PROB, seed, true).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(contextSeed);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + seed;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "fused_bias_dropout_residual", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);

                long postRoot = Nd4j.getRandom().rootState();
                long postNode = Nd4j.getRandom().nodeState();
                assertEquals(preRoot, postRoot, context + ": persistent generator root must never change");
                if (seed != 0L) {
                    assertEquals(preNode, postNode, context
                            + ": a nonzero seed must leave the persistent generator's node untouched, exactly like native");
                }
            }
        }
    }

    // Triton-mode variant, nonzero seed only -- the DERIVED binding that never reads the live
    // generator (TritonGraphBackend_compile.cu's resolveRandomBinding, TritonGraphBackend_kernel.cu's
    // RandomUse setup), the same restriction testDropoutFamilyTritonLocalRootSeedStream above
    // applies to its own sibling rows. The stochastic stage is the central RANDOM_GENERATION
    // program (RowDispatchSelect.cpp:825). assertSegmentsCompiledByBackendSubstring proves the TRITON backend
    // specifically compiled the slot, not merely "some backend" (assertRngCompiled's weaker claim).
    // Vulkan's equivalent coverage is the same CPU-authored test method above, run with
    // -Dbackend.artifactId=nd4j-vulkan -Ptest-vulkan.
    @ParameterizedTest(name = "Triton fused_bias_dropout_residual dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("fused_bias_dropout_residual (stochasticBiasSum) compiled and bit-matched on Triton")
    void testFusedBiasDropoutResidualTritonLocalRootSeedStream(DataType dtype) {
        assumeTritonBackendAvailable();
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, FUSED_BIAS_DROPOUT_PROB, SEED_A, true))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    FUSED_BIAS_DROPOUT_PROB, SEED_A, true).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual TRITON LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "fused_bias_dropout_residual", context);
                assertSegmentsCompiledByBackendSubstring(sd, "triton", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    // ───────────── fused_bias_dropout_residual: INFERENCE call (training=false, or p==0) ─────────
    // Closes the gap the two tests above deliberately left open. Before
    // kernelspec::kernelExprMapRowOf existed (MetaOpTable.h:238), each compiled-graph lane resolved
    // this row's admission with its own spec lookup and never saw KernelSpecOpTable.cpp's
    // argumentBody, so this inference call -- training=false, or training=true with p==0; no mask
    // ever drawn; the common production case -- fell through to native. The central dispatcher
    // now resolves it once for every lane (RowDispatchSelect.cpp:256), gated by the
    // SAME kernelspec::describeStochasticBiasSumProgram(...).applyDropout decision the
    // dropout-applying tests above rely on -- never a second raw tArgs/bArgs decode. These cases
    // must bind the ordinary per-element MAP program (metaArgumentBodyRow(row)'s x+bias+residual
    // body), not the RANDOM_GENERATION program above, and -- since no draw ever happens -- must
    // never advance the persistent generator at all, regardless of seed (a strictly stronger
    // invariant than the dropout-applying tests' "nonzero seed only" guarantee).
    private static Stream<Arguments> fusedBiasDropoutResidualInferenceCases() {
        List<Arguments> args = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            args.add(Arguments.of(dtype, false, FUSED_BIAS_DROPOUT_PROB)); // training=false, p>0
            args.add(Arguments.of(dtype, true, 0.0));                      // training=true,  p==0
        }
        return args.stream();
    }

    @ParameterizedTest(name = "fused_bias_dropout_residual INFERENCE dtype={0} training={1} p={2}")
    @MethodSource("fusedBiasDropoutResidualInferenceCases")
    @DisplayName("fused_bias_dropout_residual inference call (no mask draw) native parity + compiled-slot proof")
    void testFusedBiasDropoutResidualInferenceLocalRootSeedStream(DataType dtype, boolean training, double prob) {
        final long contextSeed = 999L;
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(contextSeed);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, prob, SEED_A, training))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    prob, SEED_A, training).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(contextSeed);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual INFERENCE dtype=" + dtype
                        + " training=" + training + " p=" + prob;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "fused_bias_dropout_residual", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);

                // No mask is ever drawn for this call, so unlike the dropout-applying tests above,
                // the persistent generator must stay untouched regardless of seed.
                assertEquals(preRoot, Nd4j.getRandom().rootState(),
                        context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": persistent generator node must never change (no draw)");
            }
        }
    }

    @ParameterizedTest(name = "Triton fused_bias_dropout_residual INFERENCE dtype={0} training={1} p={2}")
    @MethodSource("fusedBiasDropoutResidualInferenceCases")
    @DisplayName("fused_bias_dropout_residual inference call compiled and bit-matched on Triton (ordinary MAP program)")
    void testFusedBiasDropoutResidualInferenceTritonLocalRootSeedStream(DataType dtype, boolean training,
            double prob) {
        assumeTritonBackendAvailable();
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, prob, SEED_A, training))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    prob, SEED_A, training).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual TRITON INFERENCE dtype=" + dtype
                        + " training=" + training + " p=" + prob;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertRngCompiled(sd, "fused_bias_dropout_residual", context);
                assertSegmentsCompiledByBackendSubstring(sd, "triton", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(),
                        context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": persistent generator node must never change (no draw)");
            }
        }
    }

    // An exact multiplicative identity (1.0, preserves every finite/NaN/Inf value and the sign of
    // zero in the lane's own FLOAT32/DOUBLE compute type) ahead of the op under test, so it shares
    // its segment with a second elementwise member without perturbing the op-under-test's own math
    // or dtype -- the native oracle below stays unpadded, since the two must be bit-identical.
    // Admission of both members is the central registry's verdict; no lane-side fusibility floor
    // exists.
    private static SDVariable padWithIdentityMember(SDVariable x) {
        return x.mul(1.0);
    }

    @ParameterizedTest(name = "NVRTC fused_bias_dropout_residual INFERENCE dtype={0} training={1} p={2}")
    @MethodSource("fusedBiasDropoutResidualInferenceCases")
    @DisplayName("fused_bias_dropout_residual inference call compiled and bit-matched on NVRTC (ordinary MAP program)")
    void testFusedBiasDropoutResidualInferenceNvrtcLocalRootSeedStream(DataType dtype, boolean training,
            double prob) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA NVRTC JIT backend");
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, prob, SEED_A, training))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable paddedInput = padWithIdentityMember(input);
            SDVariable out = new FusedBiasDropoutResidual(sd, paddedInput, bias, residual,
                    prob, SEED_A, training).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual NVRTC INFERENCE dtype=" + dtype
                        + " training=" + training + " p=" + prob;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.NVRTC, sd, "fused_bias_dropout_residual", "fused_bias_dropout_residual",
                        dtype, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(),
                        context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": persistent generator node must never change (no draw)");
            }
        }
    }

    @ParameterizedTest(name = "PTX fused_bias_dropout_residual INFERENCE dtype={0} training={1} p={2}")
    @MethodSource("fusedBiasDropoutResidualInferenceCases")
    @DisplayName("fused_bias_dropout_residual inference call compiled and bit-matched on PTX (ordinary MAP program)")
    void testFusedBiasDropoutResidualInferencePtxLocalRootSeedStream(DataType dtype, boolean training, double prob) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA PTX JIT backend");
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, prob, SEED_A, training))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable paddedInput = padWithIdentityMember(input);
            SDVariable out = new FusedBiasDropoutResidual(sd, paddedInput, bias, residual,
                    prob, SEED_A, training).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual PTX INFERENCE dtype=" + dtype
                        + " training=" + training + " p=" + prob;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.PTX, sd, "fused_bias_dropout_residual", "fused_bias_dropout_residual",
                        dtype, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(),
                        context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": persistent generator node must never change (no draw)");
            }
        }
    }

    // ───────────────── modern declarable-op family: random_normal / random_bernoulli ────────────
    // See class javadoc "Two parallel op families share this row space" -- these are a SEPARATE
    // native op family from the distribution_* rows above, reached through their own Java wrapper
    // classes (SDRandom never builds them). FLOAT is the shape-function default when no
    // D_ARG is supplied. Native sampler parity is additional to the determinism check.

    @Test
    @DisplayName("random_normal (modern declarable op, mean/stddev hardcoded 0/1) determinism")
    void testModernRandomNormalDeterminism() {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            SDVariable shapeFirst = sdFirst.constant(Nd4j.createFromArray(new long[]{8}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = new RandomStandardNormal(sdFirst, new SDVariable[]{shapeFirst}).outputVariable();
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "random_normal", "random_normal (modern) seed=" + seed);

            SameDiff sdSecond = ownedGraph();
            SDVariable shapeSecond = sdSecond.constant(Nd4j.createFromArray(new long[]{8}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = new RandomStandardNormal(sdSecond, new SDVariable[]{shapeSecond}).outputVariable();
            INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);

            assertDeterministic(rawBitSignature(resultFirst, resultFirst.dataType()),
                    rawBitSignature(resultSecond, resultSecond.dataType()), "random_normal (modern) seed=" + seed);
        }
    }

    @Test
    @DisplayName("random_bernoulli (modern declarable op) determinism")
    void testModernRandomBernoulliDeterminism() {
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            SDVariable shapeFirst = sdFirst.constant(Nd4j.createFromArray(new long[]{8}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = new RandomBernoulli(sdFirst, shapeFirst, BERNOULLI_PROB).outputVariable();
            INDArray resultFirst = runWithNativeOracle(sdFirst, outFirst, seed);
            assertOpRanInPlan(sdFirst, "random_bernoulli", "random_bernoulli (modern) seed=" + seed);

            SameDiff sdSecond = ownedGraph();
            SDVariable shapeSecond = sdSecond.constant(Nd4j.createFromArray(new long[]{8}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = new RandomBernoulli(sdSecond, shapeSecond, BERNOULLI_PROB).outputVariable();
            INDArray resultSecond = runWithNativeOracle(sdSecond, outSecond, seed);

            assertDeterministic(rawBitSignature(resultFirst, resultFirst.dataType()),
                    rawBitSignature(resultSecond, resultSecond.dataType()), "random_bernoulli (modern) seed=" + seed);
        }
    }

    // ───────────────── size matrix: [1], [4096], [1, 11008], and an odd size ─────────────────────
    // Native parity plus determinism (two same-seed graphs), across seven legacy rows at four
    // shapes chosen to exercise distinct regimes: a single-element edge case, a page-aligned size
    // (4096), a 2D "KV-cache-shaped" size (1x11008, matching real LLM hidden-dim sizes elsewhere in
    // this codebase), and a deliberately odd size (4097 -- not a power of two, not divisible by any
    // common SIMD/warp width) that would expose an off-by-one or block-boundary bug a round number
    // would hide. This is a regression gate for shape-dependent indexing (the Philox counter is the
    // FLAT element index, so reshaping/resizing must not perturb per-element results for a fixed
    // seed). Each of the seven legacy families additionally compares with its same-dtype
    // native sampler and requires its own compiled-slot audit at every shape.

    private static final long[][] SIZE_MATRIX_SHAPES = {
            {1L}, {4096L}, {1L, 11008L}, {4097L}
    };

    private static void assertFamilyDeterministicAtShape(long[] shape, DataType dtype, long seed) {
        String shapeLabel = Arrays.toString(shape);
        for (int family = 0; family < 7; family++) {
            try (SameDiff first = SameDiff.create(); SameDiff second = SameDiff.create()) {
                SDVariable a = familyAtShape(first, family, dtype, shape);
                SDVariable b = familyAtShape(second, family, dtype, shape);
                INDArray actualFirst = runWithNativeOracle(first, a, seed);
                INDArray actualSecond = runWithNativeOracle(second, b, seed);
                String context = first.getVariableOutputOp(a.name()).opName()
                        + " shape=" + shapeLabel + " dtype=" + dtype + " seed=" + seed;
                assertTrue(Arrays.equals(shape, actualFirst.shape()), context + ": first shape");
                assertTrue(Arrays.equals(shape, actualSecond.shape()), context + ": second shape");
                assertDeterministic(rawBitSignature(actualFirst, dtype), rawBitSignature(actualSecond, dtype), context);
            }
        }
    }

    private static SDVariable familyAtShape(SameDiff sd, int family, DataType dtype, long[] shape) {
        switch (family) {
            case 0: return sd.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype, shape);
            case 1: return sd.random().bernoulli(BERNOULLI_PROB, dtype, shape);
            case 2: return sd.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, shape);
            case 3: return sd.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, shape);
            case 4: return sd.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, shape);
            case 5: return sd.random().gamma(2.0, 1.5, dtype, shape);
            case 6: return sd.random().poisson(4.0, dtype, shape);
            default: throw new IllegalArgumentException("Unknown RNG family " + family);
        }
    }

    @ParameterizedTest(name = "size-matrix dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("Whole family determinism across [1], [4096], [1,11008] and an odd size (4097)")
    void testSizeMatrixDeterminism(DataType dtype) {
        for (long[] shape : SIZE_MATRIX_SHAPES) {
            assertFamilyDeterministicAtShape(shape, dtype, SEED_A);
        }
    }

    // ═══════════════════════ Triton-forced RNG lane coverage (CUDA only) ═══════════════════════
    // Every test below forces GraphExecutionMode.TRITON and asserts the compiled segment's
    // audited backend name contains "triton" (TritonGraphBackend::name() == "Triton GPU"), the
    // same strength of check assertRngCompiled already applies to Vulkan. Skips cleanly (not a
    // silent pass) on non-CUDA backends via assumeTritonBackendAvailable(), the same
    // assumeTrue(name.contains("Cuda")...) pattern DspBufferAliasAccuracyTest already uses for
    // TRITON. Each test also compares raw bits against the same-dtype native oracle already
    // used above, so this is parity proof, not just a "did it compile" smoke test.

    // ── randomuniform integer storage: emitIntegerRandomUniform (RandomGenerationContract.h:348) ──

    @ParameterizedTest(name = "Triton randomuniform integer (TArg bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, TArg bounds, compiled and bit-matched on Triton")
    void testTritonModernRandomUniformIntegerTArgBoundRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        final double min = 0.0;
        final double max = 100.0;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new DistributionUniform(sd, shape, min, max, dtype).outputVariable();
            INDArray result = runRngOnTriton(sd, out);
            String context = "Triton randomuniform integer TArg-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray nativeShape = Nd4j.createFromArray(result.shape());
                 INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                Nd4j.exec(new DistributionUniform(nativeShape, expected, min, max, dtype));
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "Triton randomuniform integer (tensor bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, tensor bounds, compiled and bit-matched on Triton")
    void testTritonModernRandomUniformIntegerTensorBoundRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        final long min = 0L;
        final long max = 100L;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnTriton(sd, out);
            String context = "Triton randomuniform integer tensor-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    // INT64/UINT64 at their full representable range: a double TArg cannot carry
    // Long.MAX_VALUE exactly (only tensor bounds can), and this is the matrix cell most likely
    // to expose a bit-width or sign-extension mistake in integerUniformConstantBits/
    // emitIntegerRandomUniform's span/scale/offset arithmetic.
    @ParameterizedTest(name = "Triton randomuniform full-range int64 dtype={0}")
    @EnumSource(value = DataType.class, names = {"LONG", "UINT64"})
    @DisplayName("randomuniform INT64/UINT64 full representable range, tensor bounds, on Triton")
    void testTritonModernRandomUniformInt64FullRangeRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        final long min = dtype == DataType.UINT64 ? 0L : Long.MIN_VALUE;
        final long max = Long.MAX_VALUE; // bit pattern 0xFFFFFFFFFFFFFFFF reread as UINT64's max
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnTriton(sd, out);
            String context = "Triton randomuniform full-range dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    // ── paired Box-Muller schedules: GAUSSIAN / LOG_NORMAL ──────────────────────────────────

    @ParameterizedTest(name = "Triton gaussian dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gaussian (paired Box-Muller schedule) compiled and bit-matched on Triton")
    void testTritonGaussianRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray result = runWithNativeOracleOnTriton(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertGaussianAgainstRecord(seed == SEED_A ? GAUSSIAN_SEED_A_F64_BITS : GAUSSIAN_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "Triton gaussian DOUBLE seed=" + seed);
            }
        }
    }

    // LOG_NORMAL has no prior coverage anywhere in this class: it shares GAUSSIAN's exact
    // pairing/sample path (RandomGenerationContract.h's buildGaussianPairFromRelatives) and
    // differs only in a trailing exp() (buildLogNormalFromGaussian), so this is new, not
    // duplicated, schedule-kind coverage.
    @ParameterizedTest(name = "Triton lognormal dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_lognormal (paired Box-Muller + exp schedule) compiled and matched on Triton")
    void testTritonLogNormalRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            forceTriton(sdFirst);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultFirst = runWithNativeOracleOnTriton(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            forceTriton(sdSecond);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultSecond = runWithNativeOracleOnTriton(sdSecond, outSecond, seed);

            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "Triton lognormal " + dtype + " seed=" + seed);
        }
    }

    // ── bounded-redraw rejection schedule: TRUNCATED_NORMAL ─────────────────────────────────

    @ParameterizedTest(name = "Triton truncated dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_truncated (bounded-redraw rejection schedule) compiled and matched on Triton")
    void testTritonTruncatedRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, TRUNCATED_SIZE);
            INDArray result = runWithNativeOracleOnTriton(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertTruncatedAgainstRecord(seed == SEED_A ? TRUNCATED_SEED_A_F64_BITS : TRUNCATED_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "Triton truncated DOUBLE seed=" + seed);
            }
        }
    }

    // ── trial-loop search schedule: BINOMIAL ────────────────────────────────────────────────

    @ParameterizedTest(name = "Triton binomial dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_binomial (per-trial draw loop) compiled and bit-matched on Triton")
    void testTritonBinomialRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, BINOMIAL_SIZE);
            INDArray result = runWithNativeOracleOnTriton(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                long[] expected = seed == SEED_A ? BINOMIAL_SEED_A_F64_BITS : BINOMIAL_SEED_B_F64_BITS;
                for (int i = 0; i < BINOMIAL_SIZE; i++) {
                    assertEquals(expected[i], Double.doubleToRawLongBits(result.getDouble(i)),
                            "Triton binomial DOUBLE seed=" + seed + " element " + i);
                }
            }
        }
    }

    // ── cumulative-search schedule: CHOICE (token_sample) ───────────────────────────────────

    private static void gpuTokenSampler397SingleCase(DataType dtype, long seed, boolean greedy,
                                                      int policy, int rank, int vocab) {
        final int rows = rank == 1 ? 1 : 3;
        final int seqLen = rank == 3 ? 2 : 1;
        long[] allIds = new long[vocab + 2];
        for (int id = 0; id < vocab; id++) allIds[id] = id;
        allIds[vocab] = -1;
        allIds[vocab + 1] = vocab;
        long[] suppressed = policy == 0 ? new long[0] : policy == 2 ? allIds :
                new long[]{-1, 0, 2, 31, 32, 64, 65, 0}; // boundaries, duplicates, out-of-range
        int generated = policy == 3 ? 3 : 0; // closed policy gate versus minNewTokens=3
        int minTokens = policy == 4 ? 0 : 3;
        double temperature = greedy ? 0.0 : policy == 4 ? 0.0 : 0.7;
        int topK = greedy ? 0 : 7;
        double topP = greedy ? 0.0 : 0.8;
        long[] shape = rank == 1 ? new long[]{vocab} : rank == 2 ? new long[]{rows, vocab} :
                new long[]{rows, seqLen, vocab};
        String context = "GPU token_sample dtype=" + dtype + " seed=" + seed + " greedy=" + greedy
                + " policy=" + policy + " rank=" + rank;
        int words = (vocab + 31) / 32;
        int[] maskWords = new int[2 * words + 1];
        Arrays.fill(maskWords, -1);
        maskWords[1] = -2;
        try (INDArray flat = Nd4j.linspace(-3.0, 3.0, rows * seqLen * vocab, dtype);
             INDArray dense = flat.reshape(shape);
             INDArray backing = Nd4j.linspace(-3.0, 3.0, 2 * (rows * seqLen * vocab + 1), dtype);
             INDArray stepped = backing.get(NDArrayIndex.interval(1, 2, 2 * rows * seqLen * vocab + 1));
             INDArray logits = policy == 3 ? stepped.reshape(shape) : dense.dup(policy == 1 ? 'f' : 'c');
             INDArray maskBacking = Nd4j.createFromArray(maskWords);
             INDArray mask = maskBacking.get(NDArrayIndex.interval(1, 2, 2 * words));
             SameDiff sd = SameDiff.create()) {
            // Shared, packed allow mask excludes id 0 too; rank-3 samples ONLY the last position.
            INDArray activeMask = policy == 1 || policy == 2 ? mask : null;
            // A leading NaN must not become the greedy candidate,
            // including the last-position-only rank-3 addressing contract.
            if (greedy) {
                long[] position = rank == 1 ? new long[]{0} : rank == 2 ? new long[]{0, 0} :
                        new long[]{0, seqLen - 1, 0};
                logits.putScalar(position, Double.NaN);
            }
            long[] inputBits = rawBitSignature(logits, dtype);
            SDVariable input = sd.placeHolder("ts312_logits", dtype, shape);
            TokenSample op;
            Map<String, INDArray> placeholders;
            if (activeMask != null) {
                SDVariable maskInput = sd.placeHolder("ts312_mask", DataType.INT32, mask.shape());
                op = new TokenSample(sd, input, maskInput, temperature, topK, topP, seed);
                placeholders = Map.of("ts312_logits", logits, "ts312_mask", mask);
            } else {
                op = new TokenSample(sd, input, temperature, topK, topP, seed);
                placeholders = Map.of("ts312_logits", logits);
            }
            op.withStopTokenSuppression(minTokens, generated, suppressed);
            SDVariable out = op.outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // A CUDA artifact reaches Triton in AUTO, unforced. On a native CPU artifact AUTO's
            // audited tier is the opt-in MLIR CPU JIT (executeUntilCompiled), which the 312 cases
            // above already hold to this matrix; the Triton CPU lane is selected here so it is
            // held to the same contract instead of never running it.
            if (isNativeCpuBackend()) forceTriton(sd);
            Nd4j.getRandom().setSeed(SEED_B);
            executeUntilCompiled(sd, out, placeholders, context);
            for (int replay = 0; replay < 8; replay++) {
                long root = Nd4j.getRandom().rootState();
                long node = Nd4j.getRandom().nodeState();
                try (INDArray nativeOut = Nd4j.exec(cpuTokenSampler312Native(logits, activeMask, temperature,
                        topK, topP, seed, minTokens, generated, suppressed))[0]) {
                    long expectedRoot = Nd4j.getRandom().rootState();
                    long expectedNode = Nd4j.getRandom().nodeState();
                    Nd4j.getRandom().setStates(root, node);
                    INDArray actual = sd.outputSingle(placeholders, out.name());
                    assertEquals(nativeOut.dataType(), actual.dataType(), context + ": output dtype");
                    assertTrue(Arrays.equals(nativeOut.shape(), actual.shape()), context + ": output shape");
                    assertDeterministic(rawBitSignature(nativeOut, nativeOut.dataType()),
                            rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                    assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": native post-call root");
                    assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": native post-call node");
                    if (seed > 0 || greedy) {
                        assertEquals(root, expectedRoot, context + ": no root consumption");
                        assertEquals(node, expectedNode, context + ": no node consumption");
                    } else {
                        assertTrue(node != expectedNode, context + ": CONTEXT_ROOT must advance even if all suppressed");
                    }
                    if (policy == 2) {
                        for (long token : actual.toLongVector()) assertEquals(vocab, token, context + ": no candidate");
                    }
                    assertRngCompiled(sd, "token_sample", context);
                    assertSegmentsCompiledByBackendSubstring(sd, "triton", context);
                    assertDeterministic(inputBits, rawBitSignature(logits, dtype), context + ": read-only logits");
                }
            }
        }
    }

    // Never change RNG semantics, and never force an execution mode on a CUDA artifact (a native
    // CPU artifact selects its Triton CPU lane, see gpuTokenSampler397SingleCase). The same
    // native oracle/state check used for the CPU case above exercises real GPU emission here,
    // all storage types, masks/suppression, NaNs, strided views, and replay.
    @ParameterizedTest(name = "GPU token sampler contract dtype={0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void testGpuTokenSampler397ContractMatrix(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{0L, -7L, SEED_A}) {
            for (boolean greedy : new boolean[]{false, true}) {
                for (int policy = 0; policy <= 4; policy++) {
                    int rank = policy == 3 ? 1 : policy == 4 ? 2 : 3;
                    gpuTokenSampler397SingleCase(dtype, seed, greedy, policy, rank,
                            policy == 0 ? 513 : 65);
                }
            }
        }
    }

    // Two RUNTIME_STATE operands in one dispatch, on every lane available here. token_sample with
    // open stop-id suppression carries GENERATED_OFFSET alongside STEP_SEED (fixed seed) or
    // GENERATOR (CONTEXT_ROOT, seed 0). A lane that binds those operands to one argument (a shared
    // operand id, last write wins) reads the seed from the 4-byte offset buffer or loses the
    // suppression gate. The logits are linear and the top id (64) is suppressed, so a lost gate
    // shifts the kept set by one id and the sampled token with it: the CPU-MLIR off-by-one this
    // case pins (62 vs 63, 58 vs 59). Each lane is held to its live coverage verdict for
    // token_sample, and its output is bit-compared to the native sampler on every replay.
    static Stream<Arguments> multiRuntimeOperandLanes() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : new LaneUnderTest[] {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON,
                LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN}) {
            for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
                // FIXED (seed > 0) cells: STEP_SEED carries the seed's two UINT32 words, lo then hi; Long.MAX_VALUE,
                // 2^32 - 1, 2^31 and 2^32 set the split's edge bits. CONTEXT_ROOT (seed <= 0) cells: 0, and the
                // negative class-switch cells -7 and Long.MIN_VALUE + 3, which draw from the context GENERATOR and
                // never reach STEP_SEED (TokenSamplerContract.h: FIXED is seed > 0).
                for (long seed : new long[] {SEED_A, Long.MAX_VALUE, (1L << 32) - 1, 1L << 31, 1L << 32,
                        0L, -7L, Long.MIN_VALUE + 3}) {
                    cases.add(Arguments.of(lane, dtype, seed));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} token_sample two runtime operands dtype={1} seed={2}")
    @MethodSource("multiRuntimeOperandLanes")
    void testMultiRuntimeOperandTokenSampleParity(LaneUnderTest lane, DataType dtype, long seed) {
        lane.requireRunnable();
        if (lane == LaneUnderTest.CPU_MLIR) {
            assumeTrue(isNativeCpuBackend(), "CPU-MLIR test; select -Dbackend.artifactId=nd4j-native");
        }
        if (lane == LaneUnderTest.NVRTC || lane == LaneUnderTest.PTX) assumeCudaJitBackendAvailable(lane.name());
        final int vocab = 65;
        final int rows = 3;
        final long[] suppressed = {0, 31, 32, 64, 65, -1};
        final int minNewTokens = 3;
        final int generated = 0;
        String context = lane + " token_sample two runtime operands dtype=" + dtype + " seed=" + seed;
        Runnable restore = lane.applyEnvironment();
        try (INDArray flat = Nd4j.linspace(-3.0, 3.0, rows * vocab, dtype);
             INDArray logits = flat.reshape(rows, vocab);
             SameDiff sd = SameDiff.create()) {
            sd.setGraphExecutionMode(lane.mode);
            SDVariable input = sd.placeHolder("rt2_logits", dtype, logits.shape());
            TokenSample op = new TokenSample(sd, input, 0.7, 7, 0.8, seed);
            op.withStopTokenSuppression(minNewTokens, generated, suppressed);
            SDVariable out = op.outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> placeholders = Map.of("rt2_logits", logits);
            Nd4j.getRandom().setSeed(SEED_B);
            executeUntilCompiled(sd, out, placeholders, context);
            assertHeldToCoverage(lane, sd, "token_sample", "token_sample", dtype, context);
            for (int replay = 0; replay < 4; replay++) {
                long root = Nd4j.getRandom().rootState();
                long node = Nd4j.getRandom().nodeState();
                try (INDArray nativeOut = Nd4j.exec(cpuTokenSampler312Native(logits, null, 0.7, 7, 0.8, seed,
                        minNewTokens, generated, suppressed))[0]) {
                    long expectedRoot = Nd4j.getRandom().rootState();
                    long expectedNode = Nd4j.getRandom().nodeState();
                    Nd4j.getRandom().setStates(root, node);
                    INDArray actual = sd.outputSingle(placeholders, out.name());
                    assertEquals(nativeOut.dataType(), actual.dataType(), context + ": output dtype");
                    assertTrue(Arrays.equals(nativeOut.shape(), actual.shape()), context + ": output shape");
                    assertDeterministic(rawBitSignature(nativeOut, nativeOut.dataType()),
                            rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                    for (long token : actual.toLongVector()) {
                        assertTrue(token != 0 && token != 31 && token != 32 && token != 64,
                                context + ": suppressed id " + token + " sampled while the stop gate is open");
                    }
                    assertEquals(expectedRoot, Nd4j.getRandom().rootState(), context + ": post-call root");
                    assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": post-call node");
                }
            }
        } finally {
            restore.run();
        }
    }

    @ParameterizedTest(name = "Triton token_sample dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("token_sample (CHOICE cumulative-search schedule) compiled and matched on Triton")
    void testTritonTokenSampleRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            try (INDArray logits = Nd4j.linspace(-3.0, 3.0, 32, dtype);
                 INDArray sampledOracle = Nd4j.exec(new TokenSample(logits, 1.0, 8, 0.9, seed))[0];
                 SameDiff sd = SameDiff.create()) {
                forceTriton(sd);
                String context = "Triton token_sample dtype=" + dtype + " seed=" + seed;
                SDVariable logitsVar = sd.placeHolder("logits", dtype, logits.shape());
                SDVariable out = new TokenSample(sd, logitsVar, 1.0, 8, 0.9, seed).outputVariable();
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                // Drive the plan to its compiled kernel before the replay loop; the seed is an
                // IArg, so the lifecycle executions change no draw the loop depends on.
                executeUntilCompiled(sd, out, Map.of("logits", logits), context);
                for (int replay = 0; replay < 8; replay++) {
                    INDArray actual = sd.outputSingle(Map.of("logits", logits), out.name());
                    assertEquals(sampledOracle.dataType(), actual.dataType(), context + ": token dtype");
                    assertTrue(Arrays.equals(sampledOracle.shape(), actual.shape()), context + ": token shape");
                    assertDeterministic(rawBitSignature(sampledOracle, sampledOracle.dataType()),
                            rawBitSignature(actual, actual.dataType()), context + " replay=" + replay);
                    assertSegmentsCompiledByBackendSubstring(sd, "triton", context + " replay=" + replay);
                }
            }
        }
    }

    // ── legacy opNum 15/16 element*2^16+j stream: PoissonDistribution / GammaDistribution ───

    @ParameterizedTest(name = "Triton legacy gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gamma (legacy Marsaglia-Tsang rejection schedule) matched on Triton")
    void testTritonGammaLegacyRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            forceTriton(sdFirst);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnTriton(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            forceTriton(sdSecond);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnTriton(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "Triton legacy gamma " + dtype + " seed=" + seed);
        }
    }

    @ParameterizedTest(name = "Triton legacy poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_poisson (legacy Knuth/PTRS rejection schedule) matched on Triton")
    void testTritonPoissonLegacyRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            forceTriton(sdFirst);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().poisson(4.0, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnTriton(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            forceTriton(sdSecond);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().poisson(4.0, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnTriton(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "Triton legacy poisson " + dtype + " seed=" + seed);
        }
    }

    // ── modern element*65536+draw stream, remainder-cycled broadcast: random_gamma/poisson ──

    @ParameterizedTest(name = "Triton modern random_gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_gamma (modern element*65536+draw rejection schedule) matched on Triton")
    void testTritonModernRandomGammaRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        final int outputSize = 8;
        double[] alphaValues = {2.0, 0.0, 3.0};
        double[] betaValues = {1.5, 3.0, -0.5};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRngOnTriton(sd, out);
            String context = "Triton modern random_gamma dtype=" + dtype + " seed=" + seed;

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % alphaValues.length;
                    if (!(alphaValues[p] > 0) || !(betaValues[p] > 0)) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "Triton modern random_poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_poisson (modern element*65536+draw rejection schedule) matched on Triton")
    void testTritonModernRandomPoissonRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        final int outputSize = 8;
        double[] rateValues = {4.0, 0.0, -3.0};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            forceTriton(sd);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomPoisson(sd, shape, rate).outputVariable();
            INDArray result = runRngOnTriton(sd, out);
            String context = "Triton modern random_poisson dtype=" + dtype + " seed=" + seed;

            try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % rateValues.length;
                    if (rateValues[p] < 0) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    // ── seed-IArg reapplication on Triton (ADR-0126) ──────────────────────────────
    // Same claim as testModernRandomGammaSeedArgumentReappliedEveryExecution above -- a nonzero
    // seed IArg must force identical raw bits on every repeated execution of the SAME compiled
    // plan -- but exercised on the Triton lane specifically. ADR-0126's device-resident
    // RandomGenerator coherence protocol (RandomGeneratorDeviceState.h) means a captured CUDA
    // graph's replay must re-apply this seed on every replay, not only the capture that first
    // recorded it: the repeated runRngOnTriton calls below span DSP's eager -> frozen -> replay
    // lifecycle on the same SameDiff instance, so a stale pre-capture seed application would
    // surface as bit divergence starting at whichever iteration replay first takes over. The
    // seed-apply call itself lives in TritonGraphBackend_kernel.cu::executeSingleKernel's
    // RandomUse setup, reading the same shared DSL row every other lane reads.
    @ParameterizedTest(name = "Triton random_gamma seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("Triton random_gamma seed IArg (IArg 0) resets the generator before every execution/replay")
    void testTritonModernRandomGammaSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeTritonBackendAvailable();
        final int outputSize = 8;
        double[] alphaValues = {2.0, 1.5, 3.0};
        double[] betaValues = {1.5, 3.0, 0.8};
        SameDiff sd = ownedGraph();
        forceTriton(sd);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
        SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
        SDVariable out = new RandomGamma(sd, shape, alpha, beta, (int) SEED_A).outputVariable();

        try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
             INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnTriton(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "Triton random_gamma seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    @ParameterizedTest(name = "Triton random_poisson seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("Triton random_poisson seed IArg (IArg 0) resets the generator before every execution/replay")
    void testTritonModernRandomPoissonSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeTritonBackendAvailable();
        final int outputSize = 8;
        double[] rateValues = {4.0, 2.5, 6.0};
        SameDiff sd = ownedGraph();
        forceTriton(sd);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
        SDVariable out = new RandomPoisson(sd, shape, rate, (int) SEED_A).outputVariable();

        try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnTriton(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "Triton random_poisson seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    // ═════════════════ NVRTC/PTX-forced RNG lane coverage (CUDA only, ADR-0141) ═════════════════
    // Every pair below is runRngOnNvrtc/runRngOnPtx's or runWithNativeOracleOnNvrtc/Ptx's sibling
    // of the identically-named Triton test above, proving the central dispatcher's admission and
    // build of the SAME RandomGenerationContract.h row is bit-exact on both JIT backends.
    //
    // token_sample is NOT mirrored here: it runs on kernelspec/TokenPrograms.h's own
    // TensorLaneTable program (a different contract from RandomGenerationContract.h entirely),
    // whose NVRTC/PTX coverage is the central registry's verdict like any other row's.
    //
    // CHOICE: describeRandomGenerationSchedule DOES implement a complete
    // device program for ConstantGenRngKind::CHOICE (RandomGenerationContract.cpp's `else if
    // (program.kind == Kind::CHOICE)` branch), consumed through the exact same
    // RandomGenerationScheduleLane<V>/emitRandomGenerationSchedule interpreter the Binomial test
    // above already exercises. testTritonChoiceRawBitParity/
    // testNvrtcChoiceRawBitParity/testPtxChoiceRawBitParity below exercise it directly, now that
    // org.nd4j.linalg.api.ops.random.impl.Choice has a SameDiff-graph constructor
    // (BaseRandomOp's new two-variable constructor, added by this pass) -- every other legacy
    // random row this suite exercises (Gaussian/Binomial/Gamma/Poisson/...) already had one on its
    // own impl class (see SDRandom.normal/binomial); Choice was simply missing it.
    //
    // PERMUTATION (random_shuffle, ConstantGenRngKind::PERMUTATION): every streamed lane takes it, so
    // its COVERAGE cell is EMIT for every dtype native accepts. The central stage plan
    // (RandomStageHooks.cpp randomPermutationStages) stages an iota over the rows, the level passes
    // of PermutationTemplates.h (each loop in slices of at most PermutationPlan::kSliceRounds
    // rounds), a snapshot of the input and the gather of its rows over one INT64 index scratch; the
    // swaps run at calculated scratch slots (LaneComputedScratch.h) under per-lane predicates. The
    // generated program draws exactly what the native helper does: ops::helpers::randomShuffle
    // (helpers/cpu/randomShuffle.cpp, helpers/cuda/randomShuffle.cu) calls the same
    // PermutationTemplates.h emitPermutationUnit. The TRITON/NVRTC/PTX cases below therefore assert
    // that the lane takes the row, that its plan's output is bit-exact with native's for fewer than
    // two rows, one chunk (power 0) and several merge levels (power >= 1), in place and out of place,
    // and that the generator advances by PermutationPlan::steps() exactly as native's does.
    //
    // Vulkan's coverage of this row is the central registry verdict, like every other lane's; a Vulkan raw-bit
    // parity test for random_shuffle needs its own `-Dbackend.artifactId=nd4j-vulkan` test run
    // (GraphExecutionMode.VULKAN is a process-wide backend selection, per LaneUnderTest.java's own
    // doc comment, not a per-test setGraphExecutionMode the way the CUDA lanes here are); see
    // VulkanRandomShuffleChoiceParityTest for that coverage.
    //
    // PERMUTATION_LARGE_ROWS is the smallest row count whose PermutationPlan(rows).power is >= 2
    // (kernelspec::PermutationTemplates.h: power grows while (rows >> power) > 2^22, so power
    // reaches 2 only once rows >> 1 > 2^22, i.e. rows >= 8_388_610) -- large enough to exercise
    // TWO merge levels (levels 1 and 2; level 0 is the plain per-chunk Fisher-Yates, not a merge),
    // not just the trivial single-chunk/no-merge case the original 64-row smoke test covered.
    static final long PERMUTATION_LARGE_ROWS = 8_388_610L;

    // ── capture-abort stream-registry ───────────────────────────────────────────────────────
    // A forced capture-workspace OOM drives NativeDynamicShapePlan::abortCapture's
    // terminateActiveStreamCapture() path (NativeDynamicShapePlan_gpubackend.cu), which must
    // retire the plan's CaptureRecord in the global RandomStateRegistry
    // (sd::graph::randomStateCaptureAbort). Closing that plan frees its LaunchContext/stream; a
    // second, unrelated plan's setPlanRandomGenerator (bindRandomGenerator ->
    // thisThreadIsCapturingLocked) then walks the same registry, and a stale entry would make it
    // call cudaStreamIsCapturing on a dangling stream (SIGSEGV). The signal is whether the JVM and
    // the second plan's execution survive, not an execution-time bound.
    @Test
    @DisplayName("Capture-abort retires its RandomStateRegistry entry: a second plan's bind must "
            + "survive a prior plan's forced capture failure and close")
    void testCaptureAbortDoesNotLeakStaleCaptureRecordForRandomGenerator() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "capture-abort stream-registry repro is CUDA-only");
        String tinyWorkspace = System.getenv("ND4J_DSP_CAPTURE_WORKSPACE_MB");
        assumeTrue(tinyWorkspace != null && !tinyWorkspace.isEmpty(),
                "Run with -Dnd4j.dsp.captureWorkspaceMb=<tiny value, e.g. 1> to deterministically "
                + "force the capture-workspace-OOM abort path this repro depends on");

        final long rows = 64;
        SameDiff failing = SameDiff.create();
        try {
            failing.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
            SDVariable failingInput = failing.placeHolder("input", DataType.FLOAT, rows, 3);
            SDVariable failingOut = randomShuffleOp(failing, failingInput, DataType.FLOAT);
            failing.setOutputs(failingOut.name());
            failing.setDspAutoCompileEnabled(true);
            failing.setDspNativeAutoCompileEnabled(true);
            Nd4j.getRandom().setSeed(SEED_B);
            try (INDArray failingPlaceholder = Nd4j.linspace(0.0, (double) (rows * 3 - 1), rows * 3, DataType.FLOAT)
                    .reshape(rows, 3)) {
                Map<String, INDArray> placeholders = Map.of("input", failingPlaceholder);
                boolean sawCaptureFailure = false;
                for (int attempt = 0; attempt < MAX_LIFECYCLE_EXECUTIONS && !sawCaptureFailure; attempt++) {
                    try {
                        failing.outputSingle(placeholders, failingOut.name());
                    } catch (RuntimeException expectedWorkspaceFailure) {
                        sawCaptureFailure = true;
                    }
                }
                assertTrue(sawCaptureFailure, "expected -Dnd4j.dsp.captureWorkspaceMb=" + tinyWorkspace
                        + " to force a capture-abort within " + MAX_LIFECYCLE_EXECUTIONS + " executions; "
                        + "if this fails, the configured workspace was not small enough to force the "
                        + "OOM this repro depends on");
            }
        } finally {
            // Deterministically frees this plan's LaunchContext/stream before the second plan
            // binds: the crash this repro targets requires the FIRST plan's stream to actually be
            // gone (not merely idle) by the time the second plan's bind walks the registry.
            failing.close();
        }

        SameDiff second = ownedGraph();
        second.setGraphExecutionMode(GraphExecutionMode.AUTO);
        SDVariable secondInput = second.placeHolder("input", DataType.FLOAT, rows, 3);
        SDVariable secondOut = randomShuffleOp(second, secondInput, DataType.FLOAT);
        second.setOutputs(secondOut.name());
        second.setDspAutoCompileEnabled(true);
        second.setDspNativeAutoCompileEnabled(true);
        Nd4j.getRandom().setSeed(SEED_B);
        try (INDArray secondPlaceholder = Nd4j.linspace(0.0, (double) (rows * 3 - 1), rows * 3, DataType.FLOAT)
                .reshape(rows, 3)) {
            String context = "random_shuffle capture-abort registry repro (second, independent plan)";
            Map<String, INDArray> placeholders = Map.of("input", secondPlaceholder);
            INDArray result = executeCompiled(second, secondOut, placeholders, context);
            assertIsPermutationOf(secondPlaceholder, result, context);
        }
    }

    // Matches RandomShuffleTest's own native invocation idiom exactly (Nd4j.exec auto-creates
    // the output rather than this test pre-allocating one via addOutputs).
    static INDArray nativeRandomShuffle(INDArray input, DataType dtype) {
        return Nd4j.exec(DynamicCustomOp.builder("random_shuffle").addInputs(input).build())[0];
    }

    /** random_shuffle (ConstantGenRngKind::PERMUTATION) is a modern custom op (KernelSpecOpTable.cpp
     *  registers it by name, not as a legacyRandomRow), so -- like {@link #tensorBoundRandomUniform}
     *  -- it can be built from a raw {@link DynamicCustomOp} without a dedicated typed Java class. */
    static SDVariable randomShuffleOp(SameDiff sd, SDVariable input, DataType dtype) {
        DynamicCustomOp op = new DynamicCustomOp("random_shuffle", sd, new SDVariable[]{input}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
                return Collections.singletonList(dtype);
            }
        };
        return op.outputVariable();
    }

    /** org.eclipse.deeplearning4j.nd4j.linalg.ops.RandomShuffleTest#assertPermutation's check,
     *  inlined here (a different package, private method, no SameDiff/DSP compilation there): same
     *  multiset of values, same shape -- a dimension-zero permutation never changes what a row
     *  contains, only its position. */
    private static void assertIsPermutationOf(INDArray input, INDArray output, String context) {
        assertArrayEquals(input.shape(), output.shape(), context + ": shape");
        double[] in = input.dup('c').data().asDouble();
        double[] out = output.dup('c').data().asDouble();
        Arrays.sort(in);
        Arrays.sort(out);
        assertArrayEquals(in, out, context + ": not a permutation of the input");
    }

    // ── random_shuffle (PERMUTATION): native raw bits, state advance ──────────────────────────
    // In TRITON, NVRTC_JIT and PTX_JIT mode each case asserts, for the lane under test:
    //   1. the lane takes the row at the dtype: its live coverage cell is CENTRAL_TYPED_ADMISSION
    //      (ADR-0168, "Acceptance and coverage"), and the plan then ran the op in the lane's
    //      compiled body (assertHeldToCoverage);
    //   2. native raw-bit equality: the plan's output equals the eager "random_shuffle"
    //      DynamicCustomOp's bits for the same seed, at PERMUTATION_LARGE_ROWS (power 2, two merge
    //      levels), at 64 rows (power 0), for fewer than two rows (empty, rank-0, one row), and
    //      against the eager in-place call, which must draw and return what the out-of-place one does;
    //   3. the state advance: the generator moves by PermutationPlan::steps() in one execution (none
    //      for fewer than two rows), and consecutive executions with no reseed match native's own
    //      consecutive draws, differ from each other, and compile nothing mid-execution.
    // Every dtype native accepts (random_shuffle.cpp DECLARE_TYPES: ALL_INTS, ALL_FLOATS and BOOL) is covered: FLOAT,
    // DOUBLE, HALF, BFLOAT16, BYTE, SHORT, INT, LONG, UBYTE, UINT16, UINT32, UINT64 and BOOL.
    static final String PERMUTATION_ROW = "random_shuffle";

    /** The extents whose permutation has fewer than two rows: empty, rank-0 and a single row. */
    static final long[][] PERMUTATION_FEWER_THAN_TWO_ROWS = {{0}, {0, 3}, {}, {1}, {1, 3}};

    /** PermutationPlan::steps() (kernelspec/PermutationTemplates.h): the generator advance of one
     *  shuffle of {@code rows} rows -- none below two rows, rows - 1 for one chunk (power 0), else
     *  (rows + 2^power) * (power + 1) with the smallest power whose chunk is at most 2^22 rows. */
    static long permutationSteps(long rows) {
        if (rows < 2) return 0;
        int power = 0;
        while ((rows >> power) > (1L << 22)) power++;
        return power == 0 ? rows - 1 : (rows + (1L << power)) * (power + 1);
    }

    /** The modulus of the repeating pattern {@link #shuffleInput} fills a dtype with when the dtype cannot hold the
     *  positions of a large shuffle: a prime inside the range the dtype holds exactly, so every residue is exact in
     *  it (127 for BYTE, 251 for UBYTE, HALF and BFLOAT16, 32749 for SHORT, 65521 for UINT16). 0 for a dtype that
     *  holds the positions. */
    static long shuffleModulus(DataType dtype) {
        switch (dtype) {
            case BYTE: return 127;
            case UBYTE:
            case HALF:
            case BFLOAT16: return 251;
            case SHORT: return 32749;
            case UINT16: return 65521;
            default: return 0;
        }
    }

    /** {@code rows} rows of {@code trailing} elements of {@code dtype}, distinct enough that a wrong
     *  row order changes the bits: positions for the dtypes that hold them (FLOAT, DOUBLE, INT, LONG, UINT32,
     *  UINT64), the repeating pattern of {@link #shuffleModulus} for HALF, BFLOAT16 and the 8- and 16-bit
     *  integers, a pseudo-random bit for BOOL. */
    static INDArray shuffleInput(DataType dtype, long rows, long trailing) {
        int n = Math.toIntExact(rows * trailing);
        INDArray flat;
        long modulus = shuffleModulus(dtype);
        if (modulus > 0) {
            float[] values = new float[n];
            for (int i = 0; i < n; i++) values[i] = (float) ((i * 40503L) % modulus);
            flat = Nd4j.createFromArray(values).castTo(dtype);
        } else if (dtype == DataType.BOOL) {
            boolean[] values = new boolean[n];
            for (int i = 0; i < n; i++) values[i] = (((i * 2654435761L) >>> 13) & 1L) == 1L;
            flat = Nd4j.createFromArray(values);
        } else {
            flat = Nd4j.linspace(0.0, (double) (n - 1), n, DataType.DOUBLE).castTo(dtype);
        }
        return flat.reshape(shuffleShape(rows, trailing));
    }

    /** An input of the exact {@code shape} for the shuffles that move nothing: empty, rank-0 or one row. */
    static INDArray degenerateShuffleInput(DataType dtype, long... shape) {
        long elements = 1;
        for (long extent : shape) elements *= extent;
        if (elements == 0) return Nd4j.create(dtype, shape);
        if (shape.length == 0) return Nd4j.scalar(dtype, dtype == DataType.BOOL ? 1 : 5);
        return shuffleInput(dtype, shape[0], elements / shape[0]);
    }

    @ParameterizedTest(name = "random_shuffle TRITON bit-exact, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a TRITON plan: the generated program is native's bit for bit at power>=2")
    void testRandomShuffleTritonBitExactLarge(DataType dtype) {
        assumeTritonBackendAvailable();
        assertRandomShuffleLargeBitExact(LaneUnderTest.TRITON, dtype);
    }

    @ParameterizedTest(name = "random_shuffle TRITON state advance, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a TRITON plan: one chunk, the generator advances by steps() per execution")
    void testRandomShuffleTritonStateAdvance(DataType dtype) {
        assumeTritonBackendAvailable();
        assertRandomShuffleStateAdvance(LaneUnderTest.TRITON, dtype);
    }

    @ParameterizedTest(name = "random_shuffle TRITON in place, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a TRITON plan: the rows are native's in-place rows")
    void testRandomShuffleTritonInPlace(DataType dtype) {
        assumeTritonBackendAvailable();
        assertRandomShuffleInPlace(LaneUnderTest.TRITON, dtype);
    }

    @ParameterizedTest(name = "random_shuffle TRITON fewer than two rows, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a TRITON plan: empty, rank-0 and one-row inputs are copied, nothing drawn")
    void testRandomShuffleTritonFewerThanTwoRows(DataType dtype) {
        assumeTritonBackendAvailable();
        assertRandomShuffleFewerThanTwoRows(LaneUnderTest.TRITON, dtype);
    }

    /** The node word after one execution of a shuffle of {@code rows} rows: RandomGenerator::rewindH of
     *  PermutationPlan::steps(). A shuffle of fewer than two rows draws nothing and leaves it. */
    static long nodeAfterShuffle(long node, long rows) {
        long steps = permutationSteps(rows);
        return steps == 0 ? node : rewindNode(node, steps);
    }

    /** The shared generator moved by {@code executions} shuffles of {@code rows} rows since it held
     *  ({@code entryRoot}, {@code entryNode}): its root word never moves, its node word moves by
     *  PermutationPlan::steps() per execution. */
    static void assertGeneratorAdvanced(long entryRoot, long entryNode, long rows, int executions,
                                        String context) {
        long expectedNode = entryNode;
        for (int execution = 0; execution < executions; execution++) expectedNode = nodeAfterShuffle(expectedNode, rows);
        assertEquals(entryRoot, Nd4j.getRandom().rootState(), context + ": the root word never advances");
        assertEquals(expectedNode, Nd4j.getRandom().nodeState(), context + ": after " + executions
                + " execution(s) the generator must have advanced steps() = " + permutationSteps(rows)
                + " each");
    }

    /** The shape of {@link #shuffleInput}: a vector of {@code rows} elements, else {@code rows} rows of {@code trailing}. */
    static long[] shuffleShape(long rows, long trailing) {
        return trailing == 1 ? new long[]{rows} : new long[]{rows, trailing};
    }

    /** {@code output}'s rows are {@code input}'s, reordered and whole. Rows compare as raw storage bits, so
     *  no dtype's rounding or NaN payload can hide a changed element. */
    static void assertRowsPermuted(INDArray input, INDArray output, DataType dtype, long trailing,
                                   String context) {
        assertArrayEquals(input.shape(), output.shape(), context + ": shape");
        long[] in = rawBitSignature(input, dtype);
        long[] out = rawBitSignature(output, dtype);
        if (trailing == 1) {
            Arrays.sort(in);
            Arrays.sort(out);
            assertArrayEquals(in, out, context + ": not a permutation of the input");
            return;
        }
        assertEquals(sortedRows(in, trailing), sortedRows(out, trailing), context + ": a row did not move whole");
    }

    private static List<String> sortedRows(long[] bits, long trailing) {
        int width = Math.toIntExact(trailing);
        List<String> rows = new ArrayList<>();
        for (int at = 0; at < bits.length; at += width) {
            rows.add(Arrays.toString(Arrays.copyOfRange(bits, at, at + width)));
        }
        Collections.sort(rows);
        return rows;
    }

    /** Fails unless {@code lane}'s coverage cell for random_shuffle at {@code dtype} is its own compiled
     *  emission: the generated permutation program is admitted for every storage native accepts. */
    private static void assertLaneTakesRandomShuffle(LaneUnderTest lane, DataType dtype, String context) {
        String verdict = lane.coverageVerdict(PERMUTATION_ROW, dtype);
        assertTrue(lane.takes(PERMUTATION_ROW, dtype), lane.coverageContext(context, PERMUTATION_ROW, dtype, verdict)
                + ": the lane must take random_shuffle's generated program");
    }

    static long[] nativeShuffleBits(INDArray input, DataType dtype) {
        INDArray shuffled = nativeRandomShuffle(input, dtype);
        long[] bits = rawBitSignature(shuffled, dtype);
        shuffled.close();
        return bits;
    }

    /** The bits of a copy of {@code input} after native shuffles it in place (RandomShuffleTest's idiom:
     *  the op's output is its input array and the call is marked in place). */
    static long[] nativeInPlaceShuffleBits(INDArray input, DataType dtype) {
        try (INDArray target = input.dup()) {
            Nd4j.exec(DynamicCustomOp.builder("random_shuffle").addInputs(target).addOutputs(target)
                    .callInplace(true).build());
            return rawBitSignature(target, dtype);
        }
    }

    private SameDiff randomShuffleGraph(LaneUnderTest lane, DataType dtype, long... shape) {
        SameDiff sd = ownedGraph();
        sd.setGraphExecutionMode(lane.mode);
        SDVariable input = sd.placeHolder("input", dtype, shape);
        SDVariable out = randomShuffleOp(sd, input, dtype);
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        return sd;
    }

    /** A vector of PERMUTATION_LARGE_ROWS elements: PermutationPlan power 2, so the level-0 chunk
     *  shuffles and the two merge levels all run, each loop sliced across stages. */
    private void assertRandomShuffleLargeBitExact(LaneUnderTest lane, DataType dtype) {
        final long rows = PERMUTATION_LARGE_ROWS;
        String context = "random_shuffle " + lane.name() + " dtype=" + dtype + " rows=" + rows;
        assertLaneTakesRandomShuffle(lane, dtype, context);
        try (INDArray nativeInput = shuffleInput(dtype, rows, 1)) {
            Nd4j.getRandom().setSeed(SEED_A);
            long[] expectedBits = nativeShuffleBits(nativeInput, dtype);

            SameDiff sd = randomShuffleGraph(lane, dtype, rows);
            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Nd4j.getRandom().setSeed(SEED_A);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            try (INDArray planInput = shuffleInput(dtype, rows, 1)) {
                INDArray actual = executeCompiled(sd, out, Map.of("input", planInput), context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertRowsPermuted(planInput, actual, dtype, 1, context);
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
                assertHeldToCoverage(lane, sd, PERMUTATION_ROW, PERMUTATION_ROW, dtype, context);
            }
        }
    }

    /** The shuffle into a fresh output and the shuffle of the array itself draw the same rows; the plan,
     *  whose gather reads its own snapshot of the input, returns native's in-place rows and leaves the
     *  array it was given as it found it. */
    private void assertRandomShuffleInPlace(LaneUnderTest lane, DataType dtype) {
        final long rows = 64;
        final long trailing = 3;
        String context = "random_shuffle " + lane.name() + " dtype=" + dtype + " in place";
        assertLaneTakesRandomShuffle(lane, dtype, context);
        try (INDArray nativeInput = shuffleInput(dtype, rows, trailing)) {
            Nd4j.getRandom().setSeed(SEED_A);
            long[] inPlaceBits = nativeInPlaceShuffleBits(nativeInput, dtype);
            Nd4j.getRandom().setSeed(SEED_A);
            long[] outOfPlaceBits = nativeShuffleBits(nativeInput, dtype);
            assertDeterministic(outOfPlaceBits, inPlaceBits, context + ": native in place against out of place");

            SameDiff sd = randomShuffleGraph(lane, dtype, rows, trailing);
            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Nd4j.getRandom().setSeed(SEED_A);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            try (INDArray planInput = shuffleInput(dtype, rows, trailing)) {
                long[] inputBits = rawBitSignature(planInput, dtype);
                INDArray actual = executeCompiled(sd, out, Map.of("input", planInput), context);
                assertDeterministic(inPlaceBits, rawBitSignature(actual, dtype), context);
                assertRowsPermuted(planInput, actual, dtype, trailing, context);
                assertDeterministic(inputBits, rawBitSignature(planInput, dtype),
                        context + ": the plan must leave the array it was given as it found it");
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
                assertHeldToCoverage(lane, sd, PERMUTATION_ROW, PERMUTATION_ROW, dtype, context);
            }
        }
    }

    /** Inputs whose permutation has fewer than two rows -- empty, rank-0, one row -- are copied and draw
     *  nothing: the plan's output is native's and the generator stays where it was. */
    private void assertRandomShuffleFewerThanTwoRows(LaneUnderTest lane, DataType dtype) {
        for (long[] shape : PERMUTATION_FEWER_THAN_TWO_ROWS) {
            final long rows = shape.length == 0 ? 1 : shape[0];
            String context = "random_shuffle " + lane.name() + " dtype=" + dtype + " shape=" + Arrays.toString(shape);
            assertLaneTakesRandomShuffle(lane, dtype, context);
            try (INDArray nativeInput = degenerateShuffleInput(dtype, shape)) {
                Nd4j.getRandom().setSeed(SEED_A);
                long entryRoot = Nd4j.getRandom().rootState();
                long entryNode = Nd4j.getRandom().nodeState();
                long[] expectedBits;
                try (INDArray nativeOut = nativeRandomShuffle(nativeInput, dtype)) {
                    assertArrayEquals(shape, nativeOut.shape(), context + ": native keeps the input's extents");
                    expectedBits = rawBitSignature(nativeOut, dtype);
                }
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context + " (native)");

                SameDiff sd = randomShuffleGraph(lane, dtype, shape);
                SDVariable out = sd.getVariable(sd.outputs().get(0));
                Nd4j.getRandom().setStates(entryRoot, entryNode);
                try (INDArray planInput = degenerateShuffleInput(dtype, shape)) {
                    INDArray actual = executeCompiled(sd, out, Map.of("input", planInput), context);
                    assertArrayEquals(shape, actual.shape(), context + ": the plan keeps the input's extents");
                    assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                    assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context);
                    assertHeldToCoverage(lane, sd, PERMUTATION_ROW, PERMUTATION_ROW, dtype, context);
                }
            }
        }
    }

    /** One chunk (PermutationPlan power 0) of 64 rows of 3 elements, executed three times. */
    private void assertRandomShuffleStateAdvance(LaneUnderTest lane, DataType dtype) {
        final long rows = 64;
        final long trailing = 3;
        String context = "random_shuffle " + lane.name() + " dtype=" + dtype + " state-advance";
        assertLaneTakesRandomShuffle(lane, dtype, context);
        try (INDArray nativeInput = shuffleInput(dtype, rows, trailing)) {
            // Native's first, second and third draws from SEED_B. executeCompiled restores the
            // generator before its settled execution, so its result is the first draw and the
            // next two executions, with no reseed, must be the second and third. The third guards
            // against a fix that holds for only one post-freeze execution: the regression this
            // suite hit (a false "null array" KERNEL_FAILURE plus a JVM SIGSEGV) first reproduced
            // at the second post-compile DSP_ENTRY call.
            Nd4j.getRandom().setSeed(SEED_B);
            long[] expectedFirstBits = nativeShuffleBits(nativeInput, dtype);
            long[] expectedSecondBits = nativeShuffleBits(nativeInput, dtype);
            long[] expectedThirdBits = nativeShuffleBits(nativeInput, dtype);

            SameDiff sd = randomShuffleGraph(lane, dtype, rows, trailing);
            SDVariable out = sd.getVariable(sd.outputs().get(0));
            Nd4j.getRandom().setSeed(SEED_B);
            long entryRoot = Nd4j.getRandom().rootState();
            long entryNode = Nd4j.getRandom().nodeState();
            try (INDArray planInput = shuffleInput(dtype, rows, trailing)) {
                Map<String, INDArray> placeholders = Map.of("input", planInput);
                INDArray first = executeCompiled(sd, out, placeholders, context + " (first)");
                assertRowsPermuted(planInput, first, dtype, trailing, context + " (first)");
                long[] firstBits = rawBitSignature(first, dtype);
                assertDeterministic(expectedFirstBits, firstBits,
                        context + ": first execution must match native's first draw");
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 1, context + " (first)");
                INDArray second = sd.outputSingle(placeholders, out.name());
                assertRowsPermuted(planInput, second, dtype, trailing, context + " (second)");
                long[] secondBits = rawBitSignature(second, dtype);
                assertDeterministic(expectedSecondBits, secondBits,
                        context + ": second execution must match native's own second (state-advanced) draw");
                assertFalse(Arrays.equals(firstBits, secondBits),
                        context + ": the second execution repeated the first draw; the generator state did not advance");
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 2, context + " (second)");
                INDArray third = sd.outputSingle(placeholders, out.name());
                assertRowsPermuted(planInput, third, dtype, trailing, context + " (third)");
                assertDeterministic(expectedThirdBits, rawBitSignature(third, dtype),
                        context + ": third execution must match native's own third (state-advanced) draw");
                assertGeneratorAdvanced(entryRoot, entryNode, rows, 3, context + " (third)");
                // An execution-time bound is not a correctness test; a compile inside what should be
                // steady-state execution shows up as a non-zero midExecutionCompileCount.
                assertEquals(0, new DspHandle(sd).midExecutionCompileCount(),
                        context + ": no mid-execution recompiles expected across three post-freeze executions");
                assertHeldToCoverage(lane, sd, PERMUTATION_ROW, PERMUTATION_ROW, dtype, context);
            }
        }
    }

    @ParameterizedTest(name = "random_shuffle NVRTC bit-exact, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in an NVRTC plan: the generated program is native's bit for bit at power>=2")
    void testRandomShuffleNvrtcBitExactLarge(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        assertRandomShuffleLargeBitExact(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "random_shuffle NVRTC state advance, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in an NVRTC plan: one chunk, the generator advances by steps() per execution")
    void testRandomShuffleNvrtcStateAdvance(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        assertRandomShuffleStateAdvance(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "random_shuffle NVRTC in place, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in an NVRTC plan: the rows are native's in-place rows")
    void testRandomShuffleNvrtcInPlace(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        assertRandomShuffleInPlace(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "random_shuffle NVRTC fewer than two rows, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in an NVRTC plan: empty, rank-0 and one-row inputs are copied, nothing drawn")
    void testRandomShuffleNvrtcFewerThanTwoRows(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        assertRandomShuffleFewerThanTwoRows(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "random_shuffle PTX bit-exact, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a PTX plan: the generated program is native's bit for bit at power>=2")
    void testRandomShufflePtxBitExactLarge(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        assertRandomShuffleLargeBitExact(LaneUnderTest.PTX, dtype);
    }

    @ParameterizedTest(name = "random_shuffle PTX state advance, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a PTX plan: one chunk, the generator advances by steps() per execution")
    void testRandomShufflePtxStateAdvance(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        assertRandomShuffleStateAdvance(LaneUnderTest.PTX, dtype);
    }

    @ParameterizedTest(name = "random_shuffle PTX in place, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a PTX plan: the rows are native's in-place rows")
    void testRandomShufflePtxInPlace(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        assertRandomShuffleInPlace(LaneUnderTest.PTX, dtype);
    }

    @ParameterizedTest(name = "random_shuffle PTX fewer than two rows, dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16", "BYTE", "SHORT", "INT", "LONG",
            "UBYTE", "UINT16", "UINT32", "UINT64", "BOOL"})
    @DisplayName("random_shuffle (PERMUTATION) in a PTX plan: empty, rank-0 and one-row inputs are copied, nothing drawn")
    void testRandomShufflePtxFewerThanTwoRows(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        assertRandomShuffleFewerThanTwoRows(LaneUnderTest.PTX, dtype);
    }

    // ── choice (ConstantGenRngKind::CHOICE, legacy opNum 5) raw-bit parity ───────────────────
    // Exercises describeRandomGenerationSchedule's CHOICE branch (cumulative-probability
    // repeat-loop search) through the same RandomGenerationScheduleLane<V>/
    // emitRandomGenerationSchedule interpreter the Binomial tests above already prove works on
    // every lane. org.nd4j.linalg.api.ops.random.impl.Choice's SameDiff constructor was added by
    // this pass specifically to make this test possible (see BaseRandomOp's new two-variable
    // constructor).
    private static final int CHOICE_SIZE = 8;

    @ParameterizedTest(name = "choice dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("choice (CHOICE repeat-loop cumulative search) compiled and bit-matched on TRITON")
    void testTritonChoiceRawBitParity(DataType dtype) {
        assumeTritonBackendAvailable();
        try (INDArray nativeSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
             INDArray nativeProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
            for (long seed : new long[]{SEED_A, SEED_B}) {
                Nd4j.getRandom().setSeed(seed);
                INDArray nativeOut = Nd4j.createUninitialized(dtype, CHOICE_SIZE);
                Nd4j.getExecutioner().exec(new Choice(nativeSource, nativeProbs, nativeOut), Nd4j.getRandom());
                long[] expectedBits = rawBitSignature(nativeOut, dtype);

                SameDiff sd = ownedGraph();
                forceTriton(sd);
                SDVariable source = sd.placeHolder("source", dtype, CHOICE_SIZE);
                SDVariable probs = sd.placeHolder("probs", dtype, CHOICE_SIZE);
                SDVariable out = new Choice(sd, source, probs).outputVariable();
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                Nd4j.getRandom().setSeed(seed);
                try (INDArray compiledSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
                     INDArray compiledProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
                    String context = "choice TRITON dtype=" + dtype + " seed=" + seed;
                    INDArray actual = executeCompiled(sd, out,
                            Map.of("source", compiledSource, "probs", compiledProbs), context);
                    assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                }
            }
        }
    }

    @ParameterizedTest(name = "choice dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("choice (CHOICE repeat-loop cumulative search) compiled and bit-matched on NVRTC")
    void testNvrtcChoiceRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        try (INDArray nativeSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
             INDArray nativeProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
            for (long seed : new long[]{SEED_A, SEED_B}) {
                Nd4j.getRandom().setSeed(seed);
                INDArray nativeOut = Nd4j.createUninitialized(dtype, CHOICE_SIZE);
                Nd4j.getExecutioner().exec(new Choice(nativeSource, nativeProbs, nativeOut), Nd4j.getRandom());
                long[] expectedBits = rawBitSignature(nativeOut, dtype);

                SameDiff sd = ownedGraph();
                sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
                SDVariable source = sd.placeHolder("source", dtype, CHOICE_SIZE);
                SDVariable probs = sd.placeHolder("probs", dtype, CHOICE_SIZE);
                SDVariable out = new Choice(sd, source, probs).outputVariable();
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                Nd4j.getRandom().setSeed(seed);
                try (INDArray compiledSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
                     INDArray compiledProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
                    String context = "choice NVRTC dtype=" + dtype + " seed=" + seed;
                    INDArray actual = executeCompiled(sd, out,
                            Map.of("source", compiledSource, "probs", compiledProbs), context);
                    assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                }
            }
        }
    }

    @ParameterizedTest(name = "choice dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("choice (CHOICE repeat-loop cumulative search) compiled and bit-matched on PTX")
    void testPtxChoiceRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        try (INDArray nativeSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
             INDArray nativeProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
            for (long seed : new long[]{SEED_A, SEED_B}) {
                Nd4j.getRandom().setSeed(seed);
                INDArray nativeOut = Nd4j.createUninitialized(dtype, CHOICE_SIZE);
                Nd4j.getExecutioner().exec(new Choice(nativeSource, nativeProbs, nativeOut), Nd4j.getRandom());
                long[] expectedBits = rawBitSignature(nativeOut, dtype);

                SameDiff sd = ownedGraph();
                sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
                SDVariable source = sd.placeHolder("source", dtype, CHOICE_SIZE);
                SDVariable probs = sd.placeHolder("probs", dtype, CHOICE_SIZE);
                SDVariable out = new Choice(sd, source, probs).outputVariable();
                sd.setOutputs(out.name());
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                Nd4j.getRandom().setSeed(seed);
                try (INDArray compiledSource = Nd4j.linspace(0.0, (double) (CHOICE_SIZE - 1), CHOICE_SIZE, dtype);
                     INDArray compiledProbs = Nd4j.ones(dtype, CHOICE_SIZE)) {
                    String context = "choice PTX dtype=" + dtype + " seed=" + seed;
                    INDArray actual = executeCompiled(sd, out,
                            Map.of("source", compiledSource, "probs", compiledProbs), context);
                    assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                }
            }
        }
    }

    @Test
    @DisplayName("dropout/alpha_dropout LOCAL_ROOT_SEED stream under GraphExecutionMode.NVRTC_JIT (nonzero seed)")
    void testDropoutFamilyNvrtcLocalRootSeedStream() {
        assumeCudaJitBackendAvailable("NVRTC");
        final int size = 32;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new CustomDropOut(new INDArray[]{nativeInput}, true, SEED_A, 0.6))[0];
            long[] expectedBits = rawBitSignature(nativeOut, DataType.FLOAT);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, size);
            SDVariable out = new CustomDropOut(sd, input, true, (int) SEED_A, 0.6).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
                String context = "dropout NVRTC LOCAL_ROOT_SEED seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of("input", compiledInput);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.NVRTC, sd, "dropout", "dropout", DataType.FLOAT, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, DataType.FLOAT), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    @ParameterizedTest(name = "alpha_dropout NVRTC dtype={0} seed={1}")
    @MethodSource("dropoutFamilySeeds")
    @DisplayName("alpha_dropout NVRTC shared integer DAG compiles and preserves native raw bits")
    void testAlphaDropoutNvrtcLocalRootSeedStream(DataType dtype, long seed) {
        assumeCudaJitBackendAvailable("NVRTC");
        final int size = 32;
        final long contextSeed = 999L;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
            Nd4j.getRandom().setSeed(contextSeed);
            INDArray nativeOut = Nd4j.exec(
                    new CustomAlphaDropOut(new INDArray[]{nativeInput}, 0.6, 1.5, 0.3, -0.9, seed))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable input = sd.placeHolder("input", dtype, size);
            SDVariable out = new CustomAlphaDropOut(sd, input, 0.6, 1.5, 0.3, -0.9, seed).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(contextSeed);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, dtype)) {
                String context = "alpha_dropout NVRTC LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + seed;
                INDArray actual = executeCompiled(sd, out, Map.of("input", compiledInput), context);
                assertHeldToCoverage(LaneUnderTest.NVRTC, sd, "alpha_dropout", "alpha_dropout", dtype, context);
                assertSegmentsCompiledByBackendSubstring(sd, "nvrtc", context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                if (seed != 0L) {
                    assertEquals(preNode, Nd4j.getRandom().nodeState(),
                            context + ": a nonzero seed must leave the persistent generator's node untouched");
                }
            }
        }
    }

    @Test
    @DisplayName("dropout/alpha_dropout LOCAL_ROOT_SEED stream under GraphExecutionMode.PTX_JIT (nonzero seed)")
    void testDropoutFamilyPtxLocalRootSeedStream() {
        assumeCudaJitBackendAvailable("PTX");
        final int size = 32;
        try (INDArray nativeInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new CustomDropOut(new INDArray[]{nativeInput}, true, SEED_A, 0.6))[0];
            long[] expectedBits = rawBitSignature(nativeOut, DataType.FLOAT);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, size);
            SDVariable out = new CustomDropOut(sd, input, true, (int) SEED_A, 0.6).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = Nd4j.linspace(-3.0, 3.0, size, DataType.FLOAT)) {
                String context = "dropout PTX LOCAL_ROOT_SEED seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of("input", compiledInput);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.PTX, sd, "dropout", "dropout", DataType.FLOAT, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, DataType.FLOAT), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    // fused_bias_dropout_residual's stochastic stage (KernelSpec::stochasticBiasSum,
    // applyDropout): the central dispatcher resolves describeStochasticBiasSumProgram
    // (RowDispatchSelect.cpp:646) for every lane, so whether NVRTC or PTX emits a training-and-p>0
    // call is that lane's coverage verdict for the row, which these tests are held to.
    @ParameterizedTest(name = "NVRTC fused_bias_dropout_residual dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("fused_bias_dropout_residual (stochasticBiasSum) compiled and bit-matched on NVRTC")
    void testFusedBiasDropoutResidualNvrtcLocalRootSeedStream(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, FUSED_BIAS_DROPOUT_PROB, SEED_A, true))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    FUSED_BIAS_DROPOUT_PROB, SEED_A, true).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual NVRTC LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.NVRTC, sd, "fused_bias_dropout_residual", "fused_bias_dropout_residual",
                        dtype, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    @ParameterizedTest(name = "PTX fused_bias_dropout_residual dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("fused_bias_dropout_residual (stochasticBiasSum) compiled and bit-matched on PTX")
    void testFusedBiasDropoutResidualPtxLocalRootSeedStream(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        try (INDArray nativeInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
             INDArray nativeBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
             INDArray nativeResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
            Nd4j.getRandom().setSeed(999L);
            INDArray nativeOut = Nd4j.exec(new FusedBiasDropoutResidual(
                    nativeInput, nativeBias, nativeResidual, null, FUSED_BIAS_DROPOUT_PROB, SEED_A, true))[0];
            long[] expectedBits = rawBitSignature(nativeOut, dtype);

            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable input = sd.placeHolder("input", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable bias = sd.placeHolder("bias", dtype, FUSED_BIAS_FEATURES);
            SDVariable residual = sd.placeHolder("residual", dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
            SDVariable out = new FusedBiasDropoutResidual(sd, input, bias, residual,
                    FUSED_BIAS_DROPOUT_PROB, SEED_A, true).outputVariable();
            sd.setOutputs(out.name());
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Nd4j.getRandom().setSeed(777L);
            long preRoot = Nd4j.getRandom().rootState();
            long preNode = Nd4j.getRandom().nodeState();
            try (INDArray compiledInput = fusedBiasOperand(-3.0, 3.0, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES);
                 INDArray compiledBias = fusedBiasOperand(-1.0, 1.0, dtype, FUSED_BIAS_FEATURES);
                 INDArray compiledResidual = fusedBiasOperand(0.5, 2.5, dtype, FUSED_BIAS_BATCH, FUSED_BIAS_FEATURES)) {
                String context = "fused_bias_dropout_residual PTX LOCAL_ROOT_SEED dtype=" + dtype + " seed=" + SEED_A;
                Map<String, INDArray> placeholders = Map.of(
                        "input", compiledInput, "bias", compiledBias, "residual", compiledResidual);
                INDArray actual = executeCompiled(sd, out, placeholders, context);
                assertHeldToCoverage(LaneUnderTest.PTX, sd, "fused_bias_dropout_residual", "fused_bias_dropout_residual",
                        dtype, context);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype), context);
                assertEquals(preRoot, Nd4j.getRandom().rootState(), context + ": persistent generator root must never change");
                assertEquals(preNode, Nd4j.getRandom().nodeState(),
                        context + ": a nonzero seed must leave the persistent generator's node untouched");
            }
        }
    }

    // ── randomuniform integer storage: kernelspec::emitIntegerRandomUniform (RandomGenerationContract.h:348) ──

    @ParameterizedTest(name = "NVRTC randomuniform integer (TArg bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, TArg bounds, compiled and bit-matched on NVRTC")
    void testNvrtcModernRandomUniformIntegerTArgBoundRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final double min = 0.0;
        final double max = 100.0;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new DistributionUniform(sd, shape, min, max, dtype).outputVariable();
            INDArray result = runRngOnNvrtc(sd, out);
            String context = "NVRTC randomuniform integer TArg-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray nativeShape = Nd4j.createFromArray(result.shape());
                 INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                Nd4j.exec(new DistributionUniform(nativeShape, expected, min, max, dtype));
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX randomuniform integer (TArg bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, TArg bounds, compiled and bit-matched on PTX")
    void testPtxModernRandomUniformIntegerTArgBoundRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final double min = 0.0;
        final double max = 100.0;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new DistributionUniform(sd, shape, min, max, dtype).outputVariable();
            INDArray result = runRngOnPtx(sd, out);
            String context = "PTX randomuniform integer TArg-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray nativeShape = Nd4j.createFromArray(result.shape());
                 INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                Nd4j.exec(new DistributionUniform(nativeShape, expected, min, max, dtype));
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "NVRTC randomuniform integer (tensor bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, tensor bounds, compiled and bit-matched on NVRTC")
    void testNvrtcModernRandomUniformIntegerTensorBoundRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final long min = 0L;
        final long max = 100L;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnNvrtc(sd, out);
            String context = "NVRTC randomuniform integer tensor-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX randomuniform integer (tensor bounds) dtype={0}")
    @EnumSource(value = DataType.class,
            names = {"BYTE", "UBYTE", "SHORT", "UINT16", "INT", "UINT32", "LONG", "UINT64"})
    @DisplayName("randomuniform integer storage, tensor bounds, compiled and bit-matched on PTX")
    void testPtxModernRandomUniformIntegerTensorBoundRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final long min = 0L;
        final long max = 100L;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnPtx(sd, out);
            String context = "PTX randomuniform integer tensor-bound dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "NVRTC randomuniform full-range int64 dtype={0}")
    @EnumSource(value = DataType.class, names = {"LONG", "UINT64"})
    @DisplayName("randomuniform INT64/UINT64 full representable range, tensor bounds, on NVRTC")
    void testNvrtcModernRandomUniformInt64FullRangeRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final long min = dtype == DataType.UINT64 ? 0L : Long.MIN_VALUE;
        final long max = Long.MAX_VALUE;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnNvrtc(sd, out);
            String context = "NVRTC randomuniform full-range dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX randomuniform full-range int64 dtype={0}")
    @EnumSource(value = DataType.class, names = {"LONG", "UINT64"})
    @DisplayName("randomuniform INT64/UINT64 full representable range, tensor bounds, on PTX")
    void testPtxModernRandomUniformInt64FullRangeRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final long min = dtype == DataType.UINT64 ? 0L : Long.MIN_VALUE;
        final long max = Long.MAX_VALUE;
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{UNIFORM_SIZE}));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = tensorBoundRandomUniform(sd, shape, dtype, min, max);
            INDArray result = runRngOnPtx(sd, out);
            String context = "PTX randomuniform full-range dtype=" + dtype + " seed=" + seed;

            try (INDArray expected = Nd4j.createUninitialized(dtype, result.shape())) {
                Nd4j.getRandom().setSeed(seed);
                nativeTensorBoundRandomUniform(result.shape(), dtype, min, max, expected);
                for (int i = 0; i < UNIFORM_SIZE; i++) {
                    assertEquals(expected.getLong(i), result.getLong(i), context + " element " + i);
                }
            }
        }
    }

    // ── own-position Philox counter: ExprOp::POSITION_WORD on the JIT lanes ─────────────────
    // distribution_uniform draws one Philox block at the element's own flat position
    // (RandomGenerationContract.cpp buildPhiloxBlockAtOwnPosition: counter = POSITION_WORD 0/1).
    // NVRTC and PTX split that position through the shared composePositionWord
    // (PositionWordComposition.h) over their ConversionLane, the same definition CPU-MLIR, Triton,
    // Vulkan and MLX use. The recorded vectors fix positions 0..7. The large odd size spans many
    // blocks and a partial tail, so a word taken from anything other than the element's own flat
    // index (a block-local index, a stale row, a truncated high word) diverges from native.

    private static final long UNIFORM_POSITION_WORD_SIZE = 3L * 65536L + 7L;
    private static final String UNIFORM_ROW = "random/UniformDistribution";

    private void assertUniformPositionWordParity(LaneUnderTest lane, DataType dtype) {
        assumeCudaJitBackendAvailable(lane.name());
        lane.requireRunnable();
        if (isBitExactDtype(dtype)) {
            // The case only proves the lane's POSITION_WORD if the lane emits the row itself.
            assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(UNIFORM_ROW, dtype),
                    lane + " must emit " + UNIFORM_ROW + " at " + dtype + " for this case to exercise its "
                            + "POSITION_WORD");
        }
        for (long seed : new long[]{SEED_A, SEED_B}) {
            String context = lane + " uniform POSITION_WORD dtype=" + dtype + " seed=" + seed;
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(lane.mode);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype, UNIFORM_SIZE);
            INDArray result = runWithNativeOracle(sd, out, seed, lane);
            if (isBitExactDtype(dtype)) {
                Nd4j.getRandom().setSeed(seed);
                assertUniformAgainstRecord(seed == SEED_A ? UNIFORM_SEED_A_F32_BITS : UNIFORM_SEED_B_F32_BITS,
                        seed == SEED_A ? UNIFORM_SEED_A_F64_BITS : UNIFORM_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result, context);
            }

            SameDiff large = ownedGraph();
            large.setGraphExecutionMode(lane.mode);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outLarge = large.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype,
                    UNIFORM_POSITION_WORD_SIZE);
            INDArray resultLarge = runWithNativeOracle(large, outLarge, seed, lane);
            assertEquals(UNIFORM_POSITION_WORD_SIZE, resultLarge.length(), context + ": large output length");
        }
    }

    @ParameterizedTest(name = "NVRTC uniform POSITION_WORD dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_uniform own-position counter compiled and bit-matched on NVRTC")
    void testNvrtcUniformPositionWordRawBitParity(DataType dtype) {
        assertUniformPositionWordParity(LaneUnderTest.NVRTC, dtype);
    }

    @ParameterizedTest(name = "PTX uniform POSITION_WORD dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_uniform own-position counter compiled and bit-matched on PTX")
    void testPtxUniformPositionWordRawBitParity(DataType dtype) {
        assertUniformPositionWordParity(LaneUnderTest.PTX, dtype);
    }

    /** An output past 2^31 elements: rank 2, so OpenVINO's POSITION_WORD limb lines stay extent-sized while the
     *  flat index (word 0) passes 2^31 and carries out of limbs 0 and 1. */
    private static final long[] UNIFORM_PAST_INT32_SHAPE = {65536L, 32769L};
    /** Elements per raw-bit comparison chunk of the past-2^31 case (rawBitSignature holds an int count). */
    private static final long RAW_BIT_CHUNK = 1L << 24;

    /**
     * distribution_uniform's own-position counter on the OpenVINO lane over an output past 2^31 elements
     * (2,147,549,184), bit-matched against the same-dtype native op. It measures the OpenVINO POSITION_WORD leaf
     * (OpenVinoKernelExprLane.cpp kexprPositionWord: per-axis 16-bit limb lines, Broadcast and Add past 2^31 elements)
     * and MUL_HI's central composition at a size where a word truncated to 31 bits, a saturating Range or a dropped
     * carry diverges from native. The output is HALF, the narrowest float type the op takes, and every chunk is checked
     * against the independent PhiloxReference oracle at its own flat indices, so no second full-size output exists.
     * Run ALONE: the plan's 4 GiB outputs plus the plugin's full-size i32 intermediates.
     */
    @Test
    @DisplayName("distribution_uniform own-position counter past 2^31 elements, compiled and bit-matched on OpenVINO")
    void testOpenVinoUniformPositionWordPastInt32Elements() {
        LaneUnderTest lane = LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        String context = lane + " uniform POSITION_WORD past 2^31 elements " + Arrays.toString(UNIFORM_PAST_INT32_SHAPE);
        SameDiff sd = ownedGraph();
        Nd4j.getRandom().setSeed(SEED_A);
        DataType dtype = DataType.HALF;
        SDVariable out = sd.random().uniform(UNIFORM_FROM, UNIFORM_TO, dtype, UNIFORM_PAST_INT32_SHAPE);
        sd.setOutputs(out.name());
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        INDArray result;
        Nd4j.getRandom().setSeed(SEED_A);
        long root = Nd4j.getRandom().rootState();
        long node = Nd4j.getRandom().nodeState();
        try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
            Nd4j.getRandom().setStates(root, node);
            try (INDArray warmup = sd.outputSingle(Collections.emptyMap(), out.name())) {
                assertNotNull(warmup, context + ": warmup output");
            }
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context);
            List<String> declines = lane.selectForPlan(handle, context);
            assertTrue(declines.isEmpty(), context + ": the lane declined " + declines);
            INDArray[] previous = new INDArray[1];
            result = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> {
                        if (previous[0] != null) {
                            previous[0].close();
                            previous[0] = null;
                        }
                        Nd4j.getRandom().setStates(root, node);
                    },
                    () -> {
                        INDArray produced = sd.outputSingle(Collections.emptyMap(), out.name());
                        previous[0] = produced;
                        return produced;
                    },
                    MAX_LIFECYCLE_EXECUTIONS, context);
            assertTrue(handle.numSegments() > 0, context + ": no compiled segment");
            for (int i = 0; i < handle.numSegments(); i++) {
                assertTrue(lane.ownsCompiledSegment(handle.segmentCompiledBackend(i)),
                        context + ": segment " + i + " compiled by " + handle.segmentCompiledBackend(i));
            }
        }
        long length = UNIFORM_PAST_INT32_SHAPE[0] * UNIFORM_PAST_INT32_SHAPE[1];
        assertEquals(length, result.length(), context + ": output length");
        assertEquals(dtype, result.dataType(), context + ": output dtype");
        assertEquals("distribution_uniform", sd.getVariableOutputOp(out.name()).opName(), context + ": the uniform op");
        // RandomGenerator.h:307-317's RANGED HALF overload, as testStorageRoundedIndependentOracleAndReplay holds
        // native to: the unit stays f32; span, product and sum round to storage.
        float low = storage((float) UNIFORM_FROM, dtype);
        float high = storage((float) UNIFORM_TO, dtype);
        float span = storage(high - low, dtype);
        INDArray actualFlat = result.reshape('c', length);
        for (long start = 0; start < length; start += RAW_BIT_CHUNK) {
            long end = Math.min(length, start + RAW_BIT_CHUNK);
            float[] values;
            try (INDArray chunk = actualFlat.get(NDArrayIndex.interval(start, end)).dup('c')) {
                values = chunk.data().asFloat();
            }
            for (int i = 0; i < values.length; i++) {
                long index = start + i;
                float unit = PhiloxReference.uniformFloat(root, node, index);
                float expected = storage(low + storage(unit * span, dtype), dtype);
                if (Float.floatToRawIntBits(expected) != Float.floatToRawIntBits(values[i])) {
                    assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(values[i]),
                            context + " element " + index);
                }
            }
        }
    }

    // ── paired Box-Muller schedules: GAUSSIAN / LOG_NORMAL ──────────────────────────────────

    @ParameterizedTest(name = "NVRTC gaussian dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gaussian (paired Box-Muller schedule) compiled and bit-matched on NVRTC")
    void testNvrtcGaussianRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray result = runWithNativeOracleOnNvrtc(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertGaussianAgainstRecord(seed == SEED_A ? GAUSSIAN_SEED_A_F64_BITS : GAUSSIAN_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "NVRTC gaussian DOUBLE seed=" + seed);
            }
        }
    }

    @ParameterizedTest(name = "PTX gaussian dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gaussian (paired Box-Muller schedule) compiled and bit-matched on PTX")
    void testPtxGaussianRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray result = runWithNativeOracleOnPtx(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertGaussianAgainstRecord(seed == SEED_A ? GAUSSIAN_SEED_A_F64_BITS : GAUSSIAN_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "PTX gaussian DOUBLE seed=" + seed);
            }
        }
    }

    @ParameterizedTest(name = "NVRTC lognormal dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_lognormal (paired Box-Muller + exp schedule) compiled and matched on NVRTC")
    void testNvrtcLogNormalRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultFirst = runWithNativeOracleOnNvrtc(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultSecond = runWithNativeOracleOnNvrtc(sdSecond, outSecond, seed);

            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "NVRTC lognormal " + dtype + " seed=" + seed);
        }
    }

    @ParameterizedTest(name = "PTX lognormal dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_lognormal (paired Box-Muller + exp schedule) compiled and matched on PTX")
    void testPtxLogNormalRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultFirst = runWithNativeOracleOnPtx(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().logNormal(GAUSSIAN_MEAN, GAUSSIAN_STDDEV, dtype, GAUSSIAN_SIZE);
            INDArray resultSecond = runWithNativeOracleOnPtx(sdSecond, outSecond, seed);

            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "PTX lognormal " + dtype + " seed=" + seed);
        }
    }

    // ── bounded-redraw rejection schedule: TRUNCATED_NORMAL ─────────────────────────────────

    @ParameterizedTest(name = "NVRTC truncated dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_truncated (bounded-redraw rejection schedule) compiled and matched on NVRTC")
    void testNvrtcTruncatedRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, TRUNCATED_SIZE);
            INDArray result = runWithNativeOracleOnNvrtc(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertTruncatedAgainstRecord(seed == SEED_A ? TRUNCATED_SEED_A_F64_BITS : TRUNCATED_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "NVRTC truncated DOUBLE seed=" + seed);
            }
        }
    }

    @ParameterizedTest(name = "PTX truncated dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_truncated (bounded-redraw rejection schedule) compiled and matched on PTX")
    void testPtxTruncatedRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().normalTruncated(TRUNCATED_MEAN, TRUNCATED_STDDEV, dtype, TRUNCATED_SIZE);
            INDArray result = runWithNativeOracleOnPtx(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                Nd4j.getRandom().setSeed(seed);
                assertTruncatedAgainstRecord(seed == SEED_A ? TRUNCATED_SEED_A_F64_BITS : TRUNCATED_SEED_B_F64_BITS,
                        Nd4j.getRandom().rootState(), Nd4j.getRandom().nodeState(), result,
                        "PTX truncated DOUBLE seed=" + seed);
            }
        }
    }

    // ── trial-loop search schedule: BINOMIAL ────────────────────────────────────────────────

    @ParameterizedTest(name = "NVRTC binomial dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_binomial (per-trial draw loop) compiled and bit-matched on NVRTC")
    void testNvrtcBinomialRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, BINOMIAL_SIZE);
            INDArray result = runWithNativeOracleOnNvrtc(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                long[] expected = seed == SEED_A ? BINOMIAL_SEED_A_F64_BITS : BINOMIAL_SEED_B_F64_BITS;
                for (int i = 0; i < BINOMIAL_SIZE; i++) {
                    assertEquals(expected[i], Double.doubleToRawLongBits(result.getDouble(i)),
                            "NVRTC binomial DOUBLE seed=" + seed + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX binomial dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_binomial (per-trial draw loop) compiled and bit-matched on PTX")
    void testPtxBinomialRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = sd.random().binomial(BINOMIAL_TRIALS, BINOMIAL_PROB, dtype, BINOMIAL_SIZE);
            INDArray result = runWithNativeOracleOnPtx(sd, out, seed);
            if (dtype == DataType.DOUBLE) {
                long[] expected = seed == SEED_A ? BINOMIAL_SEED_A_F64_BITS : BINOMIAL_SEED_B_F64_BITS;
                for (int i = 0; i < BINOMIAL_SIZE; i++) {
                    assertEquals(expected[i], Double.doubleToRawLongBits(result.getDouble(i)),
                            "PTX binomial DOUBLE seed=" + seed + " element " + i);
                }
            }
        }
    }

    // ── legacy opNum 15/16 element*2^16+j stream: PoissonDistribution / GammaDistribution ───

    @ParameterizedTest(name = "NVRTC legacy gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gamma (legacy Marsaglia-Tsang rejection schedule) matched on NVRTC")
    void testNvrtcGammaLegacyRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnNvrtc(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnNvrtc(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "NVRTC legacy gamma " + dtype + " seed=" + seed);
        }
    }

    @ParameterizedTest(name = "PTX legacy gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_gamma (legacy Marsaglia-Tsang rejection schedule) matched on PTX")
    void testPtxGammaLegacyRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnPtx(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().gamma(2.0, 1.5, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnPtx(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "PTX legacy gamma " + dtype + " seed=" + seed);
        }
    }

    @ParameterizedTest(name = "NVRTC legacy poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_poisson (legacy Knuth/PTRS rejection schedule) matched on NVRTC")
    void testNvrtcPoissonLegacyRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().poisson(4.0, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnNvrtc(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().poisson(4.0, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnNvrtc(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "NVRTC legacy poisson " + dtype + " seed=" + seed);
        }
    }

    @ParameterizedTest(name = "PTX legacy poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE", "HALF", "BFLOAT16"})
    @DisplayName("distribution_poisson (legacy Knuth/PTRS rejection schedule) matched on PTX")
    void testPtxPoissonLegacyRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sdFirst = ownedGraph();
            sdFirst.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outFirst = sdFirst.random().poisson(4.0, dtype, 16);
            INDArray resultFirst = runWithNativeOracleOnPtx(sdFirst, outFirst, seed);

            SameDiff sdSecond = ownedGraph();
            sdSecond.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            Nd4j.getRandom().setSeed(seed);
            SDVariable outSecond = sdSecond.random().poisson(4.0, dtype, 16);
            INDArray resultSecond = runWithNativeOracleOnPtx(sdSecond, outSecond, seed);
            assertDeterministic(rawBitSignature(resultFirst, dtype), rawBitSignature(resultSecond, dtype),
                    "PTX legacy poisson " + dtype + " seed=" + seed);
        }
    }

    // ── modern element*65536+draw stream, remainder-cycled broadcast: random_gamma/poisson ──

    @ParameterizedTest(name = "NVRTC modern random_gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_gamma (modern element*65536+draw rejection schedule) matched on NVRTC")
    void testNvrtcModernRandomGammaRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final int outputSize = 8;
        double[] alphaValues = {2.0, 0.0, 3.0};
        double[] betaValues = {1.5, 3.0, -0.5};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRngOnNvrtc(sd, out);
            String context = "NVRTC modern random_gamma dtype=" + dtype + " seed=" + seed;

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % alphaValues.length;
                    if (!(alphaValues[p] > 0) || !(betaValues[p] > 0)) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX modern random_gamma dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_gamma (modern element*65536+draw rejection schedule) matched on PTX")
    void testPtxModernRandomGammaRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final int outputSize = 8;
        double[] alphaValues = {2.0, 0.0, 3.0};
        double[] betaValues = {1.5, 3.0, -0.5};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
            SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomGamma(sd, shape, alpha, beta).outputVariable();
            INDArray result = runRngOnPtx(sd, out);
            String context = "PTX modern random_gamma dtype=" + dtype + " seed=" + seed;

            try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
                 INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % alphaValues.length;
                    if (!(alphaValues[p] > 0) || !(betaValues[p] > 0)) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "NVRTC modern random_poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_poisson (modern element*65536+draw rejection schedule) matched on NVRTC")
    void testNvrtcModernRandomPoissonRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final int outputSize = 8;
        double[] rateValues = {4.0, 0.0, -3.0};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomPoisson(sd, shape, rate).outputVariable();
            INDArray result = runRngOnNvrtc(sd, out);
            String context = "NVRTC modern random_poisson dtype=" + dtype + " seed=" + seed;

            try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % rateValues.length;
                    if (rateValues[p] < 0) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    @ParameterizedTest(name = "PTX modern random_poisson dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("random_poisson (modern element*65536+draw rejection schedule) matched on PTX")
    void testPtxModernRandomPoissonRawBitParity(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final int outputSize = 8;
        double[] rateValues = {4.0, 0.0, -3.0};
        for (long seed : new long[]{SEED_A, SEED_B}) {
            SameDiff sd = ownedGraph();
            sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
            SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
            SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
            Nd4j.getRandom().setSeed(seed);
            SDVariable out = new RandomPoisson(sd, shape, rate).outputVariable();
            INDArray result = runRngOnPtx(sd, out);
            String context = "PTX modern random_poisson dtype=" + dtype + " seed=" + seed;

            try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
                 INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
                Nd4j.getRandom().setSeed(seed);
                INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr))[0];
                for (int i = 0; i < outputSize; i++) {
                    int p = i % rateValues.length;
                    if (rateValues[p] < 0) {
                        assertTrue(Double.isNaN(expected.getDouble(i)), context + ": native NaN element " + i);
                        assertTrue(Double.isNaN(result.getDouble(i)), context + ": compiled NaN element " + i);
                        continue;
                    }
                    assertEquals(expected.getDouble(i), result.getDouble(i), context + " element " + i);
                }
            }
        }
    }

    // ── seed-IArg reapplication on NVRTC/PTX (ADR-0126) ──────────────────────────────
    // Same claim as the Triton variant above -- a nonzero seed IArg must force identical raw
    // bits on every repeated execution of the SAME compiled plan -- exercised on the NVRTC/PTX
    // lanes specifically. Seed reapplication belongs to the central RANDOM program (the live
    // slot's IArg every execution, never only the first), reading the same shared DSL row every
    // other lane reads.

    @ParameterizedTest(name = "NVRTC random_gamma seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("NVRTC random_gamma seed IArg (IArg 0) resets the generator before every execution/replay")
    void testNvrtcModernRandomGammaSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final int outputSize = 8;
        double[] alphaValues = {2.0, 1.5, 3.0};
        double[] betaValues = {1.5, 3.0, 0.8};
        SameDiff sd = ownedGraph();
        sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
        SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
        SDVariable out = new RandomGamma(sd, shape, alpha, beta, (int) SEED_A).outputVariable();

        try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
             INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnNvrtc(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "NVRTC random_gamma seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    @ParameterizedTest(name = "PTX random_gamma seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("PTX random_gamma seed IArg (IArg 0) resets the generator before every execution/replay")
    void testPtxModernRandomGammaSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final int outputSize = 8;
        double[] alphaValues = {2.0, 1.5, 3.0};
        double[] betaValues = {1.5, 3.0, 0.8};
        SameDiff sd = ownedGraph();
        sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable alpha = sd.constant(Nd4j.createFromArray(alphaValues).castTo(dtype));
        SDVariable beta = sd.constant(Nd4j.createFromArray(betaValues).castTo(dtype));
        SDVariable out = new RandomGamma(sd, shape, alpha, beta, (int) SEED_A).outputVariable();

        try (INDArray alphaArr = Nd4j.createFromArray(alphaValues).castTo(dtype);
             INDArray betaArr = Nd4j.createFromArray(betaValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomGamma(nativeShape, alphaArr, betaArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnPtx(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "PTX random_gamma seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    @ParameterizedTest(name = "NVRTC random_poisson seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("NVRTC random_poisson seed IArg (IArg 0) resets the generator before every execution/replay")
    void testNvrtcModernRandomPoissonSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeCudaJitBackendAvailable("NVRTC");
        final int outputSize = 8;
        double[] rateValues = {4.0, 2.5, 6.0};
        SameDiff sd = ownedGraph();
        sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
        SDVariable out = new RandomPoisson(sd, shape, rate, (int) SEED_A).outputVariable();

        try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnNvrtc(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "NVRTC random_poisson seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    @ParameterizedTest(name = "PTX random_poisson seed-IArg reapplied every execution dtype={0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "DOUBLE"})
    @DisplayName("PTX random_poisson seed IArg (IArg 0) resets the generator before every execution/replay")
    void testPtxModernRandomPoissonSeedArgumentReappliedEveryExecution(DataType dtype) {
        assumeCudaJitBackendAvailable("PTX");
        final int outputSize = 8;
        double[] rateValues = {4.0, 2.5, 6.0};
        SameDiff sd = ownedGraph();
        sd.setGraphExecutionMode(GraphExecutionMode.PTX_JIT);
        SDVariable shape = sd.constant(Nd4j.createFromArray(new long[]{outputSize}));
        SDVariable rate = sd.constant(Nd4j.createFromArray(rateValues).castTo(dtype));
        SDVariable out = new RandomPoisson(sd, shape, rate, (int) SEED_A).outputVariable();

        try (INDArray rateArr = Nd4j.createFromArray(rateValues).castTo(dtype);
             INDArray nativeShape = Nd4j.createFromArray(new long[]{outputSize})) {
            Nd4j.getRandom().setSeed(999L);
            INDArray expected = Nd4j.exec(new RandomPoisson(nativeShape, rateArr, (int) SEED_A))[0];
            long[] expectedBits = rawBitSignature(expected, dtype);

            for (int execution = 0; execution < 8; execution++) {
                Nd4j.getRandom().setSeed(execution * 7919L + 1);
                INDArray actual = runRngOnPtx(sd, out);
                assertDeterministic(expectedBits, rawBitSignature(actual, dtype),
                        "PTX random_poisson seed-reapply dtype=" + dtype + " execution=" + execution);
            }
        }
    }

    // ───────────────────────────────── idx > 2^32: opt-in only, see class javadoc ────────────────

    /** Real, runnable coverage of the task's "flat index beyond 2^32" requirement -- skipped by
     *  default. See the class javadoc's "idx &gt; 2^32" section for the exact byte-size math
     *  (~16 GiB for the output buffer alone at FLOAT) that makes this infeasible on this
     *  project's documented dev GPUs (8 GB / 24 GB) or a default Surefire JVM heap. Opt in with
     *  {@code -Dnd4j.test.allowHugeRngAllocation=true} on a machine that actually has the
     *  headroom. */
    @Test
    @DisplayName("distribution_uniform flat index beyond 2^32 (opt-in, infeasible by default -- see javadoc)")
    void hugeFlatIndexUniform() {
        assumeTrue(Boolean.getBoolean("nd4j.test.allowHugeRngAllocation"),
                "Skipped by default: a FLOAT array large enough to push the Philox counter's low "
                        + "word past 2^32 (4294967296 elements) needs >= 4294967296*4 bytes "
                        + "(~16.0 GiB) for the output buffer alone -- more than this project's "
                        + "smaller documented dev GPU (RTX 3070 Ti, 8 GB), leaves no headroom on "
                        + "the 24 GB RTX 4090, and exceeds the default Surefire test JVM heap on "
                        + "CPU. Opt in with -Dnd4j.test.allowHugeRngAllocation=true on a machine "
                        + "with the memory to spare.");
        long size = (1L << 32) + 1024L;
        SameDiff sd = ownedGraph();
        Nd4j.getRandom().setSeed(SEED_A);
        SDVariable out = sd.random().uniform(UNIFORM_FROM, UNIFORM_TO, DataType.FLOAT, size);
        INDArray result = runRng(sd, out);
        assertOpRanInPlan(sd, "distribution_uniform", "huge flat index");
        // The element at (1L<<32) itself exercises counterHi=1 (RandomGenerator.h's
        // w1 = (index >> 32) & MASK32 becomes nonzero here for the first time).
        long probe = 1L << 32;
        float unit = PhiloxReference.uniformFloat(SEED_A, SEED_A ^ 0xdeadbeefL, probe);
        float expected = (float) UNIFORM_FROM + unit * ((float) UNIFORM_TO - (float) UNIFORM_FROM);
        assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(result.getFloat(probe)),
                "independent uniform oracle beyond 2^32");
    }

    // ───────────── malformed legacy random op operand sets: must throw, not sentinel ─────────────
    // Before this pass, ops/random_ops.h and ops/special_random_ops.h defined a universal
    // fallback op() overload (method_idx/method_X/method_XY) that silently returned -1/-2/-3 for
    // any operand arity a legacy random op did not really implement, so DropOut/DropOutInverted/
    // AlphaDropOut without x, or Choice/ProbablisticMerge without y, wrote that sentinel into z
    // instead of failing. Those fallbacks are now deleted; the host entry point
    // (NativeOpExecutioner::execRandom on CPU/CUDA, matching Vulkan's own executeRandom) validates
    // the operand set against kernelspec::describeRandomGenerationOperands before ever reaching
    // the op, and NativeOpExecutioner.exec(RandomOp,...) (CPU) / CudaExecutioner.exec(RandomOp,...)
    // (CUDA) surface the native refusal as a RuntimeException. The message always carries
    // "needs N input array(s), got M" from kernelspec::formatRandomGenerationOperandError -- the
    // exact text Vulkan's own executeRandom throws for the identical request.
    @Test
    @DisplayName("legacy random ops refuse operand sets they cannot run without (DropOut/DropOutInverted/AlphaDropOut without x, Choice/ProbablisticMerge without y)")
    void testLegacyRandomOpsRefuseMissingRequiredOperand() {
        try (INDArray z = Nd4j.create(DataType.FLOAT, 8)) {
            DropOut op = new DropOut();
            op.setZ(z);
            RuntimeException ex = assertThrows(RuntimeException.class,
                    () -> Nd4j.getExecutioner().exec(op, Nd4j.getRandom()),
                    "DropOut without x must throw, not silently write the removed -1 sentinel");
            assertTrue(ex.getMessage().contains("needs 1 input array(s), got 0"),
                    "DropOut without x: " + ex.getMessage());
        }

        try (INDArray z = Nd4j.create(DataType.FLOAT, 8)) {
            DropOutInverted op = new DropOutInverted();
            op.setZ(z);
            RuntimeException ex = assertThrows(RuntimeException.class,
                    () -> Nd4j.getExecutioner().exec(op, Nd4j.getRandom()),
                    "DropOutInverted without x must throw, not silently write the removed -1 sentinel");
            assertTrue(ex.getMessage().contains("needs 1 input array(s), got 0"),
                    "DropOutInverted without x: " + ex.getMessage());
        }

        try (INDArray z = Nd4j.create(DataType.FLOAT, 8)) {
            AlphaDropOut op = new AlphaDropOut();
            op.setZ(z);
            RuntimeException ex = assertThrows(RuntimeException.class,
                    () -> Nd4j.getExecutioner().exec(op, Nd4j.getRandom()),
                    "AlphaDropOut without x must throw, not silently write the removed -1 sentinel");
            assertTrue(ex.getMessage().contains("needs 1 input array(s), got 0"),
                    "AlphaDropOut without x: " + ex.getMessage());
        }

        try (INDArray source = Nd4j.create(DataType.FLOAT, 8);
             INDArray z = Nd4j.create(DataType.FLOAT, 8)) {
            Choice op = new Choice();
            op.setX(source);
            op.setZ(z);
            RuntimeException ex = assertThrows(RuntimeException.class,
                    () -> Nd4j.getExecutioner().exec(op, Nd4j.getRandom()),
                    "Choice without y must throw, not silently write the removed -3 sentinel");
            assertTrue(ex.getMessage().contains("needs 2 input array(s), got 1"),
                    "Choice without y: " + ex.getMessage());
        }

        try (INDArray x = Nd4j.create(DataType.FLOAT, 8);
             INDArray z = Nd4j.create(DataType.FLOAT, 8)) {
            ProbablisticMerge op = new ProbablisticMerge();
            op.setX(x);
            op.setZ(z);
            RuntimeException ex = assertThrows(RuntimeException.class,
                    () -> Nd4j.getExecutioner().exec(op, Nd4j.getRandom()),
                    "ProbablisticMerge without y must throw, not silently write the removed -3 sentinel");
            assertTrue(ex.getMessage().contains("needs 2 input array(s), got 1"),
                    "ProbablisticMerge without y: " + ex.getMessage());
        }
    }
}
