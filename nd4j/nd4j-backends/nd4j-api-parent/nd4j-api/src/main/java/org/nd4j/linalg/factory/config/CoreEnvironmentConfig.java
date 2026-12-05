/*
 *  ******************************************************************************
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
package org.nd4j.linalg.factory.config;

import org.nd4j.linalg.api.buffer.DataType;

/**
 * Core runtime configuration: verbose/debug mode, threading, memory limits,
 * BLAS settings, helpers, and general diagnostics.
 *
 * <p>New code should access these methods via {@code Nd4j.getEnvironment().core().isVerbose()}
 * (once the accessor is wired). Legacy flat access on Environment still works.</p>
 */
public interface CoreEnvironmentConfig {

    boolean isEnableBlas();
    void setEnableBlas(boolean reallyEnable);

    boolean isLogNativeNDArrayCreation();
    void setLogNativeNDArrayCreation(boolean logNativeNDArrayCreation);

    boolean isCheckOutputChange();
    void setCheckOutputChange(boolean reallyCheck);

    boolean isCheckInputChange();
    void setCheckInputChange(boolean reallyCheck);

    void setLogNDArrayEvents(boolean logNDArrayEvents);
    boolean isLogNDArrayEvents();

    boolean isDeleteShapeInfo();
    void setDeleteShapeInfo(boolean reallyDelete);

    boolean isVerbose();
    void setVerbose(boolean reallyVerbose);
    boolean isDebug();
    boolean isProfiling();
    boolean isDetectingLeaks();
    boolean isDebugAndVerbose();
    void setDebug(boolean reallyDebug);
    void setProfiling(boolean reallyProfile);
    void setLeaksDetector(boolean reallyDetect);
    boolean helpersAllowed();
    void allowHelpers(boolean reallyAllow);

    /**
     * Comma-separated canonical names (libnd4j execution/EngineNames.h spellings, e.g.
     * {@code onednn}, {@code cuda}, {@code arm}, {@code mps}, {@code accelerate}, {@code mlir},
     * plus vendor aliases {@code cudnn}/{@code cusolver}/{@code miopen}) of every helper engine
     * currently disabled. Empty when nothing is disabled. This is a finer-grained runtime switch
     * than {@link #helpersAllowed()}/{@link #allowHelpers(boolean)}: it targets one platform
     * helper engine (keyed by the same {@code samediff::Engine} identity every PlatformHelper
     * carries, hand-written or derived from a vendor's delegation table) rather than every
     * helper on every engine.
     *
     * @return comma-separated disabled engine names
     */
    String disabledHelperEngines();

    /**
     * Replaces the entire disabled-helper-engine set. An op whose helper engine is disabled here
     * runs its own native implementation instead -- that native body IS the op's implementation,
     * not a fallback. Throws, naming every helper engine actually compiled into this backend's
     * native artifact ({@link #compiledInHelperEngines()}), when any name in {@code names} does
     * not resolve to one of them.
     *
     * @param names comma-separated engine/vendor names, or empty/{@code null} to re-enable every
     *              helper engine
     */
    void setDisabledHelperEngines(String names);

    /**
     * Runtime override of the build-time helper-engine priority order
     * (libnd4j {@code SD_HELPER_PRIORITY} / {@code KernelDispatchHelper::helperEngines}), used
     * only for ops with more than one usable helper candidate. Named engines run first, in the
     * order given; every other engine this artifact admits keeps its original relative order,
     * appended after. Empty means "no override" (pure build-time default order).
     *
     * @return comma-separated engine names in priority order, or empty when unset
     */
    String helperEnginePriority();

    /**
     * Sets the runtime helper-engine priority override. Throws under the same compiled-in-helper
     * validation as {@link #setDisabledHelperEngines(String)}. An empty/{@code null} value is
     * equivalent to {@link #clearHelperEnginePriority()}.
     *
     * @param names comma-separated engine/vendor names in the desired priority order
     */
    void setHelperEnginePriority(String names);

    /** Clears the runtime helper-engine priority override, restoring the build-time default order. */
    void clearHelperEnginePriority();

    /**
     * Comma-separated canonical names of every helper engine actually compiled into this
     * backend's native artifact: its own native engine (e.g. {@code cpu}, {@code cuda}) plus
     * every vendor acceleration library it was built with (e.g. {@code onednn}, {@code arm},
     * {@code accelerate}, {@code mps}, {@code mlir}). This is the same list
     * {@link #setDisabledHelperEngines(String)} / {@link #setHelperEnginePriority(String)}
     * validate against and report on rejection.
     *
     * @return comma-separated compiled-in helper engine names
     */
    String compiledInHelperEngines();

    /**
     * ADR-0167 per-op routing policy for eager dispatch: {@code op[:dtype[@device]]=choice,choice;...}
     * rules naming helper-engine choices (same spellings as {@link #compiledInHelperEngines()}) plus
     * {@code native}. A rule is exclusive: only its listed choices are tried, in the listed order,
     * for a matching op; if none of them can run, dispatch fails closed naming the rule rather than
     * falling back to the engine order {@link #helperEnginePriority()} describes. Empty means no
     * per-op rule exists, so {@link #helperEnginePriority()} / the build-time order still governs.
     *
     * @return the current rule text, or empty when unset
     */
    String opHelperPriority();

    /**
     * Sets the eager per-op routing policy. Throws, naming every valid choice, on a malformed rule
     * or an unknown/not-compiled-in engine name -- never silently ignored.
     *
     * @param rules rule text in {@code op[:dtype[@device]]=choice,choice;...} form, or
     *              empty/{@code null} to clear every rule
     */
    void setOpHelperPriority(String rules);

    /** Clears every eager per-op routing rule, restoring {@link #helperEnginePriority()}'s order for all ops. */
    void clearOpHelperPriority();

    /**
     * ADR-0167 per-op routing policy for the DSP graph lane: {@code op[:dtype[@device]]=choice,choice;...}
     * rules naming graph-backend choices plus {@code native}, consulted per segment by
     * {@code NativeDynamicShapePlan::segmentGraphBackendCandidates} ahead of the (currently no-op)
     * cost-model ranking. A matching rule is exclusive and splits segmentation at its boundary, so
     * pinning one op does not drag its neighbours along. If none of its choices can realize the
     * segment, compilation fails closed naming the rule. Empty means no per-op rule exists.
     *
     * @return the current rule text, or empty when unset
     */
    String dspOpBackendPriority();

    /**
     * Sets the DSP graph-lane per-op routing policy. Throws, naming every compiled-in graph
     * backend, on a malformed rule or an unknown name.
     *
     * @param rules rule text in {@code op[:dtype[@device]]=choice,choice;...} form, or
     *              empty/{@code null} to clear every rule
     */
    void setDspOpBackendPriority(String rules);

    /** Clears every DSP graph-lane per-op routing rule. */
    void clearDspOpBackendPriority();

    /**
     * Comma-separated names of every DSP graph backend compiled into this backend's native
     * artifact (for example {@code OpenVINO,OneDNN Graph,Triton CPU}) -- the exact set
     * {@link #setDspOpBackendPriority(String)} validates a rule's choices against and reports on
     * rejection. Names may contain spaces; split on {@code ,} only. A compiled-in backend is not
     * necessarily a candidate of a given plan: a rule that excludes {@code native} and names a
     * backend the plan's execution mode does not resolve, or one that cannot realize the op, fails
     * closed at plan admission instead of falling back to native execution.
     *
     * @return comma-separated compiled-in graph backend names, empty when the artifact has none
     */
    String compiledInGraphBackends();

    /**
     * ADR-0167 per-op routing policy for in-lane realization: {@code op[:dtype[@device]]=choice,choice;...}
     * rules naming {@code mapped} (requires a resolving {@code ProgramApiMapping}) or
     * {@code translated} (skips the mapping and requires the lane's own KernelSpec token coverage),
     * optionally qualified {@code lane/choice}, consulted by {@code row_dispatch::admitSlot<Lane>}
     * and exported per cell by the KernelSpec census as {@code routePolicy}. A matching rule is
     * exclusive; if its choice cannot be realized, admission declines naming the rule. Empty means
     * no per-op rule exists, so a resolving mapping wins as it does today.
     *
     * @return the current rule text, or empty when unset
     */
    String dspOpLaneRoute();

    /**
     * Sets the in-lane per-op routing policy. Throws on a malformed rule or a choice other than
     * {@code mapped}/{@code translated} (optionally lane-qualified).
     *
     * @param rules rule text in {@code op[:dtype[@device]]=choice,choice;...} form, or
     *              empty/{@code null} to clear every rule
     */
    void setDspOpLaneRoute(String rules);

    /** Clears every in-lane per-op routing rule. */
    void clearDspOpLaneRoute();

    /**
     * How many KernelSpec admission-probe verdicts the process keeps ({@code EmissionProbe.h}'s LRU). The default is
     * 8192. 0 keeps none, so every admission re-runs the lane's dry-run emission (a test forces a probe miss between
     * two stages of one dispatch this way).
     *
     * @return the capacity in force
     */
    int kernelSpecProbeCacheCapacity();

    /**
     * Sets the KernelSpec probe verdict cache capacity. A lower value trims the cache at its next store.
     *
     * @param capacity the number of verdicts to keep, {@code >= 0}; a negative value throws
     */
    void setKernelSpecProbeCacheCapacity(int capacity);

    int tadThreshold();
    void setTadThreshold(int threshold);
    int elementwiseThreshold();
    void setElementwiseThreshold(int threshold);

    int maxThreads();
    void setMaxThreads(int max);
    int maxMasterThreads();
    void setMaxMasterThreads(int max);

    DataType defaultFloatDataType();
    void setDefaultFloatDataType(DataType dataType);

    void setMaxPrimaryMemory(long maxBytes);
    void setMaxSpecialMemory(long maxBytes);
    void setMaxDeviceMemory(long maxBytes);

    boolean isCPU();

    void setGroupLimit(int group, long numBytes);
    void setDeviceLimit(int deviceId, long numBytes);
    long getGroupLimit(int group);
    long getDeviceLimit(int deviceId);
    long getDeviceCounter(int deviceId);

    boolean isFuncTracePrintDeallocate();
    boolean isFuncTracePrintAllocate();
    void setFuncTraceForDeallocate(boolean reallyTrace);
    void setFuncTraceForAllocate(boolean reallyTrace);

    boolean isDeletePrimary();
    boolean isDeleteSpecial();
    void setDeletePrimary(boolean reallyDelete);
    void setDeleteSpecial(boolean reallyDelete);

    int blasMajorVersion();
    int blasMinorVersion();
    int blasPatchVersion();
}
