/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("source-lint")
class NnapiOutputStagingContractTest {

    @Test
    void protectedRequestedOutputOwnersSurviveReleaseUntilDestruction() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String source = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String header = Files.readString(root.resolve("libnd4j/include/graph/NativeDynamicShapePlan.h"));
        String release = source.substring(source.indexOf("int NativeDynamicShapePlan::releaseGpuIntermediates()"));
        int adoption = release.indexOf("for (NDArray* arr : toAdopt) retireRequestedOutput(arr);");
        assertTrue(adoption >= 0 && adoption < release.indexOf("planOwnedArrays_.clear()"),
                "Release must transfer requested owners before clearing active ownership");
        String retirement = header.substring(header.indexOf("SD_INLINE void retireRequestedOutput("),
                header.indexOf("int drainRetiredRequestedOutputOwners();"));
        assertTrue(retirement.contains("if (retiredRequestedOutputOwnersSet_.insert(arr).second)"),
                "Repeated adoption must enqueue a wrapper only once");
        assertTrue(retirement.contains("retiredRequestedOutputOwners_.push_back(arr);"),
                "Membership without queue insertion leaks outputs and loses staging protection");
        assertTrue(retirement.indexOf("retiredRequestedOutputOwners_.push_back(arr);")
                < retirement.indexOf("planOwnedArrays_.erase(arr);"));
        assertTrue(source.contains("for (NDArray* arr : retiredRequestedOutputOwners_) {"));
        assertTrue(source.contains("retiredRequestedOutputOwnersSet_.count(arr) != 0"));
        String drain = source.substring(source.indexOf("int NativeDynamicShapePlan::drainRetiredRequestedOutputOwners()"),
                source.indexOf("int NativeDynamicShapePlan::releaseGpuIntermediatesAfterOutputCopy()"));
        assertTrue(drain.contains("retiredRequestedOutputOwners_.clear();"));
        assertTrue(drain.contains("retiredRequestedOutputOwnersSet_.erase(array)"));
        assertTrue(drain.indexOf("planOwnedArrays_.erase(array);") < drain.indexOf("delete array;"));
        assertTrue(source.contains("for (NDArray* arr : retiredRequestedOutputOwners_) addArray(arr);"),
                "Retired but live output buffers remain part of the plan's memory budget");
    }

    @Test
    void ownedGenerationInputsRetainTheirBufferCoherenceAndLayout() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String runtime = Files.readString(root.resolve(
                "libnd4j/include/legacy/impl/DspRuntimeC.cpp"));
        int owned = runtime.indexOf("sdx_status_t runOwnedArrays(");
        int next = runtime.indexOf("sdx_status_t precompileBoundContext(", owned);
        String entry = runtime.substring(owned, next);
        assertTrue(entry.contains("return runInternal("));
        assertTrue(entry.contains("false, &publicInputs)"),
                "Owned inputs must not round-trip through the raw-host C ABI");
        assertTrue(runtime.contains("cached->dataBuffer() == source->dataBuffer()"));
        assertTrue(runtime.contains("cached->offset() == source->offset()"));
        assertTrue(runtime.contains("context->cached_input_meta[idx] = {};"),
                "A borrowed strided view must not satisfy a later contiguous raw-view cache hit");
        assertTrue(runtime.contains("equalsStrict(cached->shapeInfo(), source->shapeInfo())"));
        assertTrue(runtime.contains(
                "source->dataBuffer(), source->shapeInfo(), source->getContext(), source->offset()"),
                "Borrow the owner buffer with its complete view layout and freshness state");
    }

    @Test
    void fixedContextCapacityNeverExpandsGenerationOrContinuationBudget() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String generation = Files.readString(root.resolve(
                "libnd4j/include/legacy/impl/SdxGenerationSession.cpp"));
        int generate = generation.indexOf("SDX_API sdx_status_t sdxGenerationGenerate(");
        int continuation = generation.indexOf("SDX_API sdx_status_t sdxGenerationContinue(");
        assertTrue(generate >= 0 && continuation > generate);
        String clamp = "policy.maxNewTokens = std::min(policy.maxNewTokens, remainingContext);";
        for (String entry : new String[] {
                generation.substring(generate, continuation), generation.substring(continuation)}) {
            int budget = entry.indexOf(clamp);
            assertTrue(budget >= 0 && budget < entry.indexOf("validateCall("),
                    "Generate and Continue must clamp the request before output-capacity validation");
        }
        assertTrue(!generation.contains("generateToContextLimit"),
                "A fixed plan must not silently expand a 16-token request to the full context");
        assertTrue(generation.contains("policy.maxNewTokens - *count"),
                "Decode must subtract the first token already emitted by prefill");
    }

    @Test
    void deferredNnapiCompilationCannotReturnToHostWarmupAfterReplayStarts()
            throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String segments = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp"));
        String runtimePlan = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String compiler = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativePlanCompiler.cpp"));
        String cpuPlatform = Files.readString(root.resolve(
                "libnd4j/include/graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp"));
        String outputUtils = Files.readString(root.resolve(
                "libnd4j/include/graph/DspSegmentOutputUtils.h"));
        String plan = Files.readString(root.resolve(
                "libnd4j/include/graph/NativeDynamicShapePlan.h"));

        assertTrue(plan.contains(
                        "bool isShapesFrozen() const { return planLifecycle_.isShapesFrozen() || planLifecycle_.isReplaying(); }"),
                "The canonical frozen predicate must include replay steady state");
        assertTrue(segments.contains("GRAPH_BACKEND_PREREQUISITE_BLOCKED")
                        && segments.contains("lowering.prerequisiteBlocked()")
                        && cpuPlatform.contains("lowering.prerequisiteBlocked()")
                        && cpuPlatform.contains("DSP_THROW(COMPILE, \"%s\", message.c_str())"),
                "Missing finalized compiler inputs must be terminal before fallback or sealing");
        assertTrue(segments.contains("attemptedArtifactMatchesCurrentShape")
                        && segments.contains("COMMITTED_GRAPH_BACKEND_FAILURE")
                        && segments.contains("STALE_GRAPH_BACKEND_ARTIFACT_REJECTED")
                        && segments.contains(
                                "return DspExecutionResult(result.status, true, false);"),
                "A current-shape committed NNAPI failure must remain terminal while obsolete shape-drift artifacts return to pre-execution resolution");
        assertTrue(runtimePlan.contains("compiler-required phase cannot seal")
                        && compiler.contains("compiler calibration: preserved")
                        && outputUtils.contains("disableInPlaceConsumersOfSlots("),
                "Legacy warmup preservation may remain for other backends, but compiler sealing must stay fail closed");
    }

    @Test
    void tensorG3UsesCalibratedSignedPointwiseEdgeTpuIslands() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String source = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NnapiGraphBackend.cpp"));
        String artifact = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NnapiGraphBackend.h"));
        String lane = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NnapiKernelExprLane.cpp"));
        // The lane's ONE mapping list (nnapiApiMappings, the CALIBRATED_CONTRACT/1 CONV_2D entry included) lives
        // in the always-compiled metadata the real registration and the checkable one both pass.
        String metadata = Files.readString(root.resolve(
                "libnd4j/include/graph/kernelspec/impl/NnapiLaneMetadata.cpp"));
        String plan = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String segments = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp"));
        String backendPolicy = Files.readString(root.resolve("libnd4j/include/graph/GraphBackend.h"));
        String resolverPolicy = Files.readString(root.resolve("libnd4j/include/graph/GraphBackendResolver.h"));
        String executionPlan = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String segmentExecution = segments;

        // The calibrated Q4_K CONV_2D is selected through the central KernelSpec
        // (describeCalibratedContraction -> the lane's CALIBRATED_CONTRACT/1
        // ProgramApiMapping), and buildModel's emission IS the label: a labelled
        // row whose CONV_2D fails declines the whole segment with a named reason.
        assertTrue(source.contains("nnapi-q4k-conv-v14-finalized-per-op-calibration")
                        && source.contains("sdx.nnapi.q4.calibration.v1")
                        && source.contains("nnapiCalibratedAdmission(slotDispatch)")
                        && source.contains("nnapiCalibratedCall(calibratedDispatch, packedWeights")
                        && source.contains("NNAPI_CALIBRATED_EMIT_DECLINED")
                        && source.contains("nnapi-calibrated-q4k-conv-v1")
                        && source.contains("NNAPI_CALIBRATED_ARTIFACT_CACHE_MISS"),
                "buildModel must select the labelled Q4K row through the central contract, emit its CONV_2D, and decline a failed emission with a named reason");
        assertTrue(lane.contains("kernelspec::describeCalibratedContraction(dispatch)")
                        && lane.contains("kernelspec::calibratedContractionMetadata(dispatch)")
                        && lane.contains("kernelspec::resolveProgramRegionMapping(")
                        && metadata.contains("calibrated.semantic = \"CALIBRATED_CONTRACT/1\";")
                        && metadata.contains("calibrated.entry = \"CONV_2D\";")
                        && lane.contains("kernelspec::convertCalibratedWeights(contract, packedWeights)"),
                "Q4_K selection must resolve through the lane's central CALIBRATED_CONTRACT/1 ProgramApiMapping");
        assertTrue(source.contains("hasQ4KLowering = true;")
                        && source.contains("existing->sourceWeightIdentity == currentSourceWeightIdentity")
                        && source.contains("compiled->sourceWeightIdentity = currentSourceWeightIdentity;")
                        && source.contains("compiled->emittedCalibratedIdentity = currentSourceWeightIdentity;"),
                "The calibrated label, reuse key and emitted identity must be the same central contract identity");
        assertTrue(source.contains("if (supportedCount != operationCount) {"),
                "The required device must support every emitted operation, including the quantized CONV_2D");
        assertTrue(lane.contains("ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL")
                        && lane.contains("ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(")
                        && lane.contains("effective channel scales are implicitly")
                        && lane.contains("ANEURALNETWORKS_QUANTIZE")
                        && lane.contains("ANEURALNETWORKS_DEQUANTIZE")
                        && lane.contains("ctx.addOperation(ANEURALNETWORKS_CONV_2D, convolutionInputs, {outputOperand})"),
                "The lane's Q4K vendor binding must be one signed-INT8 per-channel 1x1 convolution through the shared support ledger");
        assertTrue(lane.contains("record.filter.data()")
                        && lane.contains("record.zeroBias.data()")
                        && lane.contains("ctx.q4kConstants->emplace_back()")
                        && source.contains("calibratedCtx.q4kConstants = &compiled.q4kConstants;")
                        && source.contains("compiled.q4kConstants.reserve("),
                "Q4K constants must bind from the artifact-owned record, not a stack temporary");
        assertTrue(lane.contains("quantizedType.scale = contract.calibration.activationScale;")
                        && lane.contains("targetType.scale = scale;")
                        && lane.contains("contract.calibration.outputScale")
                        && !lane.contains("0.03125f")
                        && !lane.contains("0.0625f"),
                "Every quantized operand's declared scale must be the finalized per-op calibration, never a constant");
        assertTrue(source.contains("policy.precompileBeforeFirstExecution = true")
                        && source.contains("policy.allowsShapeOnlyWarmup = true")
                        && source.contains("policy.deferCompilationUntilPlanFreeze = false")
                        && source.contains("policy.requiresPrecommitFunctionalWarmup = false"),
                "DSP must compile from finalized metadata before the first value-producing NNAPI execution");
        assertTrue(backendPolicy.contains("GraphBackendCompilationReadiness")
                        && backendPolicy.contains("compilationReadiness(")
                        && resolverPolicy.contains("backend->compilationReadiness(")
                        && resolverPolicy.contains("prerequisiteBlockedBackend")
                        && segmentExecution.contains("GRAPH_BACKEND_PREREQUISITE_BLOCKED")
                        && executionPlan.contains("BACKEND_PRECOMPILE_FASTPATH"),
                "Every graph backend must share one fail-closed compilation-readiness lifecycle");
        assertTrue(source.contains("#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29")
                        && lane.contains("#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29")
                        && source.contains("reason=api_below_29"),
                "API-28 admission must fail early");
        assertTrue(source.contains("mixNnapiCacheToken(loweringAwareCacheToken,")
                        && source.contains("compiled->loweringCacheIdentity")
                        && source.contains("NNAPI_DEVICE_CACHE_IDENTITY")
                        && source.contains("cacheGeneration_ != cacheGenerationAtStart")
                        && source.contains("NNAPI_MODEL_IO_IDENTITY")
                        && source.contains(
                                "completeArtifactDigest.mixString(compiled.modelIoIdentity)")
                        && source.contains(
                                "entry.wasCompiled = compiledSourceSlots.count(i) != 0"),
                "Artifact and driver-cache reuse must distinguish weights and lowering ABI and audit the emitted device artifact");
        assertTrue(source.contains("NNAPI_COMPILATION_AUDIT_REJECTED")
                        && source.contains("reason=uncovered_source_slot"),
                "The complete source-slot audit must fail before artifact publication");
        assertTrue(artifact.contains("std::vector<QuantizedQ4KConstant> q4kConstants;")
                        && artifact.contains("std::mutex executionMutex;")
                        && artifact.contains("std::string emittedCalibratedIdentity;")
                        && artifact.contains("std::string backendCacheAbi;")
                        && artifact.contains("std::string requestedOutputIdentity;")
                        && artifact.contains("std::string modelIoIdentity;"),
                "The compiled artifact must own its converted constants, execution state, lowering ABI and exact model I/O identity");
        assertTrue(executionPlan.contains("backendMergeRangeAdmitted")
                        && executionPlan.contains("backend-range-rejected"),
                "The execution plan must not merge across a backend-rejected quantized boundary");
    }

    @Test
    void tensorG3TextSessionOwnsOneFixedPrecompiledRollingPlan() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String generation = Files.readString(root.resolve(
                "libnd4j/include/legacy/impl/SdxGenerationSession.cpp"));
        String runtimeHeader = Files.readString(root.resolve(
                "libnd4j/include/dsp/runtime/dsp_runtime_c.h"));
        String metadata = Files.readString(root.resolve(
                "libnd4j/include/legacy/impl/SdxTextGenerationMetadata.cpp"));
        String nativeOps = Files.readString(root.resolve(
                "libnd4j/include/legacy/impl/NativeOps_dsp_shared.cpp"));
        String sdk = Files.readString(root.resolve(
                "nd4j/nd4j-backends/nd4j-backend-impls/nd4j-sdx-model/src/main/java/"
                        + "org/nd4j/dsp/model/SdxPlatformSdk.java"));

        assertTrue(runtimeHeader.contains("int32_t fixed_context_capacity;")
                        && runtimeHeader.contains("sdxGetGenerationContextCapacity"),
                "The stable session ABI must carry and expose one fixed physical capacity");
        int contextFactory = generation.indexOf("createBoundContext(");
        int soleContextCall = generation.indexOf("createBoundContext(", contextFactory + 1);
        assertTrue(contextFactory >= 0 && soleContextCall > contextFactory
                        && generation.indexOf("createBoundContext(", soleContextCall + 1) < 0,
                "A generation session must contain one context factory and exactly one context/plan call");
        assertTrue(!generation.contains("prefillContext")
                        && !generation.contains("clearExecutionState")
                        && generation.contains("initializeFixedPlan(session.get())")
                        && generation.contains("precompileBoundContext(")
                        && generation.contains("kMaxFixedPlanConvergencePasses")
                        && generation.contains("while ((!session->hasExecutionReport ||")
                        && generation.contains("SDX_FIXED_PLAN_CONVERGENCE")
                        && !generation.contains("stablePass < 2")
                        && generation.contains("plan_phase != 2")
                        && generation.contains("resetFixedExecutionState(session, &error)")
                        && generation.contains("droppedPromptTokens")
                        && generation.contains("effectivePrompt =")
                        && !generation.contains("generateToContextLimit")
                        && generation.contains("modelVariableShape(")
                        && generation.contains("FIXED_PLAN_KV_SHAPES_DERIVED"),
                "Load, prompt ingestion, rolling-window generation, and reset must reuse one REPLAYING plan");
        assertTrue(generation.contains(
                        "bool resetFixedExecutionState(\n    sdx_generation_session_t* session, std::string* error)")
                        && generation.contains(
                                "if (array == nullptr) array = findNamed(session->decodeOwned, name);")
                        && generation.contains(
                                "fixed execution reset could not resolve input:")
                        && generation.contains(
                                "return fail(session, SDX_STATUS_EXECUTION_FAILED, error);"),
                "Fixed-state reset must validate every KV/recurrent binding and propagate failure");
        int convergenceLoop = generation.indexOf(
                "while ((!session->hasExecutionReport ||");
        int convergenceReset = generation.indexOf(
                "resetFixedExecutionState(session, &error)", convergenceLoop);
        int convergenceExecute = generation.indexOf(
                "status = executeFixedStep(", convergenceLoop);
        assertTrue(convergenceLoop >= 0
                        && convergenceReset > convergenceLoop
                        && convergenceExecute > convergenceReset,
                "Every lifecycle-convergence pass must reset recurrent/KV state before executing the fixed plan");
        assertTrue(metadata.contains("readOptionalKvShapeTemplates(")
                        && metadata.contains(
                                "KV shape arrays must both be absent or match the KV layer count")
                        && nativeOps.contains("getLoadedModelVariableShape(")
                        && nativeOps.contains("variable->shape()"),
                "Legacy bundles may omit duplicated KV templates only when the loaded FlatGraph supplies them");
        assertTrue(sdk.contains("false,\n                256))"),
                "Tensor G3 capacity must be provider-owned rather than app-owned");
    }

    @Test
    void q4KMatmulLoweringIsBackendOwnedQuantizedAndCacheSeparated()
            throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        Path backend = root.resolve("libnd4j/include/graph/cpu/NnapiGraphBackend.cpp");
        Path header = backend.resolveSibling("NnapiGraphBackend.h");
        Path plan = root.resolve("libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp");
        Path segments = root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp");
        Path backendContract = root.resolve("libnd4j/include/graph/GraphBackend.h");
        Path resolver = root.resolve("libnd4j/include/graph/GraphBackendResolver.h");
        assertTrue(Files.isRegularFile(backend), "NNAPI backend source was not found");
        assertTrue(Files.isRegularFile(header), "NNAPI backend header was not found");
        assertTrue(Files.isRegularFile(plan), "DSP execution-plan source was not found");

        String source = Files.readString(backend);
        String artifact = Files.readString(header);
        String lane = Files.readString(backend.resolveSibling("NnapiKernelExprLane.cpp"));
        String executionPlan = Files.readString(plan);
        String segmentExecution = Files.readString(segments);
        String backendPolicy = Files.readString(backendContract);
        String resolverPolicy = Files.readString(resolver);

        // Only the central calibrated-contraction describer (MATMUL category +
        // declared packed-weight format + finalized five-string calibration)
        // admits a Q4_K row; the backend parses no op names and no calibration
        // ABI of its own.
        assertTrue(source.contains("<graph/kernelspec/CalibratedContraction.h>")
                        && lane.contains("describeCalibratedContraction(dispatch)")
                        && lane.contains("parseContractionCalibration(dispatch.slot.sArgs)") == false,
                "Only the central calibrated-contraction describer may admit a Q4_K row; the lane and backend parse no calibration ABI themselves");
        // Q4_K weight conversion must stay central (kernelspec), never a
        // backend-local decode: the backend only includes the header, and the
        // lane's conversion call goes through the one shared decode.
        assertTrue(source.contains("<graph/kernelspec/CalibratedContraction.h>")
                        && lane.contains("kernelspec::convertCalibratedWeights(contract, packedWeights)"),
                "Q4_K weight conversion must stay central (kernelspec), never a backend-local decode");
        assertTrue(lane.contains("kernelspec::convertCalibratedWeights(contract, packedWeights)")
                        && lane.contains("ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(")
                        && lane.contains("ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL")
                        && lane.contains("effective channel scales are implicitly")
                        && lane.contains("ctx.addOperation(ANEURALNETWORKS_CONV_2D, convolutionInputs, {outputOperand})"),
                "The EdgeTPU artifact must be one signed-INT8 per-channel 1x1 convolution emitted through the shared support ledger");
        assertTrue(artifact.contains("std::vector<QuantizedQ4KConstant> q4kConstants;")
                        && artifact.contains("std::mutex executionMutex;"),
                "Converted constants and execution ownership must remain in the segment artifact");
        assertTrue(source.contains("sdx.nnapi.q4.calibration.v1")
                        && source.contains("policy.precompileBeforeFirstExecution = true")
                        && source.contains("policy.allowsShapeOnlyWarmup = true")
                        && source.contains("policy.deferCompilationUntilPlanFreeze = false")
                        && source.contains("policy.requiresPrecommitFunctionalWarmup = false")
                        && source.contains("NNAPI_CALIBRATED_EMIT_DECLINED"),
                "DSP must compile from the finalized per-op calibration before the first value-producing NNAPI execution, and decline any emission failure by name");
        assertTrue(backendPolicy.contains("GraphBackendCompilationReadiness")
                        && backendPolicy.contains("compilationReadiness(")
                        && resolverPolicy.contains("backend->compilationReadiness(")
                        && resolverPolicy.contains("prerequisiteBlockedBackend")
                        && segmentExecution.contains("GRAPH_BACKEND_PREREQUISITE_BLOCKED")
                        && executionPlan.contains("BACKEND_PRECOMPILE_FASTPATH"),
                "Every graph backend must share one fail-closed compilation-readiness lifecycle");
        assertTrue(!source.contains("kTensorG3Q4ActivationScale")
                        && !source.contains("kTensorG3Q4OutputScale")
                        && !source.contains("0.03125f")
                        && !source.contains("0.0625f")
                        && !lane.contains("0.03125f")
                        && !lane.contains("0.0625f"),
                "NNAPI lowering must never embed model-independent activation/output scales");
        assertTrue(source.contains("#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29")
                        && lane.contains("#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29")
                        && source.contains("reason=api_below_29"),
                "API-28 admission must fail early");
        assertTrue(source.contains("mixNnapiCacheToken(loweringAwareCacheToken,")
                        && source.contains("compiled->loweringCacheIdentity")
                        && source.contains("existing->sourceWeightIdentity == currentSourceWeightIdentity")
                        && source.contains("existing->sourceLoweringIdentity ==")
                        && source.contains("NNAPI_DEVICE_CACHE_IDENTITY")
                        && source.contains("cacheGeneration_ != cacheGenerationAtStart"),
                "Artifact and driver-cache reuse must distinguish weights and lowering ABI");
        assertTrue(executionPlan.contains("backendMergeRangeAdmitted")
                        && executionPlan.contains("backend-range-rejected"),
                "The execution plan must not merge across a backend-rejected quantized boundary");
    }

    @Test
    void tensorG3AcceleratorContractReachesCppAndArtifactVerification()
            throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        Path options = root.resolve("libnd4j/cmake/Options.cmake");
        Path aarVerifier = root.resolve("libnd4j/tools/mobile/verify-android-accelerator-aar.sh");

        assertTrue(Files.isRegularFile(options), "CMake options source was not found");
        assertTrue(Files.isRegularFile(aarVerifier), "Android AAR verifier was not found");

        String cmake = Files.readString(options);
        String aar = Files.readString(aarVerifier);
        assertTrue(cmake.contains("add_definitions(-DSD_NNAPI_ACCELERATOR_ONLY=1)")
                        && cmake.contains("-DSD_NNAPI_REQUIRED_DEVICE_NAME=${SD_NNAPI_REQUIRED_DEVICE_NAME}")
                        && cmake.contains("SD_NNAPI_ACCELERATOR_ONLY requires SD_NNAPI_REQUIRED_DEVICE_NAME")
                        && cmake.contains("SD_NNAPI_ACCELERATOR_ONLY requires Android API 29+"),
                "Tensor G3 deployment settings must be C++ compile definitions, not metadata only");
        for (String symbol : new String[]{
                "ANeuralNetworks_getDeviceCount",
                "ANeuralNetworks_getDevice",
                "ANeuralNetworksDevice_getName",
                "ANeuralNetworksDevice_getType",
                "ANeuralNetworksDevice_getFeatureLevel",
                "ANeuralNetworksModel_getSupportedOperationsForDevices",
                "ANeuralNetworksCompilation_createForDevices"}) {
            assertTrue(aar.contains(symbol),
                    "The AAR verifier must require pinned-device symbol " + symbol);
        }
        assertTrue(aar.contains("forbidden generic NNAPI compilation")
                        && aar.contains("google-edgetpu"),
                "Tensor G3 artifacts must reject generic NNAPI and retain the required device fingerprint");
    }

    @Test
    void androidCpuImporterExcludesUnusedCompilerRuntime() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        Path producer = root.resolve(
                "nd4j/sdx-aot/src/main/android/build-android-cpu-importer-sdk.sh");
        Path acceleratorProducer = root.resolve(
                "libnd4j/tools/mobile/build-android-accelerator.sh");
        Path nativePom = root.resolve(
                "nd4j/nd4j-backends/nd4j-backend-impls/nd4j-native/pom.xml");
        assertTrue(Files.isRegularFile(producer),
                "Android CPU importer producer was not found");
        assertTrue(Files.isRegularFile(acceleratorProducer),
                "Android accelerator producer was not found");
        assertTrue(Files.isRegularFile(nativePom),
                "ND4J native Maven descriptor was not found");

        String source = Files.readString(producer);
        String acceleratorSource = Files.readString(acceleratorProducer);
        String nativePomSource = Files.readString(nativePom);
        assertTrue(source.contains("run_native_platform_stage compile -Dlibnd4j.triton=OFF")
                        && source.contains("-Dlibnd4j.triton=OFF \\")
                        && source.contains("'triton=off'")
                        && source.contains("triton_cpu_included=false"),
                "The conversion-only CPU importer must not compile or advertise Triton");
        assertTrue(source.contains("libsdx_cpu.so|libLLVM.so|libMLIR.so")
                        && source.contains(
                                "CPU importer closure contains unused compiler runtime")
                        && source.contains(
                                "CPU importer deployment contains unused compiler runtime")
                        && source.contains("compiler_runtime_included=false"),
                "The CPU importer must reject LLVM/MLIR compiler payloads before APK packaging");
        assertTrue(!source.contains("run_native_platform_stage compile -Dlibnd4j.triton=ON")
                        && !source.contains("Triton CPU and its LLVM/MLIR runtime closure remain"),
                "The importer producer must not retain the obsolete compiler-enabled contract");
        assertTrue(source.contains("':(exclude,glob)libnd4j/**/*.cu'")
                        && source.contains("':(exclude,glob)libnd4j/**/*.cuh'")
                        && source.contains("unrelated CUDA edits must")
                        && source.contains("nd4j/nd4j-backends/nd4j-api-parent/nd4j-api"),
                "Android CPU cache/source manifests must exclude CUDA translation units while retaining managed DSP lifecycle sources");
        assertTrue(source.contains("dd if=\"$source_library\" of=\"$destination_library\"")
                        && source.contains("iflag=fullblock")
                        && source.contains("managed native byte copy changed content")
                        && source.contains(
                                "managed native payload changed during Android CPU importer publication"),
                "Deployment stripping must operate on verified userspace-copied bytes and revalidate the immutable managed payload");
        assertTrue(nativePomSource.contains("<exclude name=\"*.so.tmp*\"/>")
                        && source.contains(
                                "stale_native_linker_outputs=(\"$NATIVE_BUILD_DIR\"/*.so.tmp*)")
                        && acceleratorSource.contains(
                                "stale_native_linker_outputs=(\"$NATIVE_BUILD_DIR\"/*.so.tmp*)")
                        && source.contains("rm -f -- \"${stale_native_linker_outputs[@]}\"")
                        && acceleratorSource.contains(
                                "rm -f -- \"${stale_native_linker_outputs[@]}\""),
                "Android native packaging must exclude and remove abandoned atomic-linker temporary libraries");
    }

    @Test
    void androidPlanTeardownReleasesAndAccountsForNnapiConstants() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String planHeader = Files.readString(
                root.resolve("libnd4j/include/graph/NativeDynamicShapePlan.h"));
        String planSource = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String cpuLifecycle = Files.readString(root.resolve(
                "libnd4j/include/graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp"));
        String nnapiHeader = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NnapiGraphBackend.h"));
        String nnapiSource = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NnapiGraphBackend.cpp"));

        assertTrue(cpuLifecycle.contains("platformReleaseSegmentGpuResources()")
                        && cpuLifecycle.contains("seg.resetGraphBackend();"),
                "CPU/Android session teardown must release direct graph backend artifacts");
        assertTrue(planHeader.contains("compiledGraphBackendArtifactOwnedBytes")
                        && planSource.contains(
                                "total += segment.compiledGraphBackendArtifactOwnedBytes")
                        && planHeader.contains("compiledGraphBackendArtifactOwnedBytes = 0;"),
                "The plan cache must count and clear opaque backend artifact memory");
        assertTrue(nnapiHeader.contains("size_t ownedBytes() const")
                        && nnapiHeader.contains(
                                "std::vector<QuantizedQ4KConstant>().swap(q4kConstants)")
                        && nnapiSource.contains(
                                "this, shapeKey, compiled, compiled->ownedBytes()"),
                "NNAPI must publish its Q4 constant footprint and free capacity after model teardown");
    }

    @Test
    void cudaPlanTeardownReleasesAndAccountsForCaptureWorkspaces() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String planHeader = Files.readString(
                root.resolve("libnd4j/include/graph/NativeDynamicShapePlan.h"));
        String planLifecycle = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String cudaLifecycle = Files.readString(root.resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan_cuda.cu"));

        assertTrue(planLifecycle.contains("for (const auto& entry : captureWorkspacesByDevice_)")
                        && planLifecycle.contains("total += entry.second.second")
                        && planLifecycle.contains(
                                "for (const auto& workspace : cublasWorkspaces_) total += workspace.second.second")
                        && planLifecycle.contains("!handle->isWorkspaceExternal()")
                        && planLifecycle.contains("total += handle->getWorkspaceBytes()"),
                "The plan-cache budget must include per-device shared and handle-owned replay/cuBLAS workspaces");
        int releaseStart = planLifecycle.indexOf(
                "int NativeDynamicShapePlan::releaseGpuIntermediates()");
        int graphsQuiesced = planLifecycle.indexOf(
                "platformReleaseSegmentGpuResources();", releaseStart);
        int deferredDeletesFlushed = planLifecycle.indexOf(
                "flushDeferredSlotDeletes();", releaseStart);
        int untrackedRetired = planLifecycle.indexOf(
                "std::memset(untrackedOutputCache_", releaseStart);
        int captureArenaReleased = planLifecycle.indexOf(
                "platformFreeCaptureWorkspace();", untrackedRetired);
        assertTrue(releaseStart >= 0 && graphsQuiesced > releaseStart
                        && deferredDeletesFlushed > graphsQuiesced
                        && untrackedRetired > deferredDeletesFlushed
                        && captureArenaReleased > untrackedRetired,
                "Graphs must quiesce before buffer retirement, while capture arenas stay registered until all interior DataBuffers retire");
        assertTrue(cudaLifecycle.contains(
                                "pool.unregisterCaptureWorkspace(entry.second.first)")
                        && cudaLifecycle.contains(
                                "pool.free(entry.second.first, entry.first, nullptr)")
                        && cudaLifecycle.contains("captureWorkspacesByDevice_.clear()")
                        && cudaLifecycle.contains("handle->releaseWorkspace(")
                        && cudaLifecycle.contains("removeDirtyStream(")
                        && cudaLifecycle.contains("ownedStreamDeviceId_")
                        && cudaLifecycle.contains("invalidateCacheForSegments(")
                        && cudaLifecycle.contains("sharedCaptureWorkspace_ = nullptr")
                        && cudaLifecycle.contains("sharedCaptureWorkspaceBytes_ = 0"),
                "Session reset/passivation must release shared and handle-owned capture arenas after safe retirement");
        assertTrue(planLifecycle.contains(
                                "std::memset(untrackedOutputCache_")
                        && !planLifecycle.substring(releaseStart).contains(
                                "untrackedOutputCacheSize_ = 0"),
                "A cold cached plan must retain its untracked-output pointer table for re-warmup");
    }

    @Test
    void directGraphBackendCompilationIsDistinctFromReplayHandles()
            throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String lifecycle = Files.readString(
                root.resolve("libnd4j/include/graph/DspSegmentLifecycle.h"));
        String plan = Files.readString(
                root.resolve("libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        String segments = Files.readString(
                root.resolve("libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp"));
        String cpu = Files.readString(
                root.resolve("libnd4j/include/graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp"));

        assertTrue(lifecycle.contains("markDirectGraphBackendCompiled")
                        && lifecycle.contains("SEALED:DIRECT_COMPILED")
                        && lifecycle.contains("exec.outcome = SegmentExecOutcome::DIRECT_COMPILED"),
                "Direct compiled artifacts need an explicit validated lifecycle transition");
        assertTrue(cpu.contains("GraphBackendArtifactKind::DIRECT_COMPILED")
                        && cpu.contains("SegmentLifecycle::markDirectGraphBackendCompiled")
                        && cpu.contains("executeSegmentWithSpecificBackend("),
                "CPU precompile and frozen replay must publish and execute direct backend artifacts");
        int eagerPrecompile = cpu.indexOf(
                "void NativeDynamicShapePlan::platformPrecompileSegments(");
        int eagerFallbackPolicy = cpu.indexOf(
                "ModeContract::forMode(graphExecutionMode_).allowsFallback", eagerPrecompile);
        int eagerFallbackBackend = cpu.indexOf(
                "seg.def.selectedBackend = SelectedBackend::EMULATED_REPLAY", eagerFallbackPolicy);
        int eagerFallbackHandoff = cpu.indexOf(
                "SegmentLifecycle::prepareFunctionalReplayHandoff(", eagerFallbackBackend);
        assertTrue(eagerPrecompile >= 0
                        && eagerFallbackPolicy > eagerPrecompile
                        && eagerFallbackBackend > eagerFallbackPolicy
                        && eagerFallbackHandoff > eagerFallbackBackend,
                "Eager ARM-hybrid precompile must hand rejected NNAPI/ACL ranges to explicit replay before sealing");
        assertTrue(segments.contains("seg.setResolvedGraphBackend(backend, request);")
                        && segments.contains("SegmentLifecycle::markDirectGraphBackendCompiled")
                        && segments.contains("backendIdentityChanged")
                        && segments.contains("seg.resolvedGraphBackend != backend"),
                "Lazy and same-shape recovery must recompile before publishing direct execution");
        assertTrue(plan.contains("allFrozenDispatchUnitsReady")
                        && plan.contains("SegmentExecOutcome::DIRECT_COMPILED")
                        && plan.contains("segmentHasReadyDirectArtifact"),
                "Direct readiness must be validated separately from graph replay handles");
        assertTrue(plan.contains(
                        "return seg.def.isCapturable && !seg.def.allFrozenConstants &&"),
                "All-frozen constant segments have no runtime work and must not block plan replay promotion");
        assertTrue(Files.readString(
                        root.resolve("libnd4j/include/graph/NativeDynamicShapePlan.h"))
                        .contains("def.shapeKeyState.reset();"),
                "Destroying backend ownership must also invalidate its compilation key");
    }

    @Test
    void everyOutputUsesTheCompiledDescriptorAndOwnedStorageUntilNnapiCompletes()
            throws Exception {
        Path backend = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../libnd4j/include/graph/cpu/NnapiGraphBackend.cpp")
                .normalize();
        Path backendHeader = backend.resolveSibling("NnapiGraphBackend.h");
        Path segmentExecutor = backend
                .getParent()
                .resolve("../impl/NativeDynamicShapePlan_segments.cpp")
                .normalize();
        Path planLifecycle = segmentExecutor.resolveSibling("NativeDynamicShapePlan.cpp");
        assertTrue(Files.isRegularFile(backend), "NNAPI backend source was not found at " + backend);
        assertTrue(Files.isRegularFile(backendHeader),
                "NNAPI backend header was not found at " + backendHeader);
        assertTrue(Files.isRegularFile(segmentExecutor),
                "DSP segment executor source was not found at " + segmentExecutor);
        assertTrue(Files.isRegularFile(planLifecycle),
                "DSP lifecycle source was not found at " + planLifecycle);

        String source = Files.readString(backend);
        String header = Files.readString(backendHeader);
        String segmentSource = Files.readString(segmentExecutor);
        String lifecycleSource = Files.readString(planLifecycle);
        int paddingOptIn = source.indexOf(
                "ANeuralNetworksExecution_enableInputAndOutputPadding(execution, true);");
        int staging = source.indexOf("struct StagedOutputBuffer {");
        int descriptorValidation = source.indexOf(
                "matchesCompiledDescriptor(arr, mapping.sourceDataType,",
                staging);
        int alignmentQuery = source.indexOf(
                "ANeuralNetworksCompilation_getPreferredMemoryAlignmentForOutput(",
                descriptorValidation);
        int paddingQuery = source.indexOf(
                "ANeuralNetworksCompilation_getPreferredMemoryPaddingForOutput(",
                alignmentQuery);
        int alignedAddress = source.indexOf(
                "const uintptr_t alignedDataAddress =",
                paddingQuery);
        int binding = source.indexOf(
                "void* buffer = staging.data();",
                alignedAddress);
        int wait = source.indexOf(
                "result = ANeuralNetworksEvent_wait(event);",
                binding);
        int guardValidation = source.indexOf(
                "const bool prefixGuardIntact = std::all_of(",
                wait);
        int typedView = source.indexOf(
                "NDArray boundOutput(staging.data(), 'c', stagingShape,",
                guardValidation);
        int copyBack = source.indexOf(
                "arr->assign(&boundOutput);",
                typedView);
        int preCopybackValidation = source.indexOf(
                "stage=before_copyback arr=%p db=%p",
                wait);
        int backendExecute = segmentSource.indexOf(
                "auto status = backend->executeSegment(");
        int liveSlotSnapshot = lifecycleSource.indexOf(
                "const size_t liveSlotCapacity = totalOutputSlots_ > 0");
        int sharedAliasProtection = lifecycleSource.indexOf(
                "shouldRetainDeferredSlotArray(arr, exactWrapperLive,",
                liveSlotSnapshot);
        int ownerRequeue = lifecycleSource.indexOf(
                "deferredSlotDeletes_.push_back(arr);",
                sharedAliasProtection);
        int teardownClassification = lifecycleSource.indexOf(
                "for (NDArray* arr : ownedArrays) {");
        int teardownViewDelete = lifecycleSource.indexOf(
                "for (NDArray* arr : viewArrays) delete arr;",
                teardownClassification);
        int teardownOwnerDelete = lifecycleSource.indexOf(
                "for (NDArray* arr : owningArrays) delete arr;",
                teardownViewDelete);
        int teardownClear = lifecycleSource.indexOf(
                "planOwnedArrays_.clear();",
                teardownOwnerDelete);
        int cacheConfiguration = source.indexOf(
                "ANeuralNetworksCompilation_setCaching(");
        int compilationFinish = source.indexOf(
                "ANeuralNetworksCompilation_finish(compilation);",
                cacheConfiguration);
        String lane = Files.readString(backend.resolveSibling("NnapiKernelExprLane.cpp"));
        int indexReadResolution = source.indexOf(
                "if (kernelspec::kernelExprReadsByIndex(kernelspec::metaOpRow(slots[slotIndex]))) {");
        int indexReadApiGate = source.indexOf("if (apiLevel_ < 30)", indexReadResolution);
        int indexReadLowers = source.indexOf(
                "if (nnapiKernelExprLowers(slots[slotIndex], kexprReason)) return \"\";",
                indexReadApiGate);
        int indexReadLaneEmit = source.indexOf(
                "kernelspec::indexReadShapeAxis(slots, i, totalSlots, outputSlots,");
        int emittedOperationCount = source.indexOf(
                "operationSourceSlots.size()", indexReadLaneEmit);
        int saturatedIdBoundary = source.indexOf(
                "ids[element] = static_cast<int32_t>(std::clamp<LongType>(",
                emittedOperationCount);
        // The vendor op list (NnapiLaneMetadata.h's SD_NNAPI_TENSOR_TRANSLATIONS) names OFFSET as the central
        // expansion over the lane's emitted primitives and TAKE as the lane's own EMBEDDING_LOOKUP statement; the
        // lane's table expands that one list.
        String vendorOpList = Files.readString(backend.resolveSibling("../kernelspec/NnapiLaneMetadata.h").normalize());
        int laneOffset = vendorOpList.indexOf("EXPAND(OFFSET)");
        int laneTake = vendorOpList.indexOf(
                "EMIT(TAKE, tokenTake, \"ANEURALNETWORKS_RESHAPE+ANEURALNETWORKS_EMBEDDING_LOOKUP\")", laneOffset);
        int laneReduceSum = lane.indexOf(
                "case ReduceMonoid::SUM: op = ANEURALNETWORKS_REDUCE_SUM; break;");
        int laneReduceKeepDims = lane.indexOf(
                "!addBoolScalar(lane.ctx, true, &keepDimsOperand)", laneReduceSum);

        assertTrue(header.contains("DataType sourceDataType;")
                        && header.contains("DataType bindingDataType;")
                        && header.contains("std::vector<LongType> dimensions;"),
                "Compiled NNAPI mappings must retain their source and binding descriptors");
        assertTrue(descriptorValidation >= 0,
                "Live DSP output metadata must match the compiled operand descriptor");
        assertTrue(paddingOptIn >= 0 && paddingOptIn < staging,
                "NNAPI padding support must be enabled before any operand is bound");
        assertTrue(descriptorValidation > staging,
                "Every staged output must validate the live array against its compiled descriptor");
        assertTrue(alignmentQuery > staging,
                "Output staging must query the selected compilation's preferred alignment");
        assertTrue(paddingQuery > alignmentQuery,
                "Output staging must query the selected compilation's preferred padding");
        assertTrue(alignedAddress > paddingQuery,
                "The driver-visible output address must satisfy the preferred alignment");
        assertTrue(binding > alignedAddress, "NNAPI must bind aligned owned staging storage");
        assertTrue(wait > binding, "Aligned staging storage must survive until the NNAPI event completes");
        assertTrue(guardValidation > wait,
                "The output guard must be validated after NNAPI completes");
        assertTrue(preCopybackValidation > wait && preCopybackValidation < guardValidation,
                "NNAPI must reject a closed target before validating or copying staged bytes back");
        assertTrue(typedView > guardValidation,
                "NDArray metadata must not exist while NNAPI can write the output");
        assertTrue(copyBack > typedView,
                "Validated staging must copy back through a post-execution typed view");
        assertTrue(!source.contains("NDArray* boundOutput = arr;"),
                "NNAPI must not write directly into mutable DynamicShapePlan arrays");
        assertTrue(
                source.contains("NNAPI_OUTPUT_STAGING seg[%d-%d] output=%u source_slot=%d"),
                "Detailed DSP diagnostics must identify the output and source slot");
        assertTrue(
                source.contains("static_cast<size_t>(outputLength) * elementSize"),
                "NNAPI output capacity must be derived from the compiled binding descriptor");
        assertTrue(
                source.contains("const size_t boundBytes = (rawBytes + paddingMask) & ~paddingMask;")
                        && source.contains("execution, idx, nullptr, buffer, boundBytes"),
                "NNAPI must receive the padded output capacity, not the raw tensor byte count");
        assertTrue(
                source.contains("NNAPI_OUTPUT_GUARD_CORRUPTION seg[%d-%d] output=%u"),
                "A write outside the aligned padded output must fail with segment diagnostics");
        assertTrue(backendExecute >= 0,
                "The compiled graph backend must remain the segment execution path");
        assertTrue(!segmentSource.contains("graph-backend-closed-output-replacement"),
                "Frozen DSP slots must never be replaced to paper over a closed shared buffer");
        assertTrue(liveSlotSnapshot >= 0
                        && sharedAliasProtection > liveSlotSnapshot
                        && ownerRequeue > sharedAliasProtection,
                "Deferred deletion must use one live-slot snapshot and retain only wrappers that can close a live DataBuffer");
        assertTrue(teardownClassification >= 0
                        && teardownViewDelete > teardownClassification
                        && teardownOwnerDelete > teardownViewDelete
                        && teardownClear > teardownOwnerDelete,
                "Plan teardown must classify live wrappers once, then delete views before owners");
        assertTrue(
                !lifecycleSource.substring(teardownViewDelete, teardownClear).contains("isView()"),
                "Plan teardown must never query a wrapper again after deletion has started");
        assertTrue(
                header.contains("bool compileSegment(const GraphBackendRequest& request,"),
                "NNAPI must consume the request-aware compile path instead of dropping device cache metadata");
        assertTrue(
                cacheConfiguration >= 0 && compilationFinish > cacheConfiguration,
                "NNAPI driver caching must be configured before compilation is finished");
        assertTrue(
                source.contains("deviceCompilationCacheModelKey, startSlot, endSlot, shapeKey"),
                "The NNAPI cache token must distinguish the model, segment, and concrete shape");
        assertTrue(
                source.contains("NNAPI_DEVICE_CACHE_REJECTED")
                        && !source.substring(cacheConfiguration, compilationFinish)
                                .contains("return false;"),
                "A driver cache rejection must remain a non-fatal optimization miss");
        assertTrue(indexReadResolution >= 0
                        && indexReadApiGate > indexReadResolution
                        && indexReadLowers > indexReadApiGate,
                "An NNAPI index read must resolve through the API-30 gate and the shared KernelSpec lane");
        assertTrue(indexReadLaneEmit > indexReadLowers,
                "An index read must emit from its KernelSpec token program with its axis-tensor value");
        assertTrue(laneOffset >= 0 && laneTake > laneOffset
                        && lane.contains("ANEURALNETWORKS_EMBEDDING_LOOKUP"),
                "The NNAPI lane must implement the OFFSET and TAKE primitives, TAKE through EMBEDDING_LOOKUP");
        assertTrue(!source.contains("ANEURALNETWORKS_GATHER")
                        && !source.contains("ANEURALNETWORKS_EMBEDDING_LOOKUP")
                        && !source.contains("getEmbeddingLookupContract("),
                "The NNAPI backend must not carry its own gather or embedding-lookup math");
        assertTrue(emittedOperationCount > indexReadLaneEmit,
                "NNAPI device classification must size its support vector from "
                        + "emitted NNAPI operations, not DSP slots");
        assertTrue(saturatedIdBoundary > emittedOperationCount,
                "INT64 ids must saturate at the INT32 boundary so the address graph's clamp or zero fill stays exact");
        assertTrue(laneReduceSum >= 0 && laneReduceKeepDims > laneReduceSum,
                "NNAPI REDUCE_SUM/PROD/MAX/MIN keep_dims must be emitted as a BOOL scalar by the lane's REDUCE token");
        assertTrue(!source.contains("ANEURALNETWORKS_MEAN")
                        && !source.contains("ANEURALNETWORKS_REDUCE_")
                        && !source.contains("ANEURALNETWORKS_SOFTMAX"),
                "Reductions and normalizations lower only through NnapiKernelExprLane, never a backend op catalog");
        assertTrue(!source.contains("ANeuralNetworksModel_relaxComputationFloat32toFloat16"),
                "Transformer logits must not be globally relaxed to FP16 range and precision");
    }

    @Test
    void aclValidatesConcreteContractsBeforeConfiguringVendorKernels() throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        String source = Files.readString(root.resolve(
                "libnd4j/include/graph/cpu/AclGraphBackend.cpp"));
        String lane = Files.readString(root.resolve(
                "libnd4j/include/graph/cpu/AclKernelExprLane.cpp"));
        String utility = Files.readString(root.resolve(
                "libnd4j/include/ops/declarable/platform/armcompute/armcomputeUtils.cpp"));
        String derivedHelpers = Files.readString(root.resolve(
                "libnd4j/include/ops/declarable/platform/armcompute/armDerivedEagerHelpers.cpp"));
        String primitives = Files.readString(root.resolve(
                "libnd4j/include/ops/declarable/platform/armcompute/aclPrimitives.cpp"));
        String elements = Files.readString(root.resolve("libnd4j/include/graph/kernelspec/impl/AclElements.cpp"));

        // ADR-0184: the ACL lane is a vendor op list, so the capability authority is the one storage domain
        // (AclLaneMetadata.h's aclLaneStorageDomain, read by the lane's aclLaneComputes, the SDK-free twin's
        // bindTypes and the device profile) plus the per-operation admission predicates of the list. A dtype outside
        // the domain maps to arm_compute::DataType::UNKNOWN and is declined with a stated vendor reason; BF16 is a
        // STORAGE width ACL converts through NEDepthConvertLayer, never a compute type, and no carve-out names it.
        assertTrue(lane.contains("bool aclLaneComputes(DataType type) { return aclLaneStorageDomain(type); }")
                        && lane.contains("return aclLaneComputes(type) ? kernelspec::aclStorageElements()(type) : "
                                + "arm_compute::DataType::UNKNOWN;"),
                "Typed admission must decline a dtype outside the lane's one storage domain with the vendor's own UNKNOWN");
        // Emission enforces the same shared-invocation dtype boundary: the dispatch is admitted against the vendor
        // op list before any function is configured, and an operand type ACL does not represent is refused.
        assertTrue(lane.contains("const kernelspec::RouteVerdict illegal = kernelspec::admitDispatch(lane, aclKernelLane(), dispatch);")
                        && lane.contains("if (!illegal.empty()) return reject(illegal.text());")
                        && lane.contains("if (type == arm_compute::DataType::UNKNOWN) return reject(\"an input holds a type ACL "
                                + "does not represent\");"),
                "Emission must enforce the same shared-invocation dtype boundary");
        // The eager helpers admit the SAME registered lane, through the central vendor-domain admission, before
        // any vendor graph is built (the pre-call domain admission replaced every post-vendor fix-up), and then
        // only translate the admitted dispatch onto the functions the list names.
        assertTrue(utility.contains("kernelspec::aclOperandRule(\"ACL eager\")")
                        && utility.contains("kernelspec::admitOnRegisteredLane(kernelspec::kEngineAcl, dispatch)")
                        && utility.contains("graph::emitAclKernelExprSlot(dispatch, context, inputs, outputs, reason)"),
                "Eager helpers must check the same lane before building a vendor graph");
        assertTrue(derivedHelpers.contains("armKernelExprUsable(block, _hash, output)")
                        && derivedHelpers.contains("runArmKernelExpr(block, _hash, output)")
                        && derivedHelpers.contains("armKernelExprUsable(block, hash(), output, _identity.legacyFamily, _identity.legacyOpNum)")
                        && derivedHelpers.contains("runArmKernelExpr(block, hash(), output, _identity.legacyFamily, _identity.legacyOpNum)"),
                "The derived eager helpers must consume the shared row/lane, not their own equation");
        assertFalse(derivedHelpers.contains("NEActivationLayer"),
                "A derived eager helper must not bypass typed admission through a composite activation");
        // The one eager activation primitive runs TANH with no numerics permission, the same as the lane's ADMIT
        // entry; no other eager activation spells a second numerics policy.
        assertTrue(primitives.contains("armActivationLayerInfo(ArmActivation::TANH)"),
                "The eager TANH primitive must run the NEActivationLayer TANH row");
        assertFalse(primitives.contains("approximateTranscendentalRejection"),
                "The eager TANH primitive must not decline on a numerics permission");
        int build = source.indexOf("AclGraphBackend::buildFunctions(");
        int compile = source.indexOf("bool AclGraphBackend::compileSegment(", build);
        String lowering = source.substring(build, compile);
        int descriptorGuard = lowering.indexOf("std::string descriptorReason = descriptorRejection(outArr, outputOperand(0), \"output\", 0);");
        int descriptorRejected = lowering.indexOf("recordRejection(s, descriptorReason);", descriptorGuard);
        int tensorCreation = lowering.indexOf("inputTensors[i] = srcIdx >= 0 ? getOrCreateTensor(", descriptorRejected);
        assertTrue(descriptorGuard >= 0 && descriptorRejected > descriptorGuard && tensorCreation > descriptorRejected,
                "Descriptors must be checked, and a refusal recorded, before vendor tensor creation");
        assertTrue(source.contains("kernelspec::aclStorageMapped(readType)")
                        && source.contains("auditEntry.reason = reason;"),
                "The declared storage-representability fact and concrete rejection reasons must remain authoritative");
        assertTrue(elements.contains("{K::BF16, A::BFLOAT16}")
                        && source.contains("arm_compute::DataType AclGraphBackend::mapDataType(DataType dt) "
                                + "{ return kernelspec::aclStorageElements()(dt); }")
                        && lowering.contains("recordRejection(s, rejectionReason);")
                        && lowering.contains("functionsBuilt == expectedFunctions && completeAudit"),
                "Descriptor fidelity (one storage table) and all-or-nothing compilation audit must be preserved");
        assertFalse(source.contains("bool isGatherName("),
                "The old op-name admission table must not return");
        // ADR-0184 decision 5's numerics list: the ACL translation sets fast_math=false. The strictness must be
        // stated in aclStrictGemmInfo's one call site (armcomputeUtils.cpp) and never re-enabled anywhere in the
        // ACL lane or the eager primitives -- the same absence lint NNAPI's relax pin above applies to its lane.
        assertTrue(utility.contains("info.set_fast_math(false);"),
                "aclStrictGemmInfo must state fast_math=false explicitly, not rely on the constructor default");
        assertFalse(source.contains("set_fast_math(true)") || lane.contains("set_fast_math(true)")
                || utility.contains("set_fast_math(true)") || primitives.contains("set_fast_math(true)")
                || primitives.contains("enable_fast_math = true") || primitives.contains("enable_fast_math=true")
                || primitives.contains(".fast_math(true"),
                "No ACL consumer may enable GEMM fast math (ADR-0184 decision 5's numerics list)");
        assertFalse(primitives.contains("fcInfo.enable_fast_math = true"),
                "The eager FC body must keep enable_fast_math=false");
        assertTrue(primitives.contains("fcInfo.enable_fast_math = false;"),
                "The eager FC body must state enable_fast_math=false, not rely on the field default");
    }

    @Test
    void armHybridKeepsQwenShapeOpsInsideCompiledBackends()
            throws Exception {
        Path backend = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../libnd4j/include/graph/cpu/AclGraphBackend.cpp")
                .normalize();
        Path header = backend.resolveSibling("AclGraphBackend.h");
        Path architecture = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../nd4j/nd4j-ggml/src/main/java/org/nd4j/ggml/architecture/LLaMAArchitecture.java")
                .normalize();
        assertTrue(Files.isRegularFile(backend),
                "ACL graph backend source was not found at " + backend);
        assertTrue(Files.isRegularFile(header),
                "ACL graph backend header was not found at " + header);
        assertTrue(Files.isRegularFile(architecture),
                "LLaMA architecture source was not found at " + architecture);

        String source = Files.readString(backend);
        String headerSource = Files.readString(header);
        String architectureSource = Files.readString(architecture);
        int singletonAdmission = source.indexOf(
                "bool AclGraphBackend::canResolveSlot(");
        int gatherValidation = source.indexOf("arm_compute::NEGather::validate(");
        int checkedNarrowing = source.indexOf("ACL_GATHER_INDEX_RANGE");
        int perExecutionStaging = source.indexOf("gather->stageIndices(indices)");
        int gatherRun = source.indexOf("entry.function->run();", perExecutionStaging);
        int fullAudit = source.indexOf("functionsBuilt == expectedFunctions && completeAudit");
        int segmentOwnership = source.indexOf(
                "seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);");
        int compileInvalidationLock = source.indexOf(
                "std::lock_guard<std::mutex> registryLock(cacheMtx_);");
        int denseBindingGuard = source.indexOf("!isDenseCOrder(array)");
        int stagedOutputTracking = source.indexOf("stagedProducedSlots.insert(slotIdx)");
        int stagedOutputCopyback = source.indexOf(
                "stagedProducedSlots.count(slotIdx) != 0", stagedOutputTracking);
        int int64SubtractLowering = source.indexOf("ACL_INT64_SUBTRACT_LOWERING");
        int int64SubtractValidation = source.indexOf(
                "subtract->validateBindings(left, right, output)");
        int int64SubtractRun = source.indexOf(
                "entry.function->run();", int64SubtractValidation);
        int int64Mapping = source.indexOf(
                "case DataType::INT64: return arm_compute::DataType::S64;");
        int scalarPhysicalShape = source.indexOf("shape.set(0, 1);");
        int subtractSingletonAdmission = source.indexOf(
                "isSubtractName(slots[slotIndex].ident.opName)");
        int subtractRhsContract = source.indexOf("return rightValue == 1");
        int subtractMinOverflow = source.indexOf(
                "std::numeric_limits<LongType>::min() + rightValue");
        int subtractMaxOverflow = source.indexOf(
                "std::numeric_limits<LongType>::max() + rightValue");
        int scalarStaging = source.indexOf(
                "std::memcpy(tensor->buffer(), array->buffer(), array->sizeOfT());");
        int scalarCopyback = source.indexOf(
                "std::memcpy(arr->buffer(), tensor->buffer(), arr->sizeOfT());");

        assertTrue(singletonAdmission >= 0,
                "ARM hybrid capability partitioning must see singleton ACL gathers");
        assertTrue(gatherValidation > singletonAdmission,
                "ACL gather must validate the concrete table/index/output descriptors");
        assertTrue(checkedNarrowing >= 0,
                "INT64 token IDs must be range checked before ACL S32 staging");
        assertTrue(perExecutionStaging > gatherValidation
                        && perExecutionStaging > checkedNarrowing
                        && gatherRun > perExecutionStaging,
                "Changing decode token IDs must be staged before every ACL gather execution");
        assertTrue(fullAudit > gatherValidation,
                "ACL compilation must cover every admitted DSP slot");
        assertTrue(segmentOwnership > fullAudit,
                "Mutable ACL tensors must belong to the plan segment, not a process-wide range cache");
        assertTrue(compileInvalidationLock > fullAudit
                        && compileInvalidationLock < segmentOwnership,
                "ACL artifact construction and publication must be atomic with invalidation");
        assertTrue(denseBindingGuard > segmentOwnership
                        && stagedOutputTracking > denseBindingGuard
                        && stagedOutputCopyback > stagedOutputTracking,
                "ACL must reject unsupported layouts and copy every staged output back");
        assertTrue(int64SubtractLowering > gatherValidation
                        && int64SubtractValidation > denseBindingGuard
                        && int64SubtractRun > int64SubtractValidation
                        && stagedOutputCopyback > int64SubtractRun,
                "The scalar INT64 shape subtraction must stay in the compiled ARM backend");
        assertTrue(int64Mapping >= 0 && scalarPhysicalShape > int64Mapping,
                "ND4J INT64 scalars must map to one physical ACL S64 element");
        assertTrue(subtractSingletonAdmission >= 0 && subtractRhsContract >= 0
                        && subtractMinOverflow > subtractRhsContract
                        && subtractMaxOverflow > subtractMinOverflow,
                "Singleton subtraction must enforce RHS one and both overflow boundaries");
        assertTrue(scalarStaging > denseBindingGuard && scalarCopyback > scalarStaging,
                "Staged scalar inputs and outputs require explicit one-element copies");
        assertTrue(architectureSource.contains("actualSequenceLength.sub(one)"),
                "Qwen final-position selection must remain covered by the compiled scalar subtraction");
        assertTrue(headerSource.contains("std::weak_ptr<AclFunctionGroup>")
                        && headerSource.contains("std::mutex executionMtx;"),
                "ACL artifacts must be plan-owned and serialized per compiled group");
        assertTrue(!source.contains("canFuseActivation(")
                        && !source.contains("fused with previous op"),
                "ACL must not skip a following activation without configuring real fused execution");
    }

    @Test
    void fusedKernelTailsCannotBeSkippedAcrossBackendSegmentBoundaries()
            throws Exception {
        Path lifecycle = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp")
                .normalize();
        assertTrue(Files.isRegularFile(lifecycle),
                "DSP lifecycle source was not found at " + lifecycle);

        String source = Files.readString(lifecycle);
        int helper = source.indexOf(
                "static int disableFusedChainsAcrossSegmentBoundaries(");
        int segmentMap = source.indexOf(
                "std::vector<int> slotToSegment", helper);
        int boundaryCheck = source.indexOf(
                "slotToSegment[chainSlot] != headSegment", segmentMap);
        int clearTail = source.indexOf(
                "slots[chainSlot].fusedChain.isFusedChainTail = false;", boundaryCheck);
        int clearHead = source.indexOf(
                "head.fusedChain.isFusedChainHead = false;", clearTail);
        int clearLength = source.indexOf(
                "head.fusedChain.fusedChainLength = 0;", clearHead);
        int initialApply = source.indexOf(
                "int applied = FusionPass::applyFusions(", clearLength);
        int initialGuard = source.indexOf("\"initial-fusion\"", initialApply);
        int freezeApply = source.indexOf(
                "int applied = FusionPass::applyFusions(", initialGuard);
        int freezeResegment = source.indexOf("resegmentForFreeze();", freezeApply);
        int freezeGuard = source.indexOf("\"freeze-fusion\"", freezeResegment);
        int segmentBuild = source.indexOf(
                "void NativeDynamicShapePlan::buildSegments()", freezeGuard);
        int segmentGuard = source.indexOf("\"segment-build\"", segmentBuild);

        assertTrue(helper >= 0 && segmentMap > helper && boundaryCheck > segmentMap,
                "Fused chains must be checked against the final slot-to-segment map");
        assertTrue(clearTail > boundaryCheck && clearHead > clearTail
                        && clearLength > clearHead,
                "A cross-segment chain must restore tail execution before clearing its head");
        assertTrue(initialApply > clearLength && initialGuard > initialApply,
                "Serialized plans must reject cross-segment fusion before their first warmup");
        assertTrue(freezeApply > initialGuard && freezeResegment > freezeApply
                        && freezeGuard > freezeResegment,
                "Freeze-time fusion must be validated against the final rebuilt segment map");
        assertTrue(segmentBuild > freezeGuard && segmentGuard > segmentBuild,
                "Every rebuilt segment map must revalidate fused-kernel tail skips");
        assertTrue(source.contains("FUSION_SEGMENT_BOUNDARY"),
                "Cross-segment fusion rejection needs durable DSP diagnostics");
    }

    @Test
    void nativeOpSanityLogFingerprintsLogicalOutputsAcrossExecutionPaths()
            throws Exception {
        Path segmentExecutor = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp")
                .normalize();
        Path platformPom = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("pom.xml");
        Path nnapiBackend = segmentExecutor
                .getParent()
                .resolve("../cpu/NnapiGraphBackend.cpp")
                .normalize();
        assertTrue(Files.isRegularFile(segmentExecutor),
                "DSP segment executor source was not found at " + segmentExecutor);
        assertTrue(Files.isRegularFile(platformPom),
                "platform-tests pom was not found at " + platformPom);
        assertTrue(Files.isRegularFile(nnapiBackend),
                "NNAPI backend source was not found at " + nnapiBackend);

        String source = Files.readString(segmentExecutor);
        String pom = Files.readString(platformPom);
        String nnapiSource = Files.readString(nnapiBackend);
        int scanCap = source.indexOf("kOpSanityMaxScannedValues =");
        int helper = source.indexOf("struct OpSanitySummary", scanCap);
        int hash = source.indexOf("summary->valueHash *= 0x100000001b3ULL;", helper);
        int logicalLayout = source.indexOf(
                "shape::strideDescendingCAscendingF(array->shapeInfo())", hash);
        int boundedScan = source.indexOf(
                "std::min(length, kOpSanityMaxScannedValues)", logicalLayout);
        int finiteChecks = source.indexOf("summary->nanCount++", boundedScan);
        int invalidBuffer = source.indexOf("state=invalid-buffer", finiteChecks);
        int deadState = source.indexOf("state=dead", invalidBuffer);
        int trigger = source.indexOf("diagnosticsNativeDump()", finiteChecks);
        int sync = source.indexOf("output->forceSyncToHost();", trigger);
        int event = source.indexOf("\"OP_SANITY backend=%s", sync);
        int boundaryHelper = source.indexOf("recordSegmentBoundaryOpSanity(", event);
        int backendExecution = source.indexOf("backend->executeSegment(", boundaryHelper);
        int backendRecord = source.indexOf("recordSegmentBoundaryOpSanity(", backendExecution);
        int slotExecution = source.indexOf("executeSlot(stepIdx", backendRecord);
        int slotRecord = source.indexOf("\"SLOT_BY_SLOT\"", slotExecution);

        assertTrue(scanCap >= 0 && helper > scanCap && hash > helper
                        && logicalLayout > hash && boundedScan > logicalLayout
                        && finiteChecks > boundedScan,
                "Operation sanity must sample logical values deterministically and calculate content statistics");
        assertTrue(trigger > finiteChecks,
                "Operation sanity logging must remain separately gated from full DSP diagnostics");
        assertTrue(sync > trigger && event > sync,
                "Triggered sanity logging must synchronize before emitting value evidence");
        assertTrue(event > finiteChecks,
                "Each record must include a value hash plus NaN/Inf/finite statistics");
        assertTrue(source.indexOf("scanned=%lld coverage=%s", event) >= event,
                "Large output records must disclose bounded sampling coverage");
        assertTrue(source.indexOf("arr=%p db=%p primary=%p special=%p offset=%lld", event) >= event,
                "Operation sanity records must expose wrapper and storage identities for alias diagnosis");
        assertTrue(source.indexOf("std::is_integral<T>::value", helper) < finiteChecks,
                "Integer hashes must preserve exact typed bits instead of rounding through double");
        assertTrue(invalidBuffer > finiteChecks && deadState > invalidBuffer,
                "Invalid and dead outputs must be reported without dereferencing stale buffers");
        assertTrue(source.contains("call->captureActive"),
                "Host functional replay must report values when no hardware capture is active");
        assertTrue(!source.substring(helper, event).contains("ews()"),
                "Operation sanity logging must not use deprecated element-wise stride checks");
        assertTrue(boundaryHelper > event && backendExecution > boundaryHelper
                        && backendRecord > backendExecution,
                "Compiled graph backends must log only their materialized segment-boundary outputs");
        assertTrue(slotExecution > backendRecord && slotRecord > slotExecution,
                "Explicit execution must log every completed slot using the same record format");
        assertTrue(pom.contains("<ND4J_DSP_NATIVE_DUMP_OUTPUTS>"
                        + "${nd4j.dsp.native.dumpOutputs}</ND4J_DSP_NATIVE_DUMP_OUTPUTS>")
                        && pom.contains("<ND4J_DSP_DIAG_EXEC_LIMIT>"
                        + "${nd4j.dsp.diagExecLimit}</ND4J_DSP_DIAG_EXEC_LIMIT>"),
                "Surefire must pass the opt-in trigger and execution bound into its forked JVM");
        assertTrue(nnapiSource.contains("diagDetailLimit()")
                        && nnapiSource.contains("emittedAliasCount < aliasDetailLimit")
                        && nnapiSource.contains("NNAPI_OUTPUT_TARGET_ALIAS_SUMMARY")
                        && nnapiSource.contains("aliases_omitted=%d"),
                "NNAPI identity tracing must bound alias detail and summarize omitted entries");
    }

    @Test
    void sdxImporterAcceptsTheOpSanityDiagnosticWireMode() throws Exception {
        Path importer = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../nd4j/sdx-aot/src/main/java/org/eclipse/deeplearning4j/sdx/aot/SdxGgufModelPreparer.java")
                .normalize();
        assertTrue(Files.isRegularFile(importer), "SDX importer source was not found at " + importer);

        String source = Files.readString(importer);
        // Each request starts from the operator's launch configuration and raises it (INC-c5fa1c56be30), so the
        // complete mode is one raiseDiagnostics call carrying VERIFY, full and native dumps together.
        int restores = source.indexOf("restoreLaunchDiagnostics();");
        int mode = source.indexOf("case \"op_sanity\":", restores);
        int verify = source.indexOf("raiseDiagnostics(\"VERIFY\", \"full\", true)", mode);

        assertTrue(restores >= 0 && mode > restores && verify > mode,
                "The importer must accept op_sanity as a complete VERIFY/full/native-dump mode");
    }

    @Test
    void tensorG3RawQ4PreparationProducesCalibrationAfterCanonicalization()
            throws Exception {
        Path importer = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../nd4j/sdx-aot/src/main/java/org/eclipse/deeplearning4j/sdx/aot/SdxGgufModelPreparer.java")
                .normalize();
        String source = Files.readString(importer);

        int canonicalIdentity = source.indexOf(
                "canonicalIdentity = SdxSourceIdentity.identify(canonical)");
        int calibration = source.indexOf("prepareTensorG3Q4Calibration(", canonicalIdentity);
        assertTrue(canonicalIdentity >= 0
                        && calibration > canonicalIdentity
                        && source.contains("SdxTensorG3Q4Calibration.calibrate(")
                        && source.contains("writeTensorG3Q4Profile(")
                        && source.contains("cachedTargetMatchesCanonicalProfile(")
                        && source.contains("compileOptionsBuilder.quantizationConfig(quantizationConfig)")
                        && source.contains("targetSoc, quantizationConfig != null")
                        && !source.contains("options.path(\"quantizationConfigPath\").asText(null)")
                        && !source.contains("requiresFinalizedQ4Calibration()"),
                "Raw Tensor G3 Q4 import must generate source-bound calibration internally after canonical SDZ identity exists");
    }

    @Test
    void generationPipelineRetiresFrozenBorrowerBeforeClosingRetainedInputs()
            throws Exception {
        Path pipeline = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../nd4j/samediff-llm/src/main/java/org/eclipse/deeplearning4j/llm/generation/GenerationPipeline.java")
                .normalize();
        String source = Files.readString(pipeline);
        int close = source.indexOf(
                "Every retained generation state below owns arrays");
        int reset = source.indexOf("decoder.resetSession()", close);
        int clear = source.indexOf("decoder.clearDynamicShapePlanCache()", reset);
        int retainedState = source.indexOf("InGraphKvState cachedOneShot", clear);
        int stateClose = source.indexOf("cachedOneShot.close()", retainedState);

        assertTrue(close >= 0 && reset > close && clear > reset
                        && retainedState > clear && stateClose > retainedState,
                "Pipeline close must retire the decoder session/native plan before releasing retained fixed-buffer inputs");
    }

    @Test
    void androidAotObjectCacheIncludesExactManagedClassBytes() throws Exception {
        Path identity = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../nd4j/sdx-aot/src/main/android/native-image-object-identity.sh")
                .normalize();
        Path builder = identity.resolveSibling("build-android-aot-sdk.sh");
        assertTrue(Files.isRegularFile(identity), "AOT object identity helper was not found at " + identity);
        assertTrue(Files.isRegularFile(builder), "AOT builder was not found at " + builder);

        String identitySource = Files.readString(identity);
        String builderSource = Files.readString(builder);
        assertTrue(identitySource.contains("SDX_NATIVE_IMAGE_OBJECT_STAGE_FORMAT=7")
                        && identitySource.contains("target-scoped-managed-content-v5")
                        && identitySource.contains("classes_sha256=$CLASSES_SHA256")
                        && identitySource.contains("model_classes_sha256=$MODEL_CLASSES_SHA256")
                        && identitySource.contains("fresh_class_builds_sha256=$FRESH_CLASS_BUILDS_SHA256")
                        && identitySource.contains("classpath_manifest_sha256=$CLASSPATH_MANIFEST_SHA256"),
                "Native Image machine-code reuse must be keyed by exact compiled class bytes");
        assertTrue(builderSource.contains("validate_compatible_native_image_object_stage()")
                        && builderSource.contains("source_manifest_sha256=*) continue")
                        && !builderSource.contains("classes_sha256=*) continue"),
                "Compatible object reuse may ignore final-link source paths, but never managed class bytes");
        assertTrue(builderSource.contains("nd4j/nd4j-ggml")
                        && builderSource.contains("[nd4j-ggml]=\"$FRESH_CLASSES_ROOT/nd4j-ggml\"")
                        && builderSource.contains("[nd4j-ggml]=\"org/nd4j/ggml/GGMLModelImport.class\"")
                        && builderSource.contains("CURRENT_CLASSPATH_IDS=(nd4j-native-runtime tokenizers-native-preset tokenizers-native nd4j-ggml")
                        && builderSource.contains("  nd4j-ggml\n"),
                "Android AOT cache identity must compile and hash exact nd4j-ggml classes instead of reusing a SNAPSHOT jar");
    }

    @Test
    void recurrentStateCrossesThePrefillDecodeBoundaryThroughHostOwnedStorage()
            throws Exception {
        Path session = Path.of("")
                .toAbsolutePath()
                .normalize()
                .resolve("../libnd4j/include/legacy/impl/SdxGenerationSession.cpp")
                .normalize();
        assertTrue(Files.isRegularFile(session), "SDX generation source was not found at " + session);

        String source = Files.readString(session);
        int copyStart = source.indexOf("bool copyRecurrentArrayInto(");
        int copyEnd = source.indexOf("\n}\n\n}  // namespace", copyStart);
        assertTrue(copyStart >= 0 && copyEnd > copyStart,
                "The recurrent-state transfer helper must remain explicit");
        String transfer = source.substring(copyStart, copyEnd);

        assertTrue(
                transfer.contains("source->forceSyncToHost();"),
                "Borrowed accelerator output must be synchronized before leaving the prefill context");
        assertTrue(
                transfer.contains("destination->forceSyncToHost();"),
                "The decode state must be host-authoritative before the explicit copy");
        assertTrue(
                transfer.contains("void* sourceBuffer = source->buffer();"),
                "The transfer must validate that the prefill output exposes host storage");
        assertTrue(
                transfer.contains("void* destinationBuffer = destination->buffer();"),
                "The decode state must expose independently owned host storage");
        assertTrue(
                transfer.contains("std::memcpy(destinationBuffer, sourceBuffer, bytes);"),
                "Recurrent state must cross the context boundary through an explicit host copy");
        assertTrue(
                transfer.contains("destination->tickWriteHost();"),
                "The copied decode state must be marked host-authoritative");
        assertTrue(
                !transfer.contains("destination->assign(source);"),
                "Generic assignment must not retain device-only ownership across the public ABI boundary");
    }
}
