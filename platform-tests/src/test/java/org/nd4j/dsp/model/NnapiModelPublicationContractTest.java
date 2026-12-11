/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

/** Source contracts only: these checks do not qualify an NNAPI device or linked Android artifact. */
@Tag("source-lint")
@Isolated
class NnapiModelPublicationContractTest {
    private static String source(String file) throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        return Files.readString(root.resolve("libnd4j/include/graph/cpu/" + file));
    }

    /** The first line of `report` that starts with `prefix`, or "" when none does. */
    private static String lineStartingWith(String report, String prefix) {
        for (String line : report.split("\n")) if (line.startsWith(prefix)) return line;
        return "";
    }

    private static String metadataImpl(String file) throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        return Files.readString(root.resolve("libnd4j/include/graph/kernelspec/impl/" + file));
    }

    private static String kernelspecHeader(String file) throws Exception {
        Path root = Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
        return Files.readString(root.resolve("libnd4j/include/graph/kernelspec/" + file));
    }

    @Test
    void actualApiCallsOwnTheSupportLedgerIncludingMultiOutputOperations() throws Exception {
        String context = source("NnapiKernelExprLane.h");
        String lane = source("NnapiKernelExprLane.cpp");
        String backend = source("NnapiGraphBackend.cpp");
        Pattern apiCall = Pattern.compile("\\bANeuralNetworksModel_addOperation\\s*\\(");
        assertEquals(1L, apiCall.matcher(context).results().count());
        assertEquals(0L, apiCall.matcher(lane).results().count());
        assertEquals(0L, apiCall.matcher(backend).results().count());
        String call = context.substring(context.indexOf("int addOperation("), context.indexOf("bool valid()"));
        assertTrue(call.indexOf("status == ANEURALNETWORKS_NO_ERROR")
                < call.indexOf("operationSourceSlots->push_back(sourceSlot)"));
        assertTrue(call.contains("operationOutputOperands->insert(outputs.begin(), outputs.end())"));
        assertTrue(lane.contains("lane.ctx.addOperation(ANEURALNETWORKS_SPLIT, ins, {out0, out1})"),
                "SPLIT is one support-query row even though it produces two operands");
        assertTrue(backend.contains("operationCount = static_cast<int>(operationSourceSlots.size())"));
        assertTrue(backend.contains("new bool[static_cast<size_t>(operationCount)]()"));
        assertFalse(backend.contains("std::vector<bool>"));
    }

    /**
     * READ is one of the central structural expansions: the vendor op list
     * (NnapiLaneMetadata.h's SD_NNAPI_TENSOR_TRANSLATIONS) names it as
     * {@code EXPAND(READ)} and the lane's table expands that entry through
     * {@code lane.expand(TensorOp::OP)}, exactly like ACL's own
     * {@code prefixSlicesThroughVendorPrimitiveAndStaysInSyncWithMetadata}
     * counterpart -- there is no lane-local {@code tokenRead} left to translate
     * a logical F/'c' order itself. {@code tokenPrefix} keeps the one
     * NNAPI-specific guarantee this used to cover: the operand is flattened in
     * C order (RESHAPE) and the strict prefix is selected by SLICE on that
     * flattened operand's own storage type, never a reinterpreted one.
     */
    @Test
    void readIsACentralExpansionAndPrefixSlicesWithoutChangingStorage() throws Exception {
        String lane = source("NnapiKernelExprLane.cpp");
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        assertFalse(lane.contains("std::vector<NnapiValue> tokenRead("));
        assertTrue(header.contains("EXPAND(READ)"));
        assertTrue(lane.contains("#define SD_NNAPI_EXPAND(OP) lane.expand(TensorOp::OP);"));
        assertTrue(lane.contains("SD_NNAPI_TENSOR_TRANSLATIONS(SD_NNAPI_EMIT, SD_NNAPI_EXPAND, SD_NNAPI_TOKEN_REJECT)"));
        String prefix = lane.substring(lane.indexOf("std::vector<NnapiValue> tokenPrefix("),
                lane.indexOf("std::vector<NnapiValue> tokenBroadcast("));
        assertTrue(prefix.contains("nnapiReshapeTo(lane.ctx, input, {static_cast<uint32_t>(count)}, &flat)"));
        assertTrue(prefix.contains("args.bound < 0 || args.bound == count"));
        assertTrue(prefix.contains("ANEURALNETWORKS_SLICE, {flat.operand, begin, size}, input.typeCode"),
                "Prefix selection preserves the source tensor's storage type");
        assertFalse(prefix.contains("ident.opName"));
    }

    @Test
    void artifactEvidenceIsPublishedOnlyAfterTheCorrespondingSuccessfulPhase() throws Exception {
        String backend = source("NnapiGraphBackend.cpp");
        String header = source("NnapiGraphBackend.h");
        assertTrue(header.contains("std::once_flag generatedEvidence, compiledEvidence, executedEvidence, reusedEvidence"));
        assertTrue(backend.contains("std::call_once(once"));
        assertTrue(backend.contains("member.dispatch, stage, evidenceIdentity"));
        assertTrue(backend.indexOf("ANeuralNetworksModel_finish(model)")
                < backend.indexOf("compiled.publish(kernelspec::CentralLaneEvidenceStage::GENERATED)"));
        assertTrue(backend.indexOf("ANeuralNetworksCompilation_finish(compilation)")
                < backend.indexOf("compiled->publish(kernelspec::CentralLaneEvidenceStage::COMPILED)"));
        assertTrue(backend.indexOf("seg.setCompiledGraphBackendArtifact(")
                < backend.indexOf("compiled->publish(kernelspec::CentralLaneEvidenceStage::COMPILED)"));
        assertTrue(backend.lastIndexOf("recordOutputTargetIdentity(\"after_copyback\"")
                < backend.indexOf("compiled->publish(kernelspec::CentralLaneEvidenceStage::EXECUTED)"));
        assertTrue(backend.contains("existing->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED)"));
        assertTrue(backend.contains("if (evidenceIdentity.empty()) THROW_EXCEPTION"));
        assertTrue(backend.contains("nextModelInstance.fetch_add(1, std::memory_order_relaxed)"));
        assertTrue(backend.contains("completeArtifactDigest.mixValue(compiled.compilationPreference)"));
        assertTrue(backend.contains("existing->compilationPreference == preference_"));
    }

    @Test
    void runtimeOperandsUseCurrentNativeProducerAndCanonicalCompilationIdentity() throws Exception {
        String backend = source("NnapiGraphBackend.cpp");
        int refresh = backend.indexOf("const auto liveIArgs = live.args.runtimeIArgs()");
        assertTrue(refresh > 0 && refresh < backend.indexOf("ANeuralNetworksExecution_create("));
        assertTrue(backend.contains("kernelspec::runtimeStateBindingRejection(member.dispatch, liveIArgs, liveTArgs)"));
        // Runtime-state bytes are now staged through the shared
        // kernelspec::RuntimeStateStaging policy (RuntimeStateStaging.h, bind())
        // rather than this call reading runtimeStateContent()/a staged generator
        // pointer itself per operand (staging/advance never touch the live
        // generator directly; see this loop's own comment above it).
        assertTrue(backend.contains("runtimeStateMemberNeedsGenerator(member.dispatch) && live.runtimeRandomGenerator == nullptr"));
        assertTrue(backend.contains("staging.bind(member.dispatch, live.runtimeRandomGenerator, liveIArgs, liveTArgs)"));
        assertTrue(backend.contains("live.runtimeRandomGenerator"));
        assertTrue(backend.contains("identity.add(kernelspec::compilationSlotDescriptor(dispatch));"));
        assertTrue(backend.contains("existing->compilationIdentity == currentCompilationIdentity"));
        assertFalse(backend.contains("recordingContext"));
        assertFalse(backend.contains("bumpArgGeneration"));
        assertTrue(backend.contains("for (const auto& binding : compiled.runtimeBindings) modelInputs.push_back(binding.operand)"));
    }

    @Test
    void calibratedBoundaryRetainsPackedByteAndReservedOutputEndpointContracts() throws Exception {
        String lane = source("NnapiKernelExprLane.cpp");
        String laneHeader = source("NnapiKernelExprLane.h");
        String header = source("NnapiGraphBackend.h");
        // The packed byte operand stays INT8/UINT8 (the central describer's own
        // check, exercised by convertCalibratedWeights' length/dtype guards).
        assertTrue(lane.contains("kernelspec::convertCalibratedWeights(contract, packedWeights)"));
        assertTrue(lane.contains("record.perChannelBiasScales = weights.biasQuant.scales;"));
        assertTrue(laneHeader.contains("std::vector<float> perChannelBiasScales;"));
        assertTrue(laneHeader.contains("std::vector<int8_t> filter;"));
        // The result boundary stays at the reserved interior: the dequantized
        // output operand is declared at the finalized outputScale, and the
        // symmetric +-126 interior remains the central ABI's own constant
        // (kCalibratedResultInteriorMax), never a backend-local 126.
        assertTrue(lane.contains("targetType.scale = scale;"));
        assertTrue(laneHeader.contains("std::vector<int32_t> zeroBias;"));
        assertTrue(header.indexOf("ANeuralNetworksModel_free(model)")
                < header.indexOf("std::vector<QuantizedQ4KConstant>().swap(q4kConstants)"));
    }

    @Test
    void vendorContractionUsesTheSameCentralMappingRegistryAndExactAbiDescriptors() throws Exception {
        String lane = source("NnapiKernelExprLane.cpp");
        String metadata = metadataImpl("NnapiLaneMetadata.cpp");
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        String mapped = lane.substring(lane.indexOf("std::vector<NnapiExprLane::Value> NnapiExprLane::emitMappedCall("),
                lane.indexOf("const kernelspec::KernelLane<NnapiExprLane>& nnapiKernelLane()"));
        // The lane-wide traits and the ONE mapping list are single definitions
        // in the always-compiled metadata (nnapiLaneTraits, nnapiApiMappings);
        // the real registration and the checkable one both pass them, so the
        // lane never restates either. LaneTableTraits{...} and its chained
        // .declared(...) sit on two lines, so this checks the constructor and
        // the chained call as two substrings rather than one line-wrap-brittle
        // literal.
        assertTrue(metadata.contains("kernelspec::LaneTableTraits{/*wholeSpace=*/true}"));
        assertTrue(metadata.contains(".declared(kernelspec::LaneKind::DELEGATION)"));
        assertTrue(lane.contains("nnapiExprTable(), nnapiTensorTable(), nnapiLaneTraits(),"));
        assertTrue(lane.contains("nnapiApiMappings()};"));
        assertFalse(lane.contains("kernelspec::LaneTableTraits{"));
        assertFalse(lane.contains("kernelspec::denseContractMapping("));
        // The dense BATCH_MATMUL mapping's CONTRACT/1 semantic, route and
        // MatmulProgramKind::TILED_DOT constraint are no longer hand-written
        // here: they come from the shared kernelspec::denseContractMapping()
        // builder (RowDispatch.cpp) every other dense-contract lane calls, so
        // this checks the call site, not a re-derivation of its fields.
        assertTrue(metadata.contains("kernelspec::denseContractMapping("));
        assertTrue(metadata.contains("\"android.nnapi\", kNnapiBatchMatmulEntry, 6, DataType::FLOAT32,"));
        assertTrue(header.contains("kNnapiBatchMatmulEntry = \"BATCH_MATMUL\";"));
        // The calibrated CONV_2D delegation must stay a mapping in the same
        // central registry, selected through the same resolver as CONTRACT/1.
        assertTrue(metadata.contains("calibrated.semantic = \"CALIBRATED_CONTRACT/1\";"));
        assertTrue(metadata.contains("calibrated.route = kernelspec::ProgramRoute::DELEGATE;"));
        assertTrue(metadata.contains("calibrated.entry = \"CONV_2D\";"));
        assertTrue(lane.contains("kernelspec::resolveProgramRegionMapping(region, dispatch.compute, dispatch.storage, device,"));
        assertTrue(mapped.contains("call.route != kernelspec::ProgramRoute::DELEGATE"));
        assertTrue(mapped.contains("call.operands[input]"));
        assertTrue(mapped.contains("call.results.front()"));
        assertTrue(mapped.contains("descriptor.quantFormat != kernelspec::QuantFormat::NONE"));
        assertTrue(mapped.contains("signature->operation"));
        assertFalse(mapped.contains("dispatch.row"));
        assertFalse(mapped.contains("ident.opName"));
        assertFalse(mapped.contains("ExprOp::"));
    }

    @Test
    void calibratedQ4KEmissionIsSelectedByCentralMetadataAndNeverASilentFallback() throws Exception {
        String lane = source("NnapiKernelExprLane.cpp");
        String laneHeader = source("NnapiKernelExprLane.h");
        String backend = source("NnapiGraphBackend.cpp");
        String header = source("NnapiGraphBackend.h");
        // Selection: central describer -> central region projection -> the one
        // mapping resolver. No op names, no residual-shape classifier.
        assertTrue(lane.contains("kernelspec::describeCalibratedContraction(dispatch)"));
        assertTrue(lane.contains("kernelspec::calibratedContractionMetadata(dispatch)"));
        assertTrue(lane.contains("kernelspec::resolveProgramRegionMapping(region, dispatch.compute, dispatch.storage, device,"));
        assertFalse(lane.contains("ident.opName"));
        // The backend's slot loop asks the same selection and declines a failed
        // emission by name; hasQ4KLowering and the emitted CONV_2D coincide.
        assertTrue(backend.contains("nnapiCalibratedAdmission(slotDispatch)"));
        assertTrue(backend.contains("if (!nnapiCalibratedCall(calibratedDispatch, packedWeights"));
        assertTrue(backend.contains("NNAPI_CALIBRATED_EMIT_DECLINED"));
        assertTrue(backend.contains("compiled->emittedCalibratedIdentity = currentSourceWeightIdentity;"));
        assertTrue(backend.contains("compiled.q4kConstants.reserve("));
        // Label + emission + identity invariants.
        assertTrue(backend.contains("(!hasQ4KLowering ||"));
        assertTrue(backend.contains("existing->sourceWeightIdentity == currentSourceWeightIdentity"));
        // The converted constants live in the artifact and are bound from the
        // record, never a build-stack temporary.
        assertTrue(header.contains("std::vector<QuantizedQ4KConstant> q4kConstants;"));
        assertTrue(header.contains("std::string emittedCalibratedIdentity;"));
        assertTrue(laneHeader.contains("std::vector<QuantizedQ4KConstant>* q4kConstants = nullptr;"));
        assertTrue(lane.contains("record.filter.data()"));
        assertTrue(lane.contains("record.zeroBias.data()"));
        assertTrue(lane.contains("ctx.addOperation(ANEURALNETWORKS_CONV_2D, convolutionInputs, {outputOperand})"));
        assertTrue(lane.contains("ctx.addOperation(ANEURALNETWORKS_QUANTIZE, {activationOperand}, {quantizedActivation})"));
        assertTrue(lane.contains("ctx.addOperation(ANEURALNETWORKS_DEQUANTIZE, {flatResult}, {dequantized})"));
        // Declined rows never reach the ordinary f32 CONTRACT statement.
        assertTrue(backend.contains("continue;  // the calibrated row is fully emitted; the generic lane path is reserved for other rows"));
    }

    @Test
    void forwardedAndDuplicateModelOutputsAreMaterializedBeforeIoIdentityAndPublication() throws Exception {
        String backend = source("NnapiGraphBackend.cpp");
        int publicationStart = backend.indexOf("std::unordered_set<uint32_t> publishedOutputOperands;");
        int publicationEnd = backend.indexOf("// Identify model inputs and outputs only after publication is complete.");
        assertTrue(publicationStart >= 0 && publicationEnd > publicationStart);
        String publication = backend.substring(publicationStart, publicationEnd);
        assertTrue(publication.contains("operationOutputOperands.count(mapping.operand) == 0"),
                "A forwarded model input or constant is not an operation-produced NNAPI output");
        assertTrue(publication.contains("publishedOutputOperands.count(mapping.operand) != 0"),
                "Two visible framework outputs must not publish the same NNAPI operand handle");
        assertTrue(publication.contains("ctx.addOperation(ANEURALNETWORKS_RESHAPE"));
        assertTrue(publication.contains("mapping.operand = outputOperand"));
        assertTrue(publication.contains("vectorStorage.emplace_back(dimensions.begin(), dimensions.end())"),
                "The output-shape operand must share the compiled model's constant lifetime");
        // The quantized boundary representation stays in the compiled model's
        // I/O identity, and the calibrated row's own operand declarations carry
        // the finalized scales in the lane's CONV_2D statement.
        assertTrue(backend.contains("mixValue(mapping.quantizationScale)")
                && backend.contains("mixValue(mapping.quantizationZeroPoint)"),
                "Output materialization must preserve the quantized boundary representation");
        assertFalse(publication.contains("ident.opName"));
        assertFalse(publication.contains("ExprOp::"));
        assertTrue(publicationEnd < backend.indexOf("kernelspec::ContentDigest256 modelIoDigest;"));
        assertTrue(publicationEnd < backend.indexOf("ANeuralNetworksModel_identifyInputsAndOutputs("));
    }

    /**
     * Behavioral half, the same JNI surface {@code AclCentralDispatchContractTest
     * #aclMetadataTableAdmitsHalfStorageAndStaysStructurallySealed} uses: {@code
     * Nd4j.getNativeOps().kernelSpecCatalogReport()} forces {@code crossCheckKernelSpecCatalog()} to
     * build and seal NNAPI's SDK-free checkable metadata table (NnapiLaneMetadata.cpp) on every host,
     * including an nd4j-native build with no Android NDK -- the one JNI surface this table's shape is
     * actually observable through here (the dtype-coverage/primitive-declaration reports both walk
     * registeredLaneTables() exclusively and so never see a checkable-only lane at all). Widening
     * BOOL into the WIDEN/NARROW covers() sets changes the DataType sets those calls carry, not the
     * ExprOp/TensorOp assignment seal() checks for exhaustiveness/cycles, so this is a genuine
     * regression gate against a structural break, not proof BOOL specifically is admitted; the
     * substring checks below pin the exact, kept-in-sync BOOL widening text instead.
     */
    @Test
    void nnapiMetadataTableAdmitsBoolCastsAndStaysStructurallySealed() throws Exception {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogRegistrationReport();
        assertFalse(report.contains("CHECKABLE_LANE_SEAL_FAILED") && report.contains("lane 'nnapi'"),
                "NNAPI's checkable metadata table must still seal (no ExprOp/TensorOp left unassigned, "
                        + "no composition cycle) after widening its BOOL WIDEN/NARROW coverage:\n" + report);

        String lane = source("NnapiKernelExprLane.cpp");
        String metadata = metadataImpl("NnapiLaneMetadata.cpp");
        // tokenNarrow's numeric -> BOOL leg: ANEURALNETWORKS_NOT_EQUAL against an own-type zero,
        // never the unverified numeric -> TENSOR_BOOL8 ANEURALNETWORKS_CAST row.
        assertTrue(lane.contains("if (targetCode == ANEURALNETWORKS_TENSOR_BOOL8) {"));
        assertTrue(lane.contains("ANEURALNETWORKS_NOT_EQUAL, {src.operand, zero.operand}, ANEURALNETWORKS_TENSOR_BOOL8"));
        // tokenWiden's BOOL -> numeric leg: ANEURALNETWORKS_SELECT(b, 1, 0), the same
        // canonicalization aclCastConvert (AclKernelExprLane.cpp) already uses for the identical
        // boundary.
        assertTrue(lane.contains("if (srcCode == ANEURALNETWORKS_TENSOR_BOOL8) {"));
        assertTrue(lane.contains("ANEURALNETWORKS_SELECT, {src.operand, one.operand, zero.operand}, lane.computeCode"));
        // The widened covers() sets are ONE definition: declareNnapiTensorFacts (NnapiLaneMetadata.h), which the
        // real lane's table (NnapiKernelExprLane.cpp) and its SDK-free metadata mirror (NnapiLaneMetadata.cpp)
        // both call, so the two cannot drift apart and neither restates them.
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        assertTrue(header.contains(
                "lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL, "
                        + "DataType::INT64,\n                                DataType::BFLOAT16})"));
        assertTrue(header.contains(
                ".covers(TensorOp::NARROW, {DataType::FLOAT32, DataType::HALF, DataType::INT32, DataType::BOOL, "
                        + "DataType::BFLOAT16})"));
        assertTrue(lane.contains("declareNnapiTensorFacts(lane);"));
        assertTrue(metadata.contains("declareNnapiTensorFacts(lane);"));
        assertFalse(lane.contains("covers(TensorOp::WIDEN"));
        assertFalse(metadata.contains("covers(TensorOp::WIDEN"));
    }

    /**
     * EXP/LOG/SIN/POW/TANH admit on the FLOAT32 lane through admitNnapiTranscendental, with no numerics permission,
     * each naming the NNAPI operation code it translates to; ROUND/ERF/ERFC are not listed, so seal() derives their
     * COMPOSE from the listed operations they reach (read live below). Source contract only.
     */
    @Test
    void transcendentalsAreAdmittedWithoutAPermission() throws Exception {
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        assertTrue(header.contains("ADMIT(EXP, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "
                + "\"ANEURALNETWORKS_EXP\")"));
        assertTrue(header.contains("ADMIT(LOG, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "
                + "\"ANEURALNETWORKS_LOG\")"));
        assertTrue(header.contains("ADMIT(SIN, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "
                + "\"ANEURALNETWORKS_SIN\")"));
        assertTrue(header.contains("ADMIT(POW, kexprArith, admitNnapiTranscendental<LANE>, "
                + "\"ANEURALNETWORKS_POW\")"));
        assertTrue(header.contains("ADMIT(TANH, kexprNnapiTranscendental, admitNnapiTranscendental<LANE>, "
                + "\"ANEURALNETWORKS_TANH\")"));
        // Nothing composes or supplies in the list itself: ROUND / ERF / ERFC and the rest are left unassigned.
        assertFalse(header.contains("COMPOSE("));
        String lane = source("NnapiKernelExprLane.cpp");
        assertTrue(lane.contains("NnapiValue kexprNnapiTranscendental(NnapiExprLane& lane, const NnapiExprArgs& args) {"));
        assertTrue(lane.contains("case ExprOp::TANH: op = ANEURALNETWORKS_TANH; break;"));
    }

    /**
     * The live counterpart of the source contract above: EXP/LOG/SIN/POW/TANH admit with no permission involved, read
     * through {@code Nd4j.getNativeOps().kernelSpecCatalogReport()}'s CHECKABLE_LANE_ADMIT lines
     * (KernelSpecConsistency.cpp's formatCheckableLaneExprOutcomeReport() calls admitNnapiTranscendental directly --
     * the identical predicate the ADMIT() entries above use, the same five operations as ACL's
     * AclCentralDispatchContractTest counterpart of this test). COS/TAN are not probed directly here for the same
     * reason as ACL's: neither has its own admission predicate, each reaching only the already-ADMIT()'d SIN.
     */
    @Test
    void transcendentalsAdmitLiveWithoutAPermission() {
        String admitted = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("checkable_expr");
        // CHECKABLE_LANE_ADMIT lines name the op through exprOpName(), which
        // renders every ExprOp in lowercase (KernelExpr.cpp), not the enum's
        // own uppercase spelling.
        for (String op : new String[]{"EXP", "LOG", "SIN", "POW", "TANH"}) {
            assertTrue(admitted.contains("CHECKABLE_LANE_ADMIT nnapi " + op.toLowerCase() + " ADMIT -"),
                    "expected nnapi " + op + " to admit in:\n" + admitted);
        }
    }

    /**
     * CEIL, RINT, LOG1P, COS and TAN used to be hand-declared SUPPLY on this lane (no
     * vendor primitive, and -- until this round -- no composition either). Each is now left
     * unassigned so seal() derives its outcome from the shared KernelExprMath.cpp
     * composition. CEIL and RINT reach only FLOOR, COS and TAN only the ADMIT()'d SIN, so
     * they derive COMPOSE, and the cascade over them (TRUNC, EXP_SCALED through expCore's
     * RINT, SINH/COSH through EXP_SCALED, ROUND, ERF, ERFC) derives COMPOSE with no edit of
     * its own.
     *
     * LOG1P's composition (composeLog1p, Kahan-compensated) derives COMPOSE with no numerics
     * permission: vendor accuracy is a test tolerance, not a decline. ASINH/ACOSH/ATANH, which
     * reach it, follow. FMOD and the bitwise/shift ops have no safe general
     * composition and are stated rejects with the vendor's reason, as is BOUNDED_LOOP;
     * REMAINDER/MUL_HI/LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC reach one of those walls and
     * so derive a reject (ADR-0184: the slot runs on another lane, never as a native
     * region), never a false COMPOSE.
     */
    @Test
    void previouslySuppliedPrimitivesNowDeriveComposeWithoutPatchingTheGenuineWalls() throws Exception {
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        // ADR-0184: the lane is a vendor op list, so there is no SUPPLY outcome at all -- not for the
        // composed ops, and not for the genuine walls, which are stated rejects with the vendor's reason.
        assertFalse(header.contains("SUPPLY("));
        assertFalse(header.contains("hostsNativeRegions"));
        assertFalse(header.contains("supplyOnAdmissionDecline"));
        assertTrue(header.contains("REJECT(FMOD,"));
        assertTrue(header.contains("REJECT(BIT_AND,"));
        assertTrue(header.contains("REJECT(BOUNDED_LOOP,"));

        // The COMPOSE outcome itself is read live, from
        // the catalog's checkable_expr section's CHECKABLE_LANE_EXPR lines
        // (KernelSpecConsistency.cpp's formatCheckableLaneExprOutcomeReport(), backed by
        // ExprLaneTable::composed() -- the same bit seal() sets), never grepped from
        // KernelExprMath.cpp's source text.
        String report = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("checkable_expr");
        for (String op : new String[]{"CEIL", "RINT", "COS", "TAN", "TRUNC", "SINH", "COSH", "EXP_SCALED",
                "ROUND", "ERF", "ERFC"}) {
            // CHECKABLE_LANE_EXPR lines name the op through exprOpName(), lowercase.
            assertTrue(report.contains("CHECKABLE_LANE_EXPR nnapi " + op.toLowerCase() + " COMPOSE\n"),
                    "expected nnapi " + op + " to derive COMPOSE live in:\n" + report);
        }
        // LOG1P's composition needs no numerics permission (composeLog1p), so LOG1P and the ops that reach it compose.
        for (String op : new String[]{"LOG1P", "ASINH", "ACOSH", "ATANH"}) {
            assertTrue(report.contains("CHECKABLE_LANE_EXPR nnapi " + op.toLowerCase() + " COMPOSE\n"),
                    "expected nnapi " + op + " to derive COMPOSE live in:\n" + report);
        }

        // Orthogonal to the live COMPOSE claims above: REMAINDER/MUL_HI/LGAMMA each have a
        // real shared composition this lane is NOT the subject of this round's change, and
        // FMOD deliberately has none -- a structural source check, not a behavior this round
        // altered.
        String math = metadataImpl("KernelExprMath.cpp");
        int floatSwitchStart = math.indexOf("ExprCompositionEntry exprCompositionEntry(ExprOp op) {");
        int floatSwitchEnd = math.indexOf("ExprComposition exprIntegralComposition(ExprOp op) {");
        assertTrue(floatSwitchStart > 0 && floatSwitchEnd > floatSwitchStart);
        String floatSwitch = math.substring(floatSwitchStart, floatSwitchEnd);
        // FMOD's only candidate FLOAT-side composition (x - y * TRUNC(x / y)) rounds the
        // quotient in the lane's own floating-point type first, which is numerically unsound
        // once |x| is far above |y| -- it is deliberately NOT added as a composeFmod entry here.
        assertFalse(floatSwitch.contains("ExprOp::FMOD"));
        assertTrue(floatSwitch.contains("case ExprOp::REMAINDER: return {composeRemainderFloat, 0.0};"));
        assertTrue(floatSwitch.contains("case ExprOp::MUL_HI: return {composeMulHi, 0.0};"));
        assertTrue(floatSwitch.contains("case ExprOp::LGAMMA: return {composeLgamma, 0.0};"));
    }

    /** The text of one {@code #define NAME(...)} macro, joined across its backslash continuations. */
    private static String macroBody(String text, String name) {
        int cursor = text.indexOf("#define " + name + "(");
        assertTrue(cursor >= 0, name + " is the lane's vendor op list");
        StringBuilder body = new StringBuilder();
        while (cursor < text.length()) {
            int end = text.indexOf('\n', cursor);
            if (end < 0) end = text.length();
            String line = text.substring(cursor, end);
            body.append(line).append('\n');
            if (!line.stripTrailing().endsWith("\\")) break;
            cursor = end + 1;
        }
        return body.toString();
    }

    /** Every {@code ANEURALNETWORKS_*} code inside a string literal of {@code text} (comments are dropped first). */
    private static Set<String> vendorCodesInStrings(String text) {
        Set<String> codes = new TreeSet<>();
        Matcher literal = Pattern.compile("\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(text.replaceAll("(?s)/\\*.*?\\*/", ""));
        Pattern code = Pattern.compile("ANEURALNETWORKS_[A-Z0-9_]+");
        while (literal.find()) {
            Matcher inside = code.matcher(literal.group(1));
            while (inside.find()) codes.add(inside.group());
        }
        return codes;
    }

    /**
     * ADR-0184: a vendor fusion is a LOWERING rule over consecutive operations the vendor list names. NNAPI folds an
     * activation through the fuse_code operand (FUSED_RELU / RELU1 / RELU6) and no listed operation is one of those
     * activations (ANEURALNETWORKS_RELU / RELU1 / RELU6 are not listed), so the lane has no fusion rule and every fuse
     * code it emits is FUSED_NONE. A list that grows a fused activation adds the rule (and changes this test) in the
     * same change; it never ships the activation without it. The NDK operations the list does not carry (attention,
     * recurrence, norm, top-k, sort) stay unlisted: a native-region or composed answer for any of them is a SUPPLY,
     * which is never admission.
     */
    @Test
    void everyFuseCodeTheLaneEmitsIsNoneSoTheLaneHasNoLoweringFusionRule() throws Exception {
        String lane = source("NnapiKernelExprLane.cpp");
        String backend = source("NnapiGraphBackend.cpp");
        Set<String> fuseCodes = new TreeSet<>();
        Matcher fuse = Pattern.compile("ANEURALNETWORKS_FUSED_[A-Z0-9]+").matcher(lane + "\n" + backend);
        while (fuse.find()) fuseCodes.add(fuse.group());
        assertEquals(Set.of("ANEURALNETWORKS_FUSED_NONE"), fuseCodes,
                "a fused NNAPI activation in the lane needs the lowering fusion rule added in the same change");

        String header = kernelspecHeader("NnapiLaneMetadata.h");
        Set<String> listed = new TreeSet<>();
        for (String macro : new String[]{"SD_NNAPI_EXPR_TRANSLATIONS", "SD_NNAPI_TENSOR_TRANSLATIONS"})
            listed.addAll(vendorCodesInStrings(macroBody(header, macro)));
        // The scan is not vacuous: the list names the operations the lane really emits.
        for (String carried : new String[]{"ANEURALNETWORKS_ADD", "ANEURALNETWORKS_BATCH_MATMUL",
                "ANEURALNETWORKS_REDUCE_SUM", "ANEURALNETWORKS_SELECT", "ANEURALNETWORKS_EMBEDDING_LOOKUP"})
            assertTrue(listed.contains(carried), carried + " is a listed vendor operation");
        Set<String> notCarried = Set.of("ANEURALNETWORKS_RELU", "ANEURALNETWORKS_RELU1", "ANEURALNETWORKS_RELU6",
                "ANEURALNETWORKS_LOGISTIC", "ANEURALNETWORKS_HARD_SWISH", "ANEURALNETWORKS_ELU",
                "ANEURALNETWORKS_SOFTMAX", "ANEURALNETWORKS_LOG_SOFTMAX", "ANEURALNETWORKS_L2_NORMALIZATION",
                "ANEURALNETWORKS_LOCAL_RESPONSE_NORMALIZATION", "ANEURALNETWORKS_INSTANCE_NORMALIZATION",
                "ANEURALNETWORKS_LSTM", "ANEURALNETWORKS_RNN", "ANEURALNETWORKS_SVDF",
                "ANEURALNETWORKS_UNIDIRECTIONAL_SEQUENCE_LSTM", "ANEURALNETWORKS_UNIDIRECTIONAL_SEQUENCE_RNN",
                "ANEURALNETWORKS_BIDIRECTIONAL_SEQUENCE_LSTM", "ANEURALNETWORKS_BIDIRECTIONAL_SEQUENCE_RNN",
                "ANEURALNETWORKS_QUANTIZED_16BIT_LSTM", "ANEURALNETWORKS_TOPK_V2");
        Set<String> overlap = new TreeSet<>(listed);
        overlap.retainAll(notCarried);
        assertTrue(overlap.isEmpty(), "these NDK operations are not in the vendor op list: " + overlap);
        // Nor does the real lane or its backend emit any of them: an operation outside the list would be a
        // composition or a supply, which ADR-0184 never admits.
        Matcher emitted = Pattern.compile("\\b(ANEURALNETWORKS_[A-Z0-9_]+)\\b")
                .matcher((lane + "\n" + backend).replaceAll("(?s)/\\*.*?\\*/", "").replaceAll("//[^\n]*", ""));
        Set<String> emittedNotCarried = new TreeSet<>();
        while (emitted.find()) if (notCarried.contains(emitted.group(1))) emittedNotCarried.add(emitted.group(1));
        assertTrue(emittedNotCarried.isEmpty(), "the lane emits operations its vendor op list does not name: "
                + emittedNotCarried);
    }

    /**
     * The registered API mappings are the central regions the vendor translates exactly: the dense BATCH_MATMUL
     * contraction and the calibrated CONV_2D, and nothing else. NNAPI has no attention operation; its SOFTMAX /
     * L2_NORMALIZATION / LRN / INSTANCE_NORMALIZATION state no accumulation order, its LSTM / RNN family takes per-gate
     * weight tensors the packed native operands reach only through SLICE and TRANSPOSE (a composition), and its
     * TOPK_V2 orders ties the opposite way to native; the facts live next to the vendor op list
     * (NnapiLaneMetadata.h), and no central region builder for those families is called on this lane.
     */
    @Test
    void theApiMappingListCarriesOnlyTheRegionsTheVendorTranslatesExactly() throws Exception {
        String metadata = metadataImpl("NnapiLaneMetadata.cpp");
        String lane = source("NnapiKernelExprLane.cpp");
        String header = kernelspecHeader("NnapiLaneMetadata.h");
        assertTrue(metadata.contains("return {mapping, calibrated};"));
        for (String builder : new String[]{"attentionRegionMapping(", "normRegionMapping(", "lrnRegionMapping(",
                "denseRecurrenceRegionMapping(", "topkRegionMapping(", "sortRegionMapping(", "inTopKRegionMapping(",
                "reduceRegionMapping(", "indexReduceRegionMapping("}) {
            assertFalse(metadata.contains(builder), "the checkable mapping list registers no " + builder);
            assertFalse(lane.contains(builder), "the real lane registers no " + builder);
        }
        assertTrue(header.contains("no NNAPI operation computes attention or scaled dot-product attention"));
        assertTrue(header.contains("ANEURALNETWORKS_LSTM and ANEURALNETWORKS_RNN run ONE time step"));
        assertTrue(header.contains("SOFTMAX, LOG_SOFTMAX, L2_NORMALIZATION, LOCAL_RESPONSE_NORMALIZATION and "
                + "INSTANCE_NORMALIZATION state"));
        assertTrue(header.contains("ANEURALNETWORKS_TOPK_V2 (feature level 3) orders equal values LARGER index first"));
        assertTrue(header.contains("SORT, IN_TOP_K  NNAPI has no sort or in-top-k operation."));
        // REDUCE is the one carried family: its token is the vendor's reductions, each pair admitted only where
        // declareNnapiTensorFacts says the vendor reproduces native's rule.
        assertTrue(header.contains("EMIT(REDUCE, tokenReduce,"));
        assertTrue(header.contains("nativeFoldOrder = false;"));
    }
}
