/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Source-boundary regressions, not a claim of ACL artifact or runtime coverage. */
@Tag("source-lint")
@Isolated
class AclCentralDispatchContractTest {

    /** The first line of `report` that starts with `prefix`, or "" when none does. */
    private static String lineStartingWith(String report, String prefix) {
        for (String line : report.split("\n")) if (line.startsWith(prefix)) return line;
        return "";
    }

    private String source(String name) throws Exception {
        return Files.readString(Path.of("..", "libnd4j", "include", "graph", "cpu", name));
    }

    private String kernelspecHeader(String name) throws Exception {
        return Files.readString(Path.of("..", "libnd4j", "include", "graph", "kernelspec", name));
    }

    /**
     * ADR-0184: the ACL lane is a vendor op list. The shared dispatch owns the program; the lane admits it onto the
     * arm_compute functions the list names or declines it with the central reason, and the slot runs on another
     * lane. There is no native region to hand a declined slot to, so neither the backend nor the lane may carry one.
     */
    @Test
    void sharedDispatchOwnsTheProgramAndTheLaneSuppliesNoNativeRegion() throws Exception {
        String backend = source("AclGraphBackend.cpp");
        String lane = source("AclKernelExprLane.cpp");
        String header = source("AclKernelExprLane.h");
        assertTrue(backend.contains("kernelspec::dispatchSlot("));
        assertTrue(backend.contains("emitAclKernelExprSlot(dispatch, laneCtx,"));
        assertTrue(lane.contains("kernelspec::admitDispatch(lane, aclKernelLane(), dispatch)"));
        assertTrue(lane.contains("kernelspec::emitDispatch(lane, aclKernelLane(), dispatch)"));
        for (String text : new String[]{backend, lane, header}) {
            assertFalse(text.contains("aclSuppliedOp("));
            assertFalse(text.contains("aclKernelExprLowers("));
            assertFalse(text.contains("metaLaneLowerableRow("));
            assertFalse(text.contains("slotSuppliedOp("));
            assertFalse(text.contains("emitAclNativeRegion"));
            assertFalse(text.contains("dispatchNativeRegion"));
            assertFalse(text.contains("nativeHandled"));
            assertFalse(text.contains("isNativeHandled"));
        }
        // A slot the lane admits is compiled; a slot it declines is the backend's recorded rejection, never a
        // native region of this segment.
        assertTrue(backend.contains("laneAudit.wasCompiled = true;"));
        assertFalse(backend.contains("NativeSlotRegion"));
        assertFalse(backend.contains("ACL native slot region"));
        assertFalse(lane.contains("ACL native slot region"));
    }

    @Test
    void wholeTensorBindingPreservesArgumentsAndEarlierStageOutputs() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        assertTrue(lane.contains("static constexpr bool wholeSpace = true;"));
        assertTrue(lane.contains("kernelOutputs.resize(kernel.outputs.size());"));
        assertFalse(lane.contains("kernelOutputs.assign("));
        assertTrue(lane.contains("return arguments.at(static_cast<size_t>(input));"));
        assertTrue(lane.contains("lane.arguments.push_back("));
        assertTrue(lane.contains("streams.resize(static_cast<size_t>(stream) + 1)"));
        assertTrue(lane.contains("rank = std::max(rank, values[i].shape.size())"));
        assertTrue(lane.contains("shape.assign(rank, 1);"));
        assertTrue(lane.contains("extent = value.shape[d]"));
        assertFalse(lane.contains("void positions(LongType extent"));
        assertFalse(lane.contains("Index row() const"));
        assertFalse(lane.contains("scratchSlots"));
    }

    @Test
    void activationTupleIsRejectedBeforeVendorConfigure() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        // admitAclActivation (the admission predicate) and the ADMIT table entries that bind it to
        // ABS/SQRT are single-source templates in AclLaneMetadata.h (shared with AclMetadataLane),
        // not literal .map(...) calls in AclKernelExprLane.cpp -- see this file's own comment above
        // kexprActivation ("this file's own, now-removed admitAclFloat32/admitAclActivation/
        // admitAclArithmetic").
        String header = kernelspecHeader("AclLaneMetadata.h");
        assertTrue(header.contains(
                "ADMIT(ABS, kexprActivation, admitAclActivation<LANE>, \"arm_compute::NEActivationLayer(ABS)\")"));
        assertTrue(header.contains(
                "ADMIT(SQRT, kexprActivation, admitAclActivation<LANE>, \"arm_compute::NEActivationLayer(SQRT)\")"));
        assertTrue(header.contains("ACL25.04 NEActivationLayer has no BFLOAT16 or integer activation tuple"));
        String activation = lane.substring(lane.indexOf("AclValue kexprActivation("),
                lane.indexOf("AclValue kexprNot("));
        int validation = activation.indexOf("NEActivationLayer::validate(");
        int rejection = activation.indexOf("if (!status)");
        int configure = activation.indexOf("op->configure(");
        assertTrue(validation >= 0 && rejection > validation && configure > rejection);
        assertFalse(activation.contains("aclCastConvert("));
        assertFalse(activation.contains("if (op == nullptr)"));
    }

    @Test
    void predicateStorageAndStorageRoundUseTypedBindings() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        String conversion = lane.substring(lane.indexOf("bool aclCastConvert("),
                lane.indexOf("bool aclReshapeTo("));
        int predicate = conversion.indexOf("targetArmType == arm_compute::DataType::U8");
        int identity = conversion.indexOf("if (targetArmType == src.armType)");
        assertTrue(predicate >= 0 && identity > predicate);
        assertTrue(conversion.contains("arm_compute::ComparisonOperation::NotEqual"));
        assertTrue(conversion.contains("arm_compute::NESelect"));
        assertFalse(conversion.contains("if (targetArmType == arm_compute::DataType::U8) return false;"));
        String round = lane.substring(lane.indexOf("AclValue kexprStorageRound("),
                lane.indexOf("const kernelspec::ExprLaneTable<AclExprLane>& aclExprTable()"));
        assertTrue(round.contains("lane.storageType, args.a->shape, &stored"));
        assertTrue(round.contains("stored, lane.computeType, args.a->shape, &widened"));
        assertTrue(round.contains("return widened;"));
    }

    @Test
    void contractionUsesCentralShapeAndVendorBatchCapability() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        String contraction = lane.substring(lane.indexOf("std::vector<AclValue> tokenContract("),
                lane.indexOf("const kernelspec::TensorLaneTable<AclExprLane>& aclTensorTable()"));
        assertTrue(contraction.contains("const std::vector<LongType>& outShape = args.shape;"));
        assertFalse(contraction.contains("left.shape.size() != 2"));
        assertFalse(contraction.contains("right.shape.size() != 2"));
        int validation = contraction.indexOf("NEGEMM::validate(");
        assertTrue(validation >= 0 && validation < contraction.indexOf("fn->configure("));
        // Same single-source-predicate note as activationTupleIsRejectedBeforeVendorConfigure above:
        // the ADMIT table entries live in AclLaneMetadata.h, not as literal .map(...) calls here.
        String header = kernelspecHeader("AclLaneMetadata.h");
        assertTrue(header.contains(
                "ADMIT(DIV, kexprArith, admitAclFloat32<LANE>, \"arm_compute::NEElementwiseDivision\")"));
        assertTrue(header.contains(
                "ADMIT(ADD, kexprArith, admitAclArithmetic<LANE>, \"arm_compute::NEArithmeticAddition\")"));
        assertTrue(lane.contains("arm_compute::RoundingPolicy::TO_ZERO"));
    }

    @Test
    void emittedArtifactEvidenceRetainsExactDispatchAndFollowsSuccess() throws Exception {
        String backend = source("AclGraphBackend.cpp");
        String header = source("AclGraphBackend.h");
        assertTrue(header.contains("kernelspec::RowDispatch dispatch;"));
        assertTrue(header.contains("std::string artifactId;"));
        assertTrue(backend.contains("member.dispatch = dispatch;"));
        assertTrue(backend.contains("member.compilationDescriptor = kernelspec::compilationSlotDescriptor(dispatch);"));
        // The one emission path: the lane emits, the slot is audited as compiled, and only then is the exact
        // dispatch retained as a central member (no native branch precedes it any more).
        int emission = backend.indexOf("laneResults = emitAclKernelExprSlot(dispatch, laneCtx,");
        int emittedBranch = backend.indexOf("laneAudit.wasCompiled = true;", emission);
        int retain = backend.indexOf("result->centralMembers.push_back(", emittedBranch);
        assertTrue(emission >= 0 && emittedBranch > emission && retain > emittedBranch);
        int publish = backend.indexOf("seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);");
        int compiled = backend.indexOf("CentralLaneEvidenceStage::COMPILED", publish);
        assertTrue(publish >= 0 && compiled > publish);
        int execution = backend.indexOf("Status AclGraphBackend::executeSegment(");
        int transfer = backend.indexOf("arr->tickWriteHost();", execution);
        int executed = backend.indexOf("compiled->recordEvidence(kernelspec::CentralLaneEvidenceStage::EXECUTED)", transfer);
        assertTrue(transfer > execution && executed > transfer);
        assertTrue(backend.contains("if ((evidenceStages & bit) != 0) return;"));
        assertTrue(backend.contains("member.dispatch, stage, artifactId"));
        assertTrue(backend.contains("existing->recordEvidence(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED)"));
        assertFalse(backend.contains("recordCentralLaneEvidence(kernelspec::kEngineAcl, dispatch,"));
    }

    @Test
    void runtimeValuesUseCentralContentAndCurrentCallArguments() throws Exception {
        String backend = source("AclGraphBackend.cpp");
        String lane = source("AclKernelExprLane.cpp");
        String refresh = backend.substring(backend.indexOf("AclFunctionGroup::refreshRuntimeOperands("),
                backend.indexOf("bool AclGraphBackend::AclFunctionGroup::matchesCompilationArguments("));
        assertTrue(refresh.contains("const auto liveIArgs = live.args.runtimeIArgs();"));
        assertTrue(refresh.contains("runtimeStateBindingRejection(member.dispatch, liveIArgs, liveTArgs)"));
        // Runtime-state bytes are now staged through the shared
        // kernelspec::RuntimeStateStaging policy (RuntimeStateStaging.h, bind())
        // rather than refresh calling runtimeStateContent()/runtimeStateBytes()
        // itself per operand: staging/advance never touch the live generator
        // directly, and the caller commits `staging` only after every function
        // in the segment has run (refresh's own comment above this call).
        assertTrue(refresh.contains("runtimeStateMemberNeedsGenerator(member.dispatch) && live.runtimeRandomGenerator == nullptr"));
        assertTrue(refresh.contains("staging.bind(member.dispatch, live.runtimeRandomGenerator, liveIArgs, liveTArgs)"));
        assertFalse(refresh.contains("member.dispatch.slot.iArgs"));
        assertFalse(refresh.contains("getIArguments"));
        assertFalse(refresh.contains("RandomGenerator("));
        assertTrue(lane.contains("ctx.runtimeOperands.size() != dispatch.runtimeState.size()"));
        assertTrue(lane.contains(
                "lane.arguments.emplace_back(ctx.runtimeOperands[state], type, descriptor.shape, descriptor.type)"));
        // Each member's VALUE storage is refreshed (from the staged generator copy) right before
        // its own function range, and the live generator is published exactly once, by
        // staging.commit(), only after every function of the segment has run.
        int execution = backend.indexOf("Status AclGraphBackend::executeSegment(");
        int stagingAt = backend.indexOf("kernelspec::RuntimeStateStaging staging;", execution);
        int refreshAt = backend.indexOf("compiled->refreshRuntimeOperands(member, live, staging)", stagingAt);
        int ownRun = backend.indexOf("while (cursor < member.endFunction)", refreshAt);
        int tailRun = backend.indexOf("while (cursor < compiled->functions.size())", ownRun);
        int commit = backend.indexOf("staging.commit();", tailRun);
        assertTrue(stagingAt > execution && refreshAt > stagingAt && ownRun > refreshAt
                && tailRun > ownRun && commit > tailRun);
        assertFalse(backend.substring(execution, commit).contains("advanceRuntimeState("));
        assertTrue(backend.contains("existing->matchesCompilationArguments(slots)"));
        assertTrue(backend.contains("kernelspec::compilationIArgs(member.dispatch, args.runtimeIArgs()) != frozen.iArgs"));
    }

    @Test
    void indexedPrimitivesAndVendorDelegationConsumeCentralMetadata() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        String header = kernelspecHeader("AclLaneMetadata.h");
        String metadata = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "AclLaneMetadata.cpp"));
        // OFFSET is one of the central structural expansions (expandRead/Emitter::offset/Emitter::below) rather
        // than a lane-local tokenOffset primitive, and TAKE is the vendor's NEGather: both are entries of the one
        // SD_ACL_TENSOR_TRANSLATIONS list the real table (aclTensorTable) expands.
        assertTrue(header.contains("EXPAND(OFFSET)"));
        assertTrue(header.contains("EMIT(TAKE, tokenTake, \"arm_compute::NEReshape+NEGather\")"));
        assertTrue(lane.contains("SD_ACL_TENSOR_TRANSLATIONS(SD_ACL_EMIT, SD_ACL_EXPAND, SD_ACL_TOKEN_REJECT)"));
        // TAKE's central ABI is flat C-logical indexing: tokenTake flattens both vendor operands
        // so NEGather's rank/axis restriction is physical plumbing, never a second, lane-local
        // index-decomposition algorithm.
        assertTrue(lane.contains("aclReshapeTo(lane.ctx, positions, {indexCount}, &flatIndices)"));
        assertFalse(lane.contains("layoutDecomposeLinear("));
        assertTrue(lane.contains("arm_compute::NEGather::validate("));
        // The dense NEGEMM mapping's CONTRACT/1 semantic/route and its
        // left_storage/right_storage/contraction_order constraints are no
        // longer hand-written here: they come from the shared
        // kernelspec::denseContractMapping() builder (RowDispatch.cpp) every
        // other dense-contract lane calls, so this checks the call site (the one
        // aclPrimitiveMappings() both registrations pass), not a re-derivation of its
        // fields.
        assertTrue(metadata.contains("kernelspec::denseContractMapping("));
        assertTrue(metadata.contains("\"acl.neon.negemm\", \"NEGEMM\", 2504"));
        assertTrue(lane.contains("aclPrimitiveMappings()"));
        String abi = lane.substring(lane.indexOf("AclExprLane::emitMappedCall("),
                lane.indexOf("std::vector<AclValue> tokenPad("));
        assertFalse(abi.contains("opName"));
        assertFalse(abi.contains("RowProgramKind"));
        assertTrue(abi.contains("call.results[0].shape"));
    }

    @Test
    void emptyFillNeverWritesASyntheticScalar() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        String fill = lane.substring(lane.indexOf("bool aclConstantFill("),
                lane.indexOf("bool aclCastConvert("));
        int empty = fill.indexOf("if (count == 0)");
        assertTrue(empty >= 0 && empty < fill.indexOf("std::fill("));
        assertFalse(fill.contains("if (count <= 0) count = 1;"));
    }

    @Test
    void prefixSlicesThroughVendorPrimitiveAndStaysInSyncWithMetadata() throws Exception {
        String lane = source("AclKernelExprLane.cpp");
        String metadata = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "AclLaneMetadata.cpp"));
        String prefix = lane.substring(lane.indexOf("std::vector<AclValue> tokenPrefix("),
                lane.indexOf("std::vector<AclValue> tokenBroadcast("));
        assertTrue(prefix.contains("arm_compute::NESlice"));
        assertTrue(prefix.contains("arm_compute::Coordinates(0)"));
        assertTrue(prefix.contains("args.bound < 0 || args.bound == count"));
        assertFalse(prefix.contains("wholePrefixOnly"));
        // ADR-0141 / ADR-0184: the real lane's TensorOp table and its SDK-free metadata projection expand the ONE
        // SD_ACL_TENSOR_TRANSLATIONS list, so they cannot disagree that PREFIX is the vendor's NESlice and no
        // longer limited to a whole-tensor flatten.
        assertFalse(lane.contains(".wholePrefixOnly("));
        assertFalse(metadata.contains(".wholePrefixOnly("));
        String list = kernelspecHeader("AclLaneMetadata.h");
        assertTrue(list.contains("EMIT(PREFIX, tokenPrefix, \"arm_compute::NESlice\")"));
        assertTrue(lane.contains("#define SD_ACL_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, STATEMENT, VENDOR);"));
        assertTrue(metadata.contains(
                "#define SD_ACL_EMIT(OP, STATEMENT, VENDOR) lane.emit(TensorOp::OP, aclMetadataTensorStatement, VENDOR);"));
        assertTrue(lane.contains("SD_ACL_TENSOR_TRANSLATIONS(SD_ACL_EMIT, SD_ACL_EXPAND, SD_ACL_TOKEN_REJECT)"));
        assertTrue(metadata.contains("SD_ACL_TENSOR_TRANSLATIONS(SD_ACL_EMIT, SD_ACL_EXPAND, SD_ACL_TOKEN_REJECT)"));
    }

    /**
     * Behavioral half: {@code Nd4j.getNativeOps().kernelSpecCatalogReport()} is the real JNI entry
     * point (used by {@code KernelSpecCatalogConsistencyTest}) that forces
     * {@code crossCheckKernelSpecCatalog()} to build and {@code seal()} ACL's SDK-free checkable
     * metadata table (AclLaneMetadata.cpp's {@code aclMetadataExprTable()}/{@code
     * aclMetadataTensorTable()}) on every host, including an nd4j-native build with no ARM Compute
     * Library -- this is the one JNI surface this table's shape is actually observable through on
     * such a host (RowDispatch.h's checkableLaneTables() is read only by this consistency gate, never
     * by the dtype-coverage/primitive-declaration reports, which both walk registeredLaneTables()
     * exclusively: KernelLaneCoverage.cpp's own buildReport, KernelPrimitiveConformance.cpp:530 --
     * neither one can see a checkable-only lane at all). Widening HALF into
     * aclLaneComputes/aclLaneComputesMetadata and the WIDEN/NARROW/holdsInputs/holdsOutputs covers()
     * sets changes the DataType sets those calls carry, not the ExprOp/TensorOp assignment seal()
     * checks for exhaustiveness/cycles -- so this call is a genuine regression gate against a
     * structural break (an op left unassigned, a cycle), not a proof that HALF specifically is
     * admitted; the second half of this test (the substring checks below) is what pins the exact,
     * kept-in-sync HALF widening text.
     */
    @Test
    void aclMetadataTableAdmitsHalfStorageAndStaysStructurallySealed() throws Exception {
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogRegistrationReport();
        assertFalse(report.contains("CHECKABLE_LANE_SEAL_FAILED") && report.contains("lane 'acl'"),
                "ACL's checkable metadata table must still seal (no ExprOp/TensorOp left unassigned, "
                        + "no composition cycle) after widening HALF storage support:\n" + report);
        assertFalse(report.contains("CHECKABLE_LANE_SEAL_FAILED") && report.contains("lane 'nnapi'"),
                "NNAPI's checkable metadata table must still seal after widening its BOOL WIDEN/NARROW "
                        + "coverage:\n" + report);

        // The exact widening is ONE definition: declareAclTensorFacts and aclLaneStorageDomain
        // (AclLaneMetadata.h) are called by the real lane (AclKernelExprLane.cpp) and by its SDK-free
        // projection (AclLaneMetadata.cpp), so the two cannot drift and nothing is kept in sync by hand.
        String lane = source("AclKernelExprLane.cpp");
        String metadata = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "AclLaneMetadata.cpp"));
        String facts = kernelspecHeader("AclLaneMetadata.h");
        assertTrue(facts.contains("isNativeFloatStorage(type) && info.storageBits <= 32"),
                "aclLaneStorageDomain must admit HALF and BFLOAT16 as storage widths (nativeFloatCompute "
                        + "resolves them to FLOAT32 compute before bindTypes ever runs)");
        assertTrue(lane.contains("bool aclLaneComputes(DataType type) { return aclLaneStorageDomain(type); }"),
                "the real lane's type domain must be the shared predicate");
        assertTrue(metadata.contains("aclLaneStorageDomain(types.compute) || !aclLaneStorageDomain(types.storage)"),
                "AclMetadataLane::bindTypes must admit the same domain the real lane does");
        assertTrue(lane.contains("declareAclTensorFacts(lane);"));
        assertTrue(metadata.contains("declareAclTensorFacts(lane);"));
        // WIDEN/NARROW now also admit BFLOAT16 (NEDepthConvertLayer's widen leg,
        // see the BFLOAT16 comment below) and wrap the type list onto its own
        // continuation line, so this checks the receiver/call and the exact,
        // widened type set as two separate substrings rather than one brittle
        // single-line literal.
        assertTrue(facts.contains(
                "lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, "
                        + "DataType::BFLOAT16,\n                                DataType::INT64})"));
        assertTrue(facts.contains(".covers(TensorOp::NARROW,"));
        assertTrue(facts.contains(
                "{DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16})"));
        assertTrue(facts.contains(
                "lane.holdsInputs({DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16})"));
        assertTrue(facts.contains(
                ".holdsOutputs({DataType::FLOAT32, DataType::INT32, DataType::BOOL, DataType::HALF, DataType::BFLOAT16})"));
        // BFLOAT16 is admitted, but only as a STORAGE width (never `compute`): NECast.h documents a
        // F32 -> BFLOAT16 row but no BFLOAT16 -> F32 row, so this lane routes a BFLOAT16 source through
        // NEDepthConvertLayer instead, which (unlike NECast) documents both directions -- aclCastConvert
        // dispatches on source/target type, not a hand-maintained declined list.
        assertTrue(lane.contains("DataType::BFLOAT16"));
        assertTrue(facts.contains("EMIT(WIDEN, tokenWiden, \"arm_compute::NECast/NEDepthConvertLayer\")"));
        // HALF and BFLOAT16 CONTRACT share the identical WIDEN -> FLOAT32 NEGEMM -> NARROW template
        // (aclHalfContractSignature/aclBf16ContractSignature, defined once in AclLaneMetadata.h); a
        // quantized INT8 CONTRACT is a separate ProgramApiMapping region, never a covers()/.contracts()
        // entry.
        assertTrue(facts.contains("aclBf16ContractSignature()"));
        assertTrue(facts.contains("lane.covers(TensorOp::CONTRACT, {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16})"));
        assertFalse(lane.contains("aclBf16ContractSignatureMetadata()"));
        assertFalse(metadata.contains("aclBf16ContractSignatureMetadata()"));
    }

    /**
     * EXP/LOG/SIN/POW/TANH admit on the FLOAT32 lane through admitAclTranscendental: no numerics permission gates
     * them, and vendor accuracy is a test tolerance, never a declined call. Source contract only.
     */
    @Test
    void transcendentalsAreAdmittedWithoutAPermission() throws Exception {
        String header = kernelspecHeader("AclLaneMetadata.h");
        assertTrue(header.contains(
                "ADMIT(EXP, kexprTranscendental, admitAclTranscendental<LANE>, \"arm_compute::NEExpLayer\")"));
        assertTrue(header.contains(
                "ADMIT(LOG, kexprTranscendental, admitAclTranscendental<LANE>, \"arm_compute::NELogLayer\")"));
        assertTrue(header.contains(
                "ADMIT(SIN, kexprTranscendental, admitAclTranscendental<LANE>, \"arm_compute::NESinLayer\")"));
        assertTrue(header.contains(
                "ADMIT(POW, kexprArith, admitAclTranscendental<LANE>, \"arm_compute::NEElementwisePower\")"));
        assertTrue(header.contains("ADMIT(TANH, kexprActivation, admitAclTranscendental<LANE>,"));
        assertTrue(header.contains("\"arm_compute::NEActivationLayer(TANH)\")"));
        assertTrue(header.contains(
                "kernelspec::RouteVerdict admitAclTranscendental(const Lane& lane, const kernelspec::ExprNode&) {"));
        assertFalse(header.contains("admitAclApproximateTranscendental<LANE>"));
    }

    /**
     * CEIL, RINT, LOG1P, COS and TAN used to be hand-declared SUPPLY on this lane (no ACL
     * vendor primitive, and -- until this round -- no composition either). Each is now left
     * unassigned so seal() derives its outcome from the shared KernelExprMath.cpp
     * composition. CEIL and RINT reach only FLOOR, COS and TAN only the ADMIT()'d SIN, so
     * they derive COMPOSE, and the cascade over them (TRUNC, EXP_SCALED through expCore's
     * RINT, SINH/COSH through EXP_SCALED, ROUND, ERF, ERFC) derives COMPOSE with no edit of
     * its own. A reach into a supplied-but-not-composed op is a wall (ExprLaneTable's
     * ensureCompositeOutcome), which is why RINT must not reach FMOD.
     *
     * LOG1P's composition (composeLog1p, Kahan-compensated) derives COMPOSE with no numerics
     * permission: vendor accuracy is a test tolerance, not a decline. ASINH/ACOSH/ATANH, which
     * reach it, follow. FMOD and the bitwise/shift ops have no safe general
     * composition and are stated rejects with the vendor's reason, as is BOUNDED_LOOP;
     * REMAINDER/MUL_HI/LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC reach one of those walls and
     * so derive a reject (ADR-0184: the slot runs on another lane, never as a native
     * region), never a false COMPOSE.
     *
     * The "no SUPPLY left" half below is a source assertion because it proves a structural
     * absence (no SUPPLY(...) token and no native-region host in the list) -- the COMPOSE
     * outcome itself is read live, from the catalog's checkable_expr section
     * (kernelSpecCatalogSectionReport): its CHECKABLE_LANE_EXPR lines (KernelSpecConsistency.cpp's
     * formatCheckableLaneExprOutcomeReport(), backed by ExprLaneTable::composed() -- the
     * same bit seal() sets), never grepped from KernelExprMath.cpp's source text.
     */
    @Test
    void previouslySuppliedPrimitivesNowDeriveComposeWithoutPatchingTheGenuineWalls() throws Exception {
        String header = kernelspecHeader("AclLaneMetadata.h");
        // ADR-0184: the lane is a vendor op list, so there is no SUPPLY outcome at all -- not for the
        // composed ops, and not for the genuine walls, which are stated rejects with the vendor's reason.
        assertFalse(header.contains("SUPPLY("));
        assertFalse(header.contains("COMPOSE("));
        assertFalse(header.contains("hostsNativeRegions"));
        assertFalse(header.contains("supplyOnAdmissionDecline"));
        assertTrue(header.contains("REJECT(FMOD,"));
        assertTrue(header.contains("REJECT(BIT_AND,"));
        // BOUNDED_LOOP has no ACL primitive and no composition: the vendor builds a fixed function
        // sequence at configure time, so it is a stated reject and the slot runs on another lane.
        assertTrue(header.contains("REJECT(BOUNDED_LOOP,"));

        String report = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("checkable_expr");
        for (String op : new String[]{"CEIL", "RINT", "COS", "TAN", "TRUNC", "SINH", "COSH", "EXP_SCALED",
                "ROUND", "ERF", "ERFC"}) {
            // CHECKABLE_LANE_EXPR lines name the op through exprOpName(), which
            // renders every ExprOp in lowercase (KernelExpr.cpp), not the enum's
            // own uppercase spelling.
            assertTrue(report.contains("CHECKABLE_LANE_EXPR acl " + op.toLowerCase() + " COMPOSE\n"),
                    "expected acl " + op + " to derive COMPOSE live in:\n" + report);
        }
        // LOG1P's composition needs no numerics permission (composeLog1p), so LOG1P and the ops that reach it compose.
        for (String op : new String[]{"LOG1P", "ASINH", "ACOSH", "ATANH"}) {
            assertTrue(report.contains("CHECKABLE_LANE_EXPR acl " + op.toLowerCase() + " COMPOSE\n"),
                    "expected acl " + op + " to derive COMPOSE live in:\n" + report);
        }
    }

    /**
     * EXP/LOG/SIN/POW/TANH admit live on the FLOAT32 lane: their ADMIT() entries carry no numerics permission, so
     * the CHECKABLE_LANE_ADMIT lines of the catalog's checkable_expr section read ADMIT for each. The lines come from
     * formatCheckableLaneExprOutcomeReport(), which calls admitAclTranscendental directly -- the identical predicate
     * the real ADMIT() table entry above uses, not a re-implementation of it.
     *
     * COS and TAN are not probed the same way here: neither has its own admission predicate (both derive COMPOSE,
     * reaching only the already-ADMIT()'d SIN), so SIN's own admission below is their transitive behavior.
     */
    @Test
    void transcendentalsAdmitLiveWithoutAPermission() {
        String admitted = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("checkable_expr");
        // CHECKABLE_LANE_ADMIT lines name the op through exprOpName(), lowercase (same as the
        // CHECKABLE_LANE_EXPR lines above).
        for (String op : new String[]{"EXP", "LOG", "SIN", "POW", "TANH"}) {
            assertTrue(admitted.contains("CHECKABLE_LANE_ADMIT acl " + op.toLowerCase() + " ADMIT -"),
                    "expected acl " + op + " to admit in:\n" + admitted);
        }
    }

    /**
     * ADR-0184: a vendor fusion is a lowering rule over consecutive ops the vendor list names. The pinned ACL
     * v25.04 SDK folds an activation only inside NEConvolutionLayer / NEBatchNormalizationLayer (RELU,
     * BOUNDED_RELU, LU_BOUNDED_RELU) and, undocumented as to set, through GEMMInfo; every NEElementwise*,
     * NEArithmetic* and NEPixelWiseMultiplication header states "Currently not supported". The list names none of
     * the fusing functions' activations (the listed activations are exactly ABS, SQRT and TANH) and neither
     * NEConvolutionLayer nor NEBatchNormalizationLayer, so the lane has no fusion rule. A list that grows a
     * RELU-family activation adds the rule (and changes this test) in the same change; it never ships the
     * activation without it. The vendor ops the SDK has and the list does not carry (attention, recurrence, norm,
     * top-k, sort) stay unlisted: a native-region or composed answer for any of them is a SUPPLY, which is never
     * admission.
     */
    @Test
    void theListedActivationsAreNoneTheVendorFusesSoTheLaneHasNoLoweringFusionRule() throws Exception {
        String header = kernelspecHeader("AclLaneMetadata.h");
        Matcher activation = Pattern.compile("arm_compute::NEActivationLayer\\((\\w+)\\)").matcher(header);
        Set<String> listed = new TreeSet<>();
        while (activation.find()) listed.add(activation.group(1));
        assertEquals(Set.of("ABS", "SQRT", "TANH"), listed,
                "a RELU-family activation in the ACL list needs the NEGEMM/NEConvolutionLayer lowering fusion rule "
                        + "added in the same change");
        assertFalse(header.contains("arm_compute::NEConvolutionLayer"));
        assertFalse(header.contains("arm_compute::NEBatchNormalizationLayer"));
        String lane = source("AclKernelExprLane.cpp");
        String backend = source("AclGraphBackend.cpp");
        for (String text : new String[]{lane, backend}) {
            assertFalse(text.contains("fusionRules"));
            assertFalse(text.contains("applyAclFusion"));
            assertFalse(text.contains("set_activation_info"));
        }
        // The vendor ops the SDK has and the list does not carry are not mapped: the only mapping rows the lane
        // registers are the dense NEGEMM contraction and the calibrated NEGEMMLowp contraction.
        String metadata = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "AclLaneMetadata.cpp"));
        String mappings = metadata.substring(metadata.indexOf("aclPrimitiveMappings() {"),
                metadata.indexOf("namespace {", metadata.indexOf("aclPrimitiveMappings() {")));
        assertTrue(mappings.contains("kernelspec::denseContractMapping("));
        for (String unlisted : new String[]{"attentionRegionMapping", "denseRecurrenceRegionMapping",
                "normRegionMapping", "topkRegionMapping", "sortRegionMapping", "reduceRegionMapping"}) {
            assertFalse(mappings.contains(unlisted), unlisted + " is a vendor op the ACL list does not carry");
        }
    }

    /**
     * The HALF-storage CONTRACT tuple (shared with BFLOAT16 above) accumulates in FLOAT32,
     * never in the HALF/BFLOAT16 storage width itself: WIDEN -> FLOAT32 NEGEMM -> NARROW
     * (STORAGE_ROUND). This is a source/structural contract only: a numerical comparison
     * against an fp32 reference within a derived (ULP-based, not hand-tuned) bound needs a
     * live ACL/NEON execution this suite cannot run (class doc comment above; no Maven/build
     * was authorized this round either) -- DspPlanAssertions-style derived-tolerance helpers
     * are the right place for that comparison once a build is authorized.
     */
    @Test
    void halfContractAccumulatesInFloat32AndNarrowsByStorageRound() throws Exception {
        // Both signatures are defined once, in the shared list header (the real table and its
        // SDK-free projection call the same declareAclTensorFacts).
        String lane = kernelspecHeader("AclLaneMetadata.h");
        int start = lane.indexOf("inline kernelspec::ContractSignature aclHalfContractSignature()");
        int end = lane.indexOf("inline kernelspec::ContractSignature aclBf16ContractSignature()");
        assertTrue(start > 0 && end > start);
        String body = lane.substring(start, end);
        assertTrue(body.contains("signature.left = signature.right = DataType::HALF;"));
        assertTrue(body.contains("signature.compute = signature.accumulator = DataType::FLOAT32;"));
        assertTrue(body.contains("signature.result = DataType::HALF;"));
        assertTrue(body.contains("signature.narrowing = kernelspec::ContractNarrowing::STORAGE_ROUND;"));
        int bf16Start = lane.indexOf("inline kernelspec::ContractSignature aclBf16ContractSignature()");
        String bf16Body = lane.substring(bf16Start, lane.indexOf("#define SD_ACL_EXPR_TRANSLATIONS"));
        assertTrue(bf16Body.contains("signature.left = signature.right = DataType::BFLOAT16;"));
        assertTrue(bf16Body.contains("signature.compute = signature.accumulator = DataType::FLOAT32;"));
        assertTrue(bf16Body.contains("signature.result = DataType::BFLOAT16;"));
    }

    /**
     * The calibrated INT8 contraction is published as a central CALIBRATED_CONTRACT/1
     * ProgramApiMapping (aclPrimitiveMappings), reading the same shared tuple
     * (calibratedContractSignature) and attribute-name list
     * (calibratedContractAttributeNames) NnapiKernelExprLane.cpp's own CALIBRATED_CONTRACT/1
     * entry reads, rather than restating either.
     */
    @Test
    void calibratedInt8ContractionIsPublishedThroughTheCentralRegion() throws Exception {
        // aclPrimitiveMappings() lives in the always-compiled projection (AclLaneMetadata.cpp): the real
        // lane (aclKernelLane) and the SDK-free registration pass the one list.
        String lane = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "AclLaneMetadata.cpp"));
        assertTrue(lane.contains("calibrated.semantic = \"CALIBRATED_CONTRACT/1\";"));
        assertTrue(lane.contains("calibrated.route = kernelspec::ProgramRoute::DELEGATE;"));
        assertTrue(lane.contains("calibrated.api = \"acl.neon.negemmlowp\";"));
        assertTrue(lane.contains("calibrated.entry = \"NEGEMMLowpMatrixMultiplyCore\";"));
        assertTrue(lane.contains("calibrated.contracts = {kernelspec::calibratedContractSignature()};"));
        assertTrue(lane.contains("for (const std::string& attr : kernelspec::calibratedContractAttributeNames())"));
        assertTrue(lane.contains("kernelspec::deviceCapabilityBit(kernelspec::DeviceCapability::INT8)"));
        String calibration = kernelspecHeader("CalibratedContraction.h");
        assertTrue(calibration.contains("const std::vector<std::string>& calibratedContractAttributeNames();"));
        String calibrationImpl = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "CalibratedContraction.cpp"));
        assertTrue(calibrationImpl.contains("const std::vector<std::string>& calibratedContractAttributeNames() {"));
        assertTrue(calibrationImpl.contains("\"logical\""));
        assertTrue(calibrationImpl.contains("\"identity\"};"));
        // NNAPI's own CALIBRATED_CONTRACT/1 entry reads the identical shared list.
        String nnapiLane = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "NnapiLaneMetadata.cpp"));
        assertTrue(nnapiLane.contains("for (const std::string& name : kernelspec::calibratedContractAttributeNames())"));
    }

    /**
     * The calibrated contraction quantizes its activation and dequantizes its result in FLOAT32, so
     * both operand types are admitted by the central accumulator policy (FLOAT32 and the 16-bit
     * floats that widen to it), never by a list of types the descriptor restates.
     */
    @ParameterizedTest
    @ValueSource(strings = {"activation", "result"})
    void calibratedContractionOperandTypeIsAdmittedByTheAccumulatorPolicy(String operand) throws Exception {
        String impl = Files.readString(
                Path.of("..", "libnd4j", "include", "graph", "kernelspec", "impl", "CalibratedContraction.cpp"));
        int start = impl.indexOf("const auto heldAsFloat32 =");
        int end = impl.indexOf("packed weight must keep its INT8/UINT8 byte storage");
        assertTrue(start > 0 && end > start);
        String body = impl.substring(start, end);
        assertTrue(body.contains("floatAccumulatorOf(type, FloatAccumulatorPolicy::WIDEN_HALF_BF16) == DataType::FLOAT32"));
        assertTrue(body.contains("if (!heldAsFloat32(" + operand + ".type)) {"));
        assertFalse(body.contains("DataType::HALF"));
        assertFalse(body.contains("DataType::BFLOAT16"));
    }
}
