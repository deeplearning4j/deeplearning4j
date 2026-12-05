/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Source architecture regressions, deliberately not evidence of emitted or executed coverage. */
@Tag("cpu")
@Tag(TagNames.BACKEND_FREE)
class CpuMlirCentralPrimitiveSourceContractTest {
    private static Path root() {
        Path candidate = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (candidate != null) {
            if (Files.isRegularFile(candidate.resolve("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp"))) {
                return candidate;
            }
            candidate = candidate.getParent();
        }
        throw new IllegalStateException("CPU primitive source checks require the repository checkout");
    }

    private static String source(String relative) throws IOException {
        return Files.readString(root().resolve(relative));
    }

    @Test
    void metadataEmissionIsAnInvariantFailureNotADummyValue() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        for (String name : new String[]{"metadataExprStatement", "metadataNodeStatement", "metadataTensorStatement"}) {
            Matcher body = Pattern.compile(Pattern.quote(name) + "\\([^{}]*\\)\\s*\\{([^{}]*)}", Pattern.DOTALL)
                    .matcher(lane);
            assertTrue(body.find(), name + " callback must exist");
            assertTrue(body.group(1).contains("throw std::logic_error("), name + " must never return");
            assertFalse(body.group(1).contains("return"), name + " cannot fabricate an emitted value");
        }
    }

    @Test
    void compilerAndMetadataUseTheSamePrimitiveAndTypeDeclarations() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        String metadata = source("libnd4j/include/graph/cpu/CpuKernelExprMetadata.h");
        Matcher declarations = Pattern.compile("SD_CPU_TENSOR_CAPABILITIES\\(lane\\)").matcher(lane);
        int uses = 0;
        while (declarations.find()) uses++;
        assertEquals(2, uses, "the compiler and compiler-free projection must share capability types");
        assertTrue(metadata.contains("EMIT(CONTRACT, kexprContract)"));
        assertTrue(metadata.contains("EMIT(WHEN, kexprWhen)"));
        assertTrue(metadata.contains("MAP(BITCAST, kexprBitcast, cpuAdmitBitcast<LANE>)"));
        assertTrue(metadata.contains("result.contractTile = kernelspec::LaneTableTraits::kMaxContractTile"));
        assertFalse(metadata.contains("REJECT(WHEN"));
        assertFalse(metadata.contains("REJECT(BITCAST"));
    }

    @Test
    void controlRegionsPreserveArityTypesAndGuardedSideEffects() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        assertTrue(lane.contains("requireRegionResults(carried, next, \"LOOP\")"));
        assertTrue(lane.contains("requireRegionResults(carried, next, \"WHEN\")"));
        assertTrue(lane.contains("actual.size() != expected.size()"));
        assertTrue(lane.contains("actual[i].getType() != expected[i].getType()"));
        int start = lane.indexOf("std::vector<CpuExprLane::Value> kexprWhen(");
        int end = lane.indexOf("\n}\n", start);
        assertTrue(start >= 0 && end > start);
        String when = lane.substring(start, end);
        assertTrue(when.contains("create<mlir::scf::IfOp>"));
        assertTrue(when.contains("args.body(carried, condition)"));
        assertTrue(when.contains("create<mlir::scf::YieldOp>(lane.loc, carried)"));
        assertFalse(when.contains("create<mlir::arith::SelectOp>"), "WHEN must not eagerly execute guarded writes");
    }

    @Test
    void representationPrimitivesKeepTheirIntegerWidthContract() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        String metadata = source("libnd4j/include/graph/cpu/CpuKernelExprMetadata.h");
        assertTrue(metadata.contains("kernelspec::kspecBitcastWidthOk(static_cast<unsigned>(lane.integerWidth()))"),
                "BITCAST's integer-width rule is the central ElementTypeTable predicate, not a lane-local list");
        int start = lane.indexOf("CpuExprLane::Value kexprPositionWord(");
        int end = lane.indexOf("\n}\n", start);
        assertTrue(start >= 0 && end > start);
        String word = lane.substring(start, end);
        assertTrue(word.contains("kernelspec::kspecPositionWord(*lane.builder, lane.loc, lane.position, args.node.index"),
                "POSITION_WORD is the one central word read, one zero-extended 32-bit word even in a 64-bit domain");
    }

    @Test
    void indexAndValueDomainsCrossThroughExplicitConversions() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        assertTrue(lane.contains("CpuExprLane::Index CpuExprLane::asIndex(Value value)"));
        assertTrue(lane.contains("coords.push_back(lane.asIndex(coord))"));
        assertTrue(lane.contains("asIndex(element)"));
        assertTrue(lane.contains("if (result && result.getType().isIndex())"));
        assertTrue(lane.contains("scratch store did not reach its declared storage type"));
        assertTrue(lane.contains("BOUNDED_LOOP must return its carried values and one i1 predicate"));
        assertTrue(lane.contains("BOUNDED_LOOP changed a carried value type"));
        assertTrue(lane.contains("fold state differs from its bound accumulator type"));
        assertTrue(lane.contains("const mlir::Type resultElement = compute"));
        assertTrue(lane.contains("cpuMlirRawLoad(*builder, loc, resultsBufPtr, slotIdx, resultElement)"));
        assertTrue(lane.contains("kernelspec::coordinatesInside(*this, argument.shape, coords)"),
                "stores bound every coordinate by the output's own extents through the central predicate");
    }

    @Test
    void cpuArtifactRetainsTheActualDispatchAndRefreshesLiveTypedState() throws IOException {
        String backend = source("libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp");
        String builder = source("libnd4j/include/graph/cpu/CpuIRBuilder.cpp");
        assertTrue(backend.contains("compiled->dispatch = std::move(prepared)"));
        assertTrue(backend.contains("kernelspec::compilationSlotDescriptor(member)"));
        assertTrue(backend.contains("kernelspec::runtimeStateBindingRejection(dispatch.members[member], live)"));
        assertTrue(backend.contains("kernelspec::RuntimeStateStaging staging;"));
        assertTrue(backend.contains("staging.bind(member, slot.runtimeRandomGenerator, live)"));
        assertTrue(backend.contains("kernelspec::runtimeStateMemberNeedsGenerator(member)"));
        int execute = backend.indexOf("compiled->kernel->execute(");
        int staged = backend.indexOf("runtime.bytes.push_back(std::move(operandBytes[state]))");
        assertTrue(staged >= 0 && staged < execute, "runtime state is staged before the kernel runs");
        assertTrue(backend.indexOf("staging.commit();") > execute,
                "staged generator state is published only after the kernel succeeds");
        assertTrue(backend.contains("const auto live = slot.args.runtimeIArgs()"));
        assertTrue(backend.contains("struct RuntimeInvocation"));
        assertTrue(backend.contains("new NDArray(runtime.bytes.back().data(), 'c', shape, operand.type)"));
        String header = source("libnd4j/include/graph/cpu/MlirCpuGraphBackend.h");
        assertFalse(header.contains("std::vector<NDArray*> runtimeInputs"),
                "mutable runtime values belong to an invocation, not a shared compiled artifact");
        assertTrue(builder.contains("addArrays(false)"));
        assertTrue(builder.contains("addArrays(true)"));
        assertTrue(builder.contains("segment.runtimeOperands"));
        assertFalse(backend.contains("RandomGenerator(0, 0)"));
        assertFalse(backend.contains("bumpArgGeneration("));
    }

    @Test
    void phaseEvidenceFollowsSuccessfulArtifactEventsOnlyOnce() throws IOException {
        String backend = source("libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp");
        int compiled = backend.indexOf("CentralLaneEvidenceStage::COMPILED");
        assertTrue(compiled > backend.indexOf("if (!kernel || !kernel->isValid())"));
        assertTrue(compiled > backend.indexOf("seg.setCompiledGraphBackendArtifact("));
        int executed = backend.indexOf("CentralLaneEvidenceStage::EXECUTED");
        assertTrue(executed > backend.indexOf("const bool ok = compiled->kernel->execute("));
        assertTrue(executed > backend.indexOf("if (!ok)"));
        assertTrue(backend.contains("!compiled->executionEvidencePublished.exchange(true)"));
        assertTrue(backend.contains("if (!variant->cacheEvidencePublished.exchange(true))"));
        assertTrue(backend.contains("CentralLaneEvidenceStage::CACHE_REUSED, variant->artifactIdentity"));
        assertTrue(backend.contains("compiled->artifactIdentity = \"mlir-cpu-jit:\""));
    }

    @Test
    void tiledContractionStaysVectorAndTheDispatcherOwnsScheduling() throws IOException {
        String lane = source("libnd4j/include/graph/cpu/CpuKernelExprLane.cpp");
        String dispatch = source("libnd4j/include/graph/kernelspec/RowDispatchTemplates.h");
        assertTrue(lane.contains("create<mlir::vector::FromElementsOp>"));
        assertTrue(lane.contains("create<mlir::vector::ReductionOp>"));
        assertTrue(dispatch.contains(
                "dispatchExpandsContract(tables, d, ContractGeometry::POSITION_VECTORS), tables.traits)"));
        assertTrue(dispatch.contains("emitStreamedContract(lane, tables"));
        assertFalse(lane.contains("describeMatmulContractionLayout("));
        assertFalse(lane.contains("RowProgramKind::MATMUL"));
    }
}
