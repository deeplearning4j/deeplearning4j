/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include <graph/kernelspec/LoweringContractIdentity.h>

#include <graph/kernelspec/EmissionIdentity.h>
#include <helpers/ContentDigest.h>

#include <stdexcept>
#include <string>

namespace sd {
namespace kernelspec {
namespace {

template <typename Items>
void appendValues(EmissionBytes& out, const Items& items) {
  out.value(items.size());
  for (const auto& item : items) out.value(item);
}

// Every node in construction order (children precede parents, so the order is the structure), the node's own policy
// tags, each BOUNDED_LOOP's cap, initial values and body, each INPUT_GATHER's coordinate table, each LOOP_CARRIED
// leaf's booleanness, then the outputs.
void appendExprGraph(EmissionBytes& out, const ExprGraph& graph) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  out.value(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    out.value(node.op);
    out.value(node.a);
    out.value(node.b);
    out.value(node.c);
    out.value(node.f);
    out.value(node.index);
    out.value(node.computeType);
    out.value(node.noContraction);
    out.value(node.positionCarrierConst);
    out.value(node.computeCastConst);
    const int32_t at = static_cast<int32_t>(i);
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const ExprLoopBody& loop = graph.loopBody(at);
      out.value(loop.cap);
      appendValues(out, loop.initialValues);
      appendExprGraph(out, loop.body);
    } else if (node.op == ExprOp::INPUT_GATHER) {
      const ExprGather& gather = graph.gatherInfo(at);
      out.value(gather.inputOrdinal);
      appendValues(out, gather.axisValues);
    } else if (node.op == ExprOp::LOOP_CARRIED) {
      out.value(graph.loopCarriedIsBoolean(node.index));
    }
  }
  const int32_t outputs = graph.outputCount();
  out.value(outputs);
  for (int32_t k = 0; k < outputs; ++k) out.value(graph.outputIndex(k));
}

// The row-authored programs a lowering compiles from.
void appendProgramGraphs(EmissionBytes& out, const KernelSpec& program) {
  out.value(program.hasBody);
  appendExprGraph(out, program.body);
  appendExprGraph(out, program.argumentBody);
  appendExprGraph(out, program.lastAxisHalves);
  appendExprGraph(out, program.matmulEpilogue);
  appendExprGraph(out, program.rotationElement);
  appendExprGraph(out, program.rotationAngle);
  appendExprGraph(out, program.positionBias);
  out.value(program.reduction.present);
  out.value(program.reduction.accType);
  appendExprGraph(out, program.reduction.init);
  appendExprGraph(out, program.reduction.combine);
  appendExprGraph(out, program.reduction.finalize);
}

void appendAttribute(EmissionBytes& out, const ProgramAttribute& attribute) {
  out.sized(attribute.name);
  out.value(attribute.kind);
  appendValues(out, attribute.integers);
  appendValues(out, attribute.reals);
  out.sized(attribute.text);
}

void appendContract(EmissionBytes& out, const ContractSignature& contract) {
  out.value(contract.left);
  out.value(contract.right);
  out.value(contract.leftQuant);
  out.value(contract.rightQuant);
  out.value(contract.compute);
  out.value(contract.accumulator);
  out.value(contract.result);
  out.value(contract.resultQuant);
  out.value(contract.association);
  out.value(contract.rounding);
  out.value(contract.narrowing);
  out.value(contract.inputPrecision);
  out.value(contract.fusedMultiplyAdd);
}

// ---------------------------------------------------------------------------
// The derived programs a family's describer builds PER CALL and holds on the RowDispatch: graphs composed from the
// call's own arguments and types (a GEMM's alpha/beta epilogue, a reduction's map/finalize passes, a fused chain's
// invocation spec), which the row name and the row-authored KernelSpec programs above do not determine.
// ---------------------------------------------------------------------------

void appendLoweringContract(EmissionBytes& out, const RowDispatch& dispatch);

void appendReducePasses(EmissionBytes& out, const std::vector<ReducePass>& passes) {
  out.value(passes.size());
  for (const ReducePass& pass : passes) {
    out.value(pass.monoid);
    out.value(pass.start);
    appendExprGraph(out, pass.map);
    appendExprGraph(out, pass.finalize);
    out.value(pass.extras.size());
    for (const ReduceExtra& extra : pass.extras) {
      out.value(extra.monoid);
      out.value(extra.start);
      appendExprGraph(out, extra.map);
    }
    out.value(pass.mapMaterialized);
    out.value(pass.needsReducePosition);
    out.value(pass.accumulator);
    out.value(pass.nanFirst);
  }
}

void appendMatmulProgram(EmissionBytes& out, const MatmulProgram& program) {
  out.sized(program.error);
  appendExprGraph(out, program.leftPrologue);
  appendReducePasses(out, program.passes);
  appendExprGraph(out, program.epilogue);
  out.value(program.roundEachNode);
  out.value(program.noContraction);
  out.value(program.extraAccumulators);
  out.value(program.numParams);
  out.value(program.leftPrologueReadsPasses);
  out.value(program.contractLanes);
  out.value(program.associationTree);
  out.sized(program.associationKey != nullptr ? std::string(program.associationKey) : std::string());
  out.value(program.associationBlockDim);
  out.value(program.associationElementsPerBlock);
}

void appendMapPlan(EmissionBytes& out, const KernelExprMapPlan& map) {
  const KernelExprInvocation& invocation = map.invocation;
  // A fused chain's invocation spec is composed per call; for a plain MAP it is the row itself.
  out.value(invocation.spec != nullptr);
  if (invocation.spec != nullptr) {
    out.sized(invocation.spec->name);
    appendProgramGraphs(out, *invocation.spec);
  }
  out.value(invocation.storage);
  out.value(invocation.compute);
  out.value(invocation.valueStorage);
  out.value(invocation.convertInputsToOutput);
  appendValues(out, invocation.inputs);
  appendValues(out, invocation.outputs);
  appendValues(out, invocation.fp8BodyInputs);
  appendValues(out, invocation.fp8BodyOutputs);
  appendValues(out, invocation.scalars);
  // The SCALAR_INTEGRAL slots' count, never their values: each value is the call's extent or argument, an interface
  // value outside artifact identity (ruling 9d592b03; a valueOnly iArg, ruling 4551550c). Their recipes are the
  // dispatch's integralScalarSources, which appendFamilyDerivedGraphs hashes.
  out.value(invocation.integralScalars.size());
  out.value(map.inputs.size());
  for (const KernelExprMapInput& input : map.inputs) {
    out.value(input.bound);
    out.value(input.valueBaked);
    out.value(input.stream);
    out.value(input.storage);
    out.value(input.viaOutput);
    out.value(input.constant);
    out.value(input.gathered);
    out.value(input.rawTruthiness);
    out.value(input.boundWord);
  }
  out.value(map.outputs.size());
  for (const KernelExprMapOutput& output : map.outputs) {
    out.value(output.storage);
    out.value(output.summed);
    appendValues(out, output.sumAxes);
    out.value(output.boolean);
  }
  const KernelExprIndexRead& indexRead = map.indexRead;
  out.value(indexRead.present);
  out.value(indexRead.allZero);
  out.value(indexRead.clamp);
  out.value(indexRead.tableStorage);
  appendValues(out, indexRead.tableStreams);
  out.value(indexRead.idStream);
  out.value(indexRead.idStorage);
  appendExprGraph(out, indexRead.address);
}

void appendNormProgram(EmissionBytes& out, const NormProgram& program) {
  out.sized(program.error);
  appendExprGraph(out, program.prologue);
  appendReducePasses(out, program.passes);
  appendExprGraph(out, program.epilogue);
  out.value(program.paramOutputs.size());
  for (const NormParamOutput& output : program.paramOutputs) {
    out.value(output.like);
    appendExprGraph(out, output.term);
    out.value(output.direct);
    out.value(output.perSlice);
  }
  out.value(program.streams);
  out.value(program.windowed);
  appendExprGraph(out, program.stagedTerm);
  out.value(program.stagedPass);
  appendValues(out, program.rowFolds);
  appendExprGraph(out, program.rowsEpilogue);
  out.value(program.gatherParam);
  appendExprGraph(out, program.gatherIndex);
  appendExprGraph(out, program.gatherTerm);
  out.value(program.positionInput);
}

void appendLossProgram(EmissionBytes& out, const LossReductionProgram& program) {
  out.sized(program.error);
  appendExprGraph(out, program.prologue);
  appendReducePasses(out, program.passes);
  out.value(program.outputs.size());
  for (const LossReductionOutput& output : program.outputs) {
    out.value(output.elementKind);
    appendExprGraph(out, output.epilogue);
    out.value(output.sumsToWeightsShape);
  }
}

void appendDenseRecurrenceProgram(EmissionBytes& out, const DenseRecurrenceProgram& program) {
  out.sized(program.error);
  out.value(program.kind);
  out.value(program.numGates);
  appendMatmulProgram(out, program.inputProjection);
  out.value(program.inputProjectionTransposeB);
  out.value(program.hasRecurrentProjection);
  appendMatmulProgram(out, program.recurrentProjection);
  out.value(program.hasCandidateRecurrentProjection);
  appendMatmulProgram(out, program.candidateRecurrentProjection);
  out.value(program.hasPeephole);
  appendExprGraph(out, program.gateActivation);
  appendValues(out, program.gateScalars);
  appendExprGraph(out, program.cellActivation);
  appendValues(out, program.cellScalars);
  appendExprGraph(out, program.stateCombine);
  appendValues(out, program.stateScalars);
  out.value(program.hasCellClip);
  out.value(program.cellClip);
  out.value(program.hasOutActivation);
  appendExprGraph(out, program.outActivation);
  appendValues(out, program.outScalars);
  out.value(program.hasOutputCombine);
  appendExprGraph(out, program.outputCombine);
  out.value(program.accumulatorType);
  out.value(program.outputType);
}

// A staged dispatch (stagesAsMatmul: matmul_bp, xw_plus_b_bp, an operand list, every RowGraph composite) runs its
// parts and combines instead of a program of its own, so each part is hashed as the full lowering contract it is,
// then the staging that wires them. Scratch element counts are extents and stay out.
void appendStagedParts(EmissionBytes& out, const RowDispatch& dispatch) {
  out.value(dispatch.matmulParts.size());
  for (const RowDispatch& part : dispatch.matmulParts) {
    appendLoweringContract(out, part);
    appendValues(out, part.partInputRoles);
    out.value(part.partOutputScratch);
    out.value(part.partMoreResultSinks.size());
    for (const RowDispatch::PartResultSink& sink : part.partMoreResultSinks) {
      out.value(sink.scratch);
      out.value(sink.realOutput);
    }
  }
  out.value(dispatch.matmulCombines.size());
  for (const MatmulScratchCombine& combine : dispatch.matmulCombines) {
    out.value(combine.op);
    out.value(combine.left);
    out.value(combine.right);
    out.value(combine.rightScale);
    out.value(combine.output);
    out.value(combine.leftIsRealInput);
  }
  appendValues(out, dispatch.matmulScratchTypes);
  appendValues(out, dispatch.matmulSequence);
  out.value(dispatch.matmulLoops.size());
  for (const RowDispatch::StageLoop& loop : dispatch.matmulLoops) {
    out.value(loop.first);
    out.value(loop.count);
    out.value(loop.trips);
  }
}

// THE central walk over every family's per-call derived programs. One case per RowProgramKind, no default: a new
// family fails the static_assert below until it states what it derives here (a case that appends nothing must say
// why), and a kind value outside the enumeration throws rather than hashing nothing.
void appendFamilyDerivedGraphs(EmissionBytes& out, const RowDispatch& d) {
  static_assert(kRowProgramKindCount == 49,
                "a RowProgramKind was added or removed: give it a case in appendFamilyDerivedGraphs (the per-call "
                "programs its describer holds on the RowDispatch), then update this count");
  // The bound scalar parameters every family's graphs read through SCALAR_PARAM.
  appendValues(out, d.scalars);
  // Each SCALAR_INTEGRAL slot's recipe, never the call's value of it: the values are extents and arguments the
  // SHAPE_TABLE binds per execution, outside artifact identity (ruling 9d592b03; a valueOnly iArg, ruling 4551550c).
  out.value(d.integralScalars.size());
  out.value(d.integralScalarSources.size());
  for (const RowDispatch::IntegralScalarSource& source : d.integralScalarSources) {
    out.value(source.op);
    out.value(source.ordinal);
    out.value(source.selector);
    out.value(source.hasDefault);
    out.value(source.defaultValue);
    out.value(source.valueOnly);
  }
  switch (d.kind) {
    case RowProgramKind::NATIVE:
      // No primitive program: the row runs as its native op.
      return;
    case RowProgramKind::MAP:
      appendMapPlan(out, d.map);
      return;
    case RowProgramKind::CAST:
      out.value(d.castPairs.size());
      for (const RowDispatch::CastPair& pair : d.castPairs) {
        out.value(pair.source);
        out.value(pair.program.step);
        out.value(pair.program.from);
        out.value(pair.program.to);
      }
      return;
    case RowProgramKind::REDUCE:
      out.sized(d.reduceProgram.error);
      appendReducePasses(out, d.reduceProgram.passes);
      appendValues(out, d.reduce.scalars);
      out.value(d.reduce.accumulatorType);
      return;
    case RowProgramKind::NORM:
      appendNormProgram(out, d.normProgram);
      return;
    case RowProgramKind::LOSS_REDUCTION:
      appendValues(out, d.loss.fp8BodyInputs);
      appendValues(out, d.loss.fp8BodyOutputs);
      appendLossProgram(out, d.lossProgram);
      return;
    case RowProgramKind::MATMUL:
      appendMatmulProgram(out, d.matmulProgram);
      appendMatmulProgram(out, d.matmul.program);
      appendExprGraph(out, d.matmul.listEpilogue);
      appendStagedParts(out, d);
      return;
    case RowProgramKind::ROW_GRAPH:
      appendStagedParts(out, d);
      return;
    case RowProgramKind::LINSPACE:
      appendExprGraph(out, d.linspace.positionBody);
      out.value(d.linspace.computeType);
      return;
    case RowProgramKind::ROTATION:
      // The rotation graphs are the row's (KernelSpec rotationElement/rotationAngle, hashed above); the dispatch
      // restates them at its contract's computation type.
      out.value(d.rotation.computationType);
      appendValues(out, d.rotation.scalars);
      return;
    case RowProgramKind::POSITION_BIAS:
      // The position-bias graph is the row's (KernelSpec positionBias, hashed above).
      appendValues(out, d.positionBias.scalars);
      return;
    case RowProgramKind::CONVOLUTION:
      out.sized(d.convolution.row != nullptr ? d.convolution.row->name : std::string());
      out.value(d.convolution.activation);
      appendExprGraph(out, d.convolution.epilogue);
      appendValues(out, d.convolution.scalars);
      return;
    case RowProgramKind::WINDOW:
      // A pooling window's epilogue is its convolution contract's; a resize window derives no graph.
      out.value(d.window.pooling);
      out.value(d.window.resize.kind);
      appendExprGraph(out, d.window.pool.contract.epilogue);
      appendValues(out, d.window.pool.contract.scalars);
      return;
    case RowProgramKind::DENSE_RECURRENCE:
      out.sized(d.denseRecurrence.row != nullptr ? d.denseRecurrence.row->name : std::string());
      appendDenseRecurrenceProgram(out, d.denseRecurrence.program);
      return;
    case RowProgramKind::RANDOM_GENERATION:
      out.value(d.randomGeneration.kind);
      out.value(d.randomGeneration.nativeAbi);
      out.value(d.randomGeneration.inverted);
      out.value(d.randomGeneration.probabilityPerElement);
      appendExprGraph(out, d.dropout.body);
      appendExprGraph(out, d.stochasticBiasSum.body);
      return;
    // These describers hold no per-call derived program on the RowDispatch: their lowering builds its graphs from
    // the contract's fields at emission (OrderTemplates' comparators and networks, ScanProgram, RecurrentScanProgram,
    // the attention, layout, constant-generation, token, einsum, solve, linalg, CTC, spatial, compaction, scatter,
    // updater, KV, vision-merge, TAD-move, copy and paged-KV stage programs), and those fields reach the fingerprint
    // through dispatchProgramMetadata's region.
    case RowProgramKind::ORDER:
    case RowProgramKind::ATTENTION:
    case RowProgramKind::RECURRENT_SCAN:
    case RowProgramKind::SCAN:
    case RowProgramKind::ARITHMETIC_SEQUENCE:
    case RowProgramKind::LAYOUT:
    case RowProgramKind::ONE_HOT:
    case RowProgramKind::EYE:
    case RowProgramKind::SEQUENCE_MASK:
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::BROADCAST_SHAPE:
    case RowProgramKind::REDUCTION_SHAPE:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::FILL:
    case RowProgramKind::SCALAR_FILL:
    case RowProgramKind::TOKEN_FILTER:
    case RowProgramKind::TOKEN_SAMPLER:
    case RowProgramKind::ATTENTION_BP:
    case RowProgramKind::EINSUM:
    case RowProgramKind::TRIANGULAR_SOLVE:
    case RowProgramKind::COMPACTION:
    case RowProgramKind::SCATTER_UPDATE:
    case RowProgramKind::OPTIMIZER_UPDATER:
    case RowProgramKind::SCATTER_INDEX:
    case RowProgramKind::LINALG:
    case RowProgramKind::CTC:
    case RowProgramKind::SPATIAL_TRANSFORM:
    case RowProgramKind::KV_CACHE_UPDATE:
    case RowProgramKind::KV_SCATTER:
    case RowProgramKind::KV_SCATTER_DYNAMIC:
    case RowProgramKind::VISION_EMBEDDING_MERGE:
    case RowProgramKind::TAD_SLOT_MOVE:
    case RowProgramKind::INDEPENDENT_COPY:
    case RowProgramKind::PAGED_KV_APPEND:
      return;
  }
  throw std::logic_error("loweringContractFingerprint: RowProgramKind " + std::to_string(static_cast<int>(d.kind)) +
                         " has no case in the per-family derived-program walk");
}

void appendLoweringContract(EmissionBytes& out, const RowDispatch& dispatch) {
  out.value(dispatch.kind);
  out.sized(dispatch.row != nullptr ? dispatch.row->name : std::string());
  const KernelSpec* program = dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row;
  out.value(program != nullptr);
  if (program != nullptr) appendProgramGraphs(out, *program);
  out.value(dispatch.compute);
  out.value(dispatch.storage);
  appendFamilyDerivedGraphs(out, dispatch);

  const DispatchProgramMetadata region = dispatchProgramMetadata(dispatch);
  out.sized(region.semantic);
  out.sized(region.reason);
  appendValues(out, region.inputs);
  appendValues(out, region.outputs);
  out.value(region.variadicInputs);
  out.value(region.variadicOutputs);
  size_t stated = 0;
  for (const ProgramAttribute& attribute : region.attributes)
    if (!programAttributeIsOperandExtent(attribute.name)) ++stated;
  out.value(stated);
  for (const ProgramAttribute& attribute : region.attributes)
    if (!programAttributeIsOperandExtent(attribute.name)) appendAttribute(out, attribute);
  out.value(region.contracts.size());
  for (const ContractSignature& contract : region.contracts) appendContract(out, contract);
}

}  // namespace

std::string loweringContractFingerprint(const std::vector<RowDispatch>& members) {
  EmissionBytes out;
  out.terminated(kLoweringContractFormat);
  out.value(members.size());
  for (const RowDispatch& member : members) appendLoweringContract(out, member);
  return sha256Hex(out.bytes().data(), out.bytes().size());
}

}  // namespace kernelspec
}  // namespace sd
