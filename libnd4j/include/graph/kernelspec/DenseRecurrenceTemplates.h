/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_DENSERECURRENCETEMPLATES_H
#define LIBND4J_KERNELSPEC_DENSERECURRENCETEMPLATES_H
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/ReduceContract.h>

#include <functional>
#include <string>
#include <vector>

// lstmLayer / gru / sru / Elman rnn (static_rnn, dynamic_rnn)'s build, written
// once over a carried Region
// (ScanTemplates.h's RecurrentScan section documents the Region; this
// template additionally applies a graph under its own SCALAR_PARAM list,
//   Value apply(const ExprGraph&, const std::vector<Value>&, const std::vector<double>& scalars),
// and, on the runtime-loop path, the invocation's indexed scratch,
//   Value scratchLoad(const Value& element);  void scratchStore(const Value& element, const Value& v)).
//
// The streamed schedule owns one batch row; the tensorized schedules (SRU's, and
// the cell schedule of lstmLayer / gru / Elman rnn, on a whole-space lane's
// TensorizedRegion) own [batch, hidden] as one iteration domain. All use this
// same DenseRecurrenceProgram and its ExprGraphs. Per step t (the program's pipeline), every gate's
// pre-activation is the x-side sum over k of
// x[t, b, k] * Wx[k, g*H + h] (sru: W[g*H + h, k]) plus its bias row, plus the
// h-side sum over k of h_{t-1}[k] * Wh[k, g*H + h]; gateActivation,
// cellActivation, stateCombine, outActivation and outputCombine then run as
// the program's graphs, in the accumulator type, with storage rounding at
// native materialization boundaries (including masked x and SRU's tanh(c)).
// Native runs these sums as BLAS mmul, so parity with native is ADR-0141's
// CONTRACT bound, not raw bits.
//
// Gate ordinals: LSTM_LAYER i=0 f=1 g=2 o=3; GRU reset=0 update=1
// candidate=2; SRU candidate=0 forget=1 reset=2 on the weight axis, while
// sru's bias [2*inSize] holds forget=0 reset=1 only (helpers/cpu/sru.cpp's
// sruCell). ELMAN_RNN has a single gate, ordinal 0 (program.numGates == 1):
// Wx is [nIn, nOut] and Wh is [nOut, nOut] with no gate axis to fold, and its
// bias [2*nOut] holds the x-side half at row 0 and the h-side half at row 1
// (helpers/impl/rnn.cpp's rnnCell), unlike every other kind's single bias row
// per gate. sru's x / h / c are [bS, inSize, time]; lstmLayer / gru / Elman
// rnn are TNS.
//
// Two schedules, chosen by the total unrolled term count (denseRecurrenceUnrolledTermCount,
// DenseRecurrenceContract.h), not by hidden/input individually:
//   bounded (denseRecurrenceUnrolledTermCount <= kDenseRecurrenceMaxUnrolledTermsPerStep):
//     h_{t-1} / c_{t-1} are the T loop's carried values and every gate sum is
//     unrolled when the program is emitted.
//   runtime-loop (above the budget, denseRecurrenceUncappedLiftable rows):
//     every sum is a LOOP; GRU/LSTM/ELMAN_RNN h_{t-1} or SRU c_{t-1} lives in
//     a two-slot scratch ring (step t reads slot t % 2 and writes slot
//     (t + 1) % 2, so no unit reads a value step t already overwrote), and
//     LSTM's c state uses one additional scratch slot.
namespace sd {
namespace kernelspec {

// The kernel operands and sizes of one dense-recurrence slot.
struct DenseRecurrenceGeometry {
  LongType seqLen = 0, batch = 0, input = 0, hidden = 0;
  int x = -1, mask = -1, wx = -1, wh = -1, bias = -1, bRc = -1, hInit = -1, cInit = -1;  // kernel inputs
  int wp = -1;  // LSTM_LAYER only: peephole weights Wp[3*nOut] ([2,3*nOut] bidirectional).
  int seqLenMask = -1;  // lstmLayer/gru's seqLen, Elman rnn's maxTimeStep -- NOT sru's dropout mask above.
  int hSeq = -1, hLast = -1, cLast = -1, cSeq = -1;                            // kernel outputs
  // lstmLayer's own IArgs (ADR-0159 item E / F3); gru/sru/Elman rnn never set these away from
  // their struct defaults (FORWARD/TNS -- DenseRecurrenceContract.cpp's describeGru/describeSru
  // never touch them, describeElmanRnn only ever maps timeMajor to TNS/NTS).
  DenseRecurrenceDataFormat dataFormat = DenseRecurrenceDataFormat::TNS;
  DenseRecurrenceDirection direction = DenseRecurrenceDirection::FORWARD;

  // Budget-based, not per-dimension: see denseRecurrenceUnrolledTermCount's own
  // banner comment (DenseRecurrenceContract.h) for why a flat hidden/input cap let
  // SRU's 3-gate 64x64 case (12,288 unrolled terms) through as "bounded".
  bool runtimeLoop(const DenseRecurrenceProgram& program) const {
    return denseRecurrenceUnrolledTermCount(program, hidden, input) > kDenseRecurrenceMaxUnrolledTermsPerStep;
  }
  // The runtime-loop path's two-slot recurrent-state ring.
  LongType hRingElements() const { return 2 * batch * hidden; }
  LongType scratchElements(const DenseRecurrenceProgram& program) const {
    return static_cast<LongType>(program.scratchRequest.slotCount) * batch * hidden;
  }
};

// acc + left * right, one term of a gate sum.
inline ExprGraph denseRecurrenceMacGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(2) + g.input(0) * g.input(1); });
}
// a + b: x-side + h-side, and a bias row.
inline ExprGraph denseRecurrenceAddGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
}
// a * b: GRU's reset-gated h_{t-1}.
inline ExprGraph denseRecurrenceMulGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); });
}
// round(a): native's own per-step NDArray materialization (helpers/cpu/sru.cpp's
// `c->assign(...)` then `activation(*c)`; helpers/impl/gru.cpp/lstmLayer.cpp's
// equivalent per-step assigns) rounds every intermediate gate/state/output value
// to the op's storage dtype as it goes, never carrying an unrounded accumulator-
// precision (FLOAT32/DOUBLE) value across a materialization boundary the way a
// bare `storageRound()` on an ExprGraph Expr would require -- this Region-level
// call applies it through the same `act`/`g.apply` mechanism as mac/add/mul so it
// works for every lane's own Region::Value type, not only the ExprGraph Expr one.
inline ExprGraph denseRecurrenceRoundGraph() {
  return exprGraphOf([](ExprGraph& g) { return storageRound(g.input(0)); });
}
// counter < length: the per-step seqLen/maxTimeStep "still inside the real
// sequence" predicate (ADR-0159 item E), evaluated in the integral gate
// domain (CarriedRegion::gate/gateLoad) -- the same domain
// RecurrentScanContract's own actualLen masking already uses
// (ScanTemplates.h). Mirrors impl/RecurrentScanContract.cpp's p.live exactly;
// this family keeps its own copy rather than including ScanTemplates.h, the
// same precedent impl/TokenPrograms.cpp and impl/RandomStageHooks.cpp already
// set for this identical comparison.
inline ExprGraph denseRecurrenceLiveGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
}
// counter + 1: advances the live-check counter by one step. Mirrors
// impl/RecurrentScanContract.cpp's p.advance exactly.
inline ExprGraph denseRecurrenceAdvanceGraph() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) + 1.0; });
}

// One graph evaluation the template makes, with its INPUT count and scalars.
// `gate`/`predicate` mirror ScanTemplates.h's RecurrentScanGraphUse exactly:
// `gate` routes admission through the integral position-domain LaneTypes
// (CarriedStageHooks.h's `gates`, not `values`) and `predicate` is passed
// through to admitGraph/admitBoundGraph the same way.
struct DenseRecurrenceGraphUse {
  const ExprGraph* graph = nullptr;
  int inputs = 0;
  const std::vector<double>* scalars = nullptr;
  const char* what = "";
  bool gate = false;
  bool predicate = false;
};

// Every graph the template evaluates for `program`; admission walks this.
// The three arithmetic graphs are the caller's (denseRecurrenceMacGraph /
// AddGraph / MulGraph values it also emits with).
inline std::vector<DenseRecurrenceGraphUse> denseRecurrenceGraphUses(const DenseRecurrenceProgram& program,
                                                                     const ExprGraph& mac, const ExprGraph& add,
                                                                     const ExprGraph& mul, const ExprGraph& round,
                                                                     const std::vector<double>& none,
                                                                     bool hasInputMask = false,
                                                                     bool hasSeqLenMask = false,
                                                                     const ExprGraph* live = nullptr,
                                                                     const ExprGraph* advance = nullptr) {
  const bool lstm = program.kind == DenseRecurrenceOpKind::LSTM_LAYER;
  const bool gru = program.kind == DenseRecurrenceOpKind::GRU;
  const bool sru = program.kind == DenseRecurrenceOpKind::SRU;
  const bool elman = program.kind == DenseRecurrenceOpKind::ELMAN_RNN;
  std::vector<DenseRecurrenceGraphUse> uses{
      {&mac, 3, &none, "gate sum"},
      {&add, 2, &none, "gate add"},
      // inputArity() (KernelExpr.h: "highest referenced INPUT ordinal + 1"),
      // not a hand-kept literal: gru's linearBeforeReset==false cellActivation
      // (gruCellActivationNotLinearBeforeReset) is 2 inputs without a wired
      // bRc and 3 with one (describeGru's args.bRcInput >= 0), so a fixed
      // "gru ? 2 : 3" can no longer state this row's real arity. stateCombine
      // is the same story: ELMAN_RNN's is cellActivationIdentity() (1 input),
      // unlike every other kind's 3/4, so this also reads inputArity() rather
      // than a hardcoded "lstm ? 4 : 3".
      {&program.cellActivation, program.cellActivation.inputArity(), &program.cellScalars, "cellActivation"},
      {&program.stateCombine, program.stateCombine.inputArity(), &program.stateScalars, "stateCombine"},
      // Every kind rounds its own state to storage dtype right after
      // stateCombine (see emitDenseRecurrenceProgram's own banner comment),
      // and rounds output again after outputCombine/outActivation/passthrough.
      {&round, 1, &none, "storage round"}};
  // ELMAN_RNN has no gate: gateActivation is never applied (describeElmanRnn
  // leaves it default-constructed), so admitting it here would wrongly bind
  // an empty graph -- every other kind applies it 2-3 times per step.
  if (!elman) uses.push_back({&program.gateActivation, 1, &program.gateScalars, "gateActivation"});
  if (gru && program.hasCandidateRecurrentProjection) uses.push_back({&mul, 2, &none, "reset gate"});
  if (sru && hasInputMask) uses.push_back({&mul, 2, &none, "SRU masked input"});
  if (lstm && program.hasPeephole) uses.push_back({&mul, 2, &none, "peephole"});
  if (program.hasOutActivation) uses.push_back({&program.outActivation, 1, &program.outScalars, "outActivation"});
  if (program.hasOutputCombine) uses.push_back({&program.outputCombine, lstm ? 2 : 3, &none, "outputCombine"});
  // seqLen/maxTimeStep masking (ADR-0159 item E, F2): LSTM_LAYER/GRU/ELMAN_RNN
  // only -- sru has no seqLen operand at all (its own `mask` above is an
  // unrelated dropout mask, hasInputMask's own use).
  if (hasSeqLenMask && live != nullptr && advance != nullptr) {
    uses.push_back({live, 2, &none, "seqLen live", /*gate=*/true, /*predicate=*/true});
    uses.push_back({advance, 1, &none, "seqLen advance", /*gate=*/true, /*predicate=*/false});
  }
  return uses;
}

// Why the slot's operands / sizes cannot run either schedule, or empty.
inline std::string denseRecurrenceShapeReason(const DenseRecurrenceContract& contract,
                                              const DenseRecurrenceGeometry& s) {
  if (!contract.program.ok()) return contract.program.error;
  if (!contract.reason.empty()) return contract.reason;
  const DenseRecurrenceProgram& program = contract.program;
  const bool sru = program.kind == DenseRecurrenceOpKind::SRU;
  if (program.kind == DenseRecurrenceOpKind::NONE) return "dense recurrence names no op kind";
  if (s.x < 0 || s.wx < 0) return "dense recurrence x / Wx are not kernel inputs";
  if (program.hasRecurrentProjection && s.wh < 0) return "dense recurrence Wh is not a kernel input";
  if (sru && (s.hSeq < 0 || s.cSeq < 0)) return "sru writes both its h and c sequences";
  if (s.hSeq < 0 && s.hLast < 0 && s.cLast < 0) return "dense recurrence writes no output";
  if (s.seqLen <= 0 || s.batch <= 0 || s.input <= 0 || s.hidden <= 0) return "dense recurrence has an empty extent";
  if (s.runtimeLoop(program)) {
    if (!denseRecurrenceUncappedLiftable(contract))
      return "dense recurrence above kDenseRecurrenceMaxUnrolledTermsPerStep runs only for "
             "denseRecurrenceUncappedLiftable rows";
  }
  return "";
}

// A whole-space DenseRecurrence still evaluates this same contract's gate,
// state, output and storage-rounding ExprGraphs. Its region axis is [batch,
// hidden]; input-feature and time ordinals are scalar SSA loop values, and
// complete state/output tensors are the functional while tuple. This is the
// shared algorithmic template, not a backend-owned SRU expansion. SRU has no
// recurrent projection (every gate reads x alone), so its schedule below carries
// only c_{t-1} and the two sequence outputs; the kinds with a recurrent
// projection (lstmLayer, gru, Elman rnn) run emitDenseRecurrenceTensorizedCellProgram.
template <typename Region>
void emitDenseRecurrenceTensorizedSruProgram(Region& g, const DenseRecurrenceProgram& program,
                                             const DenseRecurrenceGeometry& s, const ExprGraph& mac,
                                             const ExprGraph& add, const ExprGraph& mul, const ExprGraph& round,
                                             const typename Region::Index& batch) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const std::vector<double> none;
  if (program.kind != DenseRecurrenceOpKind::SRU)
    THROW_EXCEPTION("the tensorized SRU schedule was reached by a program that is not SRU");

  const LongType H = s.hidden;
  const int candidateGate = 0, forgetGate = 1, resetGate = 2;
  const auto& domain = g.domainShape();
  const Index features = g.featureCoordinate();
  const auto column = [&](LongType gate, const Index& h) { return g.add(g.index(gate * H), h); };
  const auto sequenceCoordinates = [&](const Index& t, const Index& feature) {
    return Indices{batch, feature, g.broadcastIndex(t, domain)};
  };
  const auto xValue = [&](const Index& t, const Index& feature) {
    Value x = g.load(s.x, sequenceCoordinates(t, feature));
    if (s.mask >= 0) {
      const Value mask = g.load(s.mask, Indices{batch, feature});
      x = g.apply(mul, Values{x, mask}, none);
      // Native materializes masked x in the input storage type before both
      // projection and residual output. Keep that boundary before widening.
      x = g.apply(round, Values{x}, none);
    }
    return x;
  };
  const auto weight = [&](LongType gate, const Index& h, const Index& k) {
    return program.inputProjectionTransposeB ? g.load(s.wx, Indices{column(gate, h), k})
                                             : g.load(s.wx, Indices{k, column(gate, h)});
  };
  const auto withBias = [&](Value accumulator, LongType biasRow, const Index& h) {
    if (s.bias >= 0 && biasRow >= 0)
      accumulator = g.apply(add, Values{accumulator, g.load(s.bias, Indices{column(biasRow, h)})}, none);
    return accumulator;
  };
  // Native builds a T-typed matmul result z, then T-typed z+b gate inputs;
  // preserve both materialization points before applying sigmoid below.
  const auto xSide = [&](const Index& t, LongType gate, const Index& h) {
    const Value sum = g.loop(s.input, Values{g.zero(domain)}, [&](const Index& k, const Values& carried) {
      return Values{g.apply(mac, Values{xValue(t, k), weight(gate, h, k), carried[0]}, none)};
    })[0];
    const Value projected = g.apply(round, Values{sum}, none);
    const LongType biasRow = gate == forgetGate ? 0 : (gate == resetGate ? 1 : -1);
    return g.apply(round, Values{withBias(projected, biasRow, h)}, none);
  };

  Value initialState = s.cInit >= 0 ? g.load(s.cInit, Indices{}) : g.zero(domain);
  const SlotOperand& hOutput = g.d.slot.outputs.at(static_cast<size_t>(s.hSeq));
  const SlotOperand& cOutput = g.d.slot.outputs.at(static_cast<size_t>(s.cSeq));
  const Value initialH = g.fullOutput(s.hSeq, 0.0);
  const Value initialC = g.fullOutput(s.cSeq, 0.0);
  const Values last = g.loop(s.seqLen, Values{initialState, initialH, initialC},
                             [&](const Index& t, const Values& carried) -> Values {
    const Value forgetRaw = g.apply(program.gateActivation,
                                    Values{xSide(t, forgetGate, features)}, program.gateScalars);
    const Value forget = g.apply(round, Values{forgetRaw}, none);
    const Value resetRaw = g.apply(program.gateActivation,
                                   Values{xSide(t, resetGate, features)}, program.gateScalars);
    const Value reset = g.apply(round, Values{resetRaw}, none);
    const Value candidate = g.apply(program.cellActivation,
                                    Values{xSide(t, candidateGate, features)}, program.cellScalars);
    const Value rawState = g.apply(program.stateCombine, Values{forget, candidate, carried[0]},
                                   program.stateScalars);
    const Value state = g.apply(round, Values{rawState}, none);
    const Value activatedRaw = program.hasOutActivation
                                   ? g.apply(program.outActivation, Values{state}, program.outScalars)
                                   : state;
    // Match the central scalar template's SRU output activation ordering: the
    // state is rounded first, then tanh(state) and the combined output each
    // materialize independently in storage dtype.
    const Value activated = g.apply(round, Values{activatedRaw}, none);
    Value output = program.hasOutputCombine
                       ? g.apply(program.outputCombine, Values{reset, activated, xValue(t, features)}, none)
                       : activated;
    output = g.apply(round, Values{output}, none);

    const Indices outputCoordinates{batch, features, g.broadcastIndex(t, domain)};
    const Value nextH = g.scatterOutput(s.hSeq, carried[1], outputCoordinates, output);
    const Value nextC = g.scatterOutput(s.cSeq, carried[2], outputCoordinates, state);
    return Values{state, nextH, nextC};
  }, 3 * s.input);  // one round holds the three gates' x-side loops (s.input rounds each): its weight on a tracing lane
  if (last.size() != 3 || hOutput.shape.empty() || cOutput.shape.empty())
    THROW_EXCEPTION("tensorized SRU loop did not return its state and both sequence outputs");
  g.store(s.hSeq, Indices{}, last[1]);
  g.store(s.cSeq, Indices{}, last[2]);
}

// The tensorized schedule of the kinds that carry a recurrent projection (lstmLayer, gru, Elman rnn): the bounded
// scalar schedule (emitDenseRecurrenceScalarProgram, below) with its one batch row replaced by the whole [batch, hidden]
// domain. Every domain element (b, u) is hidden unit u of batch row b, so a gate's x-side sum, its h-side sum and every
// gate / state / output step are the SAME ExprGraphs over the domain's tensors, in the scalar schedule's order and
// materialization points. The sums are LOOPs over k (the input features, then the hidden units) accumulating serially
// in ascending k through the same `mac` graph as the scalar schedule's unrolled sum; the gates of a step share one loop
// per side, each accumulator still its own serial sum. h_{t-1} (and lstmLayer's c_{t-1}) is a carried [batch, hidden]
// tensor, read at hidden unit k by every unit through Region::column. The sequence outputs and the final states ride
// the loop tuple as output-shaped tensors (Region::scatterOutput) and every output is written once, whole, after the
// last pass, so a bidirectional layer's backward pass continues from the forward pass's tensors (SUM reads them back
// through Region::readCarried). seqLen masking, every dataFormat, FORWARD / BACKWARD / bidirectional directions and the
// peephole are the scalar schedule's own: the counter is carried, the live / advance graphs are the contract's, and a
// backward walk's time index is index arithmetic over the per-batch length (Region::selectIndex in the integral gate
// domain). The loops are cut into the stages a lane that traces its loop holds (Region::loop); a lane with a device loop
// runs each as one loop whatever its trip count, so no size is declined here (the runtime-loop schedule's scratch ring
// exists only for a streamed lane).
template <typename Region>
void emitDenseRecurrenceTensorizedCellProgram(Region& g, const DenseRecurrenceProgram& program,
                                              const DenseRecurrenceGeometry& s, const ExprGraph& mac,
                                              const ExprGraph& add, const ExprGraph& mul, const ExprGraph& round) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const std::vector<double> none;
  const bool lstm = program.kind == DenseRecurrenceOpKind::LSTM_LAYER;
  const bool gru = program.kind == DenseRecurrenceOpKind::GRU;
  const bool elman = program.kind == DenseRecurrenceOpKind::ELMAN_RNN;
  if (!lstm && !gru && !elman)
    THROW_EXCEPTION("the tensorized cell schedule was reached by a program that is not lstmLayer, gru or Elman rnn");

  const LongType H = s.hidden;
  // The weight axis's gates: lstmLayer i=0 f=1 candidate=2 o=3, gru reset=0 update=1 candidate=2, Elman rnn's one gate.
  const int gI = 0, gF = 1, gCandidate = 2, gO = 3;
  const int gReset = 0, gUpdate = 1;
  const std::vector<LongType> gates = lstm ? std::vector<LongType>{gI, gF, gCandidate, gO}
                                           : (gru ? std::vector<LongType>{gReset, gUpdate, gCandidate}
                                                  : std::vector<LongType>{0});
  const bool backward = lstm && s.direction == DenseRecurrenceDirection::BACKWARD;
  const bool bidirectional = lstm && s.direction != DenseRecurrenceDirection::FORWARD &&
                             s.direction != DenseRecurrenceDirection::BACKWARD;
  const int passCount = bidirectional ? 2 : 1;
  const bool hasSeqLenMask = s.seqLenMask >= 0;
  // lstmLayer adds the bias to the finished (x*Wx + h*Wr) sum; gru and Elman rnn add it to the x-side projection.
  const bool biasAfterRecurrent = lstm;
  // The sum loops one step traces: the input features, the hidden units, and gru's gated candidate sum.
  const LongType stepRounds = s.input + H + (gru && program.hasCandidateRecurrentProjection ? H : 0);

  const auto& domain = g.domainShape();
  const Index batch = g.batchCoordinate();
  const Index unit = g.featureCoordinate();
  const auto at = [&](LongType v) { return g.index(v); };
  const auto column = [&](LongType gate, const Index& h) { return g.add(at(gate * H), h); };
  // dataFormat-aware x / h sequence coordinate order: TNS/T2NS [t, batch, feature], NTS [batch, t, feature], NST
  // [batch, feature, t].
  const auto seq = [&](const Index& t, const Index& feature) -> Indices {
    if (s.dataFormat == DenseRecurrenceDataFormat::NTS) return Indices{batch, t, feature};
    if (s.dataFormat == DenseRecurrenceDataFormat::NST) return Indices{batch, feature, t};
    return Indices{t, batch, feature};
  };
  // directionMode CONCAT: the passes own adjacent column ranges of the one 2*nOut-wide output; EXTRA_DIM: a pass per
  // slot of the [sL, 2, bS, nOut] output; SUM shares the coordinates of both passes (and reads pass 0's value back).
  const auto outputCoordsOf = [&](const Index& t, int pass) -> Indices {
    if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT) {
      const Index column2 = pass == 0 ? unit : g.add(unit, at(H));
      if (s.dataFormat == DenseRecurrenceDataFormat::NTS) return Indices{batch, t, column2};
      if (s.dataFormat == DenseRecurrenceDataFormat::NST) return Indices{batch, column2, t};
      return Indices{t, batch, column2};
    }
    if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM)
      return Indices{t, at(pass), batch, unit};
    return seq(t, unit);
  };
  // hL / cL / hInit / cInit of ANY bidirectional mode are [2, bS, nOut]: a leading direction slot per pass.
  const auto perPassState = [&](int pass) -> Indices {
    return bidirectional ? Indices{at(pass), batch, unit} : Indices{batch, unit};
  };
  const auto passLead = [&](Indices coords, int pass) {
    if (bidirectional) coords.insert(coords.begin(), at(pass));
    return coords;
  };
  const auto weight = [&](LongType gate, const Index& k, int pass) {
    return g.load(s.wx, passLead(program.inputProjectionTransposeB ? Indices{column(gate, unit), k}
                                                                    : Indices{k, column(gate, unit)}, pass));
  };
  const auto recurrentWeight = [&](LongType gate, const Index& k, int pass) {
    return g.load(s.wh, passLead(Indices{k, column(gate, unit)}, pass));
  };
  const auto bRcValue = [&](int pass) { return g.load(s.bRc, passLead(Indices{unit}, pass)); };
  // Wp[3*nOut] ([2, 3*nOut] bidirectional): wpGate 0/1/2 is i/f/o, Wp's own 3-wide slice order (not the 4-wide gates').
  const auto wpValue = [&](LongType wpGate, int pass) { return g.load(s.wp, passLead(Indices{column(wpGate, unit)}, pass)); };
  const auto withBias = [&](Value acc, LongType biasRow, int pass) {
    if (s.bias >= 0 && biasRow >= 0)
      acc = g.apply(add, Values{acc, g.load(s.bias, passLead(Indices{column(biasRow, unit)}, pass))}, none);
    return acc;
  };
  // Wp[wpGate] * cValue joins a gate's raw preactivation when the call wired the peephole connections: c_{t-1} for the
  // i / f gates, the JUST-COMPUTED c_t for o (DenseRecurrenceContract.h's hasPeephole).
  const auto withPeephole = [&](const Value& preact, LongType wpGate, int pass, const Value& cValue) -> Value {
    if (!program.hasPeephole) return preact;
    return g.apply(add, Values{preact, g.apply(mul, Values{cValue, wpValue(wpGate, pass)}, none)}, none);
  };
  const auto initState = [&](int src, int pass) -> Value { return src >= 0 ? g.load(src, perPassState(pass)) : g.zero(domain); };
  const auto act = [&](const ExprGraph& graph, const Values& inputs, const std::vector<double>& scalars) {
    return g.apply(graph, inputs, scalars);
  };
  // A value native stores in a storage-typed array before its next use (the gate activations, gru's r * hI, lstmLayer's
  // activation(c)); the preactivation sums that feed them stay in the accumulator type.
  const auto stored = [&](const Value& value) { return g.apply(round, Values{value}, none); };
  // The real buffer position step t reads / writes. A pure BACKWARD walk anchors at the END of the buffer even when
  // seqLen masks it short (sL-1-t); a bidirectional pass's backward half anchors at the beginning like its forward half
  // (limit-1-t while live, t past the live region -- whose value is discarded by the zeroing below -- so the index stays
  // in bounds), the same per-batch length comparison the freeze and zero below gate on.
  const auto actualTimeOf = [&](const Index& t, bool passBackward, const Value& length) -> Index {
    if (!passBackward) return t;
    if (bidirectional && hasSeqLenMask) {
      const Index now = g.broadcastIndex(t, domain);
      const Value live = g.gate(denseRecurrenceLiveGraph(), Values{now, length});
      return g.selectIndex(live, g.add(g.add(length, at(-1)), g.scale(now, -1)), now);
    }
    return g.add(at(s.seqLen - 1), g.scale(t, -1));
  };

  Value hSeq, cSeq, hLast, cLast;  // output-shaped tensors, carried across the passes, written once at the end
  if (s.hSeq >= 0) hSeq = g.fullOutput(s.hSeq, 0.0);
  if (s.cSeq >= 0) cSeq = g.fullOutput(s.cSeq, 0.0);
  if (s.hLast >= 0) hLast = g.fullOutput(s.hLast, 0.0);
  if (lstm && s.cLast >= 0) cLast = g.fullOutput(s.cLast, 0.0);

  for (int pass = 0; pass < passCount; ++pass) {
    const bool passBackward = backward || (bidirectional && pass == 1);
    Value length;
    if (hasSeqLenMask) length = g.gateLoad(s.seqLenMask, Indices{batch});

    // The loop tuple: h_{t-1}, lstmLayer's c_{t-1}, the live counter, then the sequence output tensors.
    Values initial;
    initial.push_back(initState(s.hInit, pass));
    if (lstm) initial.push_back(initState(s.cInit, pass));
    const size_t counterAt = initial.size();
    if (hasSeqLenMask) initial.push_back(g.gateConstant(0.0));
    const size_t hSeqAt = initial.size();
    if (s.hSeq >= 0) initial.push_back(hSeq);
    const size_t cSeqAt = initial.size();
    if (s.cSeq >= 0) initial.push_back(cSeq);

    const Values last = g.loop(s.seqLen, initial, [&](const Index& t, const Values& carried) -> Values {
      const Value& hPrev = carried[0];
      const Value cPrev = lstm ? carried[1] : Value();
      Value live;
      if (hasSeqLenMask) live = g.gate(denseRecurrenceLiveGraph(), Values{carried[counterAt], length});
      const auto maybeFreeze = [&](const Value& computed, const Value& previous) {
        return hasSeqLenMask ? g.select(live, computed, previous) : computed;
      };
      const auto maybeZero = [&](const Value& computed) {
        return hasSeqLenMask ? g.select(live, computed, g.zero(domain)) : computed;
      };
      const Index time = actualTimeOf(t, passBackward, length);

      // The x-side sums of every gate: sum over k of x[t, b, k] * Wx[k, gate*H + u].
      const Values xSums = g.loop(s.input, Values(gates.size(), g.zero(domain)),
                                  [&](const Index& k, const Values& sums) -> Values {
        const Value x = g.load(s.x, seq(time, k));
        Values next;
        for (size_t i = 0; i < gates.size(); ++i)
          next.push_back(g.apply(mac, Values{x, weight(gates[i], k, pass), sums[i]}, none));
        return next;
      });
      const auto xSide = [&](size_t i) { return withBias(xSums[i], biasAfterRecurrent ? -1 : gates[i], pass); };
      // The h-side sums over `over`'s gates of `state`: sum over k of state[b, k] * Wh[k, gate*H + u].
      const auto hSums = [&](const Value& state, const std::vector<LongType>& over) -> Values {
        return g.loop(H, Values(over.size(), g.zero(domain)), [&](const Index& k, const Values& sums) -> Values {
          const Value hk = g.column(state, k);
          Values next;
          for (size_t i = 0; i < over.size(); ++i)
            next.push_back(g.apply(mac, Values{hk, recurrentWeight(over[i], k, pass), sums[i]}, none));
          return next;
        });
      };

      // state / output round to storage dtype before they are carried or consumed, native's own per-step
      // materialization (the scalar schedule's note on sru's `c->assign(...)` then `activation(*c)`).
      Value state, output;
      if (lstm) {
        const Values recurrent = hSums(hPrev, gates);
        Values preact;
        for (size_t i = 0; i < gates.size(); ++i)
          preact.push_back(withBias(g.apply(add, Values{xSums[i], recurrent[i]}, none), gates[i], pass));
        const Value iPre = withPeephole(preact[0], 0, pass, cPrev);
        const Value fPre = withPeephole(preact[1], 1, pass, cPrev);
        const Value ig = stored(act(program.gateActivation, Values{iPre}, program.gateScalars));
        const Value fg = stored(act(program.gateActivation, Values{fPre}, program.gateScalars));
        const Value cg = stored(act(program.cellActivation, Values{preact[2]}, program.cellScalars));
        const Value rawState = act(program.stateCombine, Values{ig, fg, cg, cPrev}, program.stateScalars);
        state = act(round, Values{rawState}, none);
        // Peephole's o-term uses THIS step's just-computed state, so og follows stateCombine and its round.
        const Value oPre = withPeephole(preact[3], 2, pass, state);
        const Value og = stored(act(program.gateActivation, Values{oPre}, program.gateScalars));
        const Value activated = program.hasOutActivation
                                    ? stored(act(program.outActivation, Values{state}, program.outScalars))
                                    : state;
        output = program.hasOutputCombine ? act(program.outputCombine, Values{og, activated}, none) : activated;
      } else if (gru) {
        // With a candidate recurrent projection (linearBeforeReset == false) the candidate's h-side sum runs over
        // r * h_{t-1}, so it follows the reset gate; otherwise all three gates read h_{t-1} in one loop and bRc joins
        // the candidate's h-side sum before the activation (helpers/impl/gru.cpp).
        const bool projected = program.hasCandidateRecurrentProjection;
        const Values recurrent = hSums(hPrev, projected ? std::vector<LongType>{gReset, gUpdate} : gates);
        const Value reset = stored(act(program.gateActivation, Values{g.apply(add, Values{xSide(0), recurrent[0]}, none)},
                                       program.gateScalars));
        const Value update = stored(act(program.gateActivation,
                                        Values{g.apply(add, Values{xSide(1), recurrent[1]}, none)},
                                        program.gateScalars));
        Value candidate;
        if (projected) {
          const Value gatedPrev = stored(g.apply(mul, Values{hPrev, reset}, none));
          const Values gated = hSums(gatedPrev, std::vector<LongType>{gCandidate});
          Values candidateInputs{xSide(2), gated[0]};
          if (s.bRc >= 0) candidateInputs.push_back(bRcValue(pass));
          candidate = act(program.cellActivation, candidateInputs, program.cellScalars);
        } else {
          Value recurrentCandidate = recurrent[2];
          if (s.bRc >= 0) recurrentCandidate = g.apply(add, Values{recurrentCandidate, bRcValue(pass)}, none);
          candidate = act(program.cellActivation, Values{xSide(2), recurrentCandidate, reset}, program.cellScalars);
        }
        candidate = stored(candidate);
        state = act(round, Values{act(program.stateCombine, Values{update, candidate, hPrev}, program.stateScalars)},
                    none);
        output = state;
      } else {
        // Elman rnn: zx (the x-side sum with bias row 0), zh (the raw recurrent sum) and bias row 1, the recurrent half,
        // are cellActivation's three inputs (DenseRecurrenceContract.h's ELMAN_RNN banner).
        const Values recurrent = hSums(hPrev, gates);
        Values cellInputs{xSide(0), recurrent[0]};
        if (s.bias >= 0) cellInputs.push_back(g.load(s.bias, Indices{column(1, unit)}));
        const Value ht = act(program.cellActivation, cellInputs, program.cellScalars);
        state = act(round, Values{act(program.stateCombine, Values{ht}, program.stateScalars)}, none);
        output = state;
      }

      const Value roundedOutput = act(round, Values{output}, none);
      Values next;
      next.push_back(maybeFreeze(roundedOutput, hPrev));
      if (lstm) next.push_back(maybeFreeze(state, cPrev));
      if (hasSeqLenMask) next.push_back(g.gate(denseRecurrenceAdvanceGraph(), Values{carried[counterAt]}));
      if (s.hSeq >= 0) {
        const Value storeOutput = maybeZero(roundedOutput);
        const Indices coords = outputCoordsOf(time, pass);
        Value written = storeOutput;
        if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM && pass == 1) {
          // Native sums two independently rounded, independently masked buffers (`*h += *hBwd`): pass 0 already wrote its
          // own (possibly masked-zero) value at this coordinate, and this pass adds its own to what the tensor holds.
          written = act(round, Values{g.apply(add, Values{g.readCarried(s.hSeq, carried[hSeqAt], coords), storeOutput},
                                              none)},
                        none);
        }
        next.push_back(g.scatterOutput(s.hSeq, carried[hSeqAt], coords, written));
      }
      if (s.cSeq >= 0) next.push_back(g.scatterOutput(s.cSeq, carried[cSeqAt], seq(time, unit), state));
      return next;
    }, stepRounds);

    if (s.hSeq >= 0) hSeq = last[hSeqAt];
    if (s.cSeq >= 0) cSeq = last[cSeqAt];
    // lstmLayer with a zero length writes hL / cL as a hard zero (nullify), never an hInit / cInit passthrough
    // (helpers/impl/lstmLayer.cpp's lstmLayerTimeLoop) -- unlike Elman rnn, whose final h naturally stays at its carried
    // initial value, which the freeze above already reproduces. `nonEmpty` is the same live graph over (0, length).
    Value nonEmpty;
    if (hasSeqLenMask && lstm) nonEmpty = g.gate(denseRecurrenceLiveGraph(), Values{g.gateConstant(0.0), length});
    const auto finalOf = [&](const Value& value) -> Value {
      return hasSeqLenMask && lstm ? g.select(nonEmpty, value, g.zero(domain)) : value;
    };
    if (s.hLast >= 0) hLast = g.scatterOutput(s.hLast, hLast, perPassState(pass), finalOf(last[0]));
    if (lstm && s.cLast >= 0) cLast = g.scatterOutput(s.cLast, cLast, perPassState(pass), finalOf(last[1]));
  }
  if (s.hSeq >= 0) g.store(s.hSeq, Indices{}, hSeq);
  if (s.cSeq >= 0) g.store(s.cSeq, Indices{}, cSeq);
  if (s.hLast >= 0) g.store(s.hLast, Indices{}, hLast);
  if (lstm && s.cLast >= 0) g.store(s.cLast, Indices{}, cLast);
}

// The tensorized schedule of `program`: SRU's own, or the cell schedule of the kinds with a recurrent projection.
template <typename Region>
void emitDenseRecurrenceTensorizedProgram(Region& g, const DenseRecurrenceProgram& program,
                                          const DenseRecurrenceGeometry& s, const ExprGraph& mac,
                                          const ExprGraph& add, const ExprGraph& mul, const ExprGraph& round,
                                          const typename Region::Index& batch) {
  if (program.kind == DenseRecurrenceOpKind::SRU)
    emitDenseRecurrenceTensorizedSruProgram(g, program, s, mac, add, mul, round, batch);
  else
    emitDenseRecurrenceTensorizedCellProgram(g, program, s, mac, add, mul, round);
}

template <typename Region>
void emitDenseRecurrenceScalarProgram(Region& g, const DenseRecurrenceProgram& program,
                                      const DenseRecurrenceGeometry& s, const ExprGraph& mac, const ExprGraph& add,
                                      const ExprGraph& mul, const ExprGraph& round,
                                      const typename Region::Index& batch);

template <typename Region>
void emitDenseRecurrenceProgram(Region& g, const DenseRecurrenceProgram& program,
                                const DenseRecurrenceGeometry& s, const ExprGraph& mac, const ExprGraph& add,
                                const ExprGraph& mul, const ExprGraph& round,
                                const typename Region::Index& batch) {
  if constexpr (Region::tensorized)
    emitDenseRecurrenceTensorizedProgram(g, program, s, mac, add, mul, round, batch);
  else
    emitDenseRecurrenceScalarProgram(g, program, s, mac, add, mul, round, batch);
}

template <typename Region>
void emitDenseRecurrenceScalarProgram(Region& g, const DenseRecurrenceProgram& program,
                                      const DenseRecurrenceGeometry& s, const ExprGraph& mac, const ExprGraph& add,
                                      const ExprGraph& mul, const ExprGraph& round,
                                      const typename Region::Index& batch) {
  using Value = typename Region::Value;
  using Index = typename Region::Index;
  using Values = std::vector<Value>;
  using Indices = std::vector<Index>;
  const std::vector<double> none;
  const bool lstm = program.kind == DenseRecurrenceOpKind::LSTM_LAYER;
  const bool gru = program.kind == DenseRecurrenceOpKind::GRU;
  const bool sru = program.kind == DenseRecurrenceOpKind::SRU;
  const bool elman = program.kind == DenseRecurrenceOpKind::ELMAN_RNN;
  const LongType H = s.hidden;
  const int gI = 0, gF = 1, gO = 3;
  const int gCandidate = sru ? 0 : 2;
  const int gReset = gru ? 0 : 2;
  const int gUpdate = 1;
  const int sruForget = 1;
  // lstmLayer only (F3): gru/sru/Elman rnn never set direction away from
  // FORWARD or dataFormat away from TNS/NTS (DenseRecurrenceContract.cpp's
  // describeGru/describeSru never touch either field; describeElmanRnn only
  // maps timeMajor to TNS/NTS, direction stays FORWARD). BACKWARD walks the
  // real buffer position sL-1-t for every t -- unmasked AND masked, since a
  // masked backward walk's real data sits at the END of the buffer
  // ([sL-limit, sL)), matching helpers/impl/lstmLayer.cpp's backward
  // branches (lstmLayerTimeLoop) exactly: they start at sL-1 and stop at
  // sL-limit, never re-aligned to limit-1. Bidirectional (SUM/CONCAT/
  // EXTRA_DIM) runs the forward and backward passes as two fully independent
  // single-direction computations -- the same two lstmLayerTimeLoop calls
  // generic/nn/recurrent/lstmLayer.cpp makes over Wx/Wr/Wp/b/hI/cI's
  // direction-0/direction-1 slices -- combined only where the output is
  // written (see the combine lambdas below).
  const bool backward = lstm && s.direction == DenseRecurrenceDirection::BACKWARD;
  const bool bidirectional = lstm && s.direction != DenseRecurrenceDirection::FORWARD &&
                             s.direction != DenseRecurrenceDirection::BACKWARD;
  const int passCount = bidirectional ? 2 : 1;
  // seqLen/maxTimeStep masking (ADR-0159 item E, F2): LSTM_LAYER/GRU/
  // ELMAN_RNN only -- sru has no seqLen operand (its own s.mask above is an
  // unrelated dropout mask).
  const bool hasSeqLenMask = s.seqLenMask >= 0 && (lstm || gru || elman);
  const auto at = [&](LongType v) { return g.index(v); };
  const auto column = [&](LongType gate, const Index& h) { return g.add(at(gate * H), h); };
  // dataFormat-aware x / h / c sequence coordinate order: TNS/T2NS
  // [t, batch, feature], NTS [batch, t, feature], NST [batch, feature, t]
  // (sru's own fixed [bS, inSize, time] layout carries no dataFormat arg at
  // all and always uses NST's coordinate order).
  const auto seq = [&](const Index& t, const Index& feature) -> Indices {
    if (sru) return Indices{batch, feature, t};
    if (s.dataFormat == DenseRecurrenceDataFormat::NTS) return Indices{batch, t, feature};
    if (s.dataFormat == DenseRecurrenceDataFormat::NST) return Indices{batch, feature, t};
    return Indices{t, batch, feature};
  };
  // directionMode CONCAT: the forward/backward halves are adjacent column
  // ranges of the SAME 2*nOut-wide hSeq output -- the op's own shape fn
  // already allocates that width, so no second output region is needed,
  // matching generic/nn/recurrent/lstmLayer.cpp's bidirectional hFwd/hBwd view
  // split exactly (dataFormat picks which axis carries the feature columns).
  const auto concatSeq = [&](const Index& t, const Index& feature, int pass) -> Indices {
    const Index column2 = pass == 0 ? feature : g.add(feature, at(H));
    if (s.dataFormat == DenseRecurrenceDataFormat::NTS) return Indices{batch, t, column2};
    if (s.dataFormat == DenseRecurrenceDataFormat::NST) return Indices{batch, column2, t};
    return Indices{t, batch, column2};
  };
  // directionMode EXTRA_DIM: a genuinely higher-rank [sL, 2, bS, nOut] output
  // (dataFormat is always T2NS here, per lstmLayer.cpp's own REQUIRE_TRUE).
  const auto extraDimSeq = [&](const Index& t, const Index& feature, int pass) -> Indices {
    return Indices{t, at(pass), batch, feature};
  };
  // lstmLayer hL/cL/hInit/cInit for ANY bidirectional mode are always
  // [2, bS, nOut] -- one leading direction slot per pass, independent of
  // which h-sequence combine mode applies (generic/nn/recurrent/lstmLayer.cpp's DECLARE_SHAPE_FN).
  const auto perPassState = [&](const Index& feature, int pass) -> Indices {
    return bidirectional ? Indices{at(pass), batch, feature} : Indices{batch, feature};
  };
  const auto weight = [&](LongType gate, const Index& h, const Index& k, int pass) {
    Indices coords = program.inputProjectionTransposeB ? Indices{column(gate, h), k} : Indices{k, column(gate, h)};
    if (bidirectional) coords.insert(coords.begin(), at(pass));
    return g.load(s.wx, coords);
  };
  const auto withBias = [&](Value acc, LongType biasRow, const Index& h, int pass) {
    if (s.bias >= 0 && biasRow >= 0) {
      Indices coords{column(biasRow, h)};
      if (bidirectional) coords.insert(coords.begin(), at(pass));
      acc = g.apply(add, Values{acc, g.load(s.bias, coords)}, none);
    }
    return acc;
  };
  const auto recurrentWeight = [&](LongType gate, const Index& h, const Index& k, int pass) {
    Indices coords{k, column(gate, h)};
    if (bidirectional) coords.insert(coords.begin(), at(pass));
    return g.load(s.wh, coords);
  };
  const auto bRcValue = [&](const Index& h, int pass) {
    Indices coords{h};
    if (bidirectional) coords.insert(coords.begin(), at(pass));
    return g.load(s.bRc, coords);
  };
  // lstmLayer peephole Wp[3*nOut] ([2,3*nOut] bidirectional): wpGate is 0/1/2 for
  // i/f/o -- Wp's OWN 3-wide slice order (helpers/impl/lstmLayer.cpp's wpFirst/
  // wpSecond/wpThird), NOT gI/gF/gO's 4-wide Wx/Wh gate indices (gO==3, since Wx/Wh
  // also carry the candidate gate Wp has no slice for).
  const auto wpValue = [&](LongType wpGate, const Index& h, int pass) {
    Indices coords{column(wpGate, h)};
    if (bidirectional) coords.insert(coords.begin(), at(pass));
    return g.load(s.wp, coords);
  };
  // Adds Wp[wpGate]*cValue to a gate's raw preactivation when this call wired
  // peephole connections (program.hasPeephole); identity otherwise. cValue is
  // c_{t-1} for gates i/f and the JUST-COMPUTED c_t for gate o (callers below
  // pass whichever is correct for that gate -- see DenseRecurrenceContract.h's
  // hasPeephole banner comment).
  const auto withPeephole = [&](const Value& preactValue, LongType wpGate, const Index& h, int pass,
                                const Value& cValue) {
    if (!program.hasPeephole) return preactValue;
    const Value term = g.apply(mul, Values{cValue, wpValue(wpGate, h, pass)}, none);
    return g.apply(add, Values{preactValue, term}, none);
  };
  const auto initState = [&](int src, const Index& h, int pass) {
    return src >= 0 ? g.load(src, perPassState(h, pass)) : g.constant(0.0);
  };
  const auto act = [&](const ExprGraph& graph, const Values& inputs, const std::vector<double>& scalars) {
    return g.apply(graph, inputs, scalars);
  };
  // Native sru materializes x*mask into an x-typed tensor before its time
  // loop; preserve that storage-rounding boundary and reuse the same masked x
  // for both the input projection and SRU's residual output.
  const auto xValue = [&](const Index& t, const Index& feature) {
    Value value = g.load(s.x, seq(t, feature));
    if (s.mask >= 0) {
      value = g.apply(mul, Values{value, g.load(s.mask, Indices{batch, feature})}, none);
      value = act(round, Values{value}, none);
    }
    return value;
  };
  // sru's bias rows are forget=0, reset=1; lstmLayer/gru's follow the gate.
  const auto biasRowOf = [&](LongType gate) -> LongType {
    if (!sru) return gate;
    return gate == sruForget ? 0 : (gate == gReset ? 1 : -1);
  };
  // Where a gate's bias joins its preactivation. lstmLayer adds it to the finished (x*Wx + h*Wr)
  // sum (helpers/impl/lstmLayer.cpp: `z += zR`, then the bias broadcast); gru, Elman rnn and sru
  // add it to the x-side projection, before any recurrent term (gru.cpp's `temp`, rnn.cpp's
  // bFirst, sru.cpp's z + b).
  const bool biasAfterRecurrent = lstm;
  // A value native stores in a storage-typed array before its next use: every gate activation
  // (gru's r / u / c slices of `gates`, lstmLayer's ziN / zfN / zgN / zoN), gru's r * hI, and
  // lstmLayer's activation(c). The preactivation sums that feed them stay in the accumulator type.
  const auto stored = [&](const Value& value) { return g.apply(round, Values{value}, none); };
  // t is always the loop's ascending 0..seqLen-1 iteration order; actualTimeOf
  // maps it to the real buffer position a BACKWARD walk (or a bidirectional
  // pass's backward half) reads/writes. A PURE backward direction
  // (directionMode 1, `backward` above) anchors at the END of the buffer even
  // when seqLen masks it short: helpers/impl/lstmLayer.cpp's bidirectional masked-h path
  // directionMode==1 branch starts at sL-1 and stops at sL-limit, never
  // re-aligned to limit-1 -- sL-1-t, unmasked AND masked. A BIDIRECTIONAL
  // pass's backward half (SUM/CONCAT/EXTRA_DIM) instead anchors at the
  // BEGINNING, the SAME range its own forward half fills:
  // helpers/impl/lstmLayer.cpp's "backward in bidirectional mode" leg
  // branch starts at limit-1 and stops at 0, so the valid portion lands at
  // [0, limit) like the forward half, not [sL-limit, sL) -- limit-1-t while
  // live (t < limit), matching the SAME per-batch length comparison
  // maybeFreeze/maybeZero below already gate on. Past the live region (t in
  // [limit, sL)) the computed value is discarded anyway (maybeZero), so this
  // reuses the forward half's own plain-`t` placement there (in-bounds,
  // lands in the SAME [limit, sL) tail the forward half zeroes) rather than
  // a limit-1-t that would go negative. Unmasked (no seqLen, or limit == sL)
  // the live/not-live split never triggers and this is sL-1-t exactly as
  // before.
  const auto actualTimeOf = [&](const Index& t, bool passBackward, bool isBidirectional, const Values& lengthBox) {
    if (!passBackward) return t;
    if (isBidirectional && hasSeqLenMask) {
      const Index limit = g.indexFromLength(lengthBox[0]);
      const Index live = g.indexLess(t, limit);
      const Index reversed = g.add(g.add(limit, at(-1)), g.mul(t, at(-1)));
      return g.indexSelect(live, reversed, t);
    }
    return g.add(at(s.seqLen - 1), g.mul(t, at(-1)));
  };
  // outputCoordsOf: where this pass's per-step h goes. SUM shares the SAME
  // coordinates both passes (combined via the read-modify-write below);
  // CONCAT/EXTRA_DIM each pass owns disjoint coordinates, so no combine math
  // is needed there.
  const auto outputCoordsOf = [&](const Index& t2, const Index& feature, int pass) -> Indices {
    if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_CONCAT)
      return concatSeq(t2, feature, pass);
    if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_EXTRA_DIM)
      return extraDimSeq(t2, feature, pass);
    return seq(t2, feature);
  };

  if (!s.runtimeLoop(program)) {
    // ── bounded: carried h / c, unrolled sums ────────────────────────────
    const bool hasH = lstm || gru || elman;
    const bool hasC = lstm || sru;
    for (int pass = 0; pass < passCount; ++pass) {
      const bool passBackward = backward || (bidirectional && pass == 1);
      Values lengthBox;
      if (hasSeqLenMask) lengthBox.push_back(g.gateLoad(s.seqLenMask, Indices{batch}));
      Values initial;
      if (hasH)
        for (LongType h = 0; h < H; ++h) initial.push_back(initState(s.hInit, at(h), pass));
      if (hasC)
        for (LongType h = 0; h < H; ++h) initial.push_back(initState(s.cInit, at(h), pass));
      if (hasSeqLenMask) initial.push_back(g.gateConstant(0.0));
      const Values last = g.loop(s.seqLen, initial, [&](const Index& t, const Values& carried) -> Values {
        Values hPrev, cPrev;
        size_t cursor = 0;
        if (hasH) {
          hPrev.assign(carried.begin(), carried.begin() + static_cast<std::ptrdiff_t>(H));
          cursor = static_cast<size_t>(H);
        }
        if (hasC) {
          cPrev.assign(carried.begin() + static_cast<std::ptrdiff_t>(cursor),
                       carried.begin() + static_cast<std::ptrdiff_t>(cursor) + static_cast<std::ptrdiff_t>(H));
          cursor += static_cast<size_t>(H);
        }
        Values liveBox;
        if (hasSeqLenMask) liveBox.push_back(g.gate(denseRecurrenceLiveGraph(), Values{carried[cursor], lengthBox[0]}));
        const auto maybeFreeze = [&](const Value& computed, const Value& prev) {
          return hasSeqLenMask ? g.select(liveBox[0], computed, prev) : computed;
        };
        const auto maybeZero = [&](const Value& computed) {
          return hasSeqLenMask ? g.select(liveBox[0], computed, g.constant(0.0)) : computed;
        };
        const Index at_ = actualTimeOf(t, passBackward, bidirectional, lengthBox);
        Values xs;
        for (LongType k = 0; k < s.input; ++k) xs.push_back(xValue(at_, at(k)));
        // CPU/CUDA SRU stores each projection as T before adding its T bias;
        // candidate has no bias, while forget/reset each materialize z+b in T.
        const auto xSide = [&](LongType gate, LongType h) {
          Value acc = g.constant(0.0);
          for (LongType k = 0; k < s.input; ++k)
            acc = g.apply(mac, Values{xs[static_cast<size_t>(k)], weight(gate, at(h), at(k), pass), acc}, none);
          if (sru) acc = act(round, Values{acc}, none);
          const LongType biasRow = biasAfterRecurrent ? -1 : biasRowOf(gate);
          acc = withBias(acc, biasRow, at(h), pass);
          if (sru && biasRow >= 0) acc = act(round, Values{acc}, none);
          return acc;
        };
        const auto hSide = [&](const Values& vec, LongType gate, LongType h, bool addBRc) {
          Value acc = g.constant(0.0);
          for (LongType k = 0; k < H; ++k)
            acc = g.apply(mac, Values{vec[static_cast<size_t>(k)], recurrentWeight(gate, at(h), at(k), pass), acc},
                          none);
          if (addBRc && s.bRc >= 0) acc = g.apply(add, Values{acc, bRcValue(at(h), pass)}, none);
          return acc;
        };
        const auto preact = [&](LongType gate, LongType h) {
          const Value z = g.apply(add, Values{xSide(gate, h), hSide(hPrev, gate, h, false)}, none);
          return biasAfterRecurrent ? withBias(z, biasRowOf(gate), at(h), pass) : z;
        };
        Values resetVec, updateVec, forgetVec;
        if (gru) {
          for (LongType h = 0; h < H; ++h) {
            resetVec.push_back(stored(act(program.gateActivation, Values{preact(gReset, h)}, program.gateScalars)));
            updateVec.push_back(stored(act(program.gateActivation, Values{preact(gUpdate, h)}, program.gateScalars)));
          }
        } else if (sru) {
          for (LongType h = 0; h < H; ++h) {
            const Value forgetRaw = act(program.gateActivation, Values{xSide(sruForget, h)}, program.gateScalars);
            forgetVec.push_back(act(round, Values{forgetRaw}, none));
            const Value resetRaw = act(program.gateActivation, Values{xSide(gReset, h)}, program.gateScalars);
            resetVec.push_back(act(round, Values{resetRaw}, none));
          }
        }
        Values gatedPrev;
        if (gru && program.hasCandidateRecurrentProjection)
          for (LongType k = 0; k < H; ++k)
            gatedPrev.push_back(
                stored(g.apply(mul, Values{hPrev[static_cast<size_t>(k)], resetVec[static_cast<size_t>(k)]}, none)));
        Values hNext, cNext;
        for (LongType h = 0; h < H; ++h) {
          const size_t i = static_cast<size_t>(h);
          Value state, output;
          // state/output round to storage dtype here, matching native's own per-step
          // materialization: helpers/cpu/sru.cpp's sruCell does `c->assign(assignOne)`
          // (c is a concrete, storage-dtype NDArray) BEFORE `activation(*c)` reads it
          // back, and `NDArray activationC = activation(*c);` is itself a second
          // storage-dtype materialization consumed by the output combine --
          // helpers/impl/gru.cpp/lstmLayer.cpp's own per-step NDArrays round the same
          // way at every intermediate assign(). This Expr graph instead carries
          // `state`/`output` through the WHOLE per-step body (and across timesteps,
          // as the next step's cPrev/hPrev) at accumulator precision (FLOAT32 for
          // HALF/BFLOAT16 storage, matching resolveAccumulatorType) with no
          // intervening round, so for narrow storage dtypes this can land on a
          // different final rounding than native's own repeatedly-rounded chain
          // (observed: CPU_MLIR/sru/HALF, a 1-ULP divergence after the state has
          // carried across more than one timestep unrounded). storageRound(state)
          // right after state is computed -- before outActivation/outputCombine
          // consume it, and before it is carried to cNext/hPrev for the next
          // timestep -- reproduces native's assign-then-reread order exactly.
          // SRU also rounds tanh(state) before outputCombine, matching native's
          // activationC materialization; the tail round covers the final output
          // store. Both go through
          // `act`/`g.apply(round, ...)` (the same mechanism mac/add/mul use),
          // never a bare storageRound() call, because this function is templated
          // over every lane's own Region::Value type (storageRound() only
          // accepts an ExprGraph-level Expr).
          if (lstm) {
            const Value iPre = withPeephole(preact(gI, h), 0, at(h), pass, cPrev[i]);
            const Value fPre = withPeephole(preact(gF, h), 1, at(h), pass, cPrev[i]);
            const Value ig = stored(act(program.gateActivation, Values{iPre}, program.gateScalars));
            const Value fg = stored(act(program.gateActivation, Values{fPre}, program.gateScalars));
            const Value cg = stored(act(program.cellActivation, Values{preact(gCandidate, h)}, program.cellScalars));
            const Value rawState = act(program.stateCombine, Values{ig, fg, cg, cPrev[i]}, program.stateScalars);
            state = act(round, Values{rawState}, none);
            // Peephole's o-term uses THIS step's just-computed state, not cPrev --
            // so og (unlike ig/fg) can only be computed after stateCombine/round above.
            const Value oPre = withPeephole(preact(gO, h), 2, at(h), pass, state);
            const Value og = stored(act(program.gateActivation, Values{oPre}, program.gateScalars));
            const Value activated = program.hasOutActivation
                                        ? stored(act(program.outActivation, Values{state}, program.outScalars))
                                        : state;
            output = program.hasOutputCombine ? act(program.outputCombine, Values{og, activated}, none) : activated;
          } else if (gru) {
            const Value xc = xSide(gCandidate, h);
            Value cg;
            if (program.hasCandidateRecurrentProjection) {
              // addBRc=false here: gruCellActivationNotLinearBeforeReset adds bRc
              // to the FULL (zc_x + zc_h) sum itself, matching native's
              // (rhIWhC + xc) + bRc order (helpers/impl/gru.cpp's gruTimeLoop candidate block) -- not
              // to zc_h alone before combining with zc_x, which hSide's own
              // addBRc=true would do.
              Values candidateInputs{xc, hSide(gatedPrev, gCandidate, h, false)};
              if (s.bRc >= 0) candidateInputs.push_back(bRcValue(at(h), pass));
              cg = act(program.cellActivation, candidateInputs, program.cellScalars);
            } else {
              cg = act(program.cellActivation, Values{xc, hSide(hPrev, gCandidate, h, true), resetVec[i]},
                       program.cellScalars);
            }
            cg = stored(cg);
            const Value rawState = act(program.stateCombine, Values{updateVec[i], cg, hPrev[i]}, program.stateScalars);
            state = act(round, Values{rawState}, none);
            output = state;
          } else if (elman) {
            // zx (x-side accum, bias row 0 already folded in by xSide/withBias via
            // biasRowOf(0) == 0), zh (raw recurrent accum, no bias), and bias row 1
            // (the recurrent-side half) as cellActivation's own third input --
            // DenseRecurrenceContract.h's ELMAN_RNN cellActivation banner comment.
            const Value zx = xSide(0, h);
            const Value zh = hSide(hPrev, 0, h, false);
            Values cellInputs{zx, zh};
            if (s.bias >= 0) cellInputs.push_back(g.load(s.bias, Indices{column(1, at(h))}));
            const Value ht = act(program.cellActivation, cellInputs, program.cellScalars);
            const Value rawState = act(program.stateCombine, Values{ht}, program.stateScalars);
            state = act(round, Values{rawState}, none);
            output = state;
          } else {
            const Value candidate = act(program.cellActivation, Values{xSide(gCandidate, h)}, program.cellScalars);
            const Value rawState =
                act(program.stateCombine, Values{forgetVec[i], candidate, cPrev[i]}, program.stateScalars);
            state = act(round, Values{rawState}, none);
            const Value activatedRaw =
                program.hasOutActivation ? act(program.outActivation, Values{state}, program.outScalars) : state;
            const Value activated = act(round, Values{activatedRaw}, none);
            output = program.hasOutputCombine
                         ? act(program.outputCombine, Values{resetVec[i], activated, xs[i]}, none)
                         : activated;
          }
          const Value roundedOutput = act(round, Values{output}, none);
          if (hasH) hNext.push_back(hasSeqLenMask ? maybeFreeze(roundedOutput, hPrev[i]) : roundedOutput);
          if (hasC) cNext.push_back(hasSeqLenMask ? maybeFreeze(state, cPrev[i]) : state);
          if (s.hSeq >= 0) {
            const Value storeOutput = hasSeqLenMask ? maybeZero(roundedOutput) : roundedOutput;
            const Indices coords = outputCoordsOf(at_, at(h), pass);
            if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM && pass == 1) {
              // Native sums two independently-rounded, independently-masked
              // storage-dtype buffers (`*h += *hBwd`, generic/nn/recurrent/lstmLayer.cpp's bidirectional combine) --
              // pass 0 already stored its own (possibly masked-zero) value at
              // this exact coordinate; read it back (safe: this invocation
              // exclusively owns this batch row's output slice, so this is a
              // same-thread read-after-write, not a cross-invocation race) and
              // add this pass's own (possibly masked-zero) contribution.
              // loadOutput (not load): s.hSeq is an OUTPUT ordinal, and
              // load() resolves its argument through the INPUT source table
              // (CarriedStageHooks.h's `io.read`) -- passing an output
              // ordinal there silently aliases whichever input happens to
              // sit at that ordinal instead of reading the just-stored h.
              const Value existing = g.loadOutput(s.hSeq, coords);
              g.store(s.hSeq, coords, act(round, Values{g.apply(add, Values{existing, storeOutput}, none)}, none));
            } else {
              g.store(s.hSeq, coords, storeOutput);
            }
          }
          if (s.cSeq >= 0) g.store(s.cSeq, seq(at_, at(h)), state);
        }
        Values next = hNext;
        next.insert(next.end(), cNext.begin(), cNext.end());
        if (hasSeqLenMask) next.push_back(g.gate(denseRecurrenceAdvanceGraph(), Values{carried[cursor]}));
        return next;
      });
      // lstmLayer limit==0 writes hL/cL as a hard zero (nullify), never an
      // hInit/cInit passthrough (helpers/impl/lstmLayer.cpp's lstmLayerTimeLoop)
      // -- unlike Elman rnn, whose hFinal naturally stays at its carried
      // initial value when maxStep==0 (helpers/impl/rnn.cpp's rnnTimeLoop
      // never reassigns hPrev when maxStep==0), which the generic freeze
      // above already reproduces with no extra correction. `isNonEmpty`
      // reuses the SAME live graph as (0 < length).
      Values isNonEmptyBox;
      if (hasSeqLenMask && lstm) {
        Values lengthBox2{g.gateLoad(s.seqLenMask, Indices{batch})};
        isNonEmptyBox.push_back(g.gate(denseRecurrenceLiveGraph(), Values{g.gateConstant(0.0), lengthBox2[0]}));
      }
      size_t cursor = 0;
      if (hasH) {
        if (s.hLast >= 0)
          for (LongType h = 0; h < H; ++h) {
            Value finalH = last[static_cast<size_t>(h)];
            if (!isNonEmptyBox.empty()) finalH = g.select(isNonEmptyBox[0], finalH, g.constant(0.0));
            g.store(s.hLast, perPassState(at(h), pass), finalH);
          }
        cursor = static_cast<size_t>(H);
      }
      if (hasC && s.cLast >= 0)
        for (LongType h = 0; h < H; ++h) {
          Value finalC = last[cursor + static_cast<size_t>(h)];
          if (!isNonEmptyBox.empty()) finalC = g.select(isNonEmptyBox[0], finalC, g.constant(0.0));
          g.store(s.cLast, perPassState(at(h), pass), finalC);
        }
    }
    return;
  }

  // ── runtime loop: LOOP sums, recurrent-state ring and auxiliary slot ────
  // Scratch layout: `passCount` independent [2-slot h ring (+ 1 aux slot for
  // lstm's c state or gru's linearBeforeReset==false reset-gated h state)]
  // regions, back to back (DenseRecurrenceContract.cpp's scratchRequest.slotCount:
  // 6 for bidirectional lstmLayer, 3 for unidirectional lstmLayer or gru with
  // linearBeforeReset==false, 2 for linearBeforeReset==true gru / sru / elman).
  const Index units = at(H);
  const Index ringRow = g.mul(batch, units);
  const Index batchCount = at(s.batch);
  const bool hasResetScratch = gru && program.hasCandidateRecurrentProjection;
  const LongType slotsPerPass = 2 + ((lstm || hasResetScratch) ? 1 : 0);
  const auto passBase = [&](int pass) { return at(static_cast<LongType>(pass) * slotsPerPass * s.batch * H); };
  const auto ringAt = [&](int pass, const Index& slot, const Index& k) {
    return g.add(passBase(pass), g.add(g.mul(g.add(g.mul(slot, batchCount), batch), units), k));
  };
  const auto cAt = [&](int pass, const Index& h) {
    return g.add(passBase(pass), g.add(at(s.hRingElements()), g.add(ringRow, h)));
  };
  const auto sumOver = [&](LongType count, const std::function<Value(const Index&, const Value&)>& term) {
    return g.loop(count, Values{g.constant(0.0)}, [&](const Index& k, const Values& carried) -> Values {
      return Values{term(k, carried[0])};
    })[0];
  };
  const auto eachUnit = [&](const std::function<void(const Index&)>& body) {
    g.loop(H, Values{}, [&](const Index& h, const Values&) -> Values {
      body(h);
      return Values{};
    });
  };

  for (int pass = 0; pass < passCount; ++pass) {
    const bool passBackward = backward || (bidirectional && pass == 1);
    Values lengthBox;
    if (hasSeqLenMask) lengthBox.push_back(g.gateLoad(s.seqLenMask, Indices{batch}));
    // Match native's T-typed projection z and gate preactivation z+b before
    // activation; the runtime path uses accumulator precision between these sites.
    const auto xSide = [&](const Index& t, LongType gate, const Index& h) {
      Value acc = sumOver(s.input, [&](const Index& k, const Value& carried) {
        return g.apply(mac, Values{xValue(t, k), weight(gate, h, k, pass), carried}, none);
      });
      if (sru) acc = act(round, Values{acc}, none);
      const LongType biasRow = biasAfterRecurrent ? -1 : biasRowOf(gate);
      acc = withBias(acc, biasRow, h, pass);
      if (sru && biasRow >= 0) acc = act(round, Values{acc}, none);
      return acc;
    };
    std::function<Value(const Index&, const Index&, const Index&)> resetAt;
    const auto hSide = [&](const Index& t, const Index& slot, LongType gate, const Index& h, bool gated,
                           bool addBRc) {
      Value acc = sumOver(H, [&](const Index& k, const Value& carried) {
        Value prev = gated ? g.scratchLoad(cAt(pass, k)) : g.scratchLoad(ringAt(pass, slot, k));
        return g.apply(mac, Values{prev, recurrentWeight(gate, h, k, pass), carried}, none);
      });
      if (addBRc && s.bRc >= 0) acc = g.apply(add, Values{acc, bRcValue(h, pass)}, none);
      return acc;
    };
    resetAt = [&](const Index& t, const Index& slot, const Index& k) {
      const Value pre = g.apply(add, Values{xSide(t, gReset, k), hSide(t, slot, gReset, k, false, false)}, none);
      return stored(act(program.gateActivation, Values{pre}, program.gateScalars));
    };

    eachUnit([&](const Index& h) {
      if (sru)
        g.scratchStore(ringAt(pass, at(0), h), initState(s.cInit, h, pass));
      else
        g.scratchStore(ringAt(pass, at(0), h), initState(s.hInit, h, pass));
      if (lstm) g.scratchStore(cAt(pass, h), initState(s.cInit, h, pass));
    });
    g.loop(s.seqLen, hasSeqLenMask ? Values{g.gateConstant(0.0)} : Values{},
          [&](const Index& t, const Values& carried) -> Values {
      const Index slot = g.rem(t, at(2));
      const Index nextSlot = g.rem(g.add(t, at(1)), at(2));
      const Index at_ = actualTimeOf(t, passBackward, bidirectional, lengthBox);
      Values liveBox;
      if (hasSeqLenMask) liveBox.push_back(g.gate(denseRecurrenceLiveGraph(), Values{carried[0], lengthBox[0]}));
      const auto maybeFreeze = [&](const Value& computed, const Value& prev) {
        return hasSeqLenMask ? g.select(liveBox[0], computed, prev) : computed;
      };
      const auto maybeZero = [&](const Value& computed) {
        return hasSeqLenMask ? g.select(liveBox[0], computed, g.constant(0.0)) : computed;
      };
      const auto preact = [&](LongType gate, const Index& h) {
        const Value z = g.apply(add, Values{xSide(at_, gate, h), hSide(at_, slot, gate, h, false, false)}, none);
        return biasAfterRecurrent ? withBias(z, biasRowOf(gate), h, pass) : z;
      };
      if (hasResetScratch) {
        eachUnit([&](const Index& k) {
          const Value prev = g.scratchLoad(ringAt(pass, slot, k));
          g.scratchStore(cAt(pass, k), stored(g.apply(mul, Values{prev, resetAt(at_, slot, k)}, none)));
        });
      }
      eachUnit([&](const Index& h) {
        Value state;
        Value output;
        // state/output round to storage dtype here for the same reason the bounded
        // path above does (see its banner comment): native rounds every
        // intermediate NDArray (c, then activation(c)) to storage dtype as it goes,
        // while this Expr graph otherwise carries state/output through the whole
        // per-step body, and across timesteps via scratch, at accumulator
        // precision -- a real divergence from native for narrow storage dtypes.
        if (lstm) {
          const Value cPrevVal = g.scratchLoad(cAt(pass, h));
          const Value iPre = withPeephole(preact(gI, h), 0, h, pass, cPrevVal);
          const Value fPre = withPeephole(preact(gF, h), 1, h, pass, cPrevVal);
          const Value ig = stored(act(program.gateActivation, Values{iPre}, program.gateScalars));
          const Value fg = stored(act(program.gateActivation, Values{fPre}, program.gateScalars));
          const Value cg = stored(act(program.cellActivation, Values{preact(gCandidate, h)}, program.cellScalars));
          const Value rawState = act(program.stateCombine, Values{ig, fg, cg, cPrevVal}, program.stateScalars);
          state = act(round, Values{rawState}, none);
          // Same ordering constraint as the bounded path above: og needs the
          // just-computed state, so it is computed after stateCombine/round.
          const Value oPre = withPeephole(preact(gO, h), 2, h, pass, state);
          const Value og = stored(act(program.gateActivation, Values{oPre}, program.gateScalars));
          const Value activated = program.hasOutActivation
                                      ? stored(act(program.outActivation, Values{state}, program.outScalars))
                                      : state;
          output = program.hasOutputCombine ? act(program.outputCombine, Values{og, activated}, none) : activated;
          g.scratchStore(cAt(pass, h), hasSeqLenMask ? maybeFreeze(state, cPrevVal) : state);
        } else if (sru) {
          const Value forgetRaw = act(program.gateActivation, Values{xSide(at_, sruForget, h)}, program.gateScalars);
          const Value forget = act(round, Values{forgetRaw}, none);
          const Value resetRaw = act(program.gateActivation, Values{xSide(at_, gReset, h)}, program.gateScalars);
          const Value reset = act(round, Values{resetRaw}, none);
          const Value candidate = act(program.cellActivation, Values{xSide(at_, gCandidate, h)}, program.cellScalars);
          const Value rawState = act(program.stateCombine,
                                     Values{forget, candidate, g.scratchLoad(ringAt(pass, slot, h))},
                                     program.stateScalars);
          state = act(round, Values{rawState}, none);
          const Value activatedRaw = act(program.outActivation, Values{state}, program.outScalars);
          const Value activated = act(round, Values{activatedRaw}, none);
          output = act(program.outputCombine, Values{reset, activated, xValue(at_, h)}, none);
        } else if (elman) {
          // Same zx/zh/bias-row-1 binding as the bounded path's elman branch above,
          // through the runtime-loop's own LOOP-based xSide/hSide sums and h ring.
          const Value zx = xSide(at_, 0, h);
          const Value zh = hSide(at_, slot, 0, h, false, false);
          Values cellInputs{zx, zh};
          if (s.bias >= 0) cellInputs.push_back(g.load(s.bias, Indices{column(1, h)}));
          const Value ht = act(program.cellActivation, cellInputs, program.cellScalars);
          output = act(program.stateCombine, Values{ht}, program.stateScalars);
        } else {
          const Value update = stored(act(program.gateActivation, Values{preact(gUpdate, h)}, program.gateScalars));
          const Value xc = xSide(at_, gCandidate, h);
          Value cg;
          if (program.hasCandidateRecurrentProjection) {
            // addBRc=false here: gruCellActivationNotLinearBeforeReset adds bRc to
            // the FULL (zc_x + zc_h) sum itself, matching native's (rhIWhC + xc) +
            // bRc order (helpers/impl/gru.cpp's gruTimeLoop candidate block) -- see the bounded path's
            // identical comment above.
            Values candidateInputs{xc, hSide(at_, slot, gCandidate, h, true, false)};
            if (s.bRc >= 0) candidateInputs.push_back(bRcValue(h, pass));
            cg = act(program.cellActivation, candidateInputs, program.cellScalars);
          } else {
            cg = act(program.cellActivation,
                     Values{xc, hSide(at_, slot, gCandidate, h, false, true), resetAt(at_, slot, h)},
                     program.cellScalars);
          }
          cg = stored(cg);
          output = act(program.stateCombine, Values{update, cg, g.scratchLoad(ringAt(pass, slot, h))},
                      program.stateScalars);
        }
        const Value roundedOutput = act(round, Values{output}, none);
        if (sru) {
          g.scratchStore(ringAt(pass, nextSlot, h), state);
        } else {
          const Value carryOutput = hasSeqLenMask ? maybeFreeze(roundedOutput, g.scratchLoad(ringAt(pass, slot, h)))
                                                  : roundedOutput;
          g.scratchStore(ringAt(pass, nextSlot, h), carryOutput);
        }
        if (s.hSeq >= 0) {
          const Value storeOutput = hasSeqLenMask ? maybeZero(roundedOutput) : roundedOutput;
          const Indices coords = outputCoordsOf(at_, h, pass);
          if (bidirectional && s.direction == DenseRecurrenceDirection::BIDIRECTIONAL_SUM && pass == 1) {
            // See the bounded path's identical comment: same-invocation
            // read-after-write of this batch row's own output slice, through
            // loadOutput (not load) since s.hSeq is an OUTPUT ordinal.
            const Value existing = g.loadOutput(s.hSeq, coords);
            g.store(s.hSeq, coords, act(round, Values{g.apply(add, Values{existing, storeOutput}, none)}, none));
          } else {
            g.store(s.hSeq, coords, storeOutput);
          }
        }
        if (s.cSeq >= 0) g.store(s.cSeq, seq(at_, h), state);
      });
      if (!hasSeqLenMask) return Values{};
      return Values{g.gate(denseRecurrenceAdvanceGraph(), Values{carried[0]})};
    });
    const Index finalSlot = at(s.seqLen % 2);
    Values isNonEmptyBox;
    if (hasSeqLenMask && lstm) {
      Values lengthBox2{g.gateLoad(s.seqLenMask, Indices{batch})};
      isNonEmptyBox.push_back(g.gate(denseRecurrenceLiveGraph(), Values{g.gateConstant(0.0), lengthBox2[0]}));
    }
    eachUnit([&](const Index& h) {
      if (s.hLast >= 0) {
        Value finalH = g.scratchLoad(ringAt(pass, finalSlot, h));
        if (!isNonEmptyBox.empty()) finalH = g.select(isNonEmptyBox[0], finalH, g.constant(0.0));
        g.store(s.hLast, perPassState(h, pass), finalH);
      }
      if (lstm && s.cLast >= 0) {
        Value finalC = g.scratchLoad(cAt(pass, h));
        if (!isNonEmptyBox.empty()) finalC = g.select(isNonEmptyBox[0], finalC, g.constant(0.0));
        g.store(s.cLast, perPassState(h, pass), finalC);
      }
    });
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif
