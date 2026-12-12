/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch RC: recurrent cells and recurrent scans.
//
// DISPOSITION: the 16 ops registered below (lstm, lstmBlock, lstmBlockCell, lstmCell, lstmLayerCell,
// lstmLayerCellBp, lstmLayer_bp, gruCell_bp, gru_bp, sru_bp, sru_bi, sru_bi_bp, dynamic_bidirectional_rnn,
// static_bidirectional_rnn, selective_scan, ssm_scan) each have a body-less FUSED_LLM row (KernelSpecRowsQT.cpp's
// "Body-less rows"): the op's name, operand count, arguments and a sample call its shape function and REQUIREs
// accept, and no program and no expansion. Native runs each op exactly as before, and every lane declines it for
// want of a program, so the row states nothing approximate. FUSED_LLM is the existing lstmLayer / gru / sru rows'
// category: kernelCategoryTrait(FUSED_LLM) is 0, so no row states a trait the op-local descriptor lacks.
// Every op below was read against its native body, shape function and DECLARE_TYPES, then against what the
// KernelSpec vocabulary can state today (primitives and RowGraph nodes). None can be declared exactly as a
// program. A program that is only approximately native is worse than none: it makes every lane (triton, cpu_mlir,
// mlx, hexagon, vulkan, stablehlo, onednn_graph, openvino, ...) implement the wrong thing from one central
// declaration. The routes below are the programs these rows gain. A composite RowGraph is proven only by the registry
// cross-checks (KernelSpecConsistency.cpp crossCheckRowGraphs) and the lane-parity run; a graph that
// declines at its own sample shapes is reported as ROW_GRAPH_DECLINED, and a bad row fails catalog init for
// every targeted test, so no unvalidated graph is registered either.
//
// ROUTE (ADR-0184 decision 3). A row is a composition over primitives, and a missing capability is a primitive
// that every lowering lane implements, never an op-shaped expansion kind, contract arm or describer. Each entry
// below names its route as a RowGraph of existing rows (data in impl/RowGraph.cpp, listed in
// declaredRowGraphs()) plus the ADR-0184 building blocks it needs: the integer-argument scalar leaf, the
// multi-result node, RowGraph LOOP, a store at a computed index, a loop with a data-dependent trip count, a
// keyed fold.
//
// Classes: A = row written, B = a RowGraph of existing rows plus named ADR-0184 building blocks, D = not a
// kernel. This batch: A 0, B 23, D 0.
//
// The five existing recurrent rows -- lstmLayer, gru, sru, static_rnn and dynamic_rnn in KernelSpecOpTable.cpp --
// are op-shaped: each states a denseRecurrenceExpansion(kind) that decodes one native op. They migrate onto
// primitives (ADR-0184 decision 3) and are not a pattern for a new row. A new recurrent row sits inside the op's
// own `#if NOT_EXCLUDED(OP_<name>)` and, like them, states no dtypes() or signature(): admission follows the
// native DECLARE_TYPES (kernelCoverageNativeDtypeMask, NativeTypePolicy.h), so no output-type rule is restated.
//
// SHARED BLOCKERS (referenced by the entries below)
//  S1 Op-shaped expansion enums. DenseRecurrenceExpansion {NONE, LSTM_LAYER, GRU, SRU, ELMAN_RNN} and
//     RecurrentScanExpansion {NONE, MAMBA2_SSM, GATED_DELTA_RULE, GATED_DELTA_RULE_WITH_PREFIX, RWKV_WKV6,
//     RWKV_WKV7} (both in KernelSpec.h) are the existing op-shaped kinds. describeDenseRecurrenceContract and
//     describeRecurrentScanContractFromShapes decode each kind positionally for ONE native op (describeSru wants
//     x,w,b,c0,[mask] with w[3in,in]), so an op whose operands, arity or outputs differ cannot borrow a kind, and
//     ADR-0184 decision 3 rules out answering that with a new enumerator, a contract arm
//     (DenseRecurrenceContract.cpp / RecurrentScanContract.cpp) or a lane region mapping
//     (DenseRecurrenceRegionMapping.cpp). The existing kinds migrate onto primitives; a recurrent op without a row
//     is a RowGraph of existing rows plus the building blocks of S2.
//  S2 RowGraph limits, each one an ADR-0184 building block. The multi-result node (RowGraphNode::moreResults,
//     landed as ADR-0184 D2) makes one row call write every result it returns; its staged part stays one
//     single-stage program, so a result that folds (a reduction beside a map) is its own node. There is no LOOP node (ADR-0156 P5): RowGraph LOOP is the building block
//     that adds it. There are no optional nodes (RowGraph.h): a runtime flag (peephole, projection, activation
//     ids) is an iArg, read by the integer-argument scalar leaf (an ADR-0184 building block: SCALAR_PARAM reads
//     tArgs only, so no leaf reads an iArg today). The iArg-variant mechanism (IArgVariants.h) is not a route for
//     these rows: a variant is an ExprGraph MAP body copied from an already registered row, never a RowGraph, a
//     multi-result program or a contract, and no op below is a registered row to declare a family on. Time loops
//     and rows with several results (dynamic_rnn, static_rnn, causal_conv1d, gated_delta_rule) compose from
//     RowGraph LOOP and the multi-result node.
//  S3 Every _bp op is derived from its forward row by the adjoint table (ADR-0156 P2; KernelSpecBatchRows.h says
//     the same for RB/M1/LB), never by a hand-written *_BP expansion kind with its own contract arm (S1). These
//     entries wait on that table.
//  S4 One-output scans. RecurrentScanContract (an existing op-shaped kind, migrating under ADR-0184 decision 3)
//     rejects any scan row with fewer than 2 outputs ("recurrent-scan ops write y/output and stateOut";
//     stateOutSlot is output 1 for every row). selective_scan, ssm_scan and gated_linear_attn have ONE output and
//     discard their final state; lightning_attention and linear_attention_decode have ONE output and mutate
//     input 4 in place. That rule is not relaxed for them: none of the five is a scan kind. Each composes from
//     the affine scan primitive (S[0] = b[0], S[k] = a[k] * S[k-1] + b[k], ADR-0184 "Scans";
//     sequentialAffineScanAxis) and a RowGraph of existing rows, and a composition has no state-output rule.
//
// ---- RNN family (generic/nn/recurrent/). CUSTOM_OP_IMPL(name, nIn, nOut, inplace, nT, nI) ----
//
// sruCell [B]: CUSTOM_OP_IMPL(sruCell, 4, 2, false, 0, 0) in sruCell.cpp (4,2,0,0). x[bS,in], c0[bS,in], w[in,3in],
//   b[2in] -> h, c. DECLARE_TYPES(sruCell): ANY -> ALL_FLOATS. The SRU kind (S1) reads x,w,b,c0 with w[3in,in], so it
//   would mis-wire this op. Route: a validated RowGraph of about 19 existing rows (matmul, slices, sigmoid, tanh,
//   mul, rsub_scalar, add), proven by catalog init and the lane-parity run, whose two outputs h and c are one
//   multi-result node (S2). No SRU_CELL kind.
//   The body and DECLARE_SHAPE_FN(sruCell) type h and c alike with sruCellComputeType: the widest floating type among
//   the four inputs, FLOAT32 when none is floating, so "follow native" yields a floating output for any input types.
//   Sample when it lands: {{2,3},{2,3},{3,9},{6}}.
// gruCell [B]: CUSTOM_OP_IMPL(gruCell, 6, 4, false, 0, 0) in gruCell.cpp (6,4,0,0). x[bS,nIn], hLast[bS,nU],
//   Wru[nIn+nU,2nU], Wc[nIn+nU,nU], bru[2nU], bc[nU] -> r, u, c, h (all [bS,nU]); h = u*hLast + (1-u)*c.
//   DECLARE_TYPES(gruCell): every input ANY (a value input the body converts), out ALL_FLOATS. The GRU kind decodes
//   gru's layout (x[time,bS,nIn], Wx[nIn,3nU], Wh[nU,3nU], b[3nU], one output). Route: a RowGraph of about 25
//   existing rows (split Wru/Wc, two bias vectors), proven by catalog init and the lane-parity run, whose four
//   outputs r, u, c, h are one multi-result node (S2). No GRU_CELL kind.
//   The body and DECLARE_SHAPE_FN(gruCell) type the outputs with gruCellComputeType: the widest floating type among
//   the six inputs, FLOAT32 when none is floating.
//   Sample when it lands: {{2,3},{2,4},{7,8},{7,4},{8},{4}}.
// lstmCell [B]: CUSTOM_OP_IMPL(lstmCell, 8, 2, false, 3, 2) in lstmCell.cpp (8,2,0,3T,2I). xt[bS,in], ht_1[bS,numProj],
//   ct_1[bS,U], Wx[in,4U], Wh[numProj,4U], Wc[3U] (peephole), Wp[U,numProj], b[4U]; iArgs peephole, projection;
//   tArgs clipCell, clipProj, forgetBias -> ht, ct. DECLARE_TYPES(lstmCell): ANY -> ALL_FLOATS. Route: a RowGraph of
//   existing rows whose outputs ht and ct are one multi-result node (S2). The peephole / projection iArgs are read
//   through the integer-argument scalar leaf (S2); clipCell, clipProj and forgetBias are tArgs, which SCALAR_PARAM
//   already reads. No LSTM_CELL kind (S1).
//   Sample when it lands: iArgs {1,1}, tArgs {0,0,1}, {{2,3},{2,3},{2,4},{3,16},{3,16},{12},{4,3},{16}}.
// lstmBlockCell [B]: CUSTOM_OP_IMPL(lstmBlockCell, 8, 7, false, 2, 1) in lstmBlockCell.cpp (8,7,0,2T,1I). xt, cLast,
//   yLast, W[in+U,4U], Wci, Wcf, Wco[U], b[4U]; iArg peephole; tArgs forgetBias, clipCell -> i,c,f,o,z,h,y (all
//   [bS,U]). DECLARE_TYPES(lstmBlockCell): ANY -> ALL_FLOATS.
//   Route: RowGraphs of existing rows, one per (peephole, clip) pair, each selected by its operand extent; forgetBias
//   and clipCell are parent tArg reads. No LSTM_BLOCK_CELL kind (S1).
// lstmBlock [B]: CUSTOM_OP_IMPL(lstmBlock, 9, 7, false, 2, 2) in lstmBlock.cpp (9,7,0,2T,2I). maxTSLength, x, cLast,
//   yLast, W, Wci, Wcf, Wco, b; iArgs peephole, dataFormat (0 TNS, 1 NST, 2 NTS); tArgs forgetBias, clipCell ->
//   i,c,f,o,z,h,y, one per-step tensor each (helpers::lstmBlockTimeLoop). DECLARE_TYPES(lstmBlock): ANY ->
//   ALL_FLOATS. Route: RowGraph LOOPs over the time steps, one per (peephole, clip, dataFormat) triple, whose body
//   states the lstmBlockCell update and stores each of the seven results' step slices on the layout's time axis. No
//   LSTM_BLOCK kind (S1).
// lstm [B]: CUSTOM_OP_IMPL(lstm, 8, 2, false, 3, 2) in lstm.cpp (8,2,0,3T,2I), the lstmCell recurrence over time
//   (helpers/cpu/lstm.cpp). x[time,bS,in], h0[bS,numProj], c0[bS,U], then Wx, Wh, Wc, Wp, b as in lstmCell; iArgs
//   peephole, projection; tArgs clipCell, clipProj, forgetBias -> h[time,bS,numProj], c[time,bS,U].
//   DECLARE_TYPES(lstm): ANY -> ALL_FLOATS. Route: RowGraph
//   LOOP over time (S2) whose body is the lstmCell RowGraph and whose outputs h and c are one multi-result node;
//   the peephole / projection iArgs are handled as for lstmCell. No legacy-LSTM kind (S1).
// lstmLayerCell [B]: CUSTOM_OP_IMPL(lstmLayerCell, 5, 2, false, 1, 3) in lstmLayerCell.cpp (5,2,0,1T,3I), one
//   lstmLayer step: x[bS,in] or [in], Wx, Wr, hI, cI, optional b and Wp; iArgs gateAct, cellAct, outAct (INT_ARG(0)
//   to INT_ARG(2) here, against lstmLayer's 2-4); B_ARG hasBiases(0), hasPH(1) (against lstmLayer's hasPH at 4);
//   tArg cellClip. The LSTM_LAYER arm decodes lstmLayer's convention, so it cannot decode this op.
//   DECLARE_TYPES(lstmLayerCell): ANY -> ALL_FLOATS. Route: a RowGraph of existing rows
//   whose outputs are one multi-result node (S2); the activation ids are runtime iArgs, read through the
//   integer-argument scalar leaf. No LSTM_LAYER_CELL kind (S1). TU guard OP_lstmLayerCell.
// lstmLayerCellBp [B]: CUSTOM_OP_IMPL(lstmLayerCellBp, 7, 5, false, 1, 3) in lstmLayerCell.cpp (7,5,0,1T,3I).
//   DECLARE_TYPES(lstmLayerCellBp): ANY -> ALL_FLOATS. Missing: S3.
// lstmLayer_bp [B]: CUSTOM_OP_IMPL(lstmLayer_bp, 4, 1, false, 1, 5) in lstmLayer.cpp (4,1,0,1T,5I).
//   DECLARE_TYPES(lstmLayer_bp): ANY -> ALL_FLOATS with setValueInputFn(&lstmLayerValueInputs) (ADR-0131 value-input
//   conversion: the row must NOT narrow to floats). Route: the adjoint table (S3) plus RowGraph LOOP (S2) for the
//   reverse-time pass. TU guard OP_lstmLayer (the `#if NOT_EXCLUDED(OP_lstmLayer)` that opens lstmLayer.cpp).
// gruCell_bp [B]: CUSTOM_OP_IMPL(gruCell_bp, 10, 6, false, 0, 0) in gruCell.cpp (10,6,0,0). The six forward inputs +
//   dLdr, dLdu, dLdc, dLdh -> dLdx, dLdhLast, dLdW, dLdWc, dLdb, dLdbc (helpers::gruCellBp, the overload taking W and
//   Wc, in helpers/impl/gru.cpp: recomputes r,u,c, then back-propagates; writes sub-blocks of dLdW, dLdWc, dLdb).
//   DECLARE_TYPES(gruCell_bp): in0 ANY, in1-9 ALL_FLOATS -> ALL_FLOATS. Route: S3, the adjoint table of the gruCell
//   RowGraph. No GRU_CELL_BP kind or contract arm.
// gru_bp [B]: CUSTOM_OP_IMPL(gru_bp, 6, 5, false, 0, 0) in gru.cpp (6,5,0,0). x[time,bS,in], hI[bS,nOut],
//   Wx[in,3nOut], Wh[nOut,3nOut], b[3nOut], optional bRc[nOut], optional seqLen (B_ARG hasSeqLen(1)), dLdh[time,bS,
//   nOut] always LAST; B_ARG linearBeforeReset(0), default true -> dLdx, dLdhI, dLdWx, dLdWh, dLdb [, dLdbRc] (the
//   input and output declarations that open the body). DECLARE_TYPES(gru_bp): ANY -> ALL_FLOATS, and the body
//   accepts that: it converts every data tensor and dLdh to gruComputeType (the widest floating type among them,
//   FLOAT32 when none is floating) and computes a gradient output of another type in it before converting it back.
//   Route: the adjoint table (S3) plus RowGraph LOOP (S2). TU guard OP_gru_bp: gru_bp has its own
//   `#if NOT_EXCLUDED(OP_gru_bp)` inside gru.cpp, whose outer guard keeps the TU for OP_gru or OP_gru_bp.
// sru_bp [B]: CUSTOM_OP_IMPL(sru_bp, 7, 4, true, 0, 0) in sru.cpp (7,4,inplace,0,0). DECLARE_TYPES(sru_bp): ANY ->
//   ALL_FLOATS. Missing: S3. TU guard OP_sru_bp: each of sru, sru_bp, sru_bi and sru_bi_bp has its own
//   `#if NOT_EXCLUDED(OP_<name>)` inside sru.cpp, whose outer guard keeps the TU for any of the four.
// sru_bi [B]: CUSTOM_OP_IMPL(sru_bi, 4, 2, true, 0, 0) in sru.cpp (4,2,inplace,0,0), both SRU directions in one
//   helper (helpers::sruBI). x[time,bS,2in], w[2in,6in], b[4in], c0[bS,2in], optional mask[bS,2in] -> h, c
//   [time,bS,2in] (the input and output declarations that open the body and DECLARE_SHAPE_FN(sru_bi)); the body
//   also requires w, b, c0 and mask to share x's dtype (the REQUIRE_TRUE "the helpers read every array as the type
//   of the input"). DECLARE_TYPES(sru_bi): ALL_FLOATS, setSameMode(true).
//   Route: RowGraph LOOP over time, once per direction, with the sruCell RowGraph as its body and h, c as one
//   multi-result node (S2). No SRU_BI kind (S1): describeSru decodes only the unidirectional layout
//   (x[bS,in,time], w[3in,in]).
// sru_bi_bp [B]: CUSTOM_OP_IMPL(sru_bi_bp, 7, 4, true, 0, 0) in sru.cpp (7,4,inplace,0,0). DECLARE_TYPES(sru_bi_bp):
//   ALL_FLOATS, setSameMode(true). Missing: S3.
// dynamic_bidirectional_rnn [B]: CUSTOM_OP_IMPL(dynamic_bidirectional_rnn, 7, 4, false, 0, 0) in
//   dynamicBidirectionalRNN.cpp (7,4,0,0), iArg timeMajor. Inputs x, WxFW, WhFW, bFW, WxBW, WhBW, bBW plus, by width
//   (the `switch (block.width())` of the body), 8 maxTimeStep | 9 h0FW,h0BW | 10 h0FW,h0BW,maxTimeStep -> hFW, hBW,
//   hFWFinal, hBWFinal (no concat). Two dynamic_rnn evaluations around reverse_sequence of x and of the backward
//   output, iArgs {0,1} or {1,0} (the `// forward steps` to `// reverse hBWtemp` blocks of the body); a full-length
//   INT64 seqLen is synthesized when maxTimeStep is absent (the `auto seqLen = maxTimeStep` block).
//   DECLARE_TYPES(dynamic_bidirectional_rnn): ANY -> ALL_FLOATS. A RowGraph over the dynamic_rnn row is blocked by
//   (1) that row's two results h and hFinal (S2), (2) no `reverse_sequence` row (only `reverse`, in
//   KernelSpecOpTable.cpp; it belongs to the LY batch), (3) the four arities (compositeAlternatives, each
//   with its own sampleInputShapes), (4) the synthesized seqLen (a fill node with a SHAPE-bound extent).
// static_bidirectional_rnn [B]: CUSTOM_OP_IMPL(static_bidirectional_rnn, 7, 3, false, 0, 0) in
//   staticBidirectionalRNN.cpp (7,3,0,0). Same inputs and arities (the `switch (block.width())` of the body); runs
//   helpers::rnnTimeLoop forward, again over reverseSequence(x, seqLen, 0, 1), reverses the backward sequence and
//   concatenates both on axis 2 into h[time,bS,nFW+nBW] (the `// forward steps` to `// concatenate hFW and hBW`
//   blocks of the body) -> h, hFWFinal, hBWFinal. DECLARE_TYPES(static_bidirectional_rnn): ANY -> ALL_FLOATS. Same
//   blockers as dynamic_bidirectional_rnn, with the static_rnn row's two results in place of dynamic_rnn's. Its TU
//   (the `#if NOT_EXCLUDED(OP_static_bidirectional_rnn)` that opens its body) and its header (the same guard around
//   DECLARE_CUSTOM_OP(static_bidirectional_rnn) in headers/recurrent.h) are both guarded by
//   OP_static_bidirectional_rnn: a row must use the macro selective rendering defines.
//
// ---- Recurrent scans (generic/nn/) ----
//
// selective_scan [B]: CUSTOM_OP_IMPL(selective_scan, 5, 1, false, 0, 0) in selective_scan.cpp (5,1,0,0).
//   x[B,T,dim], A,B,C[B,T,N], D[dim], optional h0[B,dim,N] -> y[B,T,dim]; h = A*h + B*x, y = sum_s C*h + D*x, every
//   step rounded to the storage type T (selective_scan_impl<T>). DECLARE_TYPES(selective_scan): ALL_FLOATS ->
//   ALL_FLOATS. No existing kind fits: MAMBA2_SSM applies exp() to a per-head decay, adds
//   its skip per head rather than per channel, keeps the state as [B,H,R,C] (this op's is [B,dim,N]) and every
//   row computes in the accumulator policy (ComputePolicy::NATIVE_STORAGE exists but no row uses it). Route: the
//   affine scan primitive over the time axis (a = A broadcast over dim, b = B * x), then the C contraction and the
//   D * x skip as existing rows in a RowGraph (S4). No SELECTIVE_SCAN kind (S1).
// ssm_scan [B]: CUSTOM_OP_IMPL(ssm_scan, 5, 1, false, 0, 0) in ssm_compat_ops.cpp (5,1,0,0): aBar = exp(dt*A),
//   bBar = dt*B, then selective_scan(x, aBar, bBar, C, D=0, s). DECLARE_TYPES(ssm_scan): ALL_FLOATS -> ALL_FLOATS.
//   A small RowGraph is blocked by the missing selective_scan
//   row above, by the zero D[dim] it synthesizes (a fill node with a SHAPE-bound extent) and by the optional s
//   input (5 or 6 operands: compositeAlternatives).
// ssm_conv [B]: CUSTOM_OP_IMPL(ssm_conv, 2, 1, false, 0, 0) in ssm_compat_ops.cpp (2,1,0,0): causal_conv1d({x,w},
//   iArgs {0,0}) with the state output discarded. DECLARE_TYPES(ssm_conv): ALL_FLOATS -> ALL_FLOATS. The
//   causal_conv1d row (convolutionCausal(), KernelSpecOpTable.cpp, now scheduled through the carried-input
//   convolution schedule, ConvolutionSchedule.h ConvolutionCarry) cannot be reused as is: ConvolutionContract.cpp's
//   causal branch of describeConvolutionBindings always binds historyOutput = 1, so contractOutputArity
//   (DerivedDelegationHelper.cpp) raises the arity to two outputs through the historyOutput role of its
//   `std::max(arity, role + 1)` loop and an eager fast-path call with this op's single output throws in its
//   `supplied != arity` check. A one-node RowGraph over causal_conv1d
//   is declined too (two results, S2). Route: the multi-result node (S2), a one-node RowGraph over causal_conv1d
//   that keeps output 0 and drops the history result. A builder flag that the causal branch of
//   describeConvolutionBindings honours (a causal-conv variant without a history output) is an argument
//   convention, acceptable while no op name keys it.
// gated_linear_attn [B]: CUSTOM_OP_IMPL(gated_linear_attn, 3, 1, false, -2, 0) in gated_linear_attn_op.cpp
//   (3,1,0,-2T,0). q,k,v[B,T,H,S], optional gate[B,T,H,S]; tArg scale (default 1/sqrt(S)); zero initial state
//   [B,H,S,S] built inside the op (the `state` array the body nullifies, "GLA starts from zero recurrent state");
//   everything in the storage type T (gla_<T> in helpers/cpu/gated_linear_attn.cpp, after the body has converted
//   every operand to q's type). DECLARE_TYPES(gated_linear_attn): ALL_FLOATS -> ALL_FLOATS. Route: the
//   affine scan primitive over time with the raw (non-exp) gate as the multiplier (a = gate per state row,
//   b = k v^T), then the serial q contraction in T and the scale on y as existing rows in a RowGraph; the zero
//   initial state is a FILL and there is no stateOut (S4). No GATED_LINEAR_ATTN kind (S1).
// linear_attention_decode [B]: CUSTOM_OP_IMPL(linear_attention_decode, 5, 1, false, 0, 0) in
//   linear_attention_decode.cpp (5,1,0,0). q,k[B,1,H,Dk], v[B,1,H,Dv], decay[H], state[B,H,Dv,Dk] updated IN PLACE:
//   S = exp(-decay[h])*S + v k^T; o = S q, accumulated in DoubleOrFloat32AccT<T,S,D>: q, k, v and the output share T
//   (the body converts k and v to q's type and produces the output in it, as the helper requires), the state S and
//   the decay D are independent float types, and the dot product reads the unrounded accumulator
//   (linearAttentionDecodeCpuImpl_<T,S,D> in helpers/cpu/linear_attention_decode.cpp; its per-head scratch is sized to
//   the head dims, so the CPU path has no head-dim limit). DECLARE_TYPES(linear_attention_decode): ALL_FLOATS ->
//   ALL_FLOATS. Route: a RowGraph of existing rows: one affine update of the state
//   (a = exp(-decay[h]), b = v k^T; transposed state layout, independent T/S/D storage), then o = S q as a
//   contraction; the updated state, which native writes back into input 4, is the second result (multi-result
//   node, S2). No LINEAR_ATTENTION_DECODE kind (S1).
// lightning_attention [B]: CUSTOM_OP_IMPL(lightning_attention, 5, 1, false, 0, 0) in lightning_attention_ops.cpp
//   (5,1,0,0); iArg0 isCausal (default 1). Chunked linear attention with per-head decay, chunk size 64 (CHUNK_SIZE in
//   helpers/cpu/lightning_attention.cpp, LA_CHUNK_SIZE in helpers/cuda/lightning_attention.cu): intra-chunk scores
//   Q.K * decay^(s-s2) plus an inter-chunk state carry, state[B,H,D,D] stored back in place (the `storeMatrix(state,
//   ...)` write-back that ends lightningAttentionCpuImpl_), accumulator double if any operand is DOUBLE else float
//   (the `wide` test in lightningAttention). That is a block-parallel form, not a per-step recurrence, and its
//   rounding follows the chunk order, so RecurrentScanProgram cannot state it. Route:
//   RowGraph LOOP over the 64-wide chunks (S2), whose loop order is native's chunk order, with the inter-chunk
//   state carry as the affine scan primitive (S4) and the state written back in place as a second result
//   (multi-result node). No chunked-linear-attention contract, expansion or chunk-order accumulation rule.
// gated_delta_net_block [B]: CUSTOM_OP_IMPL(gated_delta_net_block, 7, 3, false, 0, 3) in gated_delta_net_block.cpp
//   (7,3,0,0T,3I; optional input 7 = initial state, optional tArg rmsEps = 1e-5). x[B,L,D], Wqkv, Wbeta, Wgate,
//   Wout, convWeight[D,K], convBias[D] -> out[B,L,D], recurrentState[B,H,Dk,Dv], convState[B,D,K-1].
//   DECLARE_TYPES(gated_delta_net_block): ALL_FLOATS -> ALL_FLOATS. A composite of rows that
//   exist (causal_conv1d + SiLU, sigmoid gates, K L2-norm, gated_delta_rule, RMSNorm + swish gate, matmuls). Missing:
//   multi-result nodes (causal_conv1d and gated_delta_rule return two, S2) and the fused-QKV de-interleave view.

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

// A body-less recurrent row: no dtypes() and no signature, as for the lstmLayer / gru / sru rows, because admission
// follows the op's DECLARE_TYPES (effectiveKernelSpecDtypes).
KernelSpecBuilder recurrentRow(const char* name, int numInputs) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::FUSED_LLM).traits(kernelCategoryTrait(KernelCategory::FUSED_LLM)).inputs(numInputs);
  return builder;
}

}  // namespace

bool registerRCRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_lstmCell)
  // lstmCell (8,2,0,3T,2I): its program is RowGraph.cpp's kLstmCellGraph, native's helper sequence over the canonical
  // call (one FLOAT32 / DOUBLE type, no peephole, no projection, no cell clip); every other call runs as native. The
  // sample is that call: bS 2, in 3, numUnits = numProj 4. xt [2, 3], ht_1 [2, 4], ct_1 [2, 4], Wx [3, 16],
  // Wh [4, 16], Wc [12], Wp [4, 4], b [16]; tArgs clipCell 0, clipProj 0, forgetBias 1.
  {
    extern const RowGraph kLstmCellGraph;
    require(recurrentRow("lstmCell", 8)
                .iArgDefault("peephole", 0, 0)
                .iArgDefault("projection", 1, 0)
                .sampleTArgs({0.0, 0.0, 1.0})
                .sampleInputShapes({{2, 3}, {2, 4}, {2, 4}, {3, 16}, {4, 16}, {12}, {4, 4}, {16}})
                .composite(&kLstmCellGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lstm)
  // lstm (8,2,0,3T,2I): its program is RowGraph.cpp's kLstmGraph over the canonical call (one FLOAT32 / DOUBLE type,
  // no peephole, no projection, no cell clip); every other call runs as native. Sample matches lstmCell over time 3:
  // x [time, bS, in] = [3, 2, 3], h0 [2, 4], c0 [2, 4], Wx [3, 16], Wh [4, 16], Wc [12], Wp [4, 4], b [16].
  {
    extern const RowGraph kLstmGraph;
    require(recurrentRow("lstm", 8)
                .iArgDefault("peephole", 0, 0)
                .iArgDefault("projection", 1, 0)
                .sampleTArgs({0.0, 0.0, 1.0})
                .sampleInputShapes({{3, 2, 3}, {2, 4}, {2, 4}, {3, 16}, {4, 16}, {12}, {4, 4}, {16}})
                .composite(&kLstmGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lstmBlockCell)
  // lstmBlockCell (8,7,0,2T,1I): its programs are RowGraph.cpp's lstmBlockCell graphs over one FLOAT32 / DOUBLE
  // type, one per (peephole, clip) pair: kLstmBlockCellGraph states the call without peepholes or cell clip, and
  // kLstmBlockCellAlternativeGraphs the other three pairs, each at its own sample arguments. Sample: xt [2, 3], cLast
  // [2, 4], yLast [2, 4], W [in + U, 4U] = [7, 16], Wci, Wcf, Wco [4], b [16]; iArg peephole 0; tArgs forgetBias 1,
  // clipCell 0.
  {
    extern const RowGraph kLstmBlockCellGraph;
    extern const RowGraph kLstmBlockCellAlternativeGraphs[3];
    require(recurrentRow("lstmBlockCell", 8)
                .iArgDefault("peephole", 0, 0)
                .sampleTArgs({1.0, 0.0})
                .sampleInputShapes({{2, 3}, {2, 4}, {2, 4}, {7, 16}, {4}, {4}, {4}, {16}})
                .composite(&kLstmBlockCellGraph)
                .compositeAlternatives({&kLstmBlockCellAlternativeGraphs[0], &kLstmBlockCellAlternativeGraphs[1],
                                        &kLstmBlockCellAlternativeGraphs[2]})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lstmBlock)
  // lstmBlock (9,7,0,2T,2I): its programs are RowGraph.cpp's lstmBlock graphs over one FLOAT32 / DOUBLE type, one
  // per (peephole, clip, dataFormat) triple: kLstmBlockGraph states the TNS call without peepholes or cell clip, and
  // kLstmBlockAlternativeGraphs the other eleven triples (TNS, NST, NTS), each at its own sample call. maxTSLength a
  // literal INT32 {3} (element 0 bounds the steps), x TNS [3, 2, 3], then lstmBlockCell's operands; iArgs peephole 0,
  // dataFormat 0; tArgs forgetBias 1, clipCell 0.
  {
    extern const RowGraph kLstmBlockGraph;
    extern const RowGraph kLstmBlockAlternativeGraphs[11];
    require(recurrentRow("lstmBlock", 9)
                .iArgDefault("peephole", 0, 0)
                .iArgDefault("dataFormat", 1, 0)
                .sampleTArgs({1.0, 0.0})
                .sampleInputShapes({{1}, {3, 2, 3}, {2, 4}, {2, 4}, {7, 16}, {4}, {4}, {4}, {16}})
                .literalIntInput(0, {3}, DataType::INT32, {1})
                .composite(&kLstmBlockGraph)
                .compositeAlternatives(
                    {&kLstmBlockAlternativeGraphs[0], &kLstmBlockAlternativeGraphs[1], &kLstmBlockAlternativeGraphs[2],
                     &kLstmBlockAlternativeGraphs[3], &kLstmBlockAlternativeGraphs[4], &kLstmBlockAlternativeGraphs[5],
                     &kLstmBlockAlternativeGraphs[6], &kLstmBlockAlternativeGraphs[7], &kLstmBlockAlternativeGraphs[8],
                     &kLstmBlockAlternativeGraphs[9], &kLstmBlockAlternativeGraphs[10]})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lstmLayerCell)
  // lstmLayerCell (5,2,0,1T,3I): its program is RowGraph.cpp's kLstmLayerCellGraph over the canonical call (one
  // FLOAT32 / DOUBLE type, biases, no peepholes, sigmoid gates, tanh cell and output activations, no clip); every
  // other call runs as native. The sample is that call: x [2, 3], Wx [3, 16], Wr [4, 16], b [16], hI [2, 4], cI [2, 4]
  // (B_ARG hasBiases true, hasPH false); iArgs gateAct 2 (sigmoid), cellAct 0 and outAct 0 (tanh), none of which reads
  // an alpha or beta, so the one tArg is cellClip 0.
  {
    extern const RowGraph kLstmLayerCellGraph;
    require(recurrentRow("lstmLayerCell", 6)
                .iArgDefault("gateAct", 0, 2)
                .iArgDefault("cellAct", 1, 0)
                .iArgDefault("outAct", 2, 0)
                .sampleTArgs({0.0})
                .sampleBArgs({true, false})
                .sampleInputShapes({{2, 3}, {3, 16}, {4, 16}, {16}, {2, 4}, {2, 4}})
                .composite(&kLstmLayerCellGraph)
                .registerSpec(&rowErr));
  }
  // lstmLayerCellBp (7,5,0,1T,3I), in lstmLayerCell.cpp under the same guard: its program is RowGraph.cpp's
  // kLstmLayerCellBpGraph over the canonical call (one FLOAT32 / DOUBLE type, biases b [16], no peepholes, sigmoid
  // gates, tanh cell and output activations, no clip); every other call runs as native.
  {
    extern const RowGraph kLstmLayerCellBpGraph;
    require(recurrentRow("lstmLayerCellBp", 7)
                .iArgDefault("gateAct", 0, 2)
                .iArgDefault("cellAct", 1, 0)
                .iArgDefault("outAct", 2, 0)
                .sampleTArgs({0.0})
                .sampleBArgs({true, false})
                .sampleInputShapes({{2, 3}, {3, 16}, {4, 16}, {16}, {2, 4}, {2, 4}, {2, 4}})
                .composite(&kLstmLayerCellBpGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lstmLayer)
  // lstmLayer_bp (4,1,0,1T,5I), in lstmLayer.cpp: the lstmLayer row's sample call (x [3, 2, 4] TNS, Wx [4, 20],
  // Wr [5, 20], forward direction, the eight B_ARGs with only retFullSeq set) plus dLdh [sL, bS, nOut] = [3, 2, 5].
  // Its program is the graph RowGraph.cpp's buildLstmLayerBpGraph states from a call's own arguments: the nine
  // declared graphs are that builder's over nine sample calls (lstmLayerBpSample: every data format, direction mode,
  // optional operand, gradient and activation), the row's own first, and callBuiltRowGraph builds every other call's.
  {
    extern const RowGraph kLstmLayerBpGraphs[9];
    require(recurrentRow("lstmLayer_bp", 4)
                .iArgDefault("dataFormat", 0, 0)
                .iArgDefault("directionMode", 1, 0)
                .iArgDefault("gateAct", 2, 2)
                .iArgDefault("cellAct", 3, 0)
                .iArgDefault("outAct", 4, 0)
                .sampleTArgs({0.0})
                .sampleBArgs({false, false, false, false, false, true, false, false})
                .sampleInputShapes({{3, 2, 4}, {4, 20}, {5, 20}, {3, 2, 5}})
                .composite(&kLstmLayerBpGraphs[0])
                .compositeAlternatives({&kLstmLayerBpGraphs[1], &kLstmLayerBpGraphs[2], &kLstmLayerBpGraphs[3],
                                        &kLstmLayerBpGraphs[4], &kLstmLayerBpGraphs[5], &kLstmLayerBpGraphs[6],
                                        &kLstmLayerBpGraphs[7], &kLstmLayerBpGraphs[8]})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_gruCell_bp)
  // gruCell_bp (10,6,0,0): its program is RowGraph.cpp's kGruCellBpGraph over the canonical FLOAT32 / DOUBLE call
  // (gruCell's sample x [2, 3], hi [2, 4], W [7, 8], Wc [7, 4], b [8], bc [4], then dLdr, dLdu, dLdc, dLdh [2, 4]);
  // every other call runs as native.
  {
    extern const RowGraph kGruCellBpGraph;
    require(recurrentRow("gruCell_bp", 10)
                .sampleInputShapes({{2, 3}, {2, 4}, {7, 8}, {7, 4}, {8}, {4}, {2, 4}, {2, 4}, {2, 4}, {2, 4}})
                .composite(&kGruCellBpGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_gru_bp)
  // gru_bp (6,5,0,0): the gru row's sample x [3, 2, 4], hI [2, 5], Wx [4, 15], Wh [5, 15], b [15], then dLdh
  // [3, 2, 5] last; no iArgs or tArgs (validGruParameters), linearBeforeReset its default true. The alternative call
  // adds the recurrent cell bias bRc [5] before dLdh. The two reset-before-linear graphs state the same two calls at
  // linearBeforeReset false (their own sample flag), and kGruBpByLengthGraphs the four calls with sequence lengths
  // (B_ARG(1), a literal INT32 [2] before dLdh), each a LOOP over the batch rows in native's order.
  {
    extern const RowGraph kGruBpGraph;
    extern const RowGraph kGruBpWithRecurrentBiasGraph;
    extern const RowGraph kGruBpResetBeforeLinearGraph;
    extern const RowGraph kGruBpResetBeforeLinearWithRecurrentBiasGraph;
    extern const RowGraph kGruBpByLengthGraphs[4];
    require(recurrentRow("gru_bp", 6)
                .sampleInputShapes({{3, 2, 4}, {2, 5}, {4, 15}, {5, 15}, {15}, {3, 2, 5}})
                .alternativeSampleInputShapes({{3, 2, 4}, {2, 5}, {4, 15}, {5, 15}, {15}, {5}, {3, 2, 5}})
                .composite(&kGruBpGraph)
                .compositeAlternatives({&kGruBpWithRecurrentBiasGraph, &kGruBpResetBeforeLinearGraph,
                                        &kGruBpResetBeforeLinearWithRecurrentBiasGraph, &kGruBpByLengthGraphs[0],
                                        &kGruBpByLengthGraphs[1], &kGruBpByLengthGraphs[2],
                                        &kGruBpByLengthGraphs[3]})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_sru_bp)
  // sru_bp (7,4,inplace,0,0): x [bS, K, N] = [2, 3, 4], w [3K, K] = [9, 3], b [2K] = [6], c0 [2, 3], c [2, 3, 4],
  // the last-step cotangent of c [2, 3], the cotangent of h [2, 3, 4].
  {
    extern const RowGraph kSruBpGraph;
    extern const RowGraph kSruBpSeqGradCtGraph;
    extern const RowGraph kSruBpMaskedGraph;
    extern const RowGraph kSruBpSeqGradCtMaskedGraph;
    require(recurrentRow("sru_bp", 7)
                .sampleInputShapes({{2, 3, 4}, {9, 3}, {6}, {2, 3}, {2, 3, 4}, {2, 3}, {2, 3, 4}})
                .composite(&kSruBpGraph)
                .compositeAlternatives({&kSruBpSeqGradCtGraph, &kSruBpMaskedGraph, &kSruBpSeqGradCtMaskedGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_sru_bi)
  // sru_bi (4..5,2,inplace,0,0): x [time, bS, 2 inSize] = [3, 2, 4] (inSize 2), w [2 inSize, 6 inSize] = [4, 12],
  // b [4 inSize] = [8], c0 [2, 4], optional mask [2, 4]; every operand in x's type (setSameMode).
  {
    extern const RowGraph kSruBiGraph;
    extern const RowGraph kSruBiMaskedGraph;
    require(recurrentRow("sru_bi", 4)
                .sampleInputShapes({{3, 2, 4}, {4, 12}, {8}, {2, 4}})
                .composite(&kSruBiGraph)
                .compositeAlternatives({&kSruBiMaskedGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_sru_bi_bp)
  // sru_bi_bp (7,4,inplace,0,0): sru_bi's operands, then ct [3, 2, 4], the cotangent of c0 [2, 4] and of h
  // [3, 2, 4].
  {
    extern const RowGraph kSruBiBpGraph;
    extern const RowGraph kSruBiBpMaskedGraph;
    require(recurrentRow("sru_bi_bp", 7)
                .sampleInputShapes({{3, 2, 4}, {4, 12}, {8}, {2, 4}, {3, 2, 4}, {2, 4}, {3, 2, 4}})
                .composite(&kSruBiBpGraph)
                .compositeAlternatives({&kSruBiBpMaskedGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_dynamic_bidirectional_rnn)
  // dynamic_bidirectional_rnn (7,4,0,0): batch-major x [bS, time, in] = [2, 3, 4] (iArg timeMajor 0), the forward
  // cell WxFW [4, 5], WhFW [5, 5], bFW [10] and a backward cell of another width, WxBW [4, 6], WhBW [6, 6],
  // bBW [12]; no initial states or maxTimeStep (width 7).
  {
    extern const RowGraph kDynamicBidirectionalRnnGraph;
    extern const RowGraph kDynamicBidirectionalRnnTimeMajorGraph;
    require(recurrentRow("dynamic_bidirectional_rnn", 7)
                .iArgDefault("timeMajor", 0, 0)
                .sampleInputShapes({{2, 3, 4}, {4, 5}, {5, 5}, {10}, {4, 6}, {6, 6}, {12}})
                .composite(&kDynamicBidirectionalRnnGraph)
                .compositeAlternatives({&kDynamicBidirectionalRnnTimeMajorGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_static_bidirectional_rnn)
  // static_bidirectional_rnn (7,3,0,0): time-major x [time, bS, in] = [3, 2, 4], then the same two cells; h is
  // [3, 2, 5 + 6].
  {
    extern const RowGraph kStaticBidirectionalRnnGraph;
    require(recurrentRow("static_bidirectional_rnn", 7)
                .sampleInputShapes({{3, 2, 4}, {4, 5}, {5, 5}, {10}, {4, 6}, {6, 6}, {12}})
                .composite(&kStaticBidirectionalRnnGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_selective_scan)
  // selective_scan (5..6,1,0,0): x [B, T, dim] = [2, 3, 4], A, B, C [B, T, N] = [2, 3, 5], D [dim] = [4];
  // optional h0 [B, dim, N] = [2, 4, 5], plus FP8 FLOAT32-carrier variants.
  {
    extern const RowGraph kSelectiveScanGraph;
    extern const RowGraph kSelectiveScanWithStateGraph;
    extern const RowGraph kSelectiveScanFp8Graph;
    extern const RowGraph kSelectiveScanWithStateFp8Graph;
    require(recurrentRow("selective_scan", 5)
                .sampleInputShapes({{2, 3, 4}, {2, 3, 5}, {2, 3, 5}, {2, 3, 5}, {4}})
                .composite(&kSelectiveScanGraph)
                .compositeAlternatives(
                    {&kSelectiveScanWithStateGraph, &kSelectiveScanFp8Graph, &kSelectiveScanWithStateFp8Graph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_ssm_scan)
  // ssm_scan (5..6,1,0,0): x [2, 3, 4], dt, A, B, C [B, L, state] = [2, 3, 5]; optional s [2, 4, 5],
  // plus FP8 FLOAT32-carrier variants.
  {
    extern const RowGraph kSsmScanGraph;
    extern const RowGraph kSsmScanWithStateGraph;
    extern const RowGraph kSsmScanFp8Graph;
    extern const RowGraph kSsmScanWithStateFp8Graph;
    require(recurrentRow("ssm_scan", 5)
                .sampleInputShapes({{2, 3, 4}, {2, 3, 5}, {2, 3, 5}, {2, 3, 5}, {2, 3, 5}})
                .composite(&kSsmScanGraph)
                .compositeAlternatives({&kSsmScanWithStateGraph, &kSsmScanFp8Graph, &kSsmScanWithStateFp8Graph})
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
