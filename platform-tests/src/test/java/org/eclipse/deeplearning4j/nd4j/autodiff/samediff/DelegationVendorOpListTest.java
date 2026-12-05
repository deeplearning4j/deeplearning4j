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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The vendor op list of every delegation backend (ADR-0184), printed straight from the native code
 * dispatch runs: {@code delegationVendorOpListReport} (libnd4j
 * graph/kernelspec/DelegationVendorOpList.h, full line grammar there). A delegation backend is the
 * list of ops its vendor implements plus the central translation of an op call onto them. The
 * report has one block per backend: each registered graph lane of kind DELEGATION (oneDNN Graph,
 * OpenVINO, ACL, NNAPI) with the vendor op each of its mapped / emitted tokens translates to, the
 * tokens the vendor rejects, the tokens a native kernel supplies and the tokens the lane composes;
 * and each eager vendor (oneDNN, ACL, cuDNN, ...) with the vendor entry points its registered
 * mapping rows take a region to. The backends listed are the ones this build compiles, plus ARM Compute and
 * NNAPI, which every build lists from their checkable projections (a host without the SDK still has the vendor's list).
 *
 * <p>Print the list:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=DelegationVendorOpListTest \
 *     -Dnd4j.kernelspec.delegation.oplist.file=/tmp/delegation-oplist.txt 2&gt;&amp;1 | tee /tmp/delegation-oplist.log
 * </pre>
 * Set {@code nd4j.kernelspec.delegation.oplist.file} to also write the text to a file. The test
 * checks the report is well formed; the content is the answer.
 *
 * <p>The oneDNN Graph block ({@code onednn_graph}, a build with {@code HAVE_ONEDNN}) is held to the
 * ADR-0184 form of a delegation lane: both sealed tables run in {@code delegatingVendorOps} mode, so every mapped
 * or emitted token names the {@code dnnl::graph::op::kind} (or the {@code dnnl::graph::logical_tensor} property)
 * the translation emits and no token is left unnamed; the lane supplies no native kernel (no {@code
 * DELEGATION_SUPPLY} line) and runs no native region; and every primitive the vendor lacks is a {@code
 * DELEGATION_REJECT} that names what the library is missing (Pow is one of them: the library declares the op, but
 * this build's CPU backend registers no kernel for it). The mapping rows are the contraction ({@code onednn.graph}
 * MatMul), the two static views ({@code onednn.static_view} StaticReshape / StaticTranspose) and the window regions
 * ({@code onednn.window}: the convolution, grouped convolution and deconvolution families with their backward
 * passes, and the pools), and no other region: no attention, normalization, recurrence or ordering region is
 * carried, so the central dispatcher runs such an op on another lane or natively. A {@code DELEGATION_REJECT} or
 * {@code DELEGATION_VENDOR_OP} line spells an {@code ExprOp} token the way {@code exprOpName} does (lower case:
 * {@code neg}, {@code lt}, {@code bit_and}) and a {@code TensorOp} token the way {@code tensorOpName} does (upper
 * case: {@code REDUCE}, {@code HALVES}).
 *
 * <p>The OpenVINO block ({@code openvino}, a build with {@code HAVE_OPENVINO}) is held to the same form: every
 * mapped or emitted token names the {@code ov::op::v<opset>::<Name>} op the translation emits, the lane supplies no
 * native kernel and composes no primitive of its own (a central composition over its vendor ops, truncation's, is
 * derived by the table, not stated by the lane), and its mapping rows take a contraction to {@code MatMul} and
 * the ORDER/1 sort family and top_k to {@code TopK}. Exp and Tanh are named ({@code ov::op::v0::Exp} / {@code
 * ov::op::v0::Tanh}), and the lane admits them unconditionally; their accuracy against native is the tolerance
 * TranscendentalUlpBounds.h declares for them. The primitives the opset16 vendor has no exact op for
 * (round-half-away, the C remainder, exp(x)-1, log(1+x), the two-argument arctangent, the widening
 * multiply-high, the per-element position word, the gamma family, the scaled exponential, the fused multiply-add,
 * the bit reinterpretation and the two CUDA fast exponentials), and erf / erfc (the plugin's polynomial has no bound
 * declared for this lane), are {@code DELEGATION_REJECT} lines in the lower-case spelling {@code exprOpName} uses.
 *
 * <p>The ARM Compute Library block ({@code acl}) and the Android NNAPI block ({@code nnapi}) print on every host: a
 * build without the SDK prints the block of the lane's checkable projection (AclLaneMetadata.cpp,
 * NnapiLaneMetadata.cpp), which expands the one list the real lane's tables expand, and the native report fails when
 * the registered lane and its projection print different lines. Both are held to the ADR-0184 form: every mapped or
 * emitted token names the {@code arm_compute} function or the {@code ANEURALNETWORKS_*} operation code the translation
 * emits; the lane supplies no native kernel and runs no native region; the primitives the vendor lacks (the C
 * remainder, the bitwise and shift families, the Philox word, the bounded loop, the bit reinterpretation, the run-time
 * branch) are {@code DELEGATION_REJECT} lines that state the reason; the composites whose composition reaches listed
 * ops only (MIN, MAX, FMA, CEIL, TRUNC, RINT, ROUND and RSQRT; and the composites that reach the EXP / LOG / SIN
 * leaves) are {@code DELEGATION_COMPOSED} lines and
 * never vendor ops, the set is pinned closed both ways (every COMPOSE line of either block is in the pinned set, so a
 * composition change that silently widens or narrows the derived set fails with the token named); and the only mapping rows are
 * the contraction ({@code NEGEMM} / {@code BATCH_MATMUL}) and the calibrated contraction ({@code
 * NEGEMMLowpMatrixMultiplyCore} / {@code CONV_2D}). No attention, recurrence, normalization, top_k or sort row is
 * carried, because neither SDK has one operation that computes it exactly (AclLaneMetadata.h and
 * NnapiLaneMetadata.h state the vendor fact per family). A build with {@code HAVE_ARMCOMPUTE} also lists the eager
 * {@code acl} block, whose mapping rows are held to the same rule.
 */
@Tag(TagNames.SAMEDIFF)
public class DelegationVendorOpListTest {

  private static final String TOKEN = "(?:ExprOp|TensorOp):\\S+";
  private static final String TYPES = "(?:[A-Z0-9_]+(?:,[A-Z0-9_]+)*|\\*|-)";

  private static final Pattern BACKEND =
      Pattern.compile("^DELEGATION_BACKEND (\\S+) layer=(GRAPH|EAGER) kind=DELEGATION "
          + "apis=(-|[^\\s,@]+@\\d+(?:,[^\\s,@]+@\\d+)*)$");
  private static final Pattern VENDOR_OP =
      Pattern.compile("^DELEGATION_VENDOR_OP (\\S+) (\\S+) covers=((?:ExprOp|TensorOp|REGION):\\S+) "
          + "route=(MAP|EMIT|TRANSLATE|DELEGATE) dtypes=(-|" + TYPES + "/" + TYPES + ")$");
  private static final Pattern VENDOR_OP_UNNAMED =
      Pattern.compile("^DELEGATION_VENDOR_OP_UNNAMED (\\S+) (" + TOKEN + ")$");
  private static final Pattern COMPOSED =
      Pattern.compile("^DELEGATION_COMPOSED (\\S+) (" + TOKEN + ") route=(COMPOSE|EXPAND|PRESENTATION)$");
  private static final Pattern REJECT = Pattern.compile("^DELEGATION_REJECT (\\S+) (\\S+) (\\S.*)$");
  private static final Pattern SUPPLY = Pattern.compile("^DELEGATION_SUPPLY (\\S+) (\\S+)$");
  private static final Pattern BACKEND_END =
      Pattern.compile("^DELEGATION_BACKEND_END (\\S+) vendorOps=(\\d+) unnamed=(\\d+) rejects=(\\d+) supplies=(\\d+)$");
  private static final Pattern OPLIST_END = Pattern.compile("^DELEGATION_OPLIST_END backends=(\\d+)$");

  /** The engine name oneDNN Graph registers under (kernelspec::kEngineOneDnnGraph). */
  private static final String ONEDNN_GRAPH = "onednn_graph";

  /**
   * The dnnl::graph::op::kind enumerators the oneDNN Graph lane's two sealed tables translate a primitive onto
   * (OneDnnGraphKernelExprLane.cpp's oneDnnExprTable and oneDnnTensorTable). Each is named in the report as a
   * {@code DELEGATION_VENDOR_OP} line of its own; a Reduce* op appears inside the one {@code
   * {ReduceSum,ReduceProd,ReduceMax,ReduceMin}} entry. Pow is not here: the library declares the op, but this
   * build's CPU backend registers no pattern or kernel for it, so POW is a reject (ONEDNN_GRAPH_REJECTED_TOKENS).
   */
  private static final String[] ONEDNN_GRAPH_VENDOR_OPS = {
    "Abs", "Sqrt", "Round", "Exp", "Log", "Tanh", "Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum",
    "Select", "TypeCast", "Concat", "StaticReshape", "StaticTranspose", "MatMul", "Quantize"
  };

  /**
   * The vendor op each token of the oneDNN Graph lane's two sealed tables translates onto, as {token, vendor op}
   * (oneDnnExprTable's {@code map} rows and oneDnnTensorTable's {@code emit} rows): NEG ends in the scale-1 Quantize
   * that stores its sign-flipped bytes (the library has no negation op; the byte flip is the lane's exact lowering, and
   * ADR-0154 Rule 1 holds a NaN result to NaN-ness only), FILL and BROADCAST end in Concat (the one bit-copy form that
   * repeats along an axis),
   * PREFIX is the StaticReshape of a whole prefix, the three conversions (STORAGE_ROUND, CONVERT, WIDEN, NARROW) are
   * the one TypeCast, and the leaves are the lane's own logical tensors. An ExprOp token is spelled as exprOpName
   * spells it (lower case), a TensorOp token as tensorOpName does (upper case).
   */
  private static final String[][] ONEDNN_GRAPH_TOKEN_VENDOR_OPS = {
    {"ExprOp:input", "dnnl::graph::logical_tensor"},
    {"ExprOp:scalar", "dnnl::graph::logical_tensor::property_type::constant"},
    {"ExprOp:const", "dnnl::graph::logical_tensor::property_type::constant"},
    {"ExprOp:neg", "dnnl::graph::op::kind::Quantize"},
    {"ExprOp:abs", "dnnl::graph::op::kind::Abs"},
    {"ExprOp:sqrt", "dnnl::graph::op::kind::Sqrt"},
    {"ExprOp:sqrt_seed", "dnnl::graph::op::kind::Sqrt"},
    {"ExprOp:rint", "dnnl::graph::op::kind::Round"},
    {"ExprOp:exp", "dnnl::graph::op::kind::Exp"},
    {"ExprOp:log", "dnnl::graph::op::kind::Log"},
    {"ExprOp:tanh", "dnnl::graph::op::kind::Tanh"},
    {"ExprOp:add", "dnnl::graph::op::kind::Add"},
    {"ExprOp:sub", "dnnl::graph::op::kind::Subtract"},
    {"ExprOp:mul", "dnnl::graph::op::kind::Multiply"},
    {"ExprOp:div", "dnnl::graph::op::kind::Divide"},
    {"ExprOp:max", "dnnl::graph::op::kind::Maximum"},
    {"ExprOp:min", "dnnl::graph::op::kind::Minimum"},
    {"ExprOp:select", "dnnl::graph::op::kind::Select"},
    {"ExprOp:storage_round", "dnnl::graph::op::kind::TypeCast"},
    {"ExprOp:convert", "dnnl::graph::op::kind::TypeCast"},
    {"TensorOp:WIDEN", "dnnl::graph::op::kind::TypeCast"},
    {"TensorOp:NARROW", "dnnl::graph::op::kind::TypeCast"},
    {"TensorOp:FILL", "dnnl::graph::op::kind::Concat"},
    {"TensorOp:BROADCAST", "dnnl::graph::op::kind::Concat"},
    {"TensorOp:RESHAPE", "dnnl::graph::op::kind::StaticReshape"},
    {"TensorOp:SELECT", "dnnl::graph::op::kind::Select"},
    {"TensorOp:REDUCE", "dnnl::graph::op::kind::{ReduceSum,ReduceProd,ReduceMax,ReduceMin}"},
    {"TensorOp:CONTRACT", "dnnl::graph::op::kind::MatMul"},
    {"TensorOp:PERMUTE", "dnnl::graph::op::kind::StaticTranspose"},
    {"TensorOp:PREFIX", "dnnl::graph::op::kind::StaticReshape"},
    {"TensorOp:IOTA", "dnnl::graph::op::kind::Concat"}
  };

  /**
   * The primitives oneDNN Graph's op::kind has no op for (or, for pow, no kernel this build registers). Each is a
   * {@code DELEGATION_REJECT} line that states the missing op in its reason, never a supplied native kernel, a lane
   * composition or a native region: sin, the bitwise and shift families, BIT_XOR included (no integer op), the C
   * remainder, the per-element position generators, the output extent that bounds them (output_extent) and the index
   * read, the position-returning reduction, the bounded loop and the bit reinterpretation, and the base-10 and base-2
   * logarithms (log10, log2: the library has the natural Log only); and the tensor tokens that need a Split, a
   * streamed fold, a Gather, a run-time branch or a Pad.
   */
  private static final String[] ONEDNN_GRAPH_REJECTED_TOKENS = {
    "ExprOp:sin", "ExprOp:pow",
    "ExprOp:fmod", "ExprOp:bit_and", "ExprOp:bit_or", "ExprOp:bit_xor",
    "ExprOp:bit_not", "ExprOp:shl", "ExprOp:shr", "ExprOp:position_word", "ExprOp:output_coord",
    "ExprOp:output_extent", "ExprOp:input_gather", "ExprOp:reduce_position", "ExprOp:bounded_loop", "ExprOp:bitcast",
    "ExprOp:log10", "ExprOp:log2", "TensorOp:HALVES",
    "TensorOp:CHUNK", "TensorOp:POSITIONS", "TensorOp:LOOP", "TensorOp:PRECEDES",
    "TensorOp:TAKE", "TensorOp:WHEN", "TensorOp:PAD"
  };

  /**
   * The comparisons, all six translated onto the one comparison the library has, GreaterEqual: each is the lane's one
   * static builder over its operands' FLOAT32 words (OneDnnGraphKernelExprLane.cpp's oneDnnExactCompare, ADR-0201
   * Decision 7), every GreaterEqual it emits comparing two ordered integers, so the answer is IEEE's on every operand
   * pair, NaN included, and no measurement of the library lists or rejects one.
   */
  private static final String[] ONEDNN_GRAPH_COMPARISON_TOKENS = {
    "ExprOp:lt", "ExprOp:le", "ExprOp:gt", "ExprOp:ge", "ExprOp:eq", "ExprOp:ne"
  };

  /**
   * The logical ops, translated onto GreaterEqual as the comparisons are: over {0, 1} keys AND, OR and NOT are exact
   * arithmetic ending in the same GreaterEqual(truth, 0.5) (OneDnnGraphKernelExprLane.cpp's kexprLogical), admitted by
   * the comparisons' own reader and operand rules (ADR-0201 Decision 7 item 10 supersedes ADR-0184's "no vendor
   * logical op" decline wherever an exact composition exists). Never rejected.
   */
  private static final String[] ONEDNN_GRAPH_LOGICAL_TOKENS = {"ExprOp:and", "ExprOp:or", "ExprOp:not"};

  /**
   * The structural expansions the central templates run over the lane's own listed ops (route EXPAND): READ over
   * StaticTranspose / StaticReshape, OFFSET over IOTA, Add and Multiply in exact f32 integers, and BELOW as IOTA below
   * its bound through the static comparison builder.
   */
  private static final String[] ONEDNN_GRAPH_EXPANDED_TENSOR_OPS = {"TensorOp:READ", "TensorOp:OFFSET", "TensorOp:BELOW"};

  /**
   * The composite primitives the lane runs as their ONE central composition over its own listed ops (user ruling
   * 2026-11-21): op::kind has no Floor, so floor is KernelExprMath.cpp's composeFloorFromRint, which is
   * select(rint(x) > x, rint(x) - 1, rint(x)) over Round, GreaterThan and Subtract. The result is exact for every
   * finite x, and it keeps -0, NaN and the infinities. Each prints as a {@code DELEGATION_COMPOSED} line with route
   * COMPOSE, is never rejected and never names a vendor op of its own.
   */
  private static final String[] ONEDNN_GRAPH_COMPOSED_EXPR_OPS = {"ExprOp:floor"};

  /**
   * The mapping rows of the oneDNN Graph lane (oneDnnApiMappings), as {@code api/entry@revision}: the two static
   * views, the window regions (convolution, grouped convolution, deconvolution and their backward passes, and the
   * pools) and, under {@code onednn.graph}, the one MatMul contraction row (its entry is the numeric {@code
   * dnnl_graph_op_matmul}, matched by ONEDNN_GRAPH_CONTRACT_ENTRY).
   */
  private static final String[] ONEDNN_GRAPH_REGION_VENDOR_OPS = {
    "onednn.static_view/StaticReshape@1", "onednn.static_view/StaticTranspose@1", "onednn.window/Convolution@1",
    "onednn.window/GroupedConvolution@1", "onednn.window/ConvTranspose@1", "onednn.window/ConvolutionBackward@1",
    "onednn.window/GroupedConvolutionBackward@1", "onednn.window/ConvTransposeBackward@1",
    "onednn.window/AvgPool@1", "onednn.window/AvgPoolBackward@1", "onednn.window/MaxPool@1",
    "onednn.window/MaxPoolBackward@1"
  };

  /** The one contraction row's entry: the numeric dnnl_graph_op_matmul, revision 1 of {@code onednn.graph}. */
  private static final Pattern ONEDNN_GRAPH_CONTRACT_ENTRY = Pattern.compile("^onednn\\.graph/[0-9]+@1$");

  /**
   * The central regions the oneDNN Graph mapping rows take to a vendor entry point. Attention (ATTENTION/1),
   * normalization (NORM/1), recurrence (DENSE_RECURRENCE/1) and ordering (ORDER/1) are not among them: the library
   * has no op that computes attention, a recurrent layer, top_k or a cumulative sum, and the lane lists no
   * normalization or softmax row either.
   */
  private static final String[] ONEDNN_GRAPH_REGION_SEMANTICS = {
    "REGION:CONTRACT/1", "REGION:CONVOLUTION/1", "REGION:POOL/1", "REGION:VIEW/PERMUTE/1", "REGION:VIEW/RESHAPE/1"
  };

  /**
   * The families no oneDNN Graph vendor op or mapping row names: the library has no op that computes attention, a
   * recurrent layer (LSTM / GRU), top_k, a sort or a cumulative sum, and the SoftMax and normalization ops it does
   * have are not on the list (they fold in the library's own order, and ADR-0184 names no bound for that).
   */
  private static final String[] ONEDNN_GRAPH_UNCARRIED_FAMILIES = {
    "attention", "lstm", "gru", "rnn", "topk", "top_k", "cumsum", "sort", "softmax", "norm"
  };

  /** The engine name OpenVINO registers under (kernelspec::kEngineOpenVino). */
  private static final String OPENVINO = "openvino";

  /**
   * The opset ops the OpenVINO lane's two sealed tables translate a primitive onto
   * (OpenVinoKernelExprLane.cpp's openVinoExprTable and openVinoTensorTable). Each is named in the report as a
   * {@code DELEGATION_VENDOR_OP} line of its own as {@code ov::op::v<opset>::<Name>}; the one REDUCE entry names the
   * ops it emits in one comma-separated field (CumSum, the Reduce* family, TopK and GatherElements). Exp and Tanh are
   * named (the lane maps exp and tanh onto the opset's own JIT polynomial emitters), though the lane admits them
   * unconditionally, and their accuracy against native is the tolerance TranscendentalUlpBounds.h declares; Erf is
   * not named, because the lane rejects it: the plugin's emitter is an absolute-error polynomial that returns 0 for a
   * tiny input, a deviation no ULP bound can cover.
   */
  private static final String[] OPENVINO_VENDOR_OPS = {
    "ov::op::v0::Constant", "ov::op::v0::Convert", "ov::op::v1::Select", "ov::op::v1::Divide", "ov::op::v1::Power",
    "ov::op::v1::Minimum", "ov::op::v1::Maximum", "ov::op::v3::Broadcast", "ov::op::v1::Reshape", "ov::op::v1::Split",
    "ov::op::v1::Transpose", "ov::op::v8::Slice", "ov::op::v12::Pad", "ov::op::v0::MatMul", "ov::op::v8::Gather",
    "ov::op::v5::Loop", "ov::op::v8::If", "ov::op::v0::Exp", "ov::op::v0::Tanh"
  };

  /**
   * The lane's own held storage views that name a token because no opset op carries it at all (ADR-0184's 2026-11-28
   * amendment): BITCAST is a reinterpretation of bits, which StorageBitcastOp -- an ov::OpExtension the lane registers,
   * running no arithmetic -- is in full.
   */
  private static final String[] OPENVINO_STORAGE_VIEW_OPS = {"dl4j_expr::StorageBitcast"};

  /**
   * The opset ops the one REDUCE entry names: the scan primitive, the reductions, and the ordering and picking
   * primitives the central compositions (the sampler's sorts, top_k, the NaN-first extremes) translate onto.
   */
  private static final String[] OPENVINO_REDUCE_OPS = {
    "ov::op::v0::CumSum", "ov::op::v1::ReduceProd", "ov::op::v1::ReduceMax", "ov::op::v1::ReduceMin",
    "ov::op::v1::ReduceLogicalOr", "ov::op::v1::ReduceLogicalAnd", "ov::op::v11::TopK", "ov::op::v6::GatherElements"
  };

  /**
   * The primitives the opset16 vendor has no exact op for, and the two whose opset op is not native's function.
   * Each is a {@code DELEGATION_REJECT} naming what is missing or the formula the plugin runs (the line's reason),
   * never a supplied native kernel and never a lane-local composition: the C remainder (v1::Mod is
   * x - trunc(x / y) * y from a rounded quotient, which is not fmodf), exp(x)-1, log(1+x), erf (the plugin's emitter
   * is an absolute-error polynomial that returns 0 for a tiny input, which no ULP bound covers) and erfc, the
   * two-argument arctangent, the gamma family (lgamma, digamma, polygamma, igamma, igammac), the scaled exponential, the
   * single-rounding fused multiply-add, the bit reinterpretation, the two CUDA fast exponentials and the base-10 and
   * base-2 logarithms (the opset has the natural Log only). An ExprOp token is
   * spelled as exprOpName spells it (lower case); REMAINDER is not here because the lane states no reason of its own
   * for it (its shared composition reaches fmod, so the table derives its rejection from that one). Truncation and
   * round-half-away-from-zero are not here either (user ruling 2026-11-21: a delegation lane may run a central
   * composition over vendor ops; it never states one of its own): opset16 has no truncation op, and its v5::Round
   * HALF_AWAY_FROM_ZERO is oneDNN's floor(|x| + 0.5) with the sign put back, which is not roundf, so neither vendor op
   * is used and the lane runs the one central composition instead (KernelExprMath.cpp composeTrunc and
   * composeRoundHalfAway) over its own Floor, Ceiling, Abs, comparisons, arithmetic and Select
   * ({@link #OPENVINO_COMPOSED_EXPR_OPS}).
   */
  private static final String[] OPENVINO_REJECTED_EXPR_OPS = {
    "ExprOp:fmod", "ExprOp:expm1", "ExprOp:log1p", "ExprOp:erf", "ExprOp:erfc",
    "ExprOp:atan2", "ExprOp:lgamma", "ExprOp:digamma", "ExprOp:polygamma",
    "ExprOp:igamma", "ExprOp:igammac", "ExprOp:exp_scaled", "ExprOp:fma", "ExprOp:fast_exp",
    "ExprOp:fast_exp_approx", "ExprOp:log10", "ExprOp:log2"
  };

  /**
   * The composite primitives the opset16 lane runs as their ONE central composition over its own listed ops (user
   * ruling 2026-11-21): truncation (composeTrunc), round-half-away-from-zero (composeRoundHalfAway) and the widening
   * multiply-high (composeMulHi over the i32 carrier's exact shifts, masks, products and sums). Each prints as a
   * {@code DELEGATION_COMPOSED} line with route COMPOSE, is never rejected and never names a vendor op of its own.
   */
  private static final String[] OPENVINO_COMPOSED_EXPR_OPS = {"ExprOp:trunc", "ExprOp:round", "ExprOp:mul_hi"};

  /** The engine name ARM Compute Library registers under (kernelspec::kEngineAcl). */
  private static final String ACL = "acl";

  /** The engine name Android NNAPI registers under (kernelspec::kEngineNnapi). */
  private static final String NNAPI = "nnapi";

  /**
   * The vendor op each token of the ACL lane's two sealed tables translates onto, as {token, vendor op}
   * (AclLaneMetadata.h's SD_ACL_EXPR_TRANSLATIONS and SD_ACL_TENSOR_TRANSLATIONS: the one list AclKernelExprLane.cpp's
   * real tables and AclLaneMetadata.cpp's checkable projection both expand). A vendor op is the {@code arm_compute}
   * function the statement runs; a chain joined with '+' (or '/') is the vendor's own fix-up of the one primitive.
   */
  private static final String[][] ACL_VENDOR_OPS = {
    {"ExprOp:input", "arm_compute::Tensor"},
    {"ExprOp:scalar", "arm_compute::Tensor(constant)"},
    {"ExprOp:const", "arm_compute::Tensor(constant)"},
    {"ExprOp:neg", "arm_compute::NENegLayer"},
    {"ExprOp:abs", "arm_compute::NEActivationLayer(ABS)"},
    {"ExprOp:sqrt", "arm_compute::NEActivationLayer(SQRT)"},
    {"ExprOp:not", "arm_compute::NELogicalNot"},
    {"ExprOp:add", "arm_compute::NEArithmeticAddition"},
    {"ExprOp:sub", "arm_compute::NEArithmeticSubtraction"},
    {"ExprOp:mul", "arm_compute::NEPixelWiseMultiplication"},
    {"ExprOp:div", "arm_compute::NEElementwiseDivision"},
    {"ExprOp:lt", "arm_compute::NEElementwiseComparison(Less)+NESelect"},
    {"ExprOp:le", "arm_compute::NEElementwiseComparison(LessEqual)+NESelect"},
    {"ExprOp:gt", "arm_compute::NEElementwiseComparison(Greater)+NESelect"},
    {"ExprOp:ge", "arm_compute::NEElementwiseComparison(GreaterEqual)+NESelect"},
    {"ExprOp:eq", "arm_compute::NEElementwiseComparison(Equal)+NESelect"},
    {"ExprOp:ne", "arm_compute::NEElementwiseComparison(NotEqual)+NESelect"},
    {"ExprOp:and", "arm_compute::NELogicalAnd"},
    {"ExprOp:or", "arm_compute::NELogicalOr"},
    {"ExprOp:select", "arm_compute::NESelect"},
    {"ExprOp:storage_round", "arm_compute::NECast(narrow)+NECast(widen)"},
    {"ExprOp:floor", "arm_compute::NEFloor"},
    {"ExprOp:exp", "arm_compute::NEExpLayer"},
    {"ExprOp:log", "arm_compute::NELogLayer"},
    {"ExprOp:sin", "arm_compute::NESinLayer"},
    {"ExprOp:pow", "arm_compute::NEElementwisePower"},
    {"ExprOp:tanh", "arm_compute::NEActivationLayer(TANH)"},
    {"ExprOp:output_coord", "arm_compute::Tensor(constant)"},
    {"ExprOp:output_extent", "arm_compute::Tensor(constant)"},
    {"ExprOp:reduce_position", "arm_compute::Tensor(constant)"},
    {"ExprOp:input_gather", "arm_compute::NECast+NEPixelWiseMultiplication+NEArithmeticAddition+NEReshape+NEGather"},
    {"ExprOp:truth", "arm_compute::NEElementwiseComparison(NotEqual)+NESelect"},
    {"ExprOp:convert", "arm_compute::NECast/NEDepthConvertLayer"},
    {"TensorOp:WIDEN", "arm_compute::NECast/NEDepthConvertLayer"},
    {"TensorOp:NARROW", "arm_compute::NECast"},
    {"TensorOp:FILL", "arm_compute::Tensor(constant)"},
    {"TensorOp:BROADCAST", "arm_compute::NETile"},
    {"TensorOp:RESHAPE", "arm_compute::NEReshapeLayer"},
    {"TensorOp:SELECT", "arm_compute::NESelect"},
    {"TensorOp:REDUCE", "arm_compute::NEReductionOperation/NEArgMinMaxLayer"},
    {"TensorOp:CONTRACT", "arm_compute::NEGEMM"},
    {"TensorOp:PERMUTE", "arm_compute::NEPermute"},
    {"TensorOp:PREFIX", "arm_compute::NESlice"},
    {"TensorOp:IOTA", "arm_compute::Tensor(constant)"},
    {"TensorOp:HALVES", "arm_compute::NESplit"},
    {"TensorOp:TAKE", "arm_compute::NEReshape+NEGather"},
    {"TensorOp:PAD", "arm_compute::NEPadLayer"}
  };

  /**
   * The vendor operation each token of the NNAPI lane's two sealed tables translates onto, as {token, vendor op}
   * (NnapiLaneMetadata.h's SD_NNAPI_EXPR_TRANSLATIONS and SD_NNAPI_TENSOR_TRANSLATIONS: the one list
   * NnapiKernelExprLane.cpp's real tables and NnapiLaneMetadata.cpp's checkable projection both expand). A vendor op
   * is the {@code ANEURALNETWORKS_*} operation code the statement emits, or the model-building call that writes the
   * operand; a chain joined with '+' (or '/') is the vendor's own fix-up of the one primitive.
   */
  private static final String[][] NNAPI_VENDOR_OPS = {
    {"ExprOp:input", "ANeuralNetworksModel_addOperand"},
    {"ExprOp:scalar", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"ExprOp:const", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"ExprOp:neg", "ANEURALNETWORKS_NEG"},
    {"ExprOp:abs", "ANEURALNETWORKS_ABS"},
    {"ExprOp:sqrt", "ANEURALNETWORKS_SQRT"},
    {"ExprOp:floor", "ANEURALNETWORKS_FLOOR"},
    {"ExprOp:not", "ANEURALNETWORKS_LOGICAL_NOT"},
    {"ExprOp:add", "ANEURALNETWORKS_ADD"},
    {"ExprOp:sub", "ANEURALNETWORKS_SUB"},
    {"ExprOp:mul", "ANEURALNETWORKS_MUL"},
    {"ExprOp:div", "ANEURALNETWORKS_DIV"},
    {"ExprOp:lt", "ANEURALNETWORKS_LESS"},
    {"ExprOp:le", "ANEURALNETWORKS_LESS_EQUAL"},
    {"ExprOp:gt", "ANEURALNETWORKS_GREATER"},
    {"ExprOp:ge", "ANEURALNETWORKS_GREATER_EQUAL"},
    {"ExprOp:eq", "ANEURALNETWORKS_EQUAL"},
    {"ExprOp:ne", "ANEURALNETWORKS_NOT_EQUAL"},
    {"ExprOp:and", "ANEURALNETWORKS_LOGICAL_AND"},
    {"ExprOp:or", "ANEURALNETWORKS_LOGICAL_OR"},
    {"ExprOp:select", "ANEURALNETWORKS_SELECT"},
    {"ExprOp:storage_round", "ANEURALNETWORKS_CAST(narrow)+ANEURALNETWORKS_CAST(widen)"},
    {"ExprOp:exp", "ANEURALNETWORKS_EXP"},
    {"ExprOp:log", "ANEURALNETWORKS_LOG"},
    {"ExprOp:sin", "ANEURALNETWORKS_SIN"},
    {"ExprOp:pow", "ANEURALNETWORKS_POW"},
    {"ExprOp:tanh", "ANEURALNETWORKS_TANH"},
    {"ExprOp:output_coord", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"ExprOp:output_extent", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"ExprOp:reduce_position", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"ExprOp:input_gather", "ANEURALNETWORKS_CAST+ANEURALNETWORKS_MUL+ANEURALNETWORKS_ADD+ANEURALNETWORKS_RESHAPE+"
        + "ANEURALNETWORKS_EMBEDDING_LOOKUP"},
    {"ExprOp:truth", "ANEURALNETWORKS_NOT_EQUAL"},
    {"ExprOp:convert", "ANEURALNETWORKS_CAST/ANEURALNETWORKS_NOT_EQUAL"},
    {"TensorOp:WIDEN", "ANEURALNETWORKS_CAST/ANEURALNETWORKS_SELECT"},
    {"TensorOp:NARROW", "ANEURALNETWORKS_CAST/ANEURALNETWORKS_NOT_EQUAL"},
    {"TensorOp:FILL", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"TensorOp:BROADCAST", "ANEURALNETWORKS_TILE"},
    {"TensorOp:RESHAPE", "ANEURALNETWORKS_RESHAPE"},
    {"TensorOp:HALVES", "ANEURALNETWORKS_SPLIT"},
    {"TensorOp:SELECT", "ANEURALNETWORKS_SELECT"},
    {"TensorOp:REDUCE", "ANEURALNETWORKS_REDUCE_SUM/ANEURALNETWORKS_REDUCE_PROD/ANEURALNETWORKS_REDUCE_MAX/"
        + "ANEURALNETWORKS_REDUCE_MIN/ANEURALNETWORKS_ARGMAX/ANEURALNETWORKS_ARGMIN"},
    {"TensorOp:CONTRACT", "ANEURALNETWORKS_BATCH_MATMUL"},
    {"TensorOp:PERMUTE", "ANEURALNETWORKS_TRANSPOSE"},
    {"TensorOp:PREFIX", "ANEURALNETWORKS_RESHAPE+ANEURALNETWORKS_SLICE"},
    {"TensorOp:IOTA", "ANeuralNetworksModel_setOperandValue(constant)"},
    {"TensorOp:TAKE", "ANEURALNETWORKS_RESHAPE+ANEURALNETWORKS_EMBEDDING_LOOKUP"},
    {"TensorOp:PAD", "ANEURALNETWORKS_PAD_V2"}
  };

  /**
   * The primitives neither mobile SDK implements exactly. Each is a {@code DELEGATION_REJECT} that states what the
   * vendor lacks, never a supplied native kernel and never a lane-local composition: the C remainder, the bitwise and
   * shift families, the Philox word, the bounded loop and the bit reinterpretation (and, as a tensor token, the
   * run-time branch).
   */
  private static final String[] MOBILE_REJECTED_TOKENS = {
    "ExprOp:fmod", "ExprOp:bit_and", "ExprOp:bit_or", "ExprOp:bit_xor", "ExprOp:bit_not", "ExprOp:shl", "ExprOp:shr",
    "ExprOp:position_word", "ExprOp:bounded_loop", "ExprOp:bitcast", "ExprOp:log10", "ExprOp:log2", "TensorOp:WHEN"
  };

  /**
   * The composites the central translation expands onto listed ops only (KernelExprMath.cpp), each named by both
   * lanes' own metadata prose (AclLaneMetadata.h and the NnapiKernelExprLane.cpp header): MIN and MAX are the comparison-and-select native's sd_min /
   * sd_max are (the vendor's minimum and maximum carry their own NaN rule), FMA reaches MUL and ADD, CEIL is
   * -FLOOR(-x), TRUNC is the sign-selected CEIL/FLOOR, RINT is the floor-only round-half-even fold, and ROUND is the
   * round-half-away fold over FLOOR. LOG1P, ASINH, ACOSH and ATANH reach EXP and LOG (LOG1P's Kahan form reaches
   * LOG) and derive COMPOSE on both blocks unconditionally. The lane lists no vendor op for them, so each prints as a
   * {@code DELEGATION_COMPOSED} line with route COMPOSE. These are pinned positively on both mobile blocks.
   */
  private static final String[] MOBILE_COMPOSED_EXPR_OPS = {
    "ExprOp:min", "ExprOp:max", "ExprOp:fma", "ExprOp:ceil", "ExprOp:trunc", "ExprOp:rint", "ExprOp:round",
    "ExprOp:log1p", "ExprOp:asinh", "ExprOp:acosh", "ExprOp:atanh"
  };

  /**
   * Further composites the closed-set check allows as COMPOSE on either mobile block, without a positive pin (the
   * lanes' prose does not name every one of them on both): RSQRT is 1/SQRT (the vendor's own rsqrt/round primitives
   * are not native's rounding), ATAN is the fdlibm polynomial over the arithmetic and ABS leaves, ATAN2 reaches DIV
   * and ATAN, and ASIN / ACOS reach ATAN with SQRT. COS and TAN reach SIN, and ERF / ERFC / EXPM1 / SINH / COSH /
   * EXP_SCALED reach EXP or LOG (the ACL and NNAPI transcendental leaves); the closed-set check allows them as COMPOSE
   * without requiring it. LGAMMA (Cody's rational form, Stirling's series and the reflection through the reduced
   * sin(pi x): FLOOR, RINT, SIN, COS, LOG), DIGAMMA (the asymptotic expansion and the reflection through TAN, FLOOR and
   * LOG) and POLYGAMMA (the unrolled zeta series, the DIGAMMA token and FLOOR) reach only those leaves and the mapped
   * arithmetic, comparisons and Select (KernelExprMath.cpp composeLgammaCore, composeDigammaCore, composePolygamma),
   * so both blocks derive COMPOSE for them; IGAMMA and IGAMMAC build a BOUNDED_LOOP and stay derived rejects.
   * FAST_EXP and FAST_EXP_APPROX are the lane's exact EXP on a lane with no hardware fast exponential
   * (composeFastExp / composeFastExpApprox), and SQRT_SEED is the lane's own SQRT (composeSqrtSeed).
   */
  private static final String[] MOBILE_COMPOSED_EXPR_OPS_ALLOWED = {
    "ExprOp:rsqrt", "ExprOp:atan", "ExprOp:atan2", "ExprOp:asin", "ExprOp:acos", "ExprOp:cos", "ExprOp:tan",
    "ExprOp:erf", "ExprOp:erfc", "ExprOp:expm1", "ExprOp:sinh", "ExprOp:cosh", "ExprOp:exp_scaled",
    "ExprOp:lgamma", "ExprOp:digamma", "ExprOp:polygamma", "ExprOp:fast_exp", "ExprOp:fast_exp_approx",
    "ExprOp:sqrt_seed"
  };

  /** The structural expansions the central translation runs over the emitted primitives (route EXPAND). */
  private static final String[] MOBILE_EXPANDED_TENSOR_OPS = {"TensorOp:READ", "TensorOp:OFFSET", "TensorOp:BELOW"};

  /** The streamed-fold tokens a whole-tensor lane realizes through REDUCE (route PRESENTATION), not vendor ops. */
  private static final String[] MOBILE_PRESENTED_TENSOR_OPS = {
    "TensorOp:CHUNK", "TensorOp:POSITIONS", "TensorOp:LOOP", "TensorOp:PRECEDES"
  };

  /**
   * The vendor families neither mobile SDK carries as one exact operation (AclLaneMetadata.h and NnapiLaneMetadata.h
   * state the vendor fact for each): attention, recurrence, normalization, top_k and sort. No vendor op and no mapping
   * row of either lane may name one; the central dispatcher runs such an op on another lane.
   */
  private static final String[] UNCARRIED_VENDOR_FAMILIES = {
    "attention", "lstm", "rnn", "topk", "top_k", "softmax", "normalization", "normalize", "sort"
  };

  /**
   * The families the eager ACL block's mapping rows do not name either. The eager rows do carry one-op-to-one-vendor-op
   * normalization rows ({@code acl.norm}, {@code acl.lrn}: a declarable softmax or batchnorm call is one
   * NESoftmaxLayer / NEBatchNormalizationLayer call), so the
   * normalization names are not in this list; attention, recurrence, top_k and sort stay uncarried.
   */
  private static final String[] UNCARRIED_EAGER_FAMILIES = {"attention", "lstm", "rnn", "topk", "top_k", "sort"};

  /** The contraction rows of the ACL lane's mapping table: dense NEGEMM and the calibrated NEGEMMLowp contraction. */
  private static final String[] ACL_REGION_VENDOR_OPS = {
    "acl.neon.negemm/NEGEMM@2504", "acl.neon.negemmlowp/NEGEMMLowpMatrixMultiplyCore@2504"
  };

  /** The contraction rows of the NNAPI lane's mapping table: dense BATCH_MATMUL and the calibrated CONV_2D. */
  private static final String[] NNAPI_REGION_VENDOR_OPS = {"android.nnapi/BATCH_MATMUL@6", "android.nnapi/CONV_2D@6"};

  /** One backend block as the report prints it, with the lines counted so far. */
  private static final class Block {
    final String engine;
    final boolean eager;
    final Set<String> vendorOpLines = new HashSet<>();
    /**
     * The vendor op each MAP / EMIT DELEGATION_VENDOR_OP line names (group 2 of the line): a lane table's
     * translation of one ExprOp / TensorOp. The REGION lines name a mapping row's entry point instead.
     */
    final Set<String> vendorOpNames = new HashSet<>();
    /**
     * The vendor entry point each REGION line names (group 2 of the line, {@code api/entry@revision}): the mapping
     * row a central region (a contraction, a static view, a window, an ordering) is taken to.
     */
    final Set<String> regionVendorOps = new HashSet<>();
    /** The central region each REGION line covers (group 3 of the line, {@code REGION:<semantic>}). */
    final Set<String> regionSemantics = new HashSet<>();
    /** The primitive each DELEGATION_REJECT line rejects (group 2 of the line). */
    final Set<String> rejectTokens = new HashSet<>();
    /** The vendor op each MAP / EMIT line names, by the token it covers (group 3 of the line). */
    final Map<String, String> vendorOpByToken = new HashMap<>();
    /** The route each DELEGATION_COMPOSED line states (COMPOSE, EXPAND or PRESENTATION), by token. */
    final Map<String, String> composedRoutes = new HashMap<>();
    /** The reason each DELEGATION_REJECT line states, by the primitive it rejects. */
    final Map<String, String> rejectReasons = new HashMap<>();
    int vendorOps;
    int unnamed;
    int rejects;
    int supplies;

    Block(String engine, boolean eager) {
      this.engine = engine;
      this.eager = eager;
    }
  }

  @Test
  @Timeout(3600)
  public void printDelegationVendorOpList() throws IOException {
    final String report = Nd4j.getNativeOps().delegationVendorOpListReport();
    assertNotNull(report, "delegationVendorOpListReport returned null");
    System.out.println(report);
    final String file = System.getProperty(ND4JSystemProperties.DELEGATION_OPLIST_FILE);
    if (file != null && !file.isEmpty()) {
      final Path path = Paths.get(file);
      if (path.getParent() != null) Files.createDirectories(path.getParent());
      Files.write(path, report.getBytes(StandardCharsets.UTF_8));
    }

    final List<String> malformed = new ArrayList<>();
    final Map<String, Block> closedBlocks = new HashMap<>();
    final Map<String, Block> closedEagerBlocks = new HashMap<>();
    Block block = null;
    Block previous = null;
    int backends = 0;
    Matcher end = null;
    for (String line : report.split("\n")) {
      if (line.isEmpty()) continue;
      assertFalse(line.startsWith("DELEGATION_OPLIST_ERROR"), "the native report failed: " + line);
      assertNull(end, "line after DELEGATION_OPLIST_END: " + line);
      Matcher m;
      if ((m = BACKEND.matcher(line)).matches()) {
        assertNull(block, "DELEGATION_BACKEND inside the open block of " + (block == null ? "" : block.engine));
        block = new Block(m.group(1), "EAGER".equals(m.group(2)));
        if (previous != null) {
          assertFalse(previous.eager && !block.eager, "a GRAPH block after an EAGER block: " + line);
          if (previous.eager == block.eager)
            assertTrue(previous.engine.compareTo(block.engine) <= 0,
                "blocks of one layer are not sorted by engine: " + previous.engine + ", " + block.engine);
        }
        backends++;
      } else if ((m = VENDOR_OP.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertFalse("-".equals(m.group(2)), "a vendor op line names an empty vendor token: " + line);
        final String covers = m.group(3);
        final String route = m.group(4);
        if ("MAP".equals(route)) assertTrue(covers.startsWith("ExprOp:"), "MAP covers an ExprOp: " + line);
        else if ("EMIT".equals(route)) assertTrue(covers.startsWith("TensorOp:"), "EMIT covers a TensorOp: " + line);
        else assertTrue(covers.startsWith("REGION:"), route + " covers a region: " + line);
        if (block.eager)
          assertTrue(covers.startsWith("REGION:"), "an eager backend lists mapping rows only: " + line);
        assertTrue(block.vendorOpLines.add(line), "vendor op line printed twice: " + line);
        if ("MAP".equals(route) || "EMIT".equals(route)) {
          block.vendorOpNames.add(m.group(2));
          block.vendorOpByToken.put(covers, m.group(2));
        } else {
          block.regionVendorOps.add(m.group(2));
          block.regionSemantics.add(covers);
        }
        block.vendorOps++;
      } else if ((m = VENDOR_OP_UNNAMED.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertFalse(block.eager, "an eager backend lists mapping rows only: " + line);
        block.unnamed++;
      } else if ((m = COMPOSED.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertFalse(block.eager, "an eager backend lists mapping rows only: " + line);
        block.composedRoutes.put(m.group(2), m.group(3));
      } else if ((m = REJECT.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertFalse(block.eager, "an eager backend lists mapping rows only: " + line);
        block.rejectTokens.add(m.group(2));
        block.rejectReasons.put(m.group(2), m.group(3));
        block.rejects++;
      } else if ((m = SUPPLY.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertFalse(block.eager, "an eager backend lists mapping rows only: " + line);
        block.supplies++;
      } else if ((m = BACKEND_END.matcher(line)).matches()) {
        requireInBlock(block, m.group(1), line);
        assertEquals(block.vendorOps, Integer.parseInt(m.group(2)), block.engine + ": vendorOps=");
        assertEquals(block.unnamed, Integer.parseInt(m.group(3)), block.engine + ": unnamed=");
        assertEquals(block.rejects, Integer.parseInt(m.group(4)), block.engine + ": rejects=");
        assertEquals(block.supplies, Integer.parseInt(m.group(5)), block.engine + ": supplies=");
        // A vendor with both a graph lane and eager helpers (ARM Compute) prints one block of each layer under one name.
        if (block.eager) closedEagerBlocks.put(block.engine, block);
        else closedBlocks.put(block.engine, block);
        previous = block;
        block = null;
      } else if ((m = OPLIST_END.matcher(line)).matches()) {
        assertNull(block, "DELEGATION_OPLIST_END inside the open block of " + (block == null ? "" : block.engine));
        end = m;
      } else {
        malformed.add(line);
      }
    }
    assertTrue(malformed.isEmpty(), "lines outside the DELEGATION grammar: " + malformed);
    assertNull(block, "a DELEGATION_BACKEND block is not closed");
    assertNotNull(end, "no DELEGATION_OPLIST_END line");
    assertEquals(backends, Integer.parseInt(end.group(1)), "DELEGATION_OPLIST_END backends= differs from the blocks");
    assertTrue(backends >= 1, "the report lists no delegation backend");
    if (Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"))
      assertOneDnnGraphBlock(closedBlocks.get(ONEDNN_GRAPH));
    if (Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"))
      assertOpenVinoBlock(closedBlocks.get(OPENVINO));
    // ARM Compute and NNAPI list on every host: a build without the SDK prints the lane's checkable projection.
    assertMobileLaneBlock(closedBlocks.get(ACL), ACL, new String[] {"arm_compute::"}, ACL_VENDOR_OPS,
        ACL_REGION_VENDOR_OPS, new String[] {"ACL"});
    assertMobileLaneBlock(closedBlocks.get(NNAPI), NNAPI, new String[] {"ANEURALNETWORKS_", "ANeuralNetworksModel_"},
        NNAPI_VENDOR_OPS, NNAPI_REGION_VENDOR_OPS, new String[] {"NNAPI", "ANEURALNETWORKS"});
    if (Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ARMCOMPUTE"))
      assertAclEagerBlock(closedEagerBlocks.get(ACL));
  }

  /**
   * A mobile delegation lane's block (ARM Compute or NNAPI) in the ADR-0184 form: a graph-layer delegation backend
   * whose every mapped or emitted token names the vendor function or operation code that implements it (the one list
   * {@code vendorOps}), which supplies no native kernel, whose rejects state what the vendor lacks, whose composites
   * reach listed ops only, and whose mapping rows are the two contraction rows the vendor computes exactly. The
   * attention, recurrence, normalization, top_k and sort families are named by no vendor op and no mapping row: neither
   * SDK has one operation that computes them exactly, so the central dispatcher runs such an op on another lane.
   */
  private static void assertMobileLaneBlock(Block block, String engine, String[] vendorPrefixes,
      String[][] vendorOps, String[] regionVendorOps, String[] reasonMarkers) {
    assertNotNull(block, "the report lists no " + engine + " DELEGATION_BACKEND block");
    assertFalse(block.eager, engine + " is a graph-layer lane here, not an eager vendor");
    assertEquals(0, block.unnamed,
        engine + ": every mapped or emitted token names the vendor function that implements it (no "
            + "DELEGATION_VENDOR_OP_UNNAMED line)");
    assertEquals(0, block.supplies,
        engine + ": a delegation lane supplies no native kernel (no DELEGATION_SUPPLY line)");
    assertTrue(block.vendorOps > 0, engine + " lists no vendor op");
    // Every vendor op is a function or operation code of the vendor's own API.
    for (String vendorOp : block.vendorOpNames) {
      boolean named = false;
      for (String prefix : vendorPrefixes) named |= vendorOp.startsWith(prefix);
      assertTrue(named, engine + ": a vendor op is not named by the vendor's own API: " + vendorOp);
    }
    // Each token translates onto exactly the vendor op the one list names.
    for (String[] entry : vendorOps)
      assertEquals(entry[1], block.vendorOpByToken.get(entry[0]),
          engine + ": " + entry[0] + " does not translate onto " + entry[1] + "; named: " + block.vendorOpByToken);
    // The vendor has no exact primitive for these: each is a reject that states the reason, never a supply.
    for (String token : MOBILE_REJECTED_TOKENS) {
      assertTrue(block.rejectTokens.contains(token),
          engine + " does not reject " + token + "; rejects: " + block.rejectTokens);
      assertFalse(block.vendorOpByToken.containsKey(token), engine + " names a vendor op for the rejected " + token);
      final String reason = block.rejectReasons.get(token);
      assertFalse("no reason stated".equals(reason), engine + ": the reject of " + token + " states no reason");
      boolean namesVendor = false;
      for (String marker : reasonMarkers) namesVendor |= reason.contains(marker);
      assertTrue(namesVendor, engine + ": the reject of " + token + " does not say what the vendor lacks: " + reason);
    }
    // A composite that reaches listed ops only is composed, never a vendor op of its own.
    for (String token : MOBILE_COMPOSED_EXPR_OPS) {
      assertEquals("COMPOSE", block.composedRoutes.get(token),
          engine + ": " + token + " is not composed from listed ops; composed: " + block.composedRoutes);
      assertFalse(block.vendorOpByToken.containsKey(token), engine + " names a vendor op for the composite " + token);
    }
    // The derived COMPOSE set is pinned closed: every DELEGATION_COMPOSED route=COMPOSE line of the block is one of
    // the pinned tokens. A composition whose reach changed (KernelExprMath.cpp) or a new vendor mapping that shadows
    // one must be added here after checking its reach is exact, not left to drift silently (user ruling 2026-11-21:
    // a derived COMPOSE is the one central composition over listed vendor ops, reported, never a formula of the
    // lane's own).
    for (Map.Entry<String, String> composed : block.composedRoutes.entrySet()) {
      if (!"COMPOSE".equals(composed.getValue())) continue;
      boolean pinned = false;
      for (String token : MOBILE_COMPOSED_EXPR_OPS) pinned |= composed.getKey().equals(token);
      for (String token : MOBILE_COMPOSED_EXPR_OPS_ALLOWED) pinned |= composed.getKey().equals(token);
      assertTrue(pinned, engine + ": " + composed.getKey() + " derives COMPOSE but is not in the pinned derived set"
          + " (MOBILE_COMPOSED_EXPR_OPS / MOBILE_COMPOSED_EXPR_OPS_ALLOWED"
          + "); check its shared composition's reach (KernelExprMath.cpp) is exact and pinned-listed, or the op"
          + " must derive a reject");
    }
    for (String token : MOBILE_EXPANDED_TENSOR_OPS)
      assertEquals("EXPAND", block.composedRoutes.get(token), engine + ": " + token + " is not a central expansion");
    for (String token : MOBILE_PRESENTED_TENSOR_OPS)
      assertEquals("PRESENTATION", block.composedRoutes.get(token),
          engine + ": " + token + " is not realized through REDUCE");
    // The mapping rows are the contraction rows the vendor computes exactly, and only those.
    final Set<String> regions = new HashSet<>();
    for (String region : regionVendorOps) regions.add(region);
    assertEquals(regions, block.regionVendorOps,
        engine + ": the mapping rows are the contraction rows only; regions: " + block.regionVendorOps);
    assertNoUncarriedFamily(engine, block.vendorOpNames, UNCARRIED_VENDOR_FAMILIES);
    assertNoUncarriedFamily(engine, block.regionVendorOps, UNCARRIED_VENDOR_FAMILIES);
  }

  /**
   * The eager ACL block of a {@code HAVE_ARMCOMPUTE} build: the mapping rows the eager helpers register, each one
   * declarable op taken to one vendor primitive of an {@code acl.*} entry namespace. The vendor has no attention,
   * recurrence, top_k or sort function the rows could take an op to, so no row names one.
   */
  private static void assertAclEagerBlock(Block block) {
    assertNotNull(block, "a HAVE_ARMCOMPUTE build lists no eager " + ACL + " block");
    assertTrue(block.eager, "the " + ACL + " block is not the eager one");
    assertTrue(block.vendorOps > 0, "the eager " + ACL + " block lists no mapping row");
    for (String region : block.regionVendorOps)
      assertTrue(region.startsWith("acl."), "an eager ACL mapping row is not an acl.* entry point: " + region);
    assertNoUncarriedFamily("eager " + ACL, block.regionVendorOps, UNCARRIED_EAGER_FAMILIES);
  }

  private static void assertNoUncarriedFamily(String engine, Set<String> names, String[] families) {
    for (String name : names) {
      final String lower = name.toLowerCase(Locale.ROOT);
      for (String family : families)
        assertFalse(lower.contains(family), engine + ": " + name + " names the " + family
            + " family, which the vendor does not carry as one exact operation");
    }
  }

  /**
   * The OpenVINO lane's block in the ADR-0184 form: a graph-layer delegation backend whose every mapped or emitted
   * token names the opset op that implements it, which supplies no native kernel, whose rejects say what the opset16
   * vendor lacks, and whose mapping rows take the central regions to opset entry points (MatMul for a contraction,
   * TopK for the ORDER/1 sort family and top_k).
   */
  private static void assertOpenVinoBlock(Block block) {
    assertNotNull(block, "a HAVE_OPENVINO build lists no " + OPENVINO + " DELEGATION_BACKEND block");
    assertFalse(block.eager, OPENVINO + " is a graph-layer lane, not an eager vendor");
    assertEquals(0, block.unnamed,
        OPENVINO + ": every mapped or emitted token names the opset op that implements it (no "
            + "DELEGATION_VENDOR_OP_UNNAMED line)");
    assertEquals(0, block.supplies,
        OPENVINO + ": a delegation lane supplies no native kernel (no DELEGATION_SUPPLY line)");
    assertTrue(block.vendorOps > 0, OPENVINO + " lists no vendor op");
    for (String vendorOp : block.vendorOpNames)
      assertTrue(vendorOp.startsWith("ov::op::v") || Arrays.asList(OPENVINO_STORAGE_VIEW_OPS).contains(vendorOp),
          OPENVINO + ": a vendor op is neither an ov::op name nor a held storage view: " + vendorOp);
    // BITCAST maps onto the held storage view, never a reject.
    assertEquals("dl4j_expr::StorageBitcast", block.vendorOpByToken.get("ExprOp:bitcast"),
        OPENVINO + ": ExprOp:bitcast is not StorageBitcastOp; named: " + block.vendorOpByToken);
    assertFalse(block.rejectTokens.contains("ExprOp:bitcast"),
        OPENVINO + " rejects ExprOp:bitcast although StorageBitcastOp reinterprets every same-width pair");
    for (String op : OPENVINO_VENDOR_OPS)
      assertTrue(block.vendorOpNames.contains(op),
          OPENVINO + " does not name " + op + "; named: " + block.vendorOpNames);
    final String named = String.join("|", block.vendorOpNames);
    for (String op : OPENVINO_REDUCE_OPS)
      assertTrue(named.contains(op), OPENVINO + " does not name " + op + " (the REDUCE entry); named: " + named);
    // The vendor has no exact op for these: each is a reject with its reason, never supplied.
    for (String token : OPENVINO_REJECTED_EXPR_OPS)
      assertTrue(block.rejectTokens.contains(token),
          OPENVINO + " does not reject " + token + "; rejects: " + block.rejectTokens);
    // Truncation (no opset op) and round-half-away-from-zero (v5::Round's half-away mode is oneDNN's floor(|x| + 0.5)
    // with the sign put back, not roundf) are each the central composition over the lane's own listed ops, so each
    // prints as a DELEGATION_COMPOSED line, is never rejected, and never names a vendor op of its own.
    for (String token : OPENVINO_COMPOSED_EXPR_OPS) {
      assertEquals("COMPOSE", block.composedRoutes.get(token),
          OPENVINO + ": " + token + " is not composed from listed ops; composed: " + block.composedRoutes);
      assertFalse(block.rejectTokens.contains(token),
          OPENVINO + " rejects " + token + " although its central composition reaches listed ops only");
      assertFalse(block.vendorOpByToken.containsKey(token),
          OPENVINO + " names a vendor op for the composite " + token);
    }
    // v5::Round is named for RINT only (its HALF_TO_EVEN mode is native's rint exactly); its half-away mode is not
    // roundf, so the ROUND token never maps onto it (ROUND is the composition above).
    assertEquals("ov::op::v5::Round", block.vendorOpByToken.get("ExprOp:rint"),
        OPENVINO + ": ExprOp:rint is not v5::Round (HALF_TO_EVEN); named: " + block.vendorOpByToken);
    // Erf and Mod are the ones the opset has an op for whose formula is not native's function (Erf: the plugin's
    // absolute-error polynomial, which returns 0 for a tiny input and no ULP bound can cover; Mod:
    // x - trunc(x / y) * y, not fmodf), so each is a reject and never a named vendor op.
    assertFalse(block.vendorOpNames.contains("ov::op::v0::Erf"),
        OPENVINO + " names ov::op::v0::Erf although its emitter is not native's erf; named: " + block.vendorOpNames);
    assertFalse(block.vendorOpNames.contains("ov::op::v1::Mod"),
        OPENVINO + " names ov::op::v1::Mod although it is not native's fmod; named: " + block.vendorOpNames);
    assertFalse(block.vendorOpNames.contains("ov::op::v1::FloorMod"),
        OPENVINO + " names ov::op::v1::FloorMod although it is not native's fmod; named: " + block.vendorOpNames);
    // The mapping rows: a contraction onto MatMul, the ORDER/1 sort family and top_k onto TopK (ADR-0159 G8).
    assertTrue(block.regionVendorOps.contains("openvino.opset/MatMul@13"),
        OPENVINO + " maps no contraction onto MatMul; regions: " + block.regionVendorOps);
    assertTrue(block.regionVendorOps.contains("openvino.opset/TopK@11"),
        OPENVINO + " maps no ORDER/1 row onto TopK; regions: " + block.regionVendorOps);
    // Every region entry is a vendor entry point of one of the lane's mapping namespaces.
    for (String region : block.regionVendorOps)
      assertTrue(region.startsWith("openvino.opset/") || region.startsWith("openvino.static_view/")
              || region.startsWith("openvino.window/"),
          OPENVINO + ": a region entry names another namespace: " + region);
  }

  /**
   * The oneDNN Graph lane's block in the ADR-0184 form: a graph-layer delegation backend whose sealed tables name the
   * dnnl::graph op of every mapped or emitted token, which supplies no native kernel and runs no native region,
   * whose rejects say what the library lacks, and whose mapping rows are the contraction, the two static views and
   * the window regions the library implements and no other region (no attention, normalization, recurrence or
   * ordering row: the library has no op that computes attention, a recurrent layer, top_k or a cumulative sum).
   */
  private static void assertOneDnnGraphBlock(Block block) {
    assertNotNull(block, "a HAVE_ONEDNN build lists no " + ONEDNN_GRAPH + " DELEGATION_BACKEND block");
    assertFalse(block.eager, ONEDNN_GRAPH + " is a graph-layer lane, not an eager vendor");
    assertEquals(0, block.unnamed,
        ONEDNN_GRAPH + ": every mapped or emitted token names the dnnl::graph op that implements it (no "
            + "DELEGATION_VENDOR_OP_UNNAMED line)");
    assertEquals(0, block.supplies,
        ONEDNN_GRAPH + ": a delegation lane supplies no native kernel (no DELEGATION_SUPPLY line)");
    assertTrue(block.vendorOps > 0, ONEDNN_GRAPH + " lists no vendor op");
    for (String vendorOp : block.vendorOpNames)
      assertTrue(vendorOp.startsWith("dnnl::graph::"), ONEDNN_GRAPH + ": a vendor op is not a dnnl::graph name: " + vendorOp);
    for (String kind : ONEDNN_GRAPH_VENDOR_OPS)
      assertTrue(block.vendorOpNames.contains("dnnl::graph::op::kind::" + kind),
          ONEDNN_GRAPH + " does not name dnnl::graph::op::kind::" + kind + "; named: " + block.vendorOpNames);
    assertTrue(block.vendorOpNames.contains("dnnl::graph::op::kind::{ReduceSum,ReduceProd,ReduceMax,ReduceMin}"),
        ONEDNN_GRAPH + " does not name its Reduce* ops; named: " + block.vendorOpNames);
    // Pow is declared by the library but no CPU pattern or kernel of this build implements it: a reject, not an op.
    assertFalse(block.vendorOpNames.contains("dnnl::graph::op::kind::Pow"),
        ONEDNN_GRAPH + " names Pow, which this build's CPU backend has no kernel for; named: " + block.vendorOpNames);
    // Each token translates onto exactly the vendor op the one list names.
    for (String[] entry : ONEDNN_GRAPH_TOKEN_VENDOR_OPS)
      assertEquals(entry[1], block.vendorOpByToken.get(entry[0]),
          ONEDNN_GRAPH + ": " + entry[0] + " does not translate onto " + entry[1] + "; named: "
              + block.vendorOpByToken);
    // The one comparison the library has is GreaterEqual, and every comparison is the static builder over it
    // (OneDnnGraphKernelExprLane.cpp's oneDnnExactCompare): all six are translated onto GreaterEqual, none is
    // rejected, and no measurement of the library decides which.
    for (String[] tokens : new String[][] {ONEDNN_GRAPH_COMPARISON_TOKENS, ONEDNN_GRAPH_LOGICAL_TOKENS})
      for (String token : tokens) {
        assertEquals("dnnl::graph::op::kind::GreaterEqual", block.vendorOpByToken.get(token),
            ONEDNN_GRAPH + ": " + token + " is not translated onto the library's one comparison, GreaterEqual; named: "
                + block.vendorOpByToken);
        assertFalse(block.rejectTokens.contains(token),
            ONEDNN_GRAPH + " rejects " + token + ": " + block.rejectReasons.get(token));
      }
    assertTrue(block.vendorOpNames.contains("dnnl::graph::op::kind::GreaterEqual"),
        ONEDNN_GRAPH + " does not name GreaterEqual, which every comparison is translated onto; named: "
            + block.vendorOpNames);
    // The vendor has no other comparison, no logical, bitwise or
    // shift op, no Split / Gather / Pad family, no s32 position generator that reaches a compute type and no loop:
    // each is rejected, with the missing op stated on its line, never supplied and never named as a vendor op.
    for (String token : ONEDNN_GRAPH_REJECTED_TOKENS) {
      assertTrue(block.rejectTokens.contains(token),
          ONEDNN_GRAPH + " does not reject " + token + "; rejects: " + block.rejectTokens);
      assertFalse(block.vendorOpByToken.containsKey(token), ONEDNN_GRAPH + " names a vendor op for the rejected " + token);
      final String reason = block.rejectReasons.get(token);
      assertFalse("no reason stated".equals(reason), ONEDNN_GRAPH + ": the reject of " + token + " states no reason");
      assertTrue(reason.contains("oneDNN Graph"),
          ONEDNN_GRAPH + ": the reject of " + token + " does not say what oneDNN Graph lacks: " + reason);
    }
    // Floor (no op::kind Floor) is the central composition over the lane's own Round, comparison and Subtract: a
    // DELEGATION_COMPOSED line, never rejected, never a vendor op of its own.
    for (String token : ONEDNN_GRAPH_COMPOSED_EXPR_OPS) {
      assertEquals("COMPOSE", block.composedRoutes.get(token),
          ONEDNN_GRAPH + ": " + token + " is not composed from listed ops; composed: " + block.composedRoutes);
      assertFalse(block.rejectTokens.contains(token), ONEDNN_GRAPH + " rejects the composite " + token);
      assertFalse(block.vendorOpByToken.containsKey(token), ONEDNN_GRAPH + " names a vendor op for the composite " + token);
    }
    // READ, OFFSET and BELOW are the central templates' expansions over the lane's own listed ops, never a vendor op or
    // a reject of their own.
    for (String token : ONEDNN_GRAPH_EXPANDED_TENSOR_OPS) {
      assertEquals("EXPAND", block.composedRoutes.get(token),
          ONEDNN_GRAPH + ": " + token + " is not the central expansion; composed: " + block.composedRoutes);
      assertFalse(block.rejectTokens.contains(token),
          ONEDNN_GRAPH + " rejects the expansion " + token + ": " + block.rejectReasons.get(token));
    }
    // The mapping rows: the one MatMul contraction row, the two static views and the window regions, nothing else.
    final Set<String> rows = new HashSet<>(block.regionVendorOps);
    int contractionRows = 0;
    for (String row : block.regionVendorOps) {
      if (!ONEDNN_GRAPH_CONTRACT_ENTRY.matcher(row).matches()) continue;
      contractionRows++;
      rows.remove(row);
    }
    assertEquals(1, contractionRows,
        ONEDNN_GRAPH + ": expected one onednn.graph MatMul contraction row; regions: " + block.regionVendorOps);
    final Set<String> expectedRows = new HashSet<>();
    for (String row : ONEDNN_GRAPH_REGION_VENDOR_OPS) expectedRows.add(row);
    assertEquals(expectedRows, rows,
        ONEDNN_GRAPH + ": the mapping rows are the static views and the window regions; regions: "
            + block.regionVendorOps);
    final Set<String> expectedSemantics = new HashSet<>();
    for (String semantic : ONEDNN_GRAPH_REGION_SEMANTICS) expectedSemantics.add(semantic);
    assertEquals(expectedSemantics, block.regionSemantics,
        ONEDNN_GRAPH + ": a mapping row covers a region the library does not implement exactly; regions: "
            + block.regionSemantics);
    assertNoUncarriedFamily(ONEDNN_GRAPH, block.vendorOpNames, ONEDNN_GRAPH_UNCARRIED_FAMILIES);
    assertNoUncarriedFamily(ONEDNN_GRAPH, block.regionVendorOps, ONEDNN_GRAPH_UNCARRIED_FAMILIES);
  }

  private static void requireInBlock(Block block, String engine, String line) {
    assertNotNull(block, "line outside a DELEGATION_BACKEND block: " + line);
    assertEquals(block.engine, engine, "line names another backend than its block: " + line);
  }
}
