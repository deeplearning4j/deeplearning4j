/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The MLX lane's exact ordered regions (ADR-0141, ADR-0184). Native folds a floating SUM / PROD, a prefix scan and
// the incomplete-gamma series / continued fraction one element at a time, rounding every step to nearest. MLX has no
// primitive that promises that association on its GPU backends (Metal's simd-group prefix scan and the CUDA backend's
// cooperative-groups scan regroup the line), so the lane realizes each of them as a region whose body is the CENTRAL
// step graph -- kernelspec::reduceStepOf for a fold, kernelspec::scanProgramOfMonoid for a scan, the loop's own
// standalone ExprLoopBody for a bounded loop -- never a lane-private formula, in the one way the stream's device runs
// exactly:
//
//   UNROLL         a serial extent of at most kUnrollBound is built as one MLX node per step (acc_k = acc_{k-1} op
//                  x_k), on every device: each node is one IEEE operation, so the association is the graph's own.
//   HOST_SCAN      a longer extent on MLX's CPU backend runs mx::cumsum / mx::cumprod, whose loop
//                  (backend/cpu/scan.cpp) folds one element at a time.
//   DEVICE_KERNEL  a longer extent on a GPU stream runs mx::fast::cuda_kernel / mx::fast::metal_kernel with one thread per
//                  slice and the step graph printed into the thread's loop (the CUDA dialect spells every operation
//                  with its round-to-nearest intrinsic so nvrtc cannot contract a multiply-add; the Metal dialect
//                  decides comparisons on the storage bits because Metal's float comparisons flush subnormals). The
//                  thread stops at its own continue flag, so a bounded loop exits per element, not per cap.
//
// The strategy of a fold or a scan is a pure function of the stream's device and the extent, never an admission
// decision: every strategy is exact, so a row the lane admits is the row it builds, on every device. A bounded loop of
// at most kUnrollBound iterations unrolls on every device, one copy of the body per round. A longer loop on MLX's CPU
// backend runs in stages of kUnrollBound rounds: the host drives it, computes the carried values and every element's
// continue flag at the end of a stage (the lane's tensorizedRealize) and stops as soon as no element is active, so the
// graph holds one stage whatever the cap. A longer loop on a GPU stream runs as the kernel (a float32 / float64 scope,
// or an int64 integer scope, with a body that prints), and one that does not print is declined at admission
// (loopRegionDecline), never unrolled.
//
// The AFFINE scan (cumprod_bp and cumprod_bp_scan: S[0] = b[0], S[k] = a[k] * S[k-1] + b[k], the multiply rounded
// before the add) has the same three strategies: UNROLL up to kUnrollBound positions, HOST_SCAN beyond that on MLX's
// CPU backend (one primitive that folds every line serially on the host, since MLX has no cumulative primitive for an
// affine recurrence), DEVICE_KERNEL on a GPU stream. Whatever the extent, a region emission is a bounded number of MLX
// nodes, and every emission reports how many it built through DSP diagnostics (category JIT, an "mlx.region" event
// carrying kind, strategy, extent and the node count).
//
// A device with no f64 (Metal) holds a DOUBLE as the uint64 array of its IEEE binary64 bit pattern and computes it
// exactly with integer arrays (TypeLegalization::FP64_SOFT_EXACT, kernelspec/SoftFloat64.h, ADR-0184). A region whose
// operand is such an array is told so (`soft`: a uint64 array alone does not say whether it is an integer or a binary64),
// and realizes the same central step graph over that representation: on a host-memory stream the pattern array is read
// as the float64 it is (a view, exact in both directions) and takes the host strategies; on a GPU stream the step graph
// is printed into the kernel with its arithmetic spelled by the soft binary64 (the printer's soft scope: every
// operation is the one SoftFloat64 definition printed once as a device function, never a transcription of it).
//
// The MOMENTS fold (kernelspec::ReduceMonoid::MOMENTS, native's SummaryStatsReduce online Welford) is the one region
// whose step is three coupled graphs (kernelspec::momentsPassGraphs): the (n, mean, M2) state starts at
// SummaryStatsData::initialize()'s zeros and every element folds in through those graphs, one element at a time in index
// order, in DOUBLE whatever the row's type. A host-memory stream interprets the graphs per element in one primitive; a
// GPU stream runs one thread per slice over the printed graphs.
//
#pragma once

#include <config.h>

#if HAVE_MLX

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>

#include <mlx/mlx.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace graph {
namespace mlxregion {

enum class Strategy : uint8_t { UNROLL, HOST_SCAN, DEVICE_KERNEL };

// The longest serial extent realized as one MLX node per step.
constexpr int64_t kUnrollBound = 16;

// Whether `stream` runs on MLX's CPU backend. The one place a region reads the device class.
bool streamIsHost(const mlx::core::Stream& stream);

// MLX's default device is a process-global the lane never changes (MlxGraphBackend.cpp states why it cannot be
// switched per slot). It is read in one place, MlxKernelRegion.cpp, the first time anything asks, and the three
// accessors below answer from that one read: the class, the ordinal and the stream they give describe one device, and
// no other file of the lane calls mx::default_device().
//
// Whether that device is MLX's CPU backend: the class of the process, and the ONE device authority for the lane's
// tables -- their per-class mappings (the exact libm leaves on a host, the portable compositions on a GPU) are chosen
// when a table is built, and the central registry holds one table per engine -- and for the stream selection
// (MlxGraphBackend's mlxStreamForDevice), which hands every slot a stream of this class. A slot's own class is the
// class of the stream it runs on: its device profile carries it (hostMemory), MlxExprLane::bindTypes copies it into
// the per-slot MlxExprLane::hostClass that a per-node decision such as loop admission reads, and
// emitMlxKernelExprSlot declines a slot whose profile class differs from the class of the stream it is emitted on. A
// profile that restricts neither engine nor device states no class: it takes this one, and that decline does not
// judge it.
bool processDeviceIsHost();

// The ordinal of that device.
int processDeviceOrdinal();

// The calling thread's default stream on that device. MLX resolves a default stream per thread, so it is asked for on
// every call and never kept.
mlx::core::Stream processDefaultStream();

// The strategy a serial fold or scan of `extent` positions uses on `stream`.
Strategy serialStrategy(const mlx::core::Stream& stream, int64_t extent);

// Folds the last axis of `rows` ([..., n], n >= 1) with `monoid`'s central step, one element at a time in index order,
// and returns the result with that axis kept as size 1 ([..., 1]). `seeded` starts the fold at the monoid's identity
// (identity op x0) op x1 ... as native's reduction does -- so a leading -0.0 folds to +0.0 under SUM -- and `!seeded`
// starts at x0 itself, which is how a merge of partials starts. SUM and PROD only (the association-sensitive
// monoids); anything else throws. An integer `rows` folds exactly in any order and goes straight to MLX's own reduction.
// `soft`: `rows` is the uint64 bit-pattern array of a DOUBLE on a device with no f64 (see the top of this header), and the
// result is the pattern array of the fold.
mlx::core::array orderedFold(kernelspec::ReduceMonoid monoid, const mlx::core::array& rows, bool seeded,
                             const mlx::core::Stream& stream, bool soft = false);

// native's SummaryStatsReduce online Welford fold (kernelspec::ReduceMonoid::MOMENTS) of the last axis of `rows` ([..., n],
// n >= 1), a DOUBLE whatever the row's own type: float64, or (`soft`) the uint64 bit-pattern array of a DOUBLE on a device
// with no f64. Returns the folded (n, mean, M2), each with that axis kept as size 1 ([..., 1]) and of `rows`' dtype -- the
// FoldState the REDUCE template reads back (Emitter::reduceMoments). The state starts at the zeros of
// SummaryStatsData::initialize() and each element folds in through kernelspec::momentsPassGraphs()'s three step graphs, one
// element at a time in index order, rounding every operation to nearest.
std::vector<mlx::core::array> orderedMoments(const mlx::core::array& rows, bool soft, const mlx::core::Stream& stream);

// The identity-seeded prefix scan of `x` along `axis` (native helpers/cpu/prefix.cpp: the running value starts at the
// identity and every position folds one element): inclusive[j] = (identity op x_0) op ... op x_j, exclusive[j] =
// the same fold over x_0 .. x_{j-1} (exclusive[0] is the identity), `reverse` folding from the far end. ADD and MUL
// only; AFFINE throws. An integer `x` scans exactly in any order and goes straight to MLX's own scan. `soft`: `x` is the
// uint64 bit-pattern array of a DOUBLE on a device with no f64.
mlx::core::array orderedScan(kernelspec::ScanMonoid monoid, const mlx::core::array& x, int axis, bool reverse,
                             bool exclusive, const mlx::core::Stream& stream, bool soft = false);

// The serial AFFINE scan along `axis` over the operands `a` and `b` (one shape, float32 or float64): S[0] = b[0] with no
// operation, so a -0.0 or an inf * 0 never reaches it, and S[k] = a[k] * S[k-1] + b[k], the multiply rounded before the
// add -- the b component of kernelspec::scanProgramOfAffine()'s combineB, native's cumprodBpScan. The caller has lagged
// and, for a reverse row, flipped the operands, so the scan always runs from position 0 of `axis` upward. The result has
// the operands' shape. The strategy is serialStrategy's; every strategy builds a bounded number of MLX nodes (at most
// three statements per position up to kUnrollBound, a handful beyond it). `soft`: the operands are the uint64 bit-pattern
// arrays of a DOUBLE on a device with no f64.
mlx::core::array orderedAffineScan(const mlx::core::array& a, const mlx::core::array& b, int axis,
                                   const mlx::core::Stream& stream, bool soft = false);

// A BOUNDED_LOOP (KernelExpr.h): `cap` iterations at most, an element commits an iteration's next values and then
// stops when the trailing continue flag is false.
//  - scope / integral: the type the lane computes the loop in (MlxExprLane::compute / ::integral). A device kernel
//    exists for a float32 / float64 scope and for an int64 integer scope (whose body may also use the bitwise
//    operations and the shifts, not the division); any other scope has none.
//  - initial: the carried values as the lane holds them (numeric slots in a floating type no wider than `scope`, or an
//    integer type in an integer scope, truth slots BOOL).
//  - body: the loop's standalone ExprLoopBody graph, whose K+1 outputs are the K next values and the continue flag.
//  - extent / inputs: the lane's output extent and its tensor inputs by ordinal, which a body's OUTPUT_COORD and
//    INPUT_GATHER leaves read.
//  - step: evaluates that same body through the caller's own expression walk and returns the K next values followed by
//    the continue flag as a BOOL array; it serves the unrolled form (a cap of at most kUnrollBound) and the staged
//    form (a longer loop on MLX's CPU backend).
//  - realize / evaluates: the staged form ends each stage of kUnrollBound rounds by computing the carried values and the
//    active flag (appended last) through `realize` -- the lane's tensorizedRealize -- so the graph holds one stage.
//    `evaluates` is false for a graph that is never evaluated (the admission probe): the stage end then replaces the
//    values by unevaluated arrays of their shape and dtype and there is no active flag to read, so the first stage ends
//    the loop -- it built everything a later stage would build over the same shapes, and the probe's cost does not
//    grow with the cap. A loop that needs the staged form and has no `realize` is rejected.
//  - soft: `scope` is the uint64 of a DOUBLE's bit pattern on a device with no f64 (the carried values are pattern
//    arrays). The unrolled and the staged forms run the lane's own step, which is soft arithmetic; a loop too long to
//    unroll has no device kernel there (loopRegionDecline).
struct LoopRegion {
  int64_t cap = 0;
  mlx::core::Dtype scope = mlx::core::float32;
  bool integral = false;
  bool soft = false;
  std::vector<mlx::core::array> initial;
  const kernelspec::ExprGraph* body = nullptr;
  std::vector<int64_t> extent;
  std::vector<mlx::core::array> inputs;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> step;
  std::function<std::vector<mlx::core::array>(std::vector<mlx::core::array>)> realize;
  bool evaluates = true;
};

// Returns the K final carried values.
std::vector<mlx::core::array> boundedLoop(const LoopRegion& region, const mlx::core::Stream& stream);

// Empty when a loop of `cap` iterations over `body`, computed in `scope` (`integral` when that is an integer scope), is
// realizable on the slot's device. `host` is the device's class (its profile's hostMemory, MLX's CPU backend): a host
// loop always is -- it unrolls up to kUnrollBound rounds and runs in stages beyond that, whatever its body, so no body
// has to print. On a GPU stream it is when `cap` is at most kUnrollBound so it unrolls, or the scope has a device
// kernel and the body prints as one; otherwise this says why not (a scope, an operation, or a value the kernel dialect
// cannot print). The lane's admission reads it for both classes, and the kernel reads the same printing predicate, so
// a loop the lane admits is a loop boundedLoop builds; only what a built loop alone holds (a gathered input's dtype, an
// initial value's dtype) is checked when it is built.
std::string loopRegionDecline(const kernelspec::ExprGraph& body, int64_t cap, const mlx::core::Dtype& scope,
                              bool integral, bool host, bool soft = false);

// a * b + c with ONE rounding (ExprOp::FMA's contract), elementwise over the broadcast of the three operands, which
// share one floating dtype: std::fma on MLX's CPU backend, the device's fused instruction on a GPU stream.
mlx::core::array fusedMultiplyAdd(const mlx::core::array& a, const mlx::core::array& b, const mlx::core::array& c,
                                  const mlx::core::Stream& stream);

// IEEE-754 fmod(a, b) on a GPU stream (preserving subnormals, -0.0, +-inf, NaN, and arbitrary quotients):
// MLX's Metal mx::remainder flushes subnormal operands / breaks on subnormal divisors, so GPU streams evaluate exact
// bit-shift IEEE binary32 fmod in Metal (and ::fmodf / ::fmod on CUDA).
mlx::core::array exactFmod(const mlx::core::array& a, const mlx::core::array& b, const mlx::core::Stream& stream);

}  // namespace mlxregion
}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
