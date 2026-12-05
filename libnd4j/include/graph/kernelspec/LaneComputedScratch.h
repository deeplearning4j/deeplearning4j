/* SPDX-License-Identifier: Apache-2.0 */

// Plan scratch addressed by a CALCULATED element address, for the family stage
// hooks (TokenStageHooks.h, CarriedStageHooks.h, RandomStageHooks.h): a program
// that reads or writes a scratch element somewhere its own arithmetic chose --
// a histogram bucket, a drawn permutation slot -- rather than at its
// invocation's position. Included from those hook headers, after every
// RowDispatch.h type.
//
// The lane's scratch interface (loadScratch / storeScratch) takes an Index. An
// Index is formed from row and constant arithmetic (DispatchIO::add / multiply /
// constant); a Value a program computed becomes an Index only through
// LaneIndexBridge's exact conversion. This is the one place that conversion and
// the scratch access meet, so no hook spells them side by side again and a
// lane without the bridge, or a whole-space lane (which holds no scratch address
// space), is declined once, here, by `available`.
//
// Values move in the scratch's own physical element type (KernelScratch::type).
// The typed region that owns the program's conversion tokens WIDENs what it
// loads and NARROWs what it stores around these calls.

#ifndef LIBND4J_KERNELSPEC_LANE_COMPUTED_SCRATCH_H
#define LIBND4J_KERNELSPEC_LANE_COMPUTED_SCRATCH_H

#ifndef LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H
#error "LaneComputedScratch.h is included only from the family stage hook headers (via FamilyStageHooks.h)"
#endif

namespace sd {
namespace kernelspec {

template <typename Lane>
struct LaneComputedScratch {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;

  // The lane has a scratch address space (it is streamed) and converts a Value
  // to an Index exactly.
  static constexpr bool available = !LaneWholeSpace<Lane>::value && LaneIndexBridge<Lane>::available;

  // The Index of the element address a program computed as `value`.
  static Index address(Lane& lane, const Value& value) { return LaneIndexBridge<Lane>::index(lane, value); }

  // Scratch `ordinal` (a plan-wide scratch ordinal: DispatchIO::scratchBase plus
  // the stage-local one) at an element address already in the Index domain.
  static Value loadAt(Lane& lane, int ordinal, const Index& element) { return lane.loadScratch(ordinal, element); }
  static void storeAt(Lane& lane, int ordinal, const Index& element, const Value& value) {
    lane.storeScratch(ordinal, element, value);
  }

  // The same at an element address held as a Value.
  static Value load(Lane& lane, int ordinal, const Value& element) {
    return loadAt(lane, ordinal, address(lane, element));
  }
  static void store(Lane& lane, int ordinal, const Value& element, const Value& value) {
    storeAt(lane, ordinal, address(lane, element), value);
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANE_COMPUTED_SCRATCH_H
