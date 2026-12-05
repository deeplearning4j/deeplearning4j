/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_TENSORIZEDCARRIEDREGION_H
#define LIBND4J_KERNELSPEC_TENSORIZEDCARRIEDREGION_H

#include <array/DataType.h>
#include <system/common.h>

#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Backend-neutral contract for carried programs on a whole-space lane. `Value`
// is an SSA value over an explicit tensor shape; a runtime coordinate is also
// a Value (INT64, shaped like the iteration domain), never Lane::Index. The
// provider supplies elementwise index arithmetic, iota, functional gather /
// unique scatter, and a functional loop. Loop-carried Values include all
// recurrence state and scratch tensors: no mutation of emitter-host scratch is
// permitted from a loop body. The shared recurrence program still owns the
// equations, schedules, rounding points and output writes.
//
// The provider also reports an index Value's shape (tensorizedIndexShape) and
// broadcasts a rank-0 index over a domain (tensorizedIndexBroadcast). The
// provider's gather/scatter methods consume row-major flattened offsets
// computed here. `scatterUnique` requires the caller to prove that its dynamic
// destination coordinates are in-bounds and unique. These are semantic
// preconditions of the central program, not a backend-specific recipe.
//
// The trace extent. A provider states how many rounds of a loop one trace of its lane holds, as
// `static constexpr LongType kTraceRounds` on its TensorizedCarriedRegionProvider:
//   kTensorizedUnboundedRounds  the lane's loop is a device loop (stablehlo.while, ov::op::v5::Loop): the trace holds
//                               the body once whatever the trip count, so a loop of any length is one stage;
//   kTensorizedUnrolledRounds   the lane's loop is unrolled into the graph it traces (MLX's lazy graph holds one copy of
//                               the body per round): the trace holds that many rounds.
// A provider that states none holds any count. A program whose loop is longer than the extent is cut into stages of at
// most that many rounds (RandomStageHooks.h randomPermutationSlices, for the permutation program), and the tensors that
// cross a stage boundary go through the provider's `tensorizedRealize`, which a lane with a finite extent supplies. The
// program is never shortened and never declined for its size: the extent decides where the stages end, not how many
// rounds the loop runs.
namespace sd {
namespace kernelspec {

inline constexpr LongType kTensorizedUnboundedRounds = std::numeric_limits<LongType>::max();

// The extent of a lane that unrolls a loop into its graph. igamma's two capped loops (2000 rounds each) trace about 4000
// copies of one body on MLX and held 2.57 GB, so a stage of 256 rounds holds about a sixteenth of that trace.
inline constexpr LongType kTensorizedUnrolledRounds = 256;

// The trace extent `Lane` declares: kTraceRounds of its TensorizedCarriedRegionProvider, the unbounded extent when it
// states none. `bounded` is true for a lane whose stages end with tensorizedRealize.
template <typename Lane, typename = void>
struct TensorizedTraceRounds {
  static constexpr LongType value = kTensorizedUnboundedRounds;
  static constexpr bool bounded = false;
};

template <typename Lane>
struct TensorizedTraceRounds<Lane, std::void_t<decltype(Lane::TensorizedCarriedRegionProvider::kTraceRounds)>> {
  static constexpr LongType value = Lane::TensorizedCarriedRegionProvider::kTraceRounds;
  static constexpr bool bounded = value != kTensorizedUnboundedRounds;
};

template <typename Lane>
class TensorizedCarriedRegion {
 public:
  using Value = typename Lane::Value;
  using Values = std::vector<Value>;
  using Coordinates = std::vector<Value>;
  using LoopBody = std::function<Values(const Values&, const Value&)>;

  explicit TensorizedCarriedRegion(Lane& lane) : lane_(lane) {}

  // One INT64 coordinate tensor over `iterationShape`; the returned Value is
  // separate from the provider's compile-time scalar index type.
  Value indexConstant(const std::vector<LongType>& shape, LongType value) const {
    validateShape(shape, "index constant");
    (void)elementCount(shape);
    return lane_.tensorizedIndexConstant(shape, value);
  }

  Value addIndex(const Value& left, const Value& right) const {
    return lane_.tensorizedIndexAdd(left, right);
  }

  // `value` * `scale`, per element: the address arithmetic of a coordinate that strides over a larger axis (a head
  // times the columns of a head, plus the column). Another index primitive of the provider, exposed with the others;
  // the row-major offsets gather / scatterUnique compute below are built from the same primitive.
  Value scaleIndex(const Value& value, LongType scale) const { return lane_.tensorizedIndexScale(value, scale); }

  // The provider's own shape of an index Value, and its value-contract check
  // (throws when `value` is not `shape`/`type`): the only shape/type queries
  // a caller of this region makes, never a lane-private accessor.
  std::vector<LongType> indexShape(const Value& index) const { return lane_.tensorizedIndexShape(index); }
  void checkValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
    lane_.tensorizedCheckValue(value, shape, type);
  }

  Value coordinate(const std::vector<LongType>& iterationShape, size_t axis) const {
    validateShape(iterationShape, "iteration");
    (void)elementCount(iterationShape);
    if (axis >= iterationShape.size()) throw std::invalid_argument("tensorized coordinate axis is out of range");
    return lane_.tensorizedCoordinate(iterationShape, axis);
  }

  // Broadcast a scalar loop ordinal into the same runtime-index domain as the
  // tensorized axis coordinates; static extents never become SSA indices.
  Value broadcastIndex(const Value& scalar, const std::vector<LongType>& iterationShape) const {
    validateShape(iterationShape, "iteration");
    (void)elementCount(iterationShape);
    lane_.tensorizedCheckIndex(scalar, {});
    return lane_.tensorizedIndexBroadcast(scalar, iterationShape);
  }

  // Read source[coordinates] over the requested iteration domain. Each
  // coordinate is a runtime INT64 tensor with `iterationShape`; source's
  // logical C-order strides, not host offsets or views, define the address.
  Value gather(const Value& source, const std::vector<LongType>& sourceShape, DataType sourceType,
               const Coordinates& given, const std::vector<LongType>& iterationShape) const {
    validateIndexedShape(sourceShape, given, iterationShape);
    lane_.tensorizedCheckValue(source, sourceShape, sourceType);
    const Coordinates coordinates = overIterations(given, iterationShape);
    for (const Value& coordinate : coordinates) lane_.tensorizedCheckIndex(coordinate, iterationShape);
    const LongType iterations = elementCount(iterationShape);
    const LongType sourceElements = elementCount(sourceShape);
    if (iterations == 0) return lane_.tensorizedEmptyValue(iterationShape, sourceType);
    if (sourceElements == 0) throw std::invalid_argument("tensorized gather reads an empty source");
    const Value offsets = linearOffsets(sourceShape, coordinates, iterationShape);
    return lane_.tensorizedGather(source, sourceShape, sourceType, offsets, iterationShape, sourceElements, iterations);
  }

  // Return a new source with `updates` scattered at `coordinates`. This is a
  // pure tensor value: callers inside a loop must return it as loop-carried
  // state. Duplicate destinations have no assigned order; callers must prove
  // uniqueness and derive coordinates from a one-to-one axis map.
  Value scatterUnique(const Value& source, const std::vector<LongType>& sourceShape, DataType sourceType,
                      const Coordinates& given, const std::vector<LongType>& iterationShape,
                      const Value& updates) const {
    validateIndexedShape(sourceShape, given, iterationShape);
    lane_.tensorizedCheckValue(source, sourceShape, sourceType);
    lane_.tensorizedCheckValue(updates, iterationShape, sourceType);
    const Coordinates coordinates = overIterations(given, iterationShape);
    for (const Value& coordinate : coordinates) lane_.tensorizedCheckIndex(coordinate, iterationShape);
    const LongType iterations = elementCount(iterationShape);
    const LongType sourceElements = elementCount(sourceShape);
    if (iterations == 0) return source;
    if (sourceElements == 0) throw std::invalid_argument("tensorized scatter writes an empty source");
    const Value offsets = linearOffsets(sourceShape, coordinates, iterationShape);
    return lane_.tensorizedScatterUnique(source, sourceShape, sourceType, offsets, iterationShape, updates, sourceElements,
                                         iterations);
  }

  // `carried` is an immutable loop tuple. In particular, any scratch which
  // spans iterations must be one or more of its Values and the body must
  // return the updated tuple; provider-side host mutation is not equivalent.
  Values loop(LongType rounds, Values carried, const LoopBody& body) const {
    if (rounds < 0) throw std::invalid_argument("tensorized carried loop has negative extent");
    if (!body) throw std::invalid_argument("tensorized carried loop has no body");
    return lane_.tensorizedLoop(rounds, std::move(carried), body);
  }

  // The end of one trace stage: `carried` returned with every tensor realized, so the stage that follows traces from
  // values and not from the rounds before it. Only a lane whose trace extent is finite (TensorizedTraceRounds::bounded)
  // supplies tensorizedRealize, and only a program cut into stages for that extent calls this.
  Values realize(Values carried) const { return lane_.tensorizedRealize(std::move(carried)); }

 private:
  // Each coordinate over `iterationShape`. A whole-space lane may present a
  // constant coordinate unbroadcast (rank 0, e.g. a fixed channel index): it
  // holds that one value at every iteration, so it is broadcast here; any other
  // shape must already be the iteration domain (tensorizedCheckIndex).
  Coordinates overIterations(const Coordinates& coordinates, const std::vector<LongType>& iterationShape) const {
    Coordinates result;
    result.reserve(coordinates.size());
    for (const Value& coordinate : coordinates)
      result.push_back(!iterationShape.empty() && lane_.tensorizedIndexShape(coordinate).empty()
                           ? broadcastIndex(coordinate, iterationShape)
                           : coordinate);
    return result;
  }

  static void validateShape(const std::vector<LongType>& shape, const char* what) {
    for (LongType dim : shape)
      if (dim < 0) throw std::invalid_argument(std::string("tensorized ") + what + " shape has a negative dimension");
  }

  static LongType elementCount(const std::vector<LongType>& shape) {
    validateShape(shape, "tensor");
    LongType count = 1;
    for (LongType dim : shape) {
      if (dim == 0) return 0;
      if (count > std::numeric_limits<LongType>::max() / dim)
        throw std::overflow_error("tensorized carried-region shape exceeds INT64");
      count *= dim;
    }
    return count;
  }

  static void validateIndexedShape(const std::vector<LongType>& sourceShape, const Coordinates& coordinates,
                                   const std::vector<LongType>& iterationShape) {
    validateShape(sourceShape, "source");
    validateShape(iterationShape, "iteration");
    if (coordinates.size() != sourceShape.size())
      throw std::invalid_argument("tensorized coordinate rank differs from source rank");
    // Also performs overflow validation before any provider emits IR.
    (void)elementCount(sourceShape);
    (void)elementCount(iterationShape);
  }

  Value linearOffsets(const std::vector<LongType>& sourceShape, const Coordinates& coordinates,
                      const std::vector<LongType>& iterationShape) const {
    Value offset = lane_.tensorizedIndexConstant(iterationShape, 0);
    LongType stride = 1;
    for (size_t axis = sourceShape.size(); axis-- > 0;) {
      if (stride != 1) {
        const Value term = lane_.tensorizedIndexScale(coordinates[axis], stride);
        offset = lane_.tensorizedIndexAdd(offset, term);
      } else {
        offset = lane_.tensorizedIndexAdd(offset, coordinates[axis]);
      }
      const LongType dim = sourceShape[axis];
      if (dim != 0 && stride > std::numeric_limits<LongType>::max() / dim)
        throw std::overflow_error("tensorized carried-region row-major stride exceeds INT64");
      stride *= dim;
    }
    return offset;
  }

  Lane& lane_;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TENSORIZEDCARRIEDREGION_H
