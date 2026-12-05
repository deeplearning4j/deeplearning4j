/* ******************************************************************************
 *
 * Random operations - uses ONLY float types
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
// Note: NativeOpExecutioner.h->NDArray.h uses SD_COMMON_TYPES, so we need all core types
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <graph/kernelspec/RandomGenerationContract.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/random.h>
#include <types/types.h>

namespace {

// The one launch every execRandom overload makes: the operands
// kernelspec::requireRandomGenerationWiring passes reach the kernel, the rest
// are null, so the arity launched is the wiring's.
void launchRandom(int opNum, sd::Pointer state, const sd::kernelspec::RandomGenerationWiring& wiring, const void* hX,
                  const sd::LongType* hXShapeInfo, const void* hY, const sd::LongType* hYShapeInfo, void* hZ,
                  const sd::LongType* hZShapeInfo, void* extraArguments) {
  const auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  // The op reads every operand it is given as z's type.
  if (wiring.passX && sd::ArrayOptions::dataType(hXShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: x must have the output's data type");
  if (wiring.passY && sd::ArrayOptions::dataType(hYShapeInfo) != zType)
    THROW_EXCEPTION("execRandom: y must have the output's data type");
  // A zero-extent output draws nothing and leaves the generator as it was (ADR-0126);
  // rewindH(0) still moves the state, so the launch and the advance are both skipped.
  if (shape::length(hZShapeInfo) == 0) return;
  const void* x = wiring.passX ? hX : nullptr;
  const sd::LongType* xShapeInfo = wiring.passX ? hXShapeInfo : nullptr;
  if (wiring.passY) {
    BUILD_SINGLE_SELECTOR(
        zType, functions::random::RandomFunction,
        ::execTransform(opNum, state, x, xShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraArguments),
        SD_FLOAT_TYPES);
  } else if (wiring.passX) {
    BUILD_SINGLE_SELECTOR(zType, functions::random::RandomFunction,
                          ::execTransform(opNum, state, x, xShapeInfo, hZ, hZShapeInfo, extraArguments),
                          SD_FLOAT_TYPES);
  } else {
    BUILD_SINGLE_SELECTOR(zType, functions::random::RandomFunction,
                          ::execTransform(opNum, state, hZ, hZShapeInfo, extraArguments), SD_FLOAT_TYPES);
  }
  auto rng = reinterpret_cast<sd::graph::RandomGenerator*>(state);
  rng->rewindH(shape::length(hZShapeInfo));
}

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext *lc, int opNum, sd::Pointer state, void *hZ,
                                     const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                     void *extraArguments) {
  const auto wiring =
      sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/false, /*hasY=*/false, /*yIsZ=*/false);
  launchRandom(opNum, state, wiring, nullptr, nullptr, nullptr, nullptr, hZ, hZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext *lc, int opNum, sd::Pointer state, const void *hX,
                                     const sd::LongType *hXShapeInfo, const void *dX, const sd::LongType *dXShapeInfo,
                                     void *hZ, const sd::LongType *hZShapeInfo, void *dZ,
                                     const sd::LongType *dZShapeInfo, void *extraArguments) {
  const auto wiring =
      sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/hX != nullptr, /*hasY=*/false, /*yIsZ=*/false);
  launchRandom(opNum, state, wiring, hX, hXShapeInfo, nullptr, nullptr, hZ, hZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execRandom(sd::LaunchContext *lc, int opNum, sd::Pointer state, const void *hX,
                                     const sd::LongType *hXShapeInfo, const void *dX, const sd::LongType *dXShapeInfo,
                                     const void *hY, const sd::LongType *hYShapeInfo, const void *dY,
                                     const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                     void *dZ, const sd::LongType *dZShapeInfo, void *extraArguments) {
  // y given as z is the wiring's to read (requireRandomGenerationWiring), never the kernel's.
  const auto wiring = sd::kernelspec::requireRandomGenerationWiring(opNum, /*hasX=*/hX != nullptr,
                                                                    /*hasY=*/hY != nullptr, /*yIsZ=*/hY == hZ);
  launchRandom(opNum, state, wiring, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraArguments);
}

////////////////////////////////////////////////////////////////////////
// Choice (loops/random.h): source/z of any common type, probabilities in their own float type,
// which the single-dtype launch above cannot carry. The host definition lives here, beside the
// host execRandom, so every library that compiles legacy/cpu (CPU, TPU) has exactly one.
namespace functions {
namespace random {

template <typename X, typename P>
static void execChoiceImpl(sd::Pointer state, sd::NDArray *source, sd::NDArray *probabilities, sd::NDArray *z) {
  randomOps::Choice<X, P>::specialOp(state, source->bufferAsT<X>(), source->shapeInfo(),
                                     probabilities->bufferAsT<P>(), probabilities->shapeInfo(), z->bufferAsT<X>(),
                                     z->shapeInfo(), nullptr);
}

void execChoice(sd::LaunchContext *context, sd::graph::RandomGenerator &rng, sd::NDArray *source,
                sd::NDArray *probabilities, sd::NDArray *z) {
  // As launchRandom: a zero-extent output draws nothing and leaves the generator as it was.
  if (z->lengthOf() == 0) return;
  sd::Pointer state = reinterpret_cast<sd::Pointer>(&rng);
  BUILD_DOUBLE_SELECTOR(source->dataType(), probabilities->dataType(), execChoiceImpl,
                        (state, source, probabilities, z), SD_COMMON_TYPES, SD_FLOAT_TYPES);
  rng.rewindH(z->lengthOf());
}

}  // namespace random
}  // namespace functions
