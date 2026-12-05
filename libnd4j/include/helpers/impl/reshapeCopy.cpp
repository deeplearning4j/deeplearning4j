//
// Shared body of the reshape-family ops (reshape_no_copy, reshapeas).
//

#include <helpers/reshapeCopy.h>
#include <helpers/StringStorage.h>

#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {
// True when `a` and `b` resolve to the same host or device allocation, whether they share one
// DataBuffer handle or two handles over the same memory (a view rebuild does the latter).
bool sharesStorage(NDArray* a, NDArray* b) {
  if (a == b) return true;
  DataBuffer* first = a->dataBuffer();
  DataBuffer* second = b->dataBuffer();
  if (first == second) return true;
  if (first == nullptr || second == nullptr) return false;
  void* firstPrimary = first->primary();
  void* secondPrimary = second->primary();
  if (firstPrimary != nullptr && firstPrimary == secondPrimary) return true;
  void* firstSpecial = first->special();
  void* secondSpecial = second->special();
  return firstSpecial != nullptr && firstSpecial == secondSpecial;
}

// Output C-order element o takes the input element at o's position in the F-order traversal: o's coordinates in the
// output shape give its F-linear index, and that index's coordinates in the input shape give the input element, whose
// C-order index is its storage slot (ADR 0198). The strings are written straight into the output's storage: a string
// permute is a copy, never a view, so the reversed-axes assign below would write a temporary and leave the output
// untouched.
void writeStringsInFOrder(NDArray* input, NDArray* output) {
  const char* op = "reshape (strings, 'f' order)";
  if (!input->isS() || !output->isS())
    THROW_EXCEPTION("reshape (strings, 'f' order): strings and numbers do not convert into each other");
  const int inRank = input->rankOf();
  const int outRank = output->rankOf();
  const LongType* inShape = input->shapeOf();
  const LongType* outShape = output->shapeOf();
  const LongType count = output->lengthOf();
  std::vector<LongType> outFWeight(outRank > 0 ? outRank : 1, 1);
  for (int d = 1; d < outRank; ++d) outFWeight[d] = outFWeight[d - 1] * outShape[d - 1];
  std::vector<LongType> inCWeight(inRank > 0 ? inRank : 1, 1);
  for (int d = inRank - 2; d >= 0; --d) inCWeight[d] = inCWeight[d + 1] * inShape[d + 1];
  std::vector<LongType> sourceSlot(static_cast<size_t>(count));
  for (LongType o = 0; o < count; ++o) {
    LongType rest = o;
    LongType position = 0;
    for (int d = outRank - 1; d >= 0; --d) {
      position += (rest % outShape[d]) * outFWeight[d];
      rest /= outShape[d];
    }
    LongType slot = 0;
    for (int d = 0; d < inRank; ++d) {
      slot += (position % inShape[d]) * inCWeight[d];
      position /= inShape[d];
    }
    sourceSlot[static_cast<size_t>(o)] = slot;
  }
  NDArray::preparePrimaryUse({output}, {input});
  strings::TranscodedStrings transcoded;
  const strings::StoredStrings stored = strings::stringsFor(op, *input, *output, transcoded);
  strings::writeStrings(op, *output, count, [&](LongType o) {
    const LongType slot = sourceSlot[static_cast<size_t>(o)];
    return std::make_pair(stored.at(slot), stored.bytes(slot));
  });
  NDArray::registerPrimaryUse({output}, {input});
}
}  // namespace
void writeReshapedElements(NDArray* input, NDArray* output, char order) {
  if (input->isEmpty() || input->lengthOf() == 0 || output->isEmpty() || output->lengthOf() == 0) {
    return;
  }

  // The shape function has no access to the data buffer, so the decision belongs here, and the
  // only condition that makes the op a no-op is aliasing the input's own memory: the shape
  // function's no-alloc branch reaches this point through ARRAY_COPY_OFFSET_INPUT_0 without
  // setting ARRAY_NEEDS_COPY, so that flag alone cannot identify the view case. Copying from an
  // array onto itself is not a valid traversal on any backend.
  if (sharesStorage(input, output)) {
    return;
  }

  if (order != 'f') {
    output->assign(input);
    return;
  }

  if (input->isS() || output->isS()) {
    writeStringsInFOrder(input, output);
    return;
  }

  // assign() traverses logical C coordinates. Reversing both operands'
  // axes makes that traversal logical F without allocating payload storage
  // or duplicating the stride-aware CPU/CUDA/Vulkan copy infrastructure.
  NDArray* source = input;
  NDArray* destination = output;
  try {
    if (input->rankOf() > 1) {
      std::vector<LongType> axes(input->rankOf());
      for (int d = 0; d < input->rankOf(); ++d) axes[d] = input->rankOf() - 1 - d;
      source = input->permute(axes, false, false);
    }
    if (output->rankOf() > 1) {
      std::vector<LongType> axes(output->rankOf());
      for (int d = 0; d < output->rankOf(); ++d) axes[d] = output->rankOf() - 1 - d;
      destination = output->permute(axes, false, false);
    }
    destination->assign(source);
  } catch (...) {
    if (source != input) delete source;
    if (destination != output) delete destination;
    throw;
  }
  if (source != input) delete source;
  if (destination != output) delete destination;
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
