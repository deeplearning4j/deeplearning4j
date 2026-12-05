//
// Shared body of the reshape-family ops (reshape_no_copy, reshapeas).
//

#ifndef LIBND4J_RESHAPECOPY_H
#define LIBND4J_RESHAPECOPY_H
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {
// The shape function of a reshape-family op either aliases the input (a zero-copy view) or
// describes a dense output flagged ARRAY_NEEDS_COPY. An output that is the input's own memory
// is already the result. Any other output -- the dense fallback, or a framework- or
// caller-allocated buffer of the same shape -- receives the input's elements in the logical
// traversal of `order` ('c' or 'f'). The input is never modified.
SD_LIB_HIDDEN void writeReshapedElements(NDArray* input, NDArray* output, char order);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif  // LIBND4J_RESHAPECOPY_H
