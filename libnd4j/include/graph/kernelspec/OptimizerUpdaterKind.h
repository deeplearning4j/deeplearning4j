/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_OPTIMIZERUPDATERKIND_H
#define LIBND4J_KERNELSPEC_OPTIMIZERUPDATERKIND_H

#include <cstdint>

namespace sd { namespace kernelspec {
// An optimizer is a multi-output, role-preserving elementwise state transition,
// not a unary transform of the gradient. The row owns the transition identity.
enum class OptimizerUpdaterKind : uint8_t {
  NONE = 0, SGD, ADA_DELTA, ADA_GRAD, ADA_MAX, ADABELIEF, ADAM,
  AMS_GRAD, NADAM, NESTEROVS, RMS_PROP
};
} }
#endif
