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
//  @author raver119@gmail.com
//
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/DebugHelper.h>
#include <loops/cuda/random_kernel_declarations.h>
#include <loops/random.h>
#include <ops/specials_cuda.h>
#include <system/common.h>
#include <system/op_boilerplate.h>

using namespace randomOps;

namespace functions {
namespace random {

template <>
SD_HOST void RandomFunction<float>::executeCudaSingle(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                     sd::Pointer stateHost, void* vz, sd::LongType const* zShapeBuffer,
                                                     void* vextraArguments) {
  auto z = reinterpret_cast<float*>(vz);
  auto extraArguments = reinterpret_cast<float*>(vextraArguments);

  DISPATCH_SIMPLE(randomSingle, float, PARAMS(stateHost, z, zShapeBuffer, extraArguments), OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<float16>::executeCudaSingle(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                       sd::Pointer stateHost, void* vz,
                                                       sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto z = reinterpret_cast<float16*>(vz);
  auto extraArguments = reinterpret_cast<float16*>(vextraArguments);

  DISPATCH_SIMPLE(randomSingle, float16, PARAMS(stateHost, z, zShapeBuffer, extraArguments), OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<bfloat16>::executeCudaSingle(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                        sd::Pointer stateHost, void* vz,
                                                        sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto z = reinterpret_cast<bfloat16*>(vz);
  auto extraArguments = reinterpret_cast<bfloat16*>(vextraArguments);

  DISPATCH_SIMPLE(randomSingle, bfloat16, PARAMS(stateHost, z, zShapeBuffer, extraArguments), OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<double>::executeCudaSingle(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                      sd::Pointer stateHost, void* vz,
                                                      sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto z = reinterpret_cast<double*>(vz);
  auto extraArguments = reinterpret_cast<double*>(vextraArguments);

  DISPATCH_SIMPLE(randomSingle, double, PARAMS(stateHost, z, zShapeBuffer, extraArguments), OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<float>::executeCudaDouble(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                     sd::Pointer stateHost, void const* vx,
                                                     sd::LongType const* xShapeBuffer, void* vz,
                                                     sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<float const*>(vx);
  auto z = reinterpret_cast<float*>(vz);
  auto extraArguments = reinterpret_cast<float*>(vextraArguments);

  DISPATCH_SIMPLE(randomDouble, float, PARAMS(stateHost, x, xShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<float16>::executeCudaDouble(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                       sd::Pointer stateHost, void const* vx,
                                                       sd::LongType const* xShapeBuffer, void* vz,
                                                       sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<float16 const*>(vx);
  auto z = reinterpret_cast<float16*>(vz);
  auto extraArguments = reinterpret_cast<float16*>(vextraArguments);

  DISPATCH_SIMPLE(randomDouble, float16, PARAMS(stateHost, x, xShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<bfloat16>::executeCudaDouble(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                        sd::Pointer stateHost, void const* vx,
                                                        sd::LongType const* xShapeBuffer, void* vz,
                                                        sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<bfloat16 const*>(vx);
  auto z = reinterpret_cast<bfloat16*>(vz);
  auto extraArguments = reinterpret_cast<bfloat16*>(vextraArguments);

  DISPATCH_SIMPLE(randomDouble, bfloat16, PARAMS(stateHost, x, xShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<double>::executeCudaDouble(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                      sd::Pointer stateHost, void const* vx,
                                                      sd::LongType const* xShapeBuffer, void* vz,
                                                      sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<double const*>(vx);
  auto z = reinterpret_cast<double*>(vz);
  auto extraArguments = reinterpret_cast<double*>(vextraArguments);

  DISPATCH_SIMPLE(randomDouble, double, PARAMS(stateHost, x, xShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<float>::executeCudaTriple(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                     sd::Pointer stateHost, void const* vx,
                                                     sd::LongType const* xShapeBuffer, void const* vy,
                                                     sd::LongType const* yShapeBuffer, void* vz,
                                                     sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<float const*>(vx);
  auto y = reinterpret_cast<float const*>(vy);
  auto z = reinterpret_cast<float*>(vz);
  auto extraArguments = reinterpret_cast<float*>(vextraArguments);

  DISPATCH_SIMPLE(randomTriple, float,
                  PARAMS(stateHost, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<float16>::executeCudaTriple(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                       sd::Pointer stateHost, void const* vx,
                                                       sd::LongType const* xShapeBuffer, void const* vy,
                                                       sd::LongType const* yShapeBuffer, void* vz,
                                                       sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<float16 const*>(vx);
  auto y = reinterpret_cast<float16 const*>(vy);
  auto z = reinterpret_cast<float16*>(vz);
  auto extraArguments = reinterpret_cast<float16*>(vextraArguments);

  DISPATCH_SIMPLE(randomTriple, float16,
                  PARAMS(stateHost, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<bfloat16>::executeCudaTriple(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                        sd::Pointer stateHost, void const* vx,
                                                        sd::LongType const* xShapeBuffer, void const* vy,
                                                        sd::LongType const* yShapeBuffer, void* vz,
                                                        sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<bfloat16 const*>(vx);
  auto y = reinterpret_cast<bfloat16 const*>(vy);
  auto z = reinterpret_cast<bfloat16*>(vz);
  auto extraArguments = reinterpret_cast<bfloat16*>(vextraArguments);

  DISPATCH_SIMPLE(randomTriple, bfloat16,
                  PARAMS(stateHost, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

template <>
SD_HOST void RandomFunction<double>::executeCudaTriple(dim3& launchDims, cudaStream_t* stream, int opNum,
                                                      sd::Pointer stateHost, void const* vx,
                                                      sd::LongType const* xShapeBuffer, void const* vy,
                                                      sd::LongType const* yShapeBuffer, void* vz,
                                                      sd::LongType const* zShapeBuffer, void* vextraArguments) {
  auto x = reinterpret_cast<double const*>(vx);
  auto y = reinterpret_cast<double const*>(vy);
  auto z = reinterpret_cast<double*>(vz);
  auto extraArguments = reinterpret_cast<double*>(vextraArguments);

  DISPATCH_SIMPLE(randomTriple, double,
                  PARAMS(stateHost, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer, extraArguments),
                  OPS_A(RANDOM_OPS))

  sd::DebugHelper::checkErrorCode(stream, "RandomFunction executeCudaSingle(...) failed");
}

BUILD_SINGLE_TEMPLATE(class RandomFunction, , SD_COMMON_TYPES);

}  // namespace random
}  // namespace functions

namespace {

// Choice's own kernel: source/output stay X-typed, probabilities stay P-typed. Not routed
// through the generated randomTriple_<idx>_<type> machinery (random_kernel_declarations.h /
// random_kernels_triple_*.cu), which instantiates EVERY RANDOM_OPS member for one shared
// type per generated file -- Choice is the only member that needs a second, independent,
// float-only type for one operand, so it gets its own small standalone launch instead of
// widening that shared generation (which would force Gaussian/LogNormal/Poisson/Gamma/etc.
// to also instantiate for non-float types).
template <typename X, typename P>
SD_KERNEL void executeChoiceKernel(sd::Pointer state, void const *vx, sd::LongType const *xShapeBuffer,
                                   void const *vy, sd::LongType const *yShapeBuffer, void *vz,
                                   sd::LongType const *zShapeBuffer) {
  auto x = reinterpret_cast<X const *>(vx);
  auto y = reinterpret_cast<P const *>(vy);
  auto z = reinterpret_cast<X *>(vz);
  randomOps::Choice<X, P>::specialOpCuda(state, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer, nullptr);
}

template <typename X, typename P>
static void executeChoiceCuda(dim3 &launchDims, cudaStream_t *stream, sd::Pointer state, void const *x,
                              sd::LongType const *xShapeBuffer, void const *y, sd::LongType const *yShapeBuffer,
                              void *z, sd::LongType const *zShapeBuffer) {
  executeChoiceKernel<X, P>
      <<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(state, x, xShapeBuffer, y, yShapeBuffer, z, zShapeBuffer);
  sd::DebugHelper::checkErrorCode(stream, "executeChoiceCuda(...) failed");
}

}  // namespace

namespace functions {
namespace random {

void execChoice(sd::LaunchContext *context, sd::graph::RandomGenerator &rng, sd::NDArray *source,
               sd::NDArray *probabilities, sd::NDArray *z) {
  sd::NDArray::prepareSpecialUse({z}, {source, probabilities});
  auto stream = context->getCudaStream();
  dim3 launchDims = getLaunchDims("random");
  sd::graph::RandomStateLease lease = sd::graph::randomStateAcquire(&rng, *stream);
  BUILD_DOUBLE_SELECTOR(source->dataType(), probabilities->dataType(), executeChoiceCuda,
                        (launchDims, stream, lease.device, source->specialBuffer(), source->specialShapeInfo(),
                         probabilities->specialBuffer(), probabilities->specialShapeInfo(), z->specialBuffer(),
                         z->specialShapeInfo()),
                        SD_COMMON_TYPES, SD_FLOAT_TYPES);
  sd::graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(z->lengthOf()));
  sd::NDArray::registerSpecialUse({z}, {source, probabilities});
}

}  // namespace random
}  // namespace functions
