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
// INT8 scaled GEMM — CPU implementation.
// Reference implementation for correctness verification.
//

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/int8_gemm.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////////
// INT8 scaled GEMM (CPU)
// C = (A_int8 * B_int8) * scaleA * scaleB + bias
//
// The int32 products dequantize in AccT, the DOUBLE_OR_FLOAT32 accumulator over every floating
// storage the dequantization reads -- the scales, the bias and the output
// (kernelspec/AccumulatorPolicyTypes.h) -- and the scaled sum converts into the output's storage Z
// once, at the store. cuda/int8_gemm.cu takes the same accumulator and the same output dtypes
// (SD_FLOAT_TYPES). The scales and the bias keep their own storage until int8ScaledGemm_ casts
// them into AccT vectors, which follows each array's own layout.
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename Z>
static void int8ScaledGemm_(NDArray* A, NDArray* B, NDArray* scaleA, NDArray* scaleB, NDArray* output,
                            NDArray* bias) {
    const LongType M = A->sizeAt(0);
    const LongType K = A->sizeAt(1);
    const LongType N = B->sizeAt(1);

    const DataType accumulator = DataTypeUtils::fromT<AccT>();
    NDArray* accScaleA = scaleA->cast(accumulator);
    NDArray* accScaleB = scaleB->cast(accumulator);
    NDArray* accBias = (bias != nullptr) ? bias->cast(accumulator) : nullptr;

    const int8_t* aPtr = reinterpret_cast<const int8_t*>(A->buffer());
    const int8_t* bPtr = reinterpret_cast<const int8_t*>(B->buffer());
    const AccT* sAPtr = reinterpret_cast<const AccT*>(accScaleA->buffer());
    const AccT* sBPtr = reinterpret_cast<const AccT*>(accScaleB->buffer());
    const AccT* biasPtr = (accBias != nullptr) ? reinterpret_cast<const AccT*>(accBias->buffer()) : nullptr;

    const bool perTokenA = (scaleA->lengthOf() > 1);
    const bool perChannelB = (scaleB->lengthOf() > 1);

    // buffer() is already shifted to the output's view base, so an element sits at its absolute
    // offset minus the view offset.
    Z* outPtr = output->bufferAsT<Z>();
    const LongType outBase = output->offset();

    auto func = PRAGMA_THREADS_FOR {
        for (auto m = start; m < stop; ++m) {
            const AccT sA = perTokenA ? sAPtr[m] : sAPtr[0];

            for (LongType n = 0; n < N; ++n) {
                int32_t acc = 0;
                for (LongType k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(aPtr[m * K + k]) *
                           static_cast<int32_t>(bPtr[k * N + n]);
                }

                const AccT sB = perChannelB ? sBPtr[n] : sBPtr[0];
                AccT val = static_cast<AccT>(acc) * sA * sB;
                if (biasPtr != nullptr) val += biasPtr[n];
                outPtr[output->getOffset(m * N + n) - outBase] = static_cast<Z>(val);
            }
        }
    };
    samediff::Threads::parallel_tad(func, 0, M);

    delete accScaleA;
    delete accScaleB;
    delete accBias;
}

void int8ScaledGemm(LaunchContext* context,
                     NDArray* A,
                     NDArray* B,
                     NDArray* scaleA,
                     NDArray* scaleB,
                     NDArray* output,
                     NDArray* bias) {
    if (A->dataType() != DataType::INT8 || B->dataType() != DataType::INT8) {
        THROW_EXCEPTION("int8ScaledGemm: A and B must be INT8");
    }

    const DataType accumulator = kernelspec::doubleOrFloat32Accumulator(
        {scaleA->dataType(), scaleB->dataType(), bias != nullptr ? bias->dataType() : output->dataType(),
         output->dataType()});
    NDArray::preparePrimaryUse({output}, {A, B, scaleA, scaleB, bias});
    BUILD_DOUBLE_SELECTOR(accumulator, output->dataType(), int8ScaledGemm_,
                          (A, B, scaleA, scaleB, output, bias), SD_NATIVE_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {A, B, scaleA, scaleB, bias});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
