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

#include <graph/kernelspec/BitonicNetwork.h>
#include <limits>

namespace sd {
namespace kernelspec {

bool isBitonicLength(LongType n) { return n >= 2 && (n & (n - 1)) == 0; }

LongType nextBitonicLength(LongType n) {
  if (n < 1) {
    THROW_EXCEPTION("bitonic network: length must be >= 1 to pad to a power of two");
    return 0;
  }
  LongType p = 2;
  while (p < n) {
    if (p > std::numeric_limits<LongType>::max() / 2)
      THROW_EXCEPTION("bitonic network: padded length exceeds the positive LongType range");
    p <<= 1;
  }
  return p;
}

std::vector<BitonicStep> bitonicSchedule(LongType n) {
  if (!isBitonicLength(n)) {
    THROW_EXCEPTION("bitonic network: length must be a power of two >= 2 to resolve a schedule");
    return {};
  }

  std::vector<BitonicStep> steps;
  for (LongType k = 2;; k <<= 1) {
    for (LongType j = k >> 1; j > 0; j >>= 1) {
      BitonicStep step;
      step.j = j;
      step.k = k;
      steps.push_back(step);
    }
    // Do not left-shift the largest representable positive power of two.
    if (k == n) break;
  }
  return steps;
}

// Mirrors legacy/cuda/NativeOps_sort.cu's windowBound() + the host loop
// driving bitonicArbitraryStepGenericKey/Value exactly (see the doc
// comment on BitonicArbitraryStep / bitonicArbitrarySchedule).
std::vector<BitonicArbitraryStep> bitonicArbitrarySchedule(LongType length) {
  if (length < 1) {
    THROW_EXCEPTION("bitonic arbitrary-length network: length must be >= 1 to resolve a schedule");
    return {};
  }

  std::vector<BitonicArbitraryStep> steps;
  if (length < 2) return steps;  // nothing to compare

  const LongType bound = nextBitonicLength(length);
  // Inclusive bound avoids overflowing merely to compute twice the last
  // window. The actual compare-exchange windows still match native exactly.
  for (LongType outerWindow = 2;; outerWindow <<= 1) {
    LongType n = outerWindow;
    int reverse = 0;
    do {
      BitonicArbitraryStep step;
      step.window = n;
      step.reverse = reverse;
      steps.push_back(step);
      n >>= 1;
      reverse = 1;
    } while (n > 1);
    if (outerWindow == bound) break;
  }
  return steps;
}

// Mirrors loops/cuda/specials/oesTad.cu's execOesTadKernelKey exactly: one
// round per element, no padding, no window structure.
LongType oddEvenTranspositionRounds(LongType length) {
  if (length < 0) {
    THROW_EXCEPTION("odd-even transposition network: length must be >= 0");
    return 0;
  }
  return length;
}

}  // namespace kernelspec
}  // namespace sd
