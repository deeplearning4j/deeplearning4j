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
// Created by raver119 on 20/04/18.
//
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/DebugHelper.h>
#include <helpers/DebugInfo.h>
#include <ops/declarable/headers/parity_ops.h>

namespace sd {
DebugInfo DebugHelper::debugStatistics(NDArray * input) {
  DebugInfo info;
  retrieveDebugStatistics(&info, const_cast<NDArray*>(input));
  return info;
}
void DebugHelper::retrieveDebugStatistics(DebugInfo* info, NDArray* input) {
  if (nullptr == info) return;

  info->_minValue = 0.;
  info->_maxValue = -1;
  info->_meanValue = 0.;
  info->_stdDevValue = 1.;
  info->_zeroCount = 0;
  info->_positiveCount = 0;
  info->_negativeCount = 0;
  info->_infCount = 0;
  info->_nanCount = 0;
  if (input->lengthOf() == 1) {  // scalar case
    info->_minValue = input->e<double>(0);
    info->_maxValue = info->_minValue;
    info->_meanValue = info->_minValue;
    info->_stdDevValue = info->_minValue;
    info->_zeroCount = math::sd_abs<double,double>(input->e<double>(0)) > 0.00001 ? 0 : 1;
    info->_positiveCount = input->e<double>(0) > 0 ? 1 : 0;
    info->_negativeCount = input->e<double>(0) < 0 ? 1 : 0;
    info->_infCount = math::sd_isinf(input->e<double>(0));
    info->_nanCount = math::sd_isnan(input->e<double>(0));
  } else if (input->lengthOf() > 0) {
    // TO DO: here processing for all elements with array
    auto _minValue = input->e<double>(0);
    auto _maxValue = input->e<double>(0);
    auto _meanValue = input->e<double>(0);
    auto _stdDevValue = 0.;  // info->_minValue;
    auto _zeroCount = math::sd_abs<double,double>(input->e<double>(0)) > 0.00001 ? 0L : 1L;
    auto _positiveCount = input->e<double>(0) > 0 ? 1L : 0L;
    auto _negativeCount = input->e<double>(0) < 0 ? 1L : 0L;
    auto _infCount = math::sd_isinf(input->e<double>(0)) ? 1L : 0L;
    auto _nanCount = math::sd_isnan(input->e<double>(0)) ? 1L : 0L;

    // One partial result per chunk, folded into the element-0 values above once every chunk is back.
    struct Partial {
      double minValue, maxValue, sum;
      long zeros, positives, negatives, infs, nans;
    };
    const double firstValue = _minValue;
    const int chunkLimit = sd::Environment::getInstance().maxMasterThreads();
    std::vector<Partial> parts(chunkLimit, Partial{firstValue, firstValue, 0.0, 0L, 0L, 0L, 0L, 0L});
    auto scan = PRAGMA_THREADS_FOR {
    // Chunk-local accumulators under the names the loop body uses.
    double _minValue = firstValue, _maxValue = firstValue, _meanValue = 0.0;
    long _zeroCount = 0L, _positiveCount = 0L, _negativeCount = 0L, _infCount = 0L, _nanCount = 0L;
    for (auto e = start; e < stop; e++) {
      auto current = input->e<double>(e);
      auto n = e + 1.;
      //                auto delta = current - _meanValue;
      //                auto delta2 = delta * delta;
      _minValue = math::sd_min(current, _minValue);
      _maxValue = math::sd_max(current, _maxValue);

      _meanValue += current;
      //_meanValue += delta / n; // this is a perfect formula but not working with omp in this notation
      //_stdDevValue += delta2 * e / n;

      _zeroCount += math::sd_abs<double,double>(current) > 0.00001 ? 0 : 1;
      _positiveCount += current > 0 ? 1 : 0;
      _negativeCount += current < 0 ? 1 : 0;
      _infCount += math::sd_isinf(current);
      _nanCount += math::sd_isnan(current);
    }
    parts[thread_id] = Partial{_minValue, _maxValue, _meanValue, _zeroCount, _positiveCount, _negativeCount,
                               _infCount, _nanCount};
    };
    samediff::Threads::parallel_tad(scan, 1, input->lengthOf(), 1, chunkLimit);
    for (const auto& part : parts) {
      _minValue = math::sd_min(part.minValue, _minValue);
      _maxValue = math::sd_max(part.maxValue, _maxValue);
      _meanValue += part.sum;
      _zeroCount += part.zeros;
      _positiveCount += part.positives;
      _negativeCount += part.negatives;
      _infCount += part.infs;
      _nanCount += part.nans;
    }
    *info = {_minValue,      _maxValue,  _meanValue / input->lengthOf(),
             _stdDevValue,   _zeroCount, _positiveCount,
             _negativeCount, _infCount,  _nanCount};
    _stdDevValue = 0;  // math::sd_sqrt<double, double>(info->_stdDevValue / (input->lengthOf() - 1));

    auto func = PRAGMA_REDUCE_DOUBLE {
      auto _stdDevValue = 0.0;
      for (auto e = start; e < stop; e++) {
        double current = input->e<double>(e);
        _stdDevValue += (info->_meanValue - current) * (info->_meanValue - current);  // info->_minValue;
      }

      return _stdDevValue;
    };
    _stdDevValue = samediff::Threads::parallel_double(
        func, LAMBDA_AD { return _old + _new; }, 0, input->lengthOf());

    info->_stdDevValue = math::sd_sqrt<double, double>(_stdDevValue / input->lengthOf());
  }
  // else - no statistics for empty
}
}  // namespace sd
