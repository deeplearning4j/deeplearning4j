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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 03.01.2018
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/biDiagonalUp.h>
#include <helpers/jacobiSVD.h>
#include <helpers/svd.h>
#include <system/Environment.h>

#include <algorithm>

#if NOT_EXCLUDED(OP_svd)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// svd operation, this function is not method of SVD class, it is standalone function
template <typename T>
static void svd_(NDArray* x, const std::vector<NDArray*>& outArrs, const bool fullUV, const bool calcUV,
                 const int switchNum) {
  auto s = outArrs[0];
  auto u = outArrs[1];
  auto v = outArrs[2];
  const int rank = x->rankOf();

  // A plain matrix does not need batched TAD slicing; passing the TAD view through
  // here can lose the expected 2D shape metadata before SVD construction.
  if (rank == 2) {
    helpers::SVD<T> svdObj(*x, switchNum, calcUV, calcUV, fullUV);
    s->assign(&svdObj._s);

    if (calcUV) {
      u->assign(&svdObj._u);
      v->assign(&svdObj._v);
    }

    return;
  }

  const int sRank = rank - 1;

  auto listX = x->allTensorsAlongDimension({rank - 2, rank - 1});
  auto listS = s->allTensorsAlongDimension({sRank - 1});
  ResultSet *listU(nullptr), *listV(nullptr);

  if (calcUV) {
    listU = new ResultSet(u->allTensorsAlongDimension({rank - 2, rank - 1}));
    listV = new ResultSet(v->allTensorsAlongDimension({rank - 2, rank - 1}));
  }

  const LongType numMats = static_cast<LongType>(listX.size());
  auto runRange = [&](LongType s0, LongType s1) {
    for (LongType i = s0; i < s1; ++i) {
      helpers::SVD<T> svdObj(*(listX.at(i)), switchNum, calcUV, calcUV, fullUV);
      listS.at(i)->assign(&svdObj._s);

      if (calcUV) {
        listU->at(i)->assign(&svdObj._u);
        listV->at(i)->assign(&svdObj._v);
      }
    }
  };

  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (numMats <= 1 || maxMaster <= 1) {
    runRange(0, numMats);
  } else {
    const LongType matElems = x->sizeAt(rank - 2) * x->sizeAt(rank - 1);
    const bool useWide = (numMats * matElems >= 1024);
    const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
    const int nW = static_cast<int>(std::min<LongType>(
        numMats, std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
    bool ran = false;
    if (nW >= 2) {
      struct SpinCtx {
        decltype(runRange)* fn;
        LongType total;
        int workers;
      } ctx{&runRange, numMats, nW};
      auto spinFn = +[](int tid, void* raw) {
        auto* c = static_cast<SpinCtx*>(raw);
        const LongType b0 = (static_cast<LongType>(tid) * c->total) / c->workers;
        const LongType b1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
        if (b0 < b1) (*c->fn)(b0, b1);
      };
      ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                    : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    }
    if (!ran) {
      auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
      samediff::Threads::parallel_tad(func, 0, numMats);
    }
  }

  if (calcUV) {
    delete listU;
    delete listV;
  }
}

//////////////////////////////////////////////////////////////////////////
void svd(sd::LaunchContext* context, NDArray* x, const std::vector<NDArray*>& outArrs, const bool fullUV,
         const bool calcUV, const int switchNum) {
  BUILD_SINGLE_SELECTOR(x->dataType(), svd_, (x, outArrs, fullUV, calcUV, switchNum), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
