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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/EigenValsAndVecs.h>
#include <helpers/HessenbergAndSchur.h>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
template <typename T>
EigenValsAndVecs<T>::EigenValsAndVecs(NDArray& matrix)
    : _Vals(matrix.dataType(), matrix.getContext(), true),
      _Vecs(matrix.dataType(), matrix.getContext(), true) {
  if (matrix.rankOf() != 2)
    THROW_EXCEPTION("ops::helpers::EigenValsAndVecs constructor: input matrix must be 2D !");

  if (matrix.sizeAt(0) != matrix.sizeAt(1))
    THROW_EXCEPTION("ops::helpers::EigenValsAndVecs constructor: input array must be 2D square matrix !");

  Schur<T> schur(matrix);

  NDArray* schurMatrixU = schur.u;
  NDArray* schurMatrixT = schur.t;

  std::vector<LongType> shape = {schurMatrixU->sizeAt(1), schurMatrixU->sizeAt(1), 2};
  _Vecs = NDArray(matrix.ordering(), shape, matrix.dataType(),
                  matrix.getContext());
  std::vector<LongType> shape2 = {matrix.sizeAt(1), 2};
  _Vals = NDArray(matrix.ordering(), shape2, matrix.dataType(), matrix.getContext());

  // sequence of methods calls matters
  calcEigenVals(*schurMatrixT);
  calcPseudoEigenVecs(*schurMatrixT, *schurMatrixU);  // pseudo-eigenvectors are real and will be stored in schurMatrixU
  calcEigenVecs(*schurMatrixU);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void calcEigenVals_(NDArray& schurMatrixT, NDArray& _Vals) {
  NDArray::preparePrimaryUse({&_Vals}, {&schurMatrixT});
  const int numOfCols = schurMatrixT.sizeAt(1);

  // calculate eigenvalues _Vals
  int i = 0;
  while (i < numOfCols) {
    if (i == numOfCols - 1 || schurMatrixT.t<T>(i + 1, i) == T(0.f)) {
      _Vals.r<T>(i, 0) = schurMatrixT.t<T>(i, i);  // real part
      _Vals.r<T>(i, 1) = T(0);                     // imaginary part

      if (!math::sd_isfin<T>(_Vals.t<T>(static_cast<T>(i), static_cast<T>(0)))) {
        THROW_EXCEPTION("ops::helpers::igenValsAndVec::calcEigenVals: got infinite eigen value !");
        return;
      }

      ++i;
    } else {
      T p = T(0.5) * (schurMatrixT.t<T>(i, i) - schurMatrixT.t<T>(i + 1, i + 1));
      T z;
      {
        T t0 = schurMatrixT.t<T>(i + 1, i);
        T t1 = schurMatrixT.t<T>(i, i + 1);
        T maxval = math::sd_max(math::sd_abs<T,T>(p), math::sd_max(math::sd_abs<T,T>(t0), math::sd_abs<T,T>(t1)));
        t0 /= maxval;
        t1 /= maxval;
        T p0 = p / maxval;
        z = maxval * math::sd_sqrt<T, T>(math::sd_abs<T,T>(p0 * p0 + t0 * t1));
      }

      _Vals.r<T>(i, 0) = _Vals.r<T>(i + 1, 0) = schurMatrixT.t<T>(i + 1, i + 1) + p;
      _Vals.r<T>(i, 1) = z;
      _Vals.r<T>(i + 1, 1) = -z;

      if (!(math::sd_isfin<T>(_Vals.t<T>(i, 0)) && math::sd_isfin<T>(_Vals.t<T>(i + 1, 0)) &&
            math::sd_isfin<T>(_Vals.t<T>(i, 1))) &&
          math::sd_isfin<T>(_Vals.t<T>(i + 1, 1))) {
        THROW_EXCEPTION("ops::helpers::igenValsAndVec::calcEigenVals: got infinite eigen value !");
        return;
      }

      i += 2;
    }
  }
  NDArray::registerPrimaryUse({&_Vals}, {&schurMatrixT});
}

template <typename T>
void EigenValsAndVecs<T>::calcEigenVals(NDArray& schurMatrixT) {
  calcEigenVals_<T>(schurMatrixT, _Vals);
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
void calcPseudoEigenVecs_(NDArray& schurMatrixT, NDArray& schurMatrixU, NDArray& _Vals) {
  NDArray::preparePrimaryUse({&schurMatrixT, &schurMatrixU}, {&_Vals});
  schurMatrixT.syncToHost();
  schurMatrixU.syncToHost();
  const int numOfCols = schurMatrixU.sizeAt(1);

  T norm = static_cast<T>(0);
  for (int j = 0; j < numOfCols; ++j) {
    const int colStart = math::sd_max(j - 1, 0);
    for (int k = colStart; k < numOfCols; ++k) {
      norm += math::sd_abs<T, T>(schurMatrixT.t<T>(j, k));
    }
  }

  if (norm == T(0)) return;

  for (int n = numOfCols - 1; n >= 0; n--) {
    T p = _Vals.t<T>(n, 0);  // real part
    T q = _Vals.t<T>(n, 1);  // imaginary part

    if (q == (T)0) {  // not complex

      T lastr((T)0), lastw((T)0);
      int l = n;

      schurMatrixT.r<T>(n, n) = T(1);

      for (int i = n - 1; i >= 0; i--) {
        T w = schurMatrixT.t<T>(i, i) - p;

        T r = T(0);
        for (int k = l; k <= n; ++k) {
          r += schurMatrixT.t<T>(i, k) * schurMatrixT.t<T>(k, n);
        }

        if (_Vals.t<T>(i, 1) < T(0)) {
          lastw = w;
          lastr = r;
        } else {
          l = i;
          if (_Vals.t<T>(i, 1) == T(0)) {
            if (w != T(0))
              schurMatrixT.r<T>(i, n) = -r / w;
            else
              schurMatrixT.r<T>(i, n) = -r / (DataTypeUtils::eps<T>() * norm);
          } else {
            T x = schurMatrixT.t<T>(i, i + 1);
            T y = schurMatrixT.t<T>(i + 1, i);
            T denom = (_Vals.t<T>(i, 0) - p) * (_Vals.t<T>(i, 0) - p) + _Vals.t<T>(i, 1) * _Vals.t<T>(i, 1);
            T t = (x * lastr - lastw * r) / denom;
            schurMatrixT.r<T>(i, n) = t;

            if (math::sd_abs<T,T>(x) > math::sd_abs<T,T>(lastw))
              schurMatrixT.r<T>(i + 1, n) = (-r - w * t) / x;
            else
              schurMatrixT.r<T>(i + 1, n) = (-lastr - y * t) / lastw;
          }

          T t = math::sd_abs<T,T>(schurMatrixT.t<T>(i, n));
          if ((DataTypeUtils::eps<T>() * t) * t > T(1)) {
            for (int rIdx = schurMatrixT.sizeAt(0) - numOfCols + i; rIdx < schurMatrixT.sizeAt(0); ++rIdx) {
              schurMatrixT.r<T>(rIdx, n) /= t;
            }
          }
        }
      }
    } else if (q < T(0) && n > 0) {  // complex

      T lastra(0), lastsa(0), lastw(0);
      int l = n - 1;

      if (math::sd_abs<T,T>(schurMatrixT.t<T>(n, n - 1)) > math::sd_abs<T,T>(schurMatrixT.t<T>(n - 1, n))) {
        schurMatrixT.r<T>(n - 1, n - 1) = q / schurMatrixT.t<T>(n, n - 1);
        schurMatrixT.r<T>(n - 1, n) = -(schurMatrixT.t<T>(n, n) - p) / schurMatrixT.t<T>(n, n - 1);
      } else {
        EigenValsAndVecs<T>::divideComplexNums(T(0), -schurMatrixT.t<T>(n - 1, n), schurMatrixT.t<T>(n - 1, n - 1) - p,
                                               q, schurMatrixT.r<T>(n - 1, n - 1), schurMatrixT.r<T>(n - 1, n));
      }

      schurMatrixT.r<T>(n, n - 1) = T(0);
      schurMatrixT.r<T>(n, n) = T(1);

      for (int i = n - 2; i >= 0; i--) {
        T ra = T(0);
        T sa = T(0);
        for (int k = l; k <= n; ++k) {
          const T tik = schurMatrixT.t<T>(i, k);
          ra += tik * schurMatrixT.t<T>(k, n - 1);
          sa += tik * schurMatrixT.t<T>(k, n);
        }

        T w = schurMatrixT.t<T>(i, i) - p;

        if (_Vals.t<T>(i, 1) < T(0)) {
          lastw = w;
          lastra = ra;
          lastsa = sa;
        } else {
          l = i;

          if (_Vals.t<T>(i, 1) == T(0)) {
            EigenValsAndVecs<T>::divideComplexNums(-ra, -sa, w, q, schurMatrixT.r<T>(i, n - 1),
                                                   schurMatrixT.r<T>(i, n));
          } else {
            T x = schurMatrixT.t<T>(i, i + 1);
            T y = schurMatrixT.t<T>(i + 1, i);
            T vr = (_Vals.t<T>(i, 0) - p) * (_Vals.t<T>(i, 0) - p) + _Vals.t<T>(i, 1) * _Vals.t<T>(i, 1) - q * q;
            T vi = (_Vals.t<T>(i, 0) - p) * T(2) * q;

            if ((vr == T(0)) && (vi == T(0)))
              vr = DataTypeUtils::eps<T>() * norm *
                   (math::sd_abs<T,T>(w) + math::sd_abs<T,T>(q) + math::sd_abs<T,T>(x) + math::sd_abs<T,T>(y) +
                    math::sd_abs<T,T>(lastw));

            EigenValsAndVecs<T>::divideComplexNums(x * lastra - lastw * ra + q * sa, x * lastsa - lastw * sa - q * ra,
                                                   vr, vi, schurMatrixT.r<T>(i, n - 1), schurMatrixT.r<T>(i, n));

            if (math::sd_abs<T,T>(x) > (math::sd_abs<T,T>(lastw) + math::sd_abs<T,T>(q))) {
              schurMatrixT.r<T>(i + 1, n - 1) =
                  (-ra - w * schurMatrixT.t<T>(i, n - 1) + q * schurMatrixT.t<T>(i, n)) / x;
              schurMatrixT.r<T>(i + 1, n) = (-sa - w * schurMatrixT.t<T>(i, n) - q * schurMatrixT.t<T>(i, n - 1)) / x;
            } else
              EigenValsAndVecs<T>::divideComplexNums(-lastra - y * schurMatrixT.t<T>(i, n - 1),
                                                     -lastsa - y * schurMatrixT.t<T>(i, n), lastw, q,
                                                     schurMatrixT.r<T>(i + 1, n - 1), schurMatrixT.r<T>(i + 1, n));
          }

          T t = math::sd_max(math::sd_abs<T,T>(schurMatrixT.t<T>(i, n - 1)), math::sd_abs<T,T>(schurMatrixT.t<T>(i, n)));
          if ((DataTypeUtils::eps<T>() * t) * t > T(1)) {
            for (int rIdx = i; rIdx < numOfCols; ++rIdx) {
              schurMatrixT.r<T>(rIdx, n - 1) /= t;
              schurMatrixT.r<T>(rIdx, n) /= t;
            }
          }
        }
      }
      n--;
    } else
      THROW_EXCEPTION("ops::helpers::EigenValsAndVecs::calcEigenVecs: internal bug !");
  }

  std::vector<T> colBuf(static_cast<size_t>(numOfCols));
  for (int j = numOfCols - 1; j >= 0; j--) {
    for (int rIdx = 0; rIdx < numOfCols; ++rIdx) {
      T sum = T(0);
      for (int k = 0; k <= j; ++k) {
        sum += schurMatrixU.t<T>(rIdx, k) * schurMatrixT.t<T>(k, j);
      }
      colBuf[static_cast<size_t>(rIdx)] = sum;
    }
    for (int rIdx = 0; rIdx < numOfCols; ++rIdx) {
      schurMatrixU.r<T>(rIdx, j) = colBuf[static_cast<size_t>(rIdx)];
    }
  }
  NDArray::registerPrimaryUse({&schurMatrixT, &schurMatrixU}, {&_Vals});
}

template <typename T>
void EigenValsAndVecs<T>::calcPseudoEigenVecs(NDArray& schurMatrixT, NDArray& schurMatrixU) {
  calcPseudoEigenVecs_<T>(schurMatrixT, schurMatrixU, _Vals);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void calcEigenVecs_(NDArray& schurMatrixU, NDArray& _Vals, NDArray& _Vecs) {
  NDArray::preparePrimaryUse({&_Vecs}, {&schurMatrixU, &_Vals});
  const T precision = T(2) * DataTypeUtils::eps<T>();

  const int numOfCols = schurMatrixU.sizeAt(1);

  for (int j = 0; j < numOfCols; ++j) {
    if (math::sd_abs<T,T>(_Vals.t<T>(j, 1)) <= math::sd_abs<T,T>(_Vals.t<T>(j, 0)) * precision ||
        j + 1 == numOfCols) {  // real
      T norm2 = T(0);
      for (int i = 0; i < numOfCols; ++i) {
        const T v = schurMatrixU.t<T>(i, j);
        _Vecs.r<T>(i, j, 0) = v;
        _Vecs.r<T>(i, j, 1) = T(0);
        norm2 += v * v;
      }
      if (norm2 > (T)0) {
        const T norm = math::sd_sqrt<T, T>(norm2);
        for (int i = 0; i < numOfCols; ++i) {
          _Vecs.r<T>(i, j, 0) /= norm;
        }
      }
    } else {  // complex
      T norm2a = T(0);
      T norm2b = T(0);
      for (int i = 0; i < numOfCols; ++i) {
        const T re = schurMatrixU.t<T>(i, j);
        const T im = schurMatrixU.t<T>(i, j + 1);
        _Vecs.r<T>(i, j, 0) = re;
        _Vecs.r<T>(i, j + 1, 0) = re;
        _Vecs.r<T>(i, j, 1) = im;
        _Vecs.r<T>(i, j + 1, 1) = -im;
        norm2a += re * re + im * im;
        norm2b += re * re + im * im;
      }
      if (norm2a > (T)0) {
        const T normA = math::sd_sqrt<T, T>(norm2a);
        for (int i = 0; i < numOfCols; ++i) {
          _Vecs.r<T>(i, j, 0) /= normA;
          _Vecs.r<T>(i, j, 1) /= normA;
        }
      }
      if (norm2b > (T)0) {
        const T normB = math::sd_sqrt<T, T>(norm2b);
        for (int i = 0; i < numOfCols; ++i) {
          _Vecs.r<T>(i, j + 1, 0) /= normB;
          _Vecs.r<T>(i, j + 1, 1) /= normB;
        }
      }

      ++j;
    }
  }
  NDArray::registerPrimaryUse({&_Vecs}, {&schurMatrixU, &_Vals});
}

template <typename T>
void EigenValsAndVecs<T>::calcEigenVecs(NDArray& schurMatrixU) {
  calcEigenVecs_<T>(schurMatrixU, _Vals, _Vecs);
}

template <typename T>
void eig_(NDArray& input, NDArray& vals, NDArray& vecs) {
  assert(input.rankOf() == 2 && "input is not a matrix");
  assert(input.sizeAt(0) == input.sizeAt(1) && "input is not a square matrix");
  assert(vals.rankOf() == 2 && vals.sizeAt(0) == input.sizeAt(0) && vals.sizeAt(1) == 2 &&
         "incorrect shape for the eigenvalue results vals");
  assert(vecs.rankOf() == 3 && vecs.sizeAt(0) == input.sizeAt(0) && vecs.sizeAt(1) == input.sizeAt(0) &&
         vecs.sizeAt(2) == 2 && "incorrect shape for the eigenvector results vecs");

  NDArray::preparePrimaryUse({&vals, &vecs}, {&input});
  Schur<T> schur(input);
  NDArray* schurMatrixU = schur.u;
  NDArray* schurMatrixT = schur.t;
  calcEigenVals_<T>(*schurMatrixT, vals);
  calcPseudoEigenVecs_<T>(*schurMatrixT, *schurMatrixU, vals);
  calcEigenVecs_<T>(*schurMatrixU, vals, vecs);
  NDArray::registerPrimaryUse({&vals, &vecs}, {&input});
}

void eig(NDArray& input, NDArray& vals, NDArray& vecs) {
  BUILD_SINGLE_SELECTOR(input.dataType(), eig_, (input, vals, vecs), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void eig_, (NDArray& input, NDArray& vals, NDArray& vecs), SD_FLOAT_TYPES);

BUILD_SINGLE_TEMPLATE( class EigenValsAndVecs, , SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
