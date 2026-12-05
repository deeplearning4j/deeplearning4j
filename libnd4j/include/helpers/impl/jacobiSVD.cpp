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
// Created by Yurii Shyrma on 11.01.2018
//
#include <helpers/MmulHelper.h>
#include <helpers/hhColPivQR.h>
#include <helpers/jacobiSVD.h>
#if NOT_EXCLUDED(svd)
namespace sd {
namespace ops {
namespace helpers {

namespace {

// 2x2 plane rotation [r00 r01; r10 r11]. The Jacobi sweep applies one per off-diagonal pair, so
// the rotations and their application work on scalars and strided host memory: building them as
// NDArrays cost ~10 allocations and ~50 op dispatches per pair, minutes for a 70x70 sweep.
template <typename T>
struct PlaneRotation {
  T r00, r01, r10, r11;

  PlaneRotation<T> transposed() const { return {r00, r10, r01, r11}; }
};

template <typename T>
PlaneRotation<T> readRotation(NDArray& rotation) {
  return {rotation.t<T>(0, 0), rotation.t<T>(0, 1), rotation.t<T>(1, 0), rotation.t<T>(1, 1)};
}

template <typename T>
void writeRotation(const PlaneRotation<T>& rot, NDArray& rotation) {
  rotation.r<T>(0, 0) = rot.r00;
  rotation.r<T>(0, 1) = rot.r01;
  rotation.r<T>(1, 0) = rot.r10;
  rotation.r<T>(1, 1) = rot.r11;
}

// [row_i; row_j] = rot * [row_i; row_j]
template <typename T>
void rotateRows(T* buffer, LongType rowStride, LongType colStride, LongType cols, int i, int j,
                const PlaneRotation<T>& rot) {
  T* rowI = buffer + i * rowStride;
  T* rowJ = buffer + j * rowStride;
  for (LongType k = 0; k < cols; ++k) {
    const T a = rowI[k * colStride];
    const T b = rowJ[k * colStride];
    rowI[k * colStride] = rot.r00 * a + rot.r01 * b;
    rowJ[k * colStride] = rot.r10 * a + rot.r11 * b;
  }
}

// [col_i, col_j] = [col_i, col_j] * rot
template <typename T>
void rotateCols(T* buffer, LongType rowStride, LongType colStride, LongType rows, int i, int j,
                const PlaneRotation<T>& rot) {
  T* colI = buffer + i * colStride;
  T* colJ = buffer + j * colStride;
  for (LongType k = 0; k < rows; ++k) {
    const T a = colI[k * rowStride];
    const T b = colJ[k * rowStride];
    colI[k * rowStride] = a * rot.r00 + b * rot.r10;
    colJ[k * rowStride] = a * rot.r01 + b * rot.r11;
  }
}

template <typename T>
void checkRotationTarget(NDArray& block, const char* caller) {
  if (block.rankOf() != 2)
    THROW_EXCEPTION((std::string("ops::helpers::JacobiSVD ") + caller + ": block must be a 2D matrix !").c_str());
  if (block.dataType() != DataTypeUtils::fromT<T>())
    THROW_EXCEPTION((std::string("ops::helpers::JacobiSVD ") + caller +
                     ": block data type does not match the rotation type !").c_str());
}

template <typename T>
bool jacobiRotation(const T x, const T y, const T z, PlaneRotation<T>& rot) {
  T denom = (T)(2.f) * math::sd_abs<T, T>(y);

  if (denom < DataTypeUtils::min<T>()) {
    rot = {(T)1.f, (T)0.f, (T)0.f, (T)1.f};
    return false;
  }

  T tau = (x - z) / denom;
  T w = math::sd_sqrt<T, T>(tau * tau + (T)1.f);
  T t;

  if (tau > (T)0.)
    t = (T)1.f / (tau + w);
  else
    t = (T)1.f / (tau - w);

  T sign = t > (T)0. ? (T)1.f : (T)-1.f;

  T cos = (T)1.f / math::sd_sqrt<T, T>(t * t + (T)1.f);
  T sin = -sign * (y / math::sd_abs<T, T>(y)) * math::sd_abs<T, T>(t) * cos;

  rot = {cos, sin, -sin, cos};
  return true;
}

// Left and right rotations that diagonalise [m00 m01; m10 m11].
template <typename T>
void svd2x2Rotations(const T m00, const T m01, const T m10, const T m11, PlaneRotation<T>& left,
                     PlaneRotation<T>& right) {
  PlaneRotation<T> rotation;
  T t = m00 + m11;
  T d = m10 - m01;

  if (math::sd_abs<T, T>(d) < DataTypeUtils::min<T>()) {
    rotation = {(T)1, (T)0, (T)0, (T)1};
  } else {
    T u = t / d;
    T tmp = math::sd_sqrt<T, T>((T)1.f + u * u);
    rotation = {u / tmp, (T)1.f / tmp, -((T)1.f / tmp), u / tmp};
  }

  // m = rotation * m
  const T s00 = rotation.r00 * m00 + rotation.r01 * m10;
  const T s01 = rotation.r00 * m01 + rotation.r01 * m11;
  const T s11 = rotation.r10 * m01 + rotation.r11 * m11;

  jacobiRotation<T>(s00, s01, s11, right);

  // left = rotation * right^T
  left = {rotation.r00 * right.r00 + rotation.r01 * right.r01, rotation.r00 * right.r10 + rotation.r01 * right.r11,
          rotation.r10 * right.r00 + rotation.r11 * right.r01, rotation.r10 * right.r10 + rotation.r11 * right.r11};
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
JacobiSVD<T>::JacobiSVD(NDArray& matrix, const bool calcU, const bool calcV, const bool fullUV)
    : _m(matrix.dataType(), matrix.getContext(), true),
      _s(matrix.dataType(), matrix.getContext(), true),
      _u(matrix.dataType(), matrix.getContext(), true),
      _v(matrix.dataType(), matrix.getContext(), true) {
  if (matrix.rankOf() != 2 || matrix.isScalar())
    THROW_EXCEPTION("ops::helpers::JacobiSVD constructor: input array must be 2D matrix !");

  _rows = static_cast<int>(matrix.sizeAt(0));
  _cols = static_cast<int>(matrix.sizeAt(1));
  _diagSize = math::sd_min(_rows, _cols);

  _calcU = calcU;
  _calcV = calcV;
  _fullUV = fullUV;

  std::vector<LongType> sShape = {_diagSize};
  _s = NDArray(matrix.ordering(),sShape, matrix.dataType(), matrix.getContext());

  if (_calcU) {
    std::vector<LongType> rowsShape = {_rows,_rows};
    std::vector<LongType> rowsShape2 = {_rows,_diagSize};
    if (_fullUV)
      _u = NDArray(matrix.ordering(), rowsShape, matrix.dataType(), matrix.getContext());
    else
      _u = NDArray(matrix.ordering(), rowsShape2, matrix.dataType(), matrix.getContext());
  } else {
    std::vector<LongType> rowsShape = {_rows, 1};
    _u = NDArray(matrix.ordering(), rowsShape, matrix.dataType(), matrix.getContext());
  }
  if (_calcV) {
    if (_fullUV) {
      std::vector<LongType> colsShape = {_cols, _cols};
      _v = NDArray(matrix.ordering(), colsShape, matrix.dataType(), matrix.getContext());
    }
    else {
      std::vector<LongType> shape = {_cols, _diagSize};
      _v = NDArray(matrix.ordering(),shape, matrix.dataType(), matrix.getContext());
    }
  } else {
    std::vector<LongType> vShape = {_cols, 1};
    _v = NDArray(matrix.ordering(), vShape, matrix.dataType(), matrix.getContext());
  }
  std::vector<LongType> mShape = {_diagSize, _diagSize};
  _m = NDArray(matrix.ordering(), mShape, matrix.dataType(), matrix.getContext());


  evalData(matrix);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void JacobiSVD<T>::mulRotationOnLeft(const int i, const int j, NDArray& block, NDArray& rotation) {
  if (i == j) return;

  checkRotationTarget<T>(block, "mulRotationOnLeft");
  if (j + 1 > block.sizeAt(0) || i + 1 > block.sizeAt(0))
    THROW_EXCEPTION(
        "ops::helpers::JacobiSVD mulRotationOnLeft: some or both integer arguments are out of array row range !");

  const PlaneRotation<T> rot = readRotation<T>(rotation);
  NDArray::preparePrimaryUse({&block}, {&block}, true);
  rotateRows<T>(block.bufferAsT<T>(), block.strideAt(0), block.strideAt(1), block.sizeAt(1), i, j, rot);
  NDArray::registerPrimaryUse({&block}, {&block});
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void JacobiSVD<T>::mulRotationOnRight(const int i, const int j, NDArray& block, NDArray& rotation) {
  if (i == j) return;

  checkRotationTarget<T>(block, "mulRotationOnRight");
  if (j + 1 > block.sizeAt(1) || i + 1 > block.sizeAt(1))
    THROW_EXCEPTION(
        "ops::helpers::JacobiSVD mulRotationOnRight: some or both integer arguments are out of array column range !");

  const PlaneRotation<T> rot = readRotation<T>(rotation);
  NDArray::preparePrimaryUse({&block}, {&block}, true);
  rotateCols<T>(block.bufferAsT<T>(), block.strideAt(0), block.strideAt(1), block.sizeAt(0), i, j, rot);
  NDArray::registerPrimaryUse({&block}, {&block});
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
bool JacobiSVD<T>::isBlock2x2NotDiag(NDArray& block, int p, int q, T& maxElem) {
  std::vector<LongType> shape = {2, 2};
  NDArray rotation(_m.ordering(), shape, _m.dataType(), _m.getContext());

  T n = math::sd_sqrt<T, T>(block.t<T>(p, p) * block.t<T>(p, p) + block.t<T>(q, p) * block.t<T>(q, p));

  const T almostZero = DataTypeUtils::min<T>();
  const T precision = DataTypeUtils::eps<T>();

  if (n == (T)0.f) {
    block.r<T>(p, p) = (T)0;
    block.r<T>(q, p) = (T)0;
  } else {
    T v = block.t<T>(p, p) / n;

    rotation.r<T>(0, 0) = rotation.r<T>(1, 1) = v;

    v = block.t<T>(q, p) / n;
    rotation.r<T>(0, 1) = v;

    rotation.r<T>(1, 0) = -rotation.template t<T>(0, 1);
    mulRotationOnLeft(p, q, block, rotation);
    NDArray *rotT = rotation.transpose();
    if (_calcU) mulRotationOnRight(p, q, _u, *rotT);
    delete rotT;
  }

  maxElem =
      math::sd_max(maxElem, math::sd_max(math::sd_abs<T,T>(block.t<T>(p, p)), math::sd_abs<T,T>(block.t<T>(q, q))));
  T threshold = math::sd_max(almostZero, precision * maxElem);

  return math::sd_abs<T,T>(block.t<T>(p, q)) > threshold || math::sd_abs<T,T>(block.t<T>(q, p)) > threshold;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
bool JacobiSVD<T>::createJacobiRotation(const T& x, const T& y, const T& z, NDArray& rotation) {
  PlaneRotation<T> rot;
  const bool rotated = jacobiRotation<T>(x, y, z, rot);
  writeRotation<T>(rot, rotation);
  return rotated;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void JacobiSVD<T>::createJacobiRotationGivens(const T& p, const T& q, NDArray& rotation) {
  T cos, sin;

  if (q == (T)0) {
    cos = p < (T)0 ? (T)-1 : (T)1;
    sin = (T)0;
  } else if (p == (T)0) {
    cos = (T)0;
    sin = q < (T)0 ? (T)1 : (T)-1;
  } else if (math::sd_abs<T,T>(p) > math::sd_abs<T,T>(q)) {
    T t = q / p;
    T u = math::sd_sqrt<T, T>((T)1 + t * t);
    if (p < (T)0) u = -u;
    cos = (T)1 / u;
    sin = -t * cos;
  } else {
    T t = p / q;
    T u = math::sd_sqrt<T, T>((T)1 + t * t);
    if (q < (T)0) u = -u;
    sin = -(T)1 / u;
    cos = -t * sin;
  }

  rotation.r<T>(0, 1) = sin;
  rotation.r<T>(1, 0) = -sin;
  rotation.r<T>(0, 0) = rotation.r<T>(1, 1) = cos;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void JacobiSVD<T>::svd2x2(NDArray& block, int p, int q, NDArray& left, NDArray& right) {
  PlaneRotation<T> leftRot, rightRot;
  svd2x2Rotations<T>(block.t<T>(p, p), block.t<T>(p, q), block.t<T>(q, p), block.t<T>(q, q), leftRot, rightRot);
  writeRotation<T>(leftRot, left);
  writeRotation<T>(rightRot, right);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void JacobiSVD<T>::evalData(NDArray& matrix) {
  const T precision = (T)2.f * DataTypeUtils::eps<T>();
  const T almostZero = DataTypeUtils::min<T>();

  auto* scaleResult = matrix.reduceNumber(reduce::AMax);
  T scale = scaleResult->template t<T>(0);
  delete scaleResult;
  if (scale <   (T)1.f) scale = (T)1.f;

  if (_rows > _cols) {
    NDArray *scaled = matrix / scale;
    HHcolPivQR qr(*scaled);
    delete scaled;
    NDArray qrRef = *qr._qr;
    
    NDArray *mAssignPtr = qrRef({0, _cols, 0, _cols});
    NDArray mAssign = *mAssignPtr;
    _m.assign(&mAssign);
    delete mAssignPtr;
    
    _m.fillAsTriangular<T>(0., 0, 0, _m, 'l',false);

    HHsequence hhSeg(qr._qr, qr._coeffs, 'u');

    // Only when U is wanted: otherwise _u is a column and has no room for the full matrix
    if (_fullUV && _calcU)
      hhSeg.applyTo(&_u);
    else if (_calcU) {
      _u.setIdentity();
      hhSeg.mulLeft(&_u);
    }


    if (_calcV) _v.assign(qr._permut);
  } else if (_rows < _cols) {
    NDArray *matrixT = matrix.transpose();
    NDArray *scaled = (*matrixT) / scale;
    HHcolPivQR qr(*scaled);
    delete scaled;
    NDArray qrRef = *qr._qr;
    
    NDArray *mAssignPtr = qrRef({0, _rows, 0, _rows});
    NDArray mAssign = *mAssignPtr;
    _m.assign(&mAssign);
    delete mAssignPtr;
    
    _m.fillAsTriangular<T>(0., 0, 0, _m, 'l',false);
    _m.transposei();

    HHsequence hhSeg(qr._qr, qr._coeffs, 'u');  // type = 'u' is not mistake here !

    // Only when V is wanted: otherwise _v is a column and has no room for the full matrix
    if (_fullUV && _calcV)
      hhSeg.applyTo(&_v);
    else if (_calcV) {
      _v.setIdentity();
      hhSeg.mulLeft(&_v);
    }


    if (_calcU) _u.assign(qr._permut);

    delete matrixT;
  } else {
    NDArray *mAssignPtr = matrix({0, _diagSize, 0, _diagSize});
    NDArray *mAssignDiv = (*mAssignPtr) / scale;
    _m.assign(mAssignDiv);
    delete mAssignDiv;
    delete mAssignPtr;

    if (_calcU) _u.setIdentity();

    if (_calcV) _v.setIdentity();
  }


  NDArray::preparePrimaryUse({&_m, &_u, &_v}, {&_m, &_u, &_v}, true);
  T* m = _m.bufferAsT<T>();
  const LongType mRowStride = _m.strideAt(0);
  const LongType mColStride = _m.strideAt(1);
  auto mAt = [&](int r, int c) -> T { return m[r * mRowStride + c * mColStride]; };

  T maxDiagElem = static_cast<T>(0.);
  for (int i = 0; i < _diagSize; ++i) {
    T current = math::sd_abs<T,T>(mAt(i, i));
    if (maxDiagElem < current) maxDiagElem = current;
  }

  bool stop = false;

  while (!stop) {
    stop = true;

    for (int p = 1; p < _diagSize; ++p) {
      for (int q = 0; q < p; ++q) {
        T threshold = math::sd_max(almostZero, precision * maxDiagElem);

        if (math::sd_abs<T,T>(mAt(p, q)) > threshold || math::sd_abs<T,T>(mAt(q, p)) > threshold) {
          stop = false;

          PlaneRotation<T> rotLeft, rotRight;
          svd2x2Rotations<T>(mAt(p, p), mAt(p, q), mAt(q, p), mAt(q, q), rotLeft, rotRight);

          rotateRows<T>(m, mRowStride, mColStride, _diagSize, p, q, rotLeft);
          if (_calcU)
            rotateCols<T>(_u.bufferAsT<T>(), _u.strideAt(0), _u.strideAt(1), _u.sizeAt(0), p, q,
                          rotLeft.transposed());

          rotateCols<T>(m, mRowStride, mColStride, _diagSize, p, q, rotRight);

          if (_calcV)
            rotateCols<T>(_v.bufferAsT<T>(), _v.strideAt(0), _v.strideAt(1), _v.sizeAt(0), p, q, rotRight);

          maxDiagElem = math::sd_max(
              maxDiagElem, math::sd_max(math::sd_abs<T,T>(mAt(p, p)), math::sd_abs<T,T>(mAt(q, q))));
        }
      }
    }
  }
  NDArray::registerPrimaryUse({&_m, &_u, &_v}, {&_m, &_u, &_v});


  for (int i = 0; i < _diagSize; ++i) {
    _s.r<T>(i) = math::sd_abs<T,T>(_m.t<T>(i, i));

    if (_calcU && _m.t<T>(i, i) < (T)0.) {
      NDArray *tempPtr = _u({0, 0, i, i + 1}, true);
      NDArray temp = *tempPtr;
      temp.applyTransform(transform::Neg, &temp, nullptr);
      delete tempPtr;
    }
  }



  _s *= scale;
  for (int i = 0; i < _diagSize; i++) {
    NDArray *sSlicePtr = _s({i, -1});
    NDArray sSlice = *sSlicePtr;
    
    NDArray *indexNum = sSlice.indexReduceNumber(indexreduce::IndexMax, nullptr);
    int pos = indexNum->template e<int>(0);
    auto* maxResult = sSlice.reduceNumber(reduce::Max);
    T maxSingVal = maxResult->template t<T>(0);
    delete maxResult;
    
    delete sSlicePtr;
    delete indexNum;

    if (maxSingVal == (T)0.) break;

    if (pos) {
      pos += i;

      math::sd_swap<T>(_s.r<T>(i), _s.r<T>(pos));

      if (_calcU) {
        NDArray *temp1Ptr = _u({0, 0, pos, pos + 1}, true);
        NDArray temp1 = *temp1Ptr;
        
        NDArray *temp2Ptr = _u({0, 0, i, i + 1}, true);
        NDArray temp2 = *temp2Ptr;
        
        temp1.swapUnsafe(temp2);
        
        delete temp1Ptr;
        delete temp2Ptr;
      }

      if (_calcV) {
        NDArray *temp1Ptr = _v({0, 0, pos, pos + 1}, true);
        NDArray temp1 = *temp1Ptr;
        
        NDArray *temp2Ptr = _v({0, 0, i, i + 1}, true);
        NDArray temp2 = *temp2Ptr;
        
        temp1.swapUnsafe(temp2);
        
        delete temp1Ptr;
        delete temp2Ptr;
      }
    }
  }

}

BUILD_SINGLE_TEMPLATE( class JacobiSVD, , SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
