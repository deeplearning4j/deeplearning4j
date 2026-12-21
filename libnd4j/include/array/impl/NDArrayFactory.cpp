/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// Created by GS <sgazeos@gmail.com> on 2018-12-20.
// @author Oleg Semeniv <oleg.semeniv@gmail.com>
//
#include <array/NDArrayFactory.h>

#include <sys/stat.h>
#include <helpers/ConstantHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/LoopsCoordsHelper.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringUtils.h>
#include <legacy/NativeOps.h>

#include <type_traits>

namespace sd {

// A factory array owns the DataBuffer the factory allocated for it. NDArray(buffer, shapeInfo,
// context) borrows its buffer (it wraps callers' and Java's buffers), so every factory array,
// down to the scalar temporaries of `array op scalar`, leaked its buffer: about 70 KB each with
// the host allocation padding. The buffer-wrapping NDArray constructor leaves ownership with the
// caller, which is right for borrowed storage but wrong here, so this adopts it and is
// exception-safe: if NDArray construction throws, the buffer this factory allocated is freed
// rather than leaked.
NDArray* NDArrayFactory::wrapOwned(DataBuffer* buffer, LongType* shapeInfo, LaunchContext* context) {
  NDArray* result = nullptr;
  try {
    result = new NDArray(buffer, shapeInfo, context);
  } catch (...) {
    delete buffer;
    throw;
  }
  result->_ownsBuffer = true;
  return result;
}

SD_LIB_EXPORT NDArray* NDArrayFactory::create(DataType dataType, char order, const std::vector<LongType>& shape, LaunchContext* context) {
  if ((int)shape.size() > SD_MAX_RANK)
    THROW_EXCEPTION("NDArrayFactory::create: rank of NDArray can't exceed 32");

  auto shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dataType, order, shape);
  LongType allocSize = shape::length(shapeInfo) * DataTypeUtils::sizeOfElement(dataType);
  DataBuffer* buffer = new DataBuffer(allocSize, dataType, context->getWorkspace());
  NDArray* result = wrapOwned(buffer, shapeInfo, context);
  result->nullify();
  return result;
}


////////////////////////////////////////////////////////////////////////
template <>
SD_LIB_EXPORT NDArray* NDArrayFactory::create<bool>(const char order, const std::vector<LongType>& shape,
                                                   const std::vector<bool>& data, LaunchContext* context) {
  if ((int)shape.size() > SD_MAX_RANK)
    THROW_EXCEPTION("NDArrayFactory::create: rank of NDArray can't exceed 32 !");

  auto shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(BOOL, order, shape);

  if (static_cast<size_t>(shape::length(shapeInfo)) != data.size()) {
    sd_printf("NDArrayFactory::create: data size [%i] doesn't match shape length [%lld]\n", data.size(),
              shape::length(shapeInfo));
    THROW_EXCEPTION("NDArrayFactory::create: data size doesn't match shape");
  }

  bool* hostBuffer = nullptr;
  ALLOCATE(hostBuffer, context->getWorkspace(), data.size(), bool);
  std::copy(data.begin(), data.end(), hostBuffer);

  DataBuffer * buffer = new DataBuffer(hostBuffer, data.size() * sizeof(bool), BOOL, true, context->getWorkspace());

  NDArray *result = wrapOwned(buffer, shapeInfo, context);
  return result;
}

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::create(const char order,
                                const std::vector<LongType>& shape,
                                const std::vector<T>& data,
                               LaunchContext* context) {
  if (shape.size() > SD_MAX_RANK)
    THROW_EXCEPTION("NDArrayFactory::create: rank of NDArray can't exceed 32 !");
  auto shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataTypeUtils::fromT<T>(), order, shape);

  //scalars can be created with zero length
  if (shape::length(shapeInfo) != 0 && data.size() != 1 && static_cast<size_t>(shape::length(shapeInfo)) != data.size()) {
    sd_printf("NDArrayFactory::create: data size [%i] doesn't match shape length [%lld]\n", data.size(),
              shape::length(shapeInfo));
    THROW_EXCEPTION("NDArrayFactory::create: data size doesn't match shape");
  }

  //note here we use data.size() to work around the scalar case. If the shape is zero but the data is actually length 1 we need this reflected
  //to create a correct length data buffer. The copying constructor owns its storage, so copy straight
  // from the vector: an intermediate host allocation here was never freed.
  DataBuffer *  buffer = new DataBuffer(
      data.data(), DataTypeUtils::fromT<T>(), data.size() * sizeof(T), context->getWorkspace());

  NDArray *result = wrapOwned(buffer, shapeInfo, context);
  return result;
}

// Update the instantiation macro to use the expanded type pattern
#define TMPL_INSTANTIATE_CREATE_A_TYPE(TYPE) \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create<TYPE>(const char order, const std::vector<sd::LongType>& shape, \
                                                      const std::vector<TYPE>& data, sd::LaunchContext* context);

#define TMPL_INSTANTIATE_CREATE_A(T) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(T), \
    CONCAT(EXPAND_TYPE_APPLY_, GET_SECOND(T))(TMPL_INSTANTIATE_CREATE_A_TYPE) \
))

ITERATE_LIST((SD_NUMERIC_TYPES), TMPL_INSTANTIATE_CREATE_A)

#undef TMPL_INSTANTIATE_CREATE_A_TYPE
#undef TMPL_INSTANTIATE_CREATE_A
////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::create_(const char order, std::vector<LongType>& shape, LaunchContext* context) {
  return create_(order, shape, DataTypeUtils::fromT<T>(), context);
}
BUILD_SINGLE_TEMPLATE(NDArray* NDArrayFactory::create_,
                      (const char order,  std::vector<sd::LongType>& shape, sd::LaunchContext* context),
                      SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////
template <typename T>
void NDArrayFactory::memcpyFromVector(void* ptr, const std::vector<T>& vector) {
  memcpy(ptr, vector.data(), vector.size() * sizeof(T));
}

template <>
void SD_LIB_EXPORT NDArrayFactory::memcpyFromVector(void* ptr, const std::vector<bool>& vector) {
  auto p = reinterpret_cast<bool*>(ptr);
  for (size_t e = 0; e < vector.size(); e++) p[e] = vector[e];
}


#define TMPL_INSTANTIATE_MEMCPY(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT void NDArrayFactory::memcpyFromVector<GET_SECOND(TYPE)>(void* ptr, const std::vector<GET_SECOND(TYPE)>& vector); \
))

ITERATE_LIST((SD_NUMERIC_TYPES), TMPL_INSTANTIATE_MEMCPY)
#undef TMPL_INSTANTIATE_MEMCPY

#ifndef __JAVACPP_HACK__
////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::valueOf(const std::initializer_list<LongType>& shape, const T value, const char order,
                                 LaunchContext* context) {
  std::vector<sd::LongType> shape2 = shape;
  return valueOf(shape2, value, order);
}

#define TMPL_INSTANTIATE_VALUEOF_A(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::valueOf<GET_SECOND(TYPE)>(const std::initializer_list<sd::LongType>& shape, \
                                                        const GET_SECOND(TYPE) value, const char order, \
                                                        sd::LaunchContext* context); \
))
ITERATE_LIST((SD_NUMERIC_TYPES), TMPL_INSTANTIATE_VALUEOF_A)

#undef TMPL_INSTANTIATE_VALUEOF_A



#endif

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::create_(const T scalar, LaunchContext* context) {
  sd::LongType  size = DataTypeUtils::sizeOfElement(DataTypeUtils::fromT<T>());
  DataBuffer *  buffer =
      new DataBuffer(size,
                     DataTypeUtils::fromT<T>(),
                     context->getWorkspace(),
                     true);

  auto desc = ShapeBuilders::createScalarShapeInfo(DataTypeUtils::fromT<T>());
  auto constDesc = ConstantShapeHelper::getInstance().bufferForShapeInfo(desc);
  delete[] desc;
  auto recast = const_cast<LongType*>(constDesc->primary());
  NDArray* res = wrapOwned(buffer, recast, context);
  res->p<T>(0,scalar);

  res->tickWriteHost();
  res->syncToDevice();

  return res;
}

#define TMPL_INSTANTIATE_CREATE_C(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create_<GET_SECOND(TYPE)>(const GET_SECOND(TYPE) scalar, sd::LaunchContext* context); \
))
ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_CREATE_C)

#undef TMPL_INSTANTIATE_CREATE_C

NDArray* NDArrayFactory::create(DataType dtype, LaunchContext *context) {
  return create(dtype,0, context);
}

template <typename T>
NDArray* NDArrayFactory::create(DataType type, const T scalar, LaunchContext* context) {
  if (type == DataTypeUtils::fromT<T>()) return NDArrayFactory::create(scalar, context);

  // Avoid `new NDArray(type, context)` + `p(0, scalar)`: the scalar NDArray
  // constructor invokes `setToZeroBuffers()` (marking device/special current on
  // GPU backends), which then forces `p(0, scalar)`'s `preparePrimaryUse(..., true)`
  // to run a full D2H copy + stream synchronize just to overwrite all bytes of a
  // brand-new scalar. Allocate a 1-element primary buffer directly like create(T).
  if (!DataTypeUtils::isS(type) && DataTypeUtils::sizeOfElement(type) > 0) {
    LaunchContext* ctx = context != nullptr ? context : LaunchContext::defaultContext();
    DataBuffer* buffer = new DataBuffer(DataTypeUtils::sizeOfElement(type), type, ctx->getWorkspace(), true);
    auto shapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(type);
    NDArray* res = wrapOwned(buffer, shapeInfo, ctx);
    res->tickWriteHost();
    res->p(0, scalar);
    return res;
  }

  NDArray *res = new NDArray(type, context);
  res->tickWriteHost();
  res->p(0, scalar);
  res->syncToDevice();

  return res;
}

#define TMPL_INSTANTIATE_CREATE_D(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create<GET_SECOND(TYPE)>(DataType type, const GET_SECOND(TYPE) scalar, sd::LaunchContext* context); \
))

ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_CREATE_D)

#undef TMPL_INSTANTIATE_CREATE_D

template <typename T>
NDArray* NDArrayFactory::create(const T scalar, LaunchContext* context) {
  DataBuffer *  buffer =
      new DataBuffer(1 * sizeof(T), DataTypeUtils::fromT<T>(), context->getWorkspace(), true);

  auto shapeInfo = ConstantShapeHelper::getInstance().scalarShapeInfo(DataTypeUtils::fromT<T>());
  NDArray *res = wrapOwned(buffer, shapeInfo, context);
  res->bufferAsT<T>()[0] = scalar;

  res->tickWriteHost();
  res->syncToDevice();

  return res;
}

#define TMPL_INSTANTIATE_CREATE_E(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create<GET_SECOND(TYPE)>(const GET_SECOND(TYPE) scalar, sd::LaunchContext* context); \
))
ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_CREATE_E)
#undef TMPL_INSTANTIATE_CREATE_E

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::create_(const char order, const std::vector<LongType>& shape, const std::vector<T>& data,
                                 LaunchContext* context) {
  return NDArrayFactory::create<T>(order, shape, data, context);
}

#define TMPL_INSTANTIATE_CREATE_F(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create_<GET_SECOND(TYPE)>(const char order, const std::vector<sd::LongType>& shape, \
                                                        const std::vector<GET_SECOND(TYPE)>& data, sd::LaunchContext* context); \
))

ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_CREATE_F)


#undef TMPL_INSTANTIATE_CREATE_F

////////////////////////////////////////////////////////////////////////
template <>
SD_LIB_EXPORT NDArray* NDArrayFactory::valueOf(std::vector<LongType>& shape, NDArray* value, const char order,
                                               LaunchContext* context) {
  auto result = create_(order, shape, value->dataType(), context);
  result->assign(value);
  return result;
}

template <>
SD_LIB_EXPORT NDArray* NDArrayFactory::valueOf(std::vector<LongType>& shape, NDArray& value, const char order,
                                               LaunchContext* context) {
  auto result = create_(order, shape, value.dataType(), context);
  result->assign(&value);
  return result;
}

template <typename T>
NDArray* NDArrayFactory::valueOf(std::vector<LongType>& shape,  T value, const char order,
                                 LaunchContext* context) {
  auto result = create_(order, shape, DataTypeUtils::fromT<T>());
  result->assign(value);
  return result;
}

// Replace TMPL_INSTANTIATE_VALUEOF
#define TMPL_INSTANTIATE_VALUEOF(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* \
    NDArrayFactory::valueOf<GET_SECOND(TYPE)>(std::vector<sd::LongType>& shape,  GET_SECOND(TYPE) value, \
                                                        const char order, sd::LaunchContext* context); \
))

ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_VALUEOF)


#undef TMPL_INSTANTIATE_VALUEOF

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::linspace(const T from, const T to, const LongType numElements) {
  NDArray* result = NDArrayFactory::vector<T>(numElements);

  // Delegate to NDArray::linspace which batches writes and syncs once.
  // DO NOT use p<T>() per element — each call triggers syncToDevice()
  // copying the ENTIRE buffer, causing O(n^2) data transfer.
  if (numElements <= 1) {
    double startVal = static_cast<double>(from);
    result->linspace(startVal, 0.0);
  } else {
    double startVal = static_cast<double>(from);
    double stepVal = static_cast<double>(to - from) / static_cast<double>(numElements - 1);
    result->linspace(startVal, stepVal);
  }

  return result;
}

#define TMPL_INSTANTIATE_LINSPACE(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::linspace<GET_SECOND(TYPE)>(const GET_SECOND(TYPE) from, const GET_SECOND(TYPE) to, \
                                                         const sd::LongType numElements); \
))
ITERATE_LIST((SD_NUMERIC_TYPES), TMPL_INSTANTIATE_LINSPACE)



#undef TMPL_INSTANTIATE_LINSPACE
////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::vector(LongType length,  T value, LaunchContext* context) {
  DataBuffer *  buffer =
      new DataBuffer(length * sizeof(T), DataTypeUtils::fromT<T>(), context->getWorkspace(), true);
  auto desc = ShapeBuilders::createVectorShapeInfo(DataTypeUtils::fromT<T>(),length);
  auto constDesc = ConstantShapeHelper::getInstance().bufferForShapeInfo(desc);
  delete[] desc;
  auto recast = const_cast<LongType*>(constDesc->primary());
  auto res = wrapOwned(buffer, recast, context);
  if (value == (T)0.0f)
    res->nullify();
  else
    res->assign(value);

  return res;
}

#define TMPL_INSTANTIATE_VECTOR(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::vector<GET_SECOND(TYPE)>(sd::LongType length, const GET_SECOND(TYPE) startingValue, \
                                                       sd::LaunchContext* context); \
))

ITERATE_LIST((SD_COMMON_TYPES), TMPL_INSTANTIATE_VECTOR)




////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray *NDArrayFactory::create(const char order, const std::vector<LongType>& shape, LaunchContext* context) {
  return create(order, shape, DataTypeUtils::fromT<T>(), context);
}
BUILD_SINGLE_TEMPLATE(NDArray *NDArrayFactory::create,
                      (const char order, const std::vector<sd::LongType>& shape, sd::LaunchContext* context),
                      SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::create(const char order, const std::vector<LongType>& shape, DataType dtype,
                               LaunchContext* context) {
  if ((int)shape.size() > SD_MAX_RANK)
    THROW_EXCEPTION("NDArrayFactory::create: rank of NDArray can't exceed 32");


  auto shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dtype, order, shape);

  DataBuffer *  buffer = new DataBuffer(
      shape::length(shapeInfo) * DataTypeUtils::sizeOfElement(dtype), dtype, context->getWorkspace());

  NDArray *result = wrapOwned(buffer, shapeInfo, context);
  result->nullify();

  return result;
}

NDArray* NDArrayFactory::create_(DataType dtype, LaunchContext* context) {
  auto result = create(dtype, context);
  return result;
}

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray *NDArrayFactory::create(const std::vector<T>& values, LaunchContext* context) {
  DataBuffer *  buffer =
      new DataBuffer(values.size() * sizeof(T), DataTypeUtils::fromT<T>(), context->getWorkspace(), true);

  auto shapeInfo = ConstantShapeHelper::getInstance().vectorShapeInfo(values.size(), DataTypeUtils::fromT<T>());
  NDArray *res = wrapOwned(buffer, shapeInfo, context);
  memcpyFromVector<T>(res->buffer(), values);

  res->tickWriteHost();
  res->syncToDevice();

  return res;
}

#define TMPL_INSTANTIATE_CREATE_G(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray* NDArrayFactory::create<GET_SECOND(TYPE)>(const std::vector<GET_SECOND(TYPE)>& values, sd::LaunchContext* context); \
))

ITERATE_LIST((SD_NUMERIC_TYPES), TMPL_INSTANTIATE_CREATE_G)


////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray* NDArrayFactory::empty_(LaunchContext* context) {
  auto shapeInfo = ShapeBuilders::createScalarShapeInfo(DataTypeUtils::fromT<T>(), context->getWorkspace());
  ArrayOptions::setPropertyBit(shapeInfo, ARRAY_EMPTY);
  auto result = new NDArray(nullptr, shapeInfo, context, false, 0);

  delete[] shapeInfo;

  return result;
}
BUILD_SINGLE_TEMPLATE(NDArray* NDArrayFactory::empty_, (sd::LaunchContext * context),
                      SD_COMMON_TYPES);

NDArray* NDArrayFactory::empty_(DataType dataType, LaunchContext* context) {
  if (context == nullptr) context = LaunchContext ::defaultContext();

  auto shapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, context->getWorkspace());
  ArrayOptions::setPropertyBit(shapeInfo, ARRAY_EMPTY);
  auto result = new NDArray(nullptr, shapeInfo, context, false, 0);

  delete[] shapeInfo;

  return result;
}

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray *NDArrayFactory::empty(LaunchContext* context) {
  return empty(DataTypeUtils::fromT<T>(), context);
}
BUILD_SINGLE_TEMPLATE(NDArray *NDArrayFactory::empty, (sd::LaunchContext * context),
                      SD_COMMON_TYPES);

////////////////////////////////////////////////////////////////////////
SD_LIB_EXPORT NDArray* NDArrayFactory::empty(DataType dataType, LaunchContext* context) {
  auto shapeInfo = ShapeBuilders::createScalarShapeInfo(dataType, context->getWorkspace());
  ArrayOptions::setPropertyBit(shapeInfo, ARRAY_EMPTY);
  NDArray *result= new NDArray(nullptr, shapeInfo, context, false, 0);

  delete[] shapeInfo;

  return result;
}

////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::valueOf(std::vector<LongType>& shape, NDArray& value, const char order,
                                 LaunchContext* context) {
  auto res = create_(order, shape, value.dataType(), context);
  res->assign(&value);
  return res;
}

////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::create_(const char order, std::vector<LongType>& shape, DataType dataType,
                                 LaunchContext* context) {
  return new NDArray(order, shape, dataType, context);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
NDArray *NDArrayFactory::create(T* buffer, const char order, const std::initializer_list<LongType>& shape,
                               LaunchContext* context) {
  if ((int)shape.size() > SD_MAX_RANK)
    THROW_EXCEPTION("NDArrayFactory::create: Rank of NDArray can't exceed 32");

  std::vector<LongType> shp(shape);
  auto shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataTypeUtils::fromT<T>(), order, shp);

  DataBuffer *  pBuffer = new DataBuffer(
      buffer, shape::length(shapeInfo) * sizeof(T), DataTypeUtils::fromT<T>(), false, context->getWorkspace());

  // The array owns the DataBuffer object, which borrows the caller's memory (isOwner false).
  NDArray *result = wrapOwned(pBuffer, shapeInfo, context);
  return result;
}

// Replace TMPL_INSTANTIATE_CREATE_H
#define TMPL_INSTANTIATE_CREATE_H(TYPE) \
EVAL(SD_IF_SINGLE_ALIAS_COMPILED_DECL( \
    GET_FIRST(TYPE), \
    template SD_LIB_EXPORT NDArray *NDArrayFactory::create<GET_SECOND(TYPE)>(GET_SECOND(TYPE)* buffer, const char order, \
                                                      const std::initializer_list<sd::LongType>& shape,  \
                                                      sd::LaunchContext* context); \
))
ITERATE_LIST((SD_COMMON_TYPES),TMPL_INSTANTIATE_CREATE_H)




#if defined(HAS_UTF16)
/////////////////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(const char16_t* u16string, DataType dtype, LaunchContext* context) {
  return new NDArray(u16string, dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const char16_t* u16string, DataType dtype, LaunchContext* context) {
  return string_(std::u16string(u16string), dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const std::u16string& u16string, DataType dtype, LaunchContext* context) {
  auto res = new NDArray(u16string, dtype, context);
  return res;
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string(const std::u16string& u16string, DataType dtype, LaunchContext* context) {
  return new NDArray(u16string, dtype, context);
}
#endif
#if defined(HAS_UTF32)
#if defined(HAS_UTF32)
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(const char32_t* u32string, DataType dtype, LaunchContext* context) {
  return new NDArray(u32string, dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const char32_t* u32string, DataType dtype, LaunchContext* context) {
  return string_(std::u32string(u32string), dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const std::u32string& u32string, DataType dtype, LaunchContext* context) {
  auto res = new NDArray(u32string, dtype, context);
  return res;
}
/////////////////////////////////////////////////////////////////////////
NDArray * NDArrayFactory::string(const std::u32string& u32string, DataType dtype, LaunchContext* context) {
  return new NDArray(u32string, dtype, context);
}
#endif
#endif
#if defined(HAS_UTF8)
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(const char* str, DataType dtype, LaunchContext* context) {
  return new NDArray(str, dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const char* str, DataType dtype, LaunchContext* context) {
  return string_(std::string(str), dtype, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(const std::string& str, DataType dtype, LaunchContext* context) {
  auto res = new NDArray(str, dtype, context);
  return res;
}
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(const std::string& str, DataType dtype, LaunchContext* context) {
  return new NDArray(str, dtype, context);
}
#endif
#if defined(HAS_UTF8)
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<const char*>& strings,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, strings, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<const char*>& strings,
                                 DataType dataType, LaunchContext* context) {
  std::vector<std::string> vec(strings.size());
  int cnt = 0;
  for (auto s : strings) vec[cnt++] = std::string(s);

  return string_(shape, vec, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<std::string>& string,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, string, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<std::string>& string,
                                 DataType dataType, LaunchContext* context) {
  auto res = new NDArray(shape, string, dataType, context);
  return res;
}
#endif
#if defined(HAS_UTF16)
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape,
                               const std::initializer_list<const char16_t*>& strings, DataType dataType,
                               LaunchContext* context) {
  return new NDArray(shape, std::vector<const char16_t*>(strings), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<const char16_t*>& strings,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, strings, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string(std::vector<LongType>& shape,
                               const std::initializer_list<std::u16string>& string,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, std::vector<std::u16string>(string), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape,
                                 const std::initializer_list<const char16_t*>& strings, DataType dataType,
                                 LaunchContext* context) {
  return string_(shape, std::vector<const char16_t*>(strings), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<const char16_t*>& strings,
                                 DataType dataType, LaunchContext* context) {
  std::vector<std::u16string> vec(strings.size());
  int cnt = 0;
  for (auto s : strings) vec[cnt++] = std::u16string(s);

  return string_(shape, vec, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape,
                                 const std::initializer_list<std::u16string>& string, DataType dataType,
                                 LaunchContext* context) {
  return string_(shape, std::vector<std::u16string>(string), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<std::u16string>& string,
                                 DataType dataType, LaunchContext* context) {
  auto res = new NDArray(shape, string, dataType, context);
  return res;
}
/////////////////////////////////////////////////////////////////////////
NDArray * NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<std::u16string>& string,
                               DataType dtype, LaunchContext* context) {
  return new NDArray(shape, string, dtype, context);
}
#endif
#if defined(HAS_UTF32)
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape,
                               const std::initializer_list<const char32_t*>& strings, DataType dataType,
                               LaunchContext* context) {
  return new NDArray(shape, std::vector<const char32_t*>(strings), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray * NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<const char32_t*>& strings,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, strings, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray *NDArrayFactory::string(std::vector<LongType>& shape,
                               const std::initializer_list<std::u32string>& string,
                               DataType dataType, LaunchContext* context) {
  return new NDArray(shape, std::vector<std::u32string>(string), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape,
                                 const std::initializer_list<const char32_t*>& strings, DataType dataType,
                                 LaunchContext* context) {
  return string_(shape, std::vector<const char32_t*>(strings), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<const char32_t*>& strings,
                                 DataType dataType, LaunchContext* context) {
  std::vector<std::u32string> vec(strings.size());
  int cnt = 0;
  for (auto s : strings) vec[cnt++] = std::u32string(s);
  return string_(shape, vec, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape,
                                 const std::initializer_list<std::u32string>& string, DataType dataType,
                                 LaunchContext* context) {
  return string_(shape, std::vector<std::u32string>(string), dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray* NDArrayFactory::string_(std::vector<LongType>& shape, const std::vector<std::u32string>& string,
                                 DataType dataType, LaunchContext* context) {
  // Default constructor was deleted to prevent uninitialized NDArrays (nullptr _shapeInfo)
  return new NDArray(shape, string, dataType, context);
}
/////////////////////////////////////////////////////////////////////////
NDArray * NDArrayFactory::string(std::vector<LongType>& shape, const std::vector<std::u32string>& string,
                               DataType dtype, LaunchContext* context) {
  return new NDArray(shape, string, dtype, context);
}
#endif

namespace {
long getFileSize(const char *filename) {
  struct stat stat_buf;
  int rc = stat(filename, &stat_buf);
  return rc == 0 ? stat_buf.st_size : -1;
}
}

NDArray NDArrayFactory::fromNpyFile(const char* fileName) {
  auto size = getFileSize(fileName);
  if (size < 0) THROW_EXCEPTION("File doesn't exit");

  // Frees the file's bytes on every path out, the parse failures included.
  struct NumpyFileBytes {
    char* bytes;
    ~NumpyFileBytes() { releaseNumpy(bytes); }
  } file{reinterpret_cast<char*>(numpyFromFile(std::string(fileName)))};
  auto pNPY = file.bytes;

  // The header and body are checked against the file size: the parse reads them in place.
  if (size < 10 || 10 + ((static_cast<unsigned char>(pNPY[8]) | (static_cast<unsigned char>(pNPY[9]) << 8))) > size)
    THROW_EXCEPTION("fromNpyFile: the file is too short for its npy header");
  auto nBuffer =
      reinterpret_cast<void*>(dataPointForNumpy(pNPY));
  // shapeBufferForNumpy reports a header it cannot parse through the error context and returns null.
  auto shape =
      reinterpret_cast<LongType*>(shapeBufferForNumpy(pNPY));
  if (shape == nullptr) {
    std::string message = std::string("fromNpyFile: ") + lastErrorMessage();
    THROW_EXCEPTION(message.c_str());
  }

  auto length = shape::length(shape);
  int8_t* buffer = nullptr;
  memory::Workspace* workspace = nullptr;
  auto byteLen = length * DataTypeUtils::sizeOfElement(ArrayOptions::dataType(shape));
  if ((reinterpret_cast<char*>(nBuffer) - pNPY) + byteLen > size)
    THROW_EXCEPTION("fromNpyFile: the file is too short for its npy body");

  ALLOCATE(buffer, workspace, byteLen, int8_t);
  memcpy(buffer, nBuffer, byteLen);

  return NDArray(buffer, shape, LaunchContext::defaultContext(), true, 0);
}
}  // namespace sd
