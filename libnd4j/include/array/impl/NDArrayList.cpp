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
// @author raver119@gmail.com
//

#include <array/NDArrayList.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/stack.h>

#include <algorithm>
#include <iterator>
#include <limits>
#if NOT_EXCLUDED(OP_stack)
namespace sd {
NDArrayList::NDArrayList(int height, bool expandable) {
  _expandable = expandable;
  _elements.store(0);
  _counter.store(0);
  _id.first = 0;
  _id.second = 0;
  _height = height;
   sd_debug("\nCreating NDArrayList\n","");
}

NDArrayList::~NDArrayList() {
  sd_debug("\nDeleting NDArrayList: [%i]\n", _chunks.size());
  for (auto const& v : _chunks) delete v.second;

  _chunks.clear();
}

NDArray* NDArrayList::read(int idx) { return readRaw(idx)->dup(); }  // dup() already returns NDArray*

sd::DataType NDArrayList::dataType() { return _dtype; }

NDArray* NDArrayList::readRaw(int idx) {
  if (_chunks.count(idx) < 1) {
    sd_debug("Non-existent chunk requested: [%i]\n", idx);
    THROW_EXCEPTION("Bad index");
  }

  return _chunks[idx];
}


NDArray* NDArrayList::remove(int idx) {
  if(!isWritten(idx)) {
    sd_debug("Non-existent chunk requested: [%i]\n", idx);
    THROW_EXCEPTION("Bad index");
  }

  // Capture the removed chunk's value BEFORE freeing it: the previous body called
  // readRaw(idx)->dup() after delete _chunks[idx], dup()'ing an already-freed pointer.
  NDArray *removed = _chunks[idx];
  NDArray *result = removed->dup();
  _chunks.erase(idx);
  delete removed;
  _elements--;

  // Shift every later chunk's key down by one, matching Java List.remove(int)'s
  // shift-left semantics (see TensorArrayRemove's doc comment in
  // org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRemove): forward element j
  // of the post-removal list is pre-removal element j for j < idx, and pre-removal
  // element j+1 for j >= idx. _chunks is a sparse index->chunk map (not a dense
  // vector), so the shift is done key-by-key; collecting keys first (rather than
  // mutating while iterating _chunks) and shifting in ascending order means each
  // target key (key-1) has already been vacated by the previous iteration.
  std::vector<int> laterKeys;
  for (auto const &kv : _chunks) {
    if (kv.first > idx) laterKeys.push_back(kv.first);
  }
  std::sort(laterKeys.begin(), laterKeys.end());
  for (int key : laterKeys) {
    NDArray *arr = _chunks[key];
    _chunks.erase(key);
    _chunks[key - 1] = arr;
  }

  return result;
}


void NDArrayList::setDataType(sd::DataType dtype) {
  if (dtype == DataType::UNKNOWN || dtype == DataType::ANY || dtype == DataType::INHERIT)
    THROW_EXCEPTION("NDArrayList::setDataType: the element dtype must be a concrete data type");
  if (!_chunks.empty() && dtype != _dtype)
    THROW_EXCEPTION("NDArrayList::setDataType: the list already stores elements of a different dtype");
  _dtype = dtype;
}

sd::Status NDArrayList::write(int idx, NDArray* array) {
  // Validate before touching any state: a rejected element must leave the list as it
  // was (the previous body bumped _elements / freed the replaced chunk first, leaving a
  // dangling chunk or a phantom count behind a failed write). The element is owned
  // here either way, so a rejected one is freed rather than leaked by every caller.
  const char* rejection = nullptr;
  if (_dtype != DataType::UNKNOWN && array->dataType() != _dtype) {
    rejection = "NDArrayList: element dtype differs from the list's element dtype";
  } else if (!_shape.empty()) {
    // reference shape is [1, inner...] after a first write, or the full source shape
    // when split_list inferred it; only the inner dimensions are checked.
    if (static_cast<size_t>(array->rankOf()) == _shape.size()) {
      for (size_t e = 1; e < _shape.size() && rejection == nullptr; e++)
        if (_shape[e] != array->sizeAt(e)) rejection = "NDArrayList: all arrays must have same size along inner dimensions";
    } else if (static_cast<size_t>(array->rankOf()) == _shape.size() - 1) {
      // _shape is [1, elem_dim0, elem_dim1, ...] from a first write; element dim 0 may vary across
      // elements (e.g. TensorArraySplit chunks and their backward gradients before stack_list/concat),
      // while trailing inner dimensions (e >= 2, i.e. array->sizeAt(1..)) must match.
      for (size_t e = 2; e < _shape.size() && rejection == nullptr; e++)
        if (_shape[e] != array->sizeAt(e - 1)) rejection = "NDArrayList: all arrays must have same size along inner dimensions";
    } else {
      rejection = "NDArrayList: all arrays must have same size along inner dimensions";
    }
  }
  if (rejection != nullptr) {
    const std::string message = std::string(rejection) + " (index " + std::to_string(idx) + ", list dtype " +
                                DataTypeUtils::asString(_dtype) + ", element dtype " +
                                DataTypeUtils::asString(array->dataType()) + ", element shape " +
                                ShapeUtils::shapeAsString(array) + ")";
    delete array;
    return Logger::logStatusMsg(Status::BAD_INPUT, message.c_str());
  }

  if (_dtype == DataType::UNKNOWN) _dtype = array->dataType();
  if (_shape.empty()) {
    // reference shape on first write: a leading 1, then the element's own shape
    _shape.emplace_back(1);
    for (int e = 0; e < array->rankOf(); e++) _shape.emplace_back(array->sizeAt(e));
  }

  if (_chunks.count(idx) == 0)
    _elements++;
  else
    delete _chunks[idx];

  // storing reference
  _chunks[idx] = array;

  return Status::OK;
}

std::vector<sd::LongType>& NDArrayList::shape() { return _shape; }

int NDArrayList::counter() { return _counter++; }

sd::Status NDArrayList::unstack(NDArray* array, LongType axis) {
  _axis = axis;
  std::vector<sd::LongType> args({axis});
  auto newAxis = ShapeUtils::evalDimsToExclude(array->rankOf(),1, args.data());
  auto result = array->allTensorsAlongDimension(*newAxis);
  delete newAxis;
  for (sd::LongType e = 0; e < result.size(); e++) {
    auto chunk = result.at(e);
    // write() owns the dup, also when it rejects it
    sd::Status status = write(e, chunk->dup(array->ordering()));
    if (status != Status::OK) return status;
  }
  return Status::OK;
}

NDArray* NDArrayList::stack() {
  int numElements = _elements.load();
  if(numElements < 1) {
    // An empty list stacks to an empty array of its element dtype. A list that was
    // neither declared (setDataType) nor written has no element dtype to give it.
    if (_dtype == DataType::UNKNOWN)
      THROW_EXCEPTION("NDArrayList::stack: an empty list with no declared element dtype has no dtype to stack to");
    return NDArrayFactory::empty_(_dtype, _context);
  }
  std::vector<NDArray*> inputs(numElements);
  for (int e = 0; e < numElements; e++) {
    if(!_chunks[e]->isEmpty())
      _chunks[e]->syncToDevice();
    inputs[e] = _chunks[e];
  }

  if(inputs[0] == nullptr) {
    THROW_EXCEPTION("First input element was a null ptr!");
  }

  auto inShapeInfo = inputs[0]->shapeInfo();
  int rank = shape::rank(inShapeInfo);
  NDArray* array = nullptr;

  if (shape::isEmptyConst(inShapeInfo)) {
    switch (rank) {
      case 0: {
        if (numElements == 1) {
          std::vector<sd::LongType> shape = {0};
          array = new NDArray(inputs[0]->ordering(), shape, ArrayOptions::dataType(inShapeInfo), inputs[0]->getContext());
        } else {
          std::vector<sd::LongType> shape =  {(sd::LongType)numElements, 0};
          array = new NDArray('c', shape, ArrayOptions::dataType(inShapeInfo),
                              inputs[0]->getContext());
        }
      }
    }
  } else {

    std::vector<sd::LongType> outShape(inShapeInfo + 1, inShapeInfo + 1 + rank);
    outShape.insert(outShape.begin(), (sd::LongType)numElements);
    array =
        new NDArray(shape::order(inShapeInfo), outShape, ArrayOptions::dataType(inShapeInfo), inputs[0]->getContext());
  }

  ops::helpers::stack(inputs[0]->getContext(), inputs, *array, 0);

  return array;
}

std::pair<int, int>& NDArrayList::id() { return _id; }

std::string& NDArrayList::name() { return _name; }

sd::LaunchContext* NDArrayList::context() { return _context; }

int NDArrayList::elements() { return _elements.load(); }

int NDArrayList::height() {
  return (int)_chunks.size();
}

int NDArrayList::denseLength() {
  int maxIdx = -1;
  for (auto const& kv : _chunks) {
    if (kv.first > maxIdx) maxIdx = kv.first;
  }
  return maxIdx + 1;
}

bool NDArrayList::isWritten(int index) {
  if (_chunks.count(index) > 0)
    return true;
  else
    return false;
}

NDArray* NDArrayList::pick(std::initializer_list<LongType> indices) {
  std::vector<LongType> idcs(indices);
  return pick(idcs);
}

NDArray* NDArrayList::pick(std::vector<LongType>& indices) {
  // Same rule as read/readRaw: every index must name a written chunk. Validate
  // before allocating so a bad index neither leaks the result nor lets
  // operator[] default-insert a null chunk.
  if (indices.empty()) THROW_EXCEPTION("NDArrayList::pick requires at least one index");
  for (auto v : indices) {
    if (v < 0 || v > std::numeric_limits<int>::max() || !isWritten(static_cast<int>(v))) {
      sd_debug("Non-existent chunk requested: [%lld]\n", (long long)v);
      THROW_EXCEPTION("Bad index");
    }
  }

  std::vector<sd::LongType> shape(_shape);

  shape[_axis] = indices.size();
  // do we have to enforce C order here?
  auto array = new NDArray('c', shape, readRaw(static_cast<int>(indices[0]))->dataType(), _context);
  const sd::LongType *axis2 = const_cast<sd::LongType *>(&_axis);
  std::vector<sd::LongType> *axis = ShapeUtils::evalDimsToExclude(shape.size(),1, axis2);
  auto tads = array->allTensorsAlongDimension(*axis);
  int indicesSize = indices.size();

  if (tads.size() != indicesSize) {
    delete axis;
    delete array;
    THROW_EXCEPTION("Number of TADs should match number of indices");
  }

  for (int e = 0; e < indicesSize; e++) tads.at(e)->assign(readRaw(static_cast<int>(indices[e])));

  delete axis;
  return array;
}

NDArrayList* NDArrayList::clone() {
  auto list = new NDArrayList(_height, _expandable);
  // Every field that describes the list's contents travels with the copy:
  // pick/stack/write read the reference shape and dtype, so a clone without
  // them indexed an empty _shape (pick's shape[_axis] write).
  list->_context = _context;
  list->_dtype = _dtype;
  list->_shape = _shape;
  list->_axis = _axis;
  list->_id.first = _id.first;
  list->_id.second = _id.second;
  list->_name = _name;
  list->_elements.store(_elements.load());
  list->_counter.store(_counter.load());

  for (auto const& v : _chunks) {
    list->_chunks[v.first] = v.second->dup();  // dup() already returns NDArray*
  }

  return list;
}

bool NDArrayList::equals(NDArrayList& other) {
  if (_axis != other._axis) return false;

  if (_chunks.size() != other._chunks.size()) return false;

  for (auto const& v : _chunks) {
    if (other._chunks.count(v.first) == 0) return false;

    auto arrThis = _chunks[v.first];
    auto arrThat = other._chunks[v.first];

    if (!arrThis->equalsTo(arrThat)) return false;
  }

  return true;
}
}  // namespace sd
#endif