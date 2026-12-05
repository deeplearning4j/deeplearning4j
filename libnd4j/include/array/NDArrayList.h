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
// This class describes collection of NDArrays
//
// @author raver119!gmail.com
//

#ifndef NDARRAY_LIST_H
#define NDARRAY_LIST_H
#include <array/NDArray.h>
#include <memory/Workspace.h>
#include <system/common.h>

#include <atomic>
#include <string>
#include <unordered_map>

namespace sd {
class SD_LIB_EXPORT NDArrayList {
 private:
  // workspace where chunks belong to
  // sd::memory::Workspace* _workspace = nullptr;
  sd::LaunchContext *_context = sd::LaunchContext ::defaultContext();

  // numeric and symbolic ids of this list
  std::pair<int, int> _id;
  std::string _name;

  // element dtype: declared by setDataType() (create_list's D_ARG(0)), otherwise
  // adopted from the first write. UNKNOWN means neither has happened yet.
  sd::DataType _dtype = sd::DataType::UNKNOWN;

  // stored chunks
  SD_MAP_IMPL<int, sd::NDArray *> _chunks;

  // just a counter, for stored elements
  std::atomic<int> _elements;
  std::atomic<int> _counter;

  // reference shape
  std::vector<sd::LongType> _shape;

  // unstack axis
  sd::LongType _axis = 0;

  //
  bool _expandable = false;

  // maximum number of elements
  int _height = 0;

 public:
  NDArrayList(int height, bool expandable = false);
  ~NDArrayList();

  sd::DataType dataType();

  // Declares the element dtype before anything is written (TF TensorArrayV3's
  // dtype attr, Java TensorArray's D_ARG(0)). Every later write must match it.
  // Throws for a non-concrete dtype or one that disagrees with stored elements.
  void setDataType(sd::DataType dtype);

  NDArray *remove(int idx);
  NDArray *read(int idx);
  NDArray *readRaw(int idx);
  // Takes ownership of array, also when it is rejected (then it is freed). Rejects
  // an element whose dtype differs from the list's, or whose inner dimensions
  // differ from the reference shape; a rejected write leaves the list unchanged.
  sd::Status write(int idx, NDArray *array);

  NDArray *pick(std::initializer_list<LongType> indices);
  NDArray *pick(std::vector<LongType> &indices);
  bool isWritten(int index);

  std::vector<sd::LongType> &shape();

  NDArray *stack();
  // Writes every TAD of array along axis; returns the first rejected write's status.
  sd::Status unstack(NDArray *array, LongType axis);

  std::pair<int, int> &id();
  std::string &name();
  // sd::memory::Workspace* workspace();
  sd::LaunchContext *context();
  NDArrayList *clone();

  bool equals(NDArrayList &other);

  int elements();
  int height();

  // Dense length: one past the highest written index, or 0 if nothing has been
  // written (e.g. 6 after writes at indices 0, 2, 5). Matches java.util.ArrayList#size()
  // as TensorArrayWrite's Java emulation uses it (null-padded up to the written index) --
  // and therefore TF TensorArraySizeV3 -- which height()/elements() (the sparse count of
  // chunks actually written, e.g. 3 for the same writes) does not.
  int denseLength();

  int counter();
};
}  // namespace sd

#endif
