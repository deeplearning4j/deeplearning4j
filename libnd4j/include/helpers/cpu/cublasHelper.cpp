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
#include "../cublasHelper.h"

namespace sd {
static void* handle_() { return nullptr; }

static void destroyHandle_(void* handle) {}

CublasHelper::CublasHelper() {
  auto numDevices = 1;
  _cache.resize(numDevices);
  _solvers.resize(numDevices);
  _cudnn.resize(numDevices);
  _sparse.resize(numDevices, nullptr);
  for (int e = 0; e < numDevices; e++) {
    _cache[e] = handle_();
    _solvers[e] = handle_();
    _cudnn[e] = nullptr;
    _sparse[e] = nullptr;
  }
}

CublasHelper::~CublasHelper() {}

CublasHelper& CublasHelper::getInstance() {
  static CublasHelper instance;
  return instance;
}

void* CublasHelper::handle() { return nullptr; }

void* CublasHelper::ltHandle() { return nullptr; }

void* CublasHelper::handle(int deviceId) { return nullptr; }

void* CublasHelper::existingHandle() { return nullptr; }

void* CublasHelper::ltHandle(int deviceId) { return nullptr; }

void* CublasHelper::solver() { return nullptr; }

void* CublasHelper::cudnn() { return nullptr; }

void* CublasHelper::sparseHandle() { return nullptr; }

void* CublasHelper::sparseHandle(int deviceId) { return nullptr; }
}  // namespace sd
