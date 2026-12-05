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

#include <exceptions/ErrorContextProbeGuard.h>
#include <execution/LaunchContext.h>

namespace sd {

ErrorContextProbeGuard::ErrorContextProbeGuard() {
  try {
    _ref = LaunchContext::currentErrorReference();
  } catch (...) {
    _ref = nullptr;
  }
  if (_ref == nullptr) return;
  _code = _ref->errorCode();
  if (_code != 0) {
    // errorMessage() assumes its caller is consuming the error and
    // nullifies _errorCode as a side effect (ErrorReference.cpp) -- put
    // the snapshotted code straight back so taking this snapshot is
    // itself invisible to anything observing the live state.
    _message = _ref->errorMessage();
    _ref->setErrorCode(_code);
  }
}

ErrorContextProbeGuard::~ErrorContextProbeGuard() {
  if (_ref == nullptr) return;
  _ref->setErrorCode(_code);
  if (_code != 0) _ref->setErrorMessage(_message);
}

}  // namespace sd
