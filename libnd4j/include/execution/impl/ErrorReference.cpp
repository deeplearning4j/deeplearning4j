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

#include <execution/ErrorReference.h>
#include <cstring>

namespace sd {
namespace {
// Copies at most capacity-1 bytes of the message plus its terminator. strncpy zero-fills the
// entire remainder of the destination, so every success-path clear (setErrorMessage("") from
// updatePlanRuntimeIArgs and NativeDynamicShapePlan::execute) wrote the full 4 KB buffer per
// eager call; readers only ever see the NUL-terminated prefix.
void copyBoundedMessage(char* destination, size_t capacity, const char* message, size_t length) {
  const size_t count = length < capacity - 1 ? length : capacity - 1;
  if (count > 0) std::memcpy(destination, message, count);
  destination[count] = '\0';
}
}  // namespace

int ErrorReference::errorCode() { return _errorCode; }

const char* ErrorReference::errorMessage() {
  // since we're fetching error message - error code will be assumed consumed & nullified
  _errorCode = 0;
  return _errorMessage;
}

void ErrorReference::setErrorCode(int errorCode) { _errorCode = errorCode; }

void ErrorReference::setErrorMessage(std::string message) {
  // c_str() stops at the first NUL exactly as the strncpy this replaced did.
  copyBoundedMessage(_errorMessage, ERROR_MSG_SIZE, message.c_str(), std::strlen(message.c_str()));
}

void ErrorReference::setErrorMessage(const char* message) {
  copyBoundedMessage(_errorMessage, ERROR_MSG_SIZE, message, message == nullptr ? 0 : std::strlen(message));
}
}  // namespace sd
