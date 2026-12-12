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

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <ops/declarable/helpers/print_variable.h>

namespace sd {
namespace ops {
namespace helpers {

void print_special(LaunchContext& /*ctx*/, NDArray& array, const std::string& message) {
  array.syncToHost();
  array.printIndexedBuffer(message.c_str());
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
