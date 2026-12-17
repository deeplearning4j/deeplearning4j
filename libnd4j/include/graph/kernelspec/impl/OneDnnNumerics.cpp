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
#include <graph/kernelspec/OneDnnNumerics.h>

#if HAVE_ONEDNN

namespace sd {
namespace kernelspec {

namespace {

// The configuration, stated once (OneDnnNumerics.h): the eager attr setters and the graph constructor below both read
// these four values.
constexpr dnnl::fpmath_mode kFpmath = dnnl::fpmath_mode::strict;
constexpr bool kFpmathApplyToInt = false;
constexpr dnnl::accumulation_mode kAccumulation = dnnl::accumulation_mode::strict;
constexpr bool kDeterministic = true;

}  // namespace

void oneDnnConfigureStrictAttr(dnnl::primitive_attr& attr) {
  attr.set_fpmath_mode(kFpmath, kFpmathApplyToInt);
  attr.set_accumulation_mode(kAccumulation);
  attr.set_deterministic(kDeterministic);
}

dnnl::primitive_attr oneDnnStrictAttr() {
  dnnl::primitive_attr attr;
  oneDnnConfigureStrictAttr(attr);
  return attr;
}

dnnl::graph::graph oneDnnStrictGraph(dnnl::engine::kind kind) {
  // The two-argument constructor fixes the mode at construction; the graph constructors take no apply_to_int, so the
  // setter states it as well (a graph accepts it until finalize()).
  dnnl::graph::graph graph(kind, kFpmath);
  graph.set_fpmath_mode(kFpmath, kFpmathApplyToInt);
  return graph;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ONEDNN
