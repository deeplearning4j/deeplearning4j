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
// @author saudet
// @author raver119@gmail.com
//
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/lrn.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {
PLATFORM_IMPL(lrn, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() == 4, 0, "lrn: Input rank of 4 expected, but got %i instead", input->rankOf());

  double alpha = T_ARG(1);
  double beta = T_ARG(2);
  double bias = T_ARG(0);
  int depth = INT_ARG(0);

  dnnl_memory_desc_t empty;
  dnnl::memory::desc lrn_src_md(empty), lrn_dst_md(empty), user_src_md(empty), user_dst_md(empty);

  onednnUtils::getONEDNNMemoryDescLrn(input, nullptr, output, &lrn_src_md, nullptr, &lrn_dst_md, &user_src_md, nullptr,
                                      &user_dst_md, input->rankOf() - 1);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, local_size, alpha, beta, k)
  auto lrn_prim_desc = lrn_forward::primitive_desc(engine, prop_kind::forward_inference, algorithm::lrn_across_channels,
                                                    lrn_src_md, lrn_dst_md, (2 * depth + 1),
                                                    alpha * (2 * depth + 1), beta, bias);
  auto user_src_memory = dnnl::memory(user_src_md, engine, input->buffer());
  auto user_dst_memory = dnnl::memory(user_dst_md, engine, output->buffer());

  auto lrn_src_memory = user_src_memory;
  if (lrn_prim_desc.src_desc() != user_src_memory.get_desc()) {
    lrn_src_memory = dnnl::memory(lrn_prim_desc.src_desc(), engine);
    reorder(user_src_memory, lrn_src_memory).execute(stream, user_src_memory, lrn_src_memory);
  }

  auto lrn_dst_memory = user_dst_memory;
  if (lrn_prim_desc.dst_desc() != user_dst_memory.get_desc()) {
    lrn_dst_memory = dnnl::memory(lrn_prim_desc.dst_desc(), engine);
  }

  lrn_forward(lrn_prim_desc).execute(stream, {{DNNL_ARG_SRC, lrn_src_memory}, {DNNL_ARG_DST, lrn_dst_memory}});

  if (lrn_prim_desc.dst_desc() != user_dst_memory.get_desc()) {
    reorder(lrn_dst_memory, user_dst_memory).execute(stream, lrn_dst_memory, user_dst_memory);
  }

  stream.wait();

  return sd::Status::OK;
};

PLATFORM_CHECK(lrn, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // oneDNN lrn_across_channels takes one centred local_size = 2 * depth + 1; the asymmetric native window
  // (INT_ARG(1) depthAfter != INT_ARG(0) depthBefore, e.g. an even ONNX LRN size) stays on the native helper.
  // The primitive reads neighbouring channels after writing dst, so an output sharing storage with the input (lrn is
  // inplaceable, and views can overlap) stays on the native helper, which handles both the exact alias and overlap.
  Requirements req("ONEDNN LRN OP");
  req.expectTrue(makeInfoVariable(block.getIArguments()->size() <= 2 && helpers::lrnWindowIsSymmetric(block),
                                  "LRN_SYMMETRIC_WINDOW"),
                 "oneDNN LRN has no asymmetric window (depthAfter != depthBefore)") &&
      req.expectTrue(makeInfoVariable(!helpers::lrnSharesStorage(*output, *input), "LRN_OUTPUT_DISTINCT"),
                     "output does not share storage with input") &&
      req.expectTrue(sd::ONEDNNStream::isSupported({input, output}), ONEDNN_STREAM_NOT_SUPPORTED);
  req.logTheSuccess();
  return req;
}
}  // namespace platforms
}  // namespace ops
}  // namespace sd
