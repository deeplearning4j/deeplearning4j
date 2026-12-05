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

#ifndef LIBND4J_KERNELSPEC_ONEDNNNUMERICS_H
#define LIBND4J_KERNELSPEC_ONEDNNNUMERICS_H

#include <config.h>

#if HAVE_ONEDNN

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>

namespace sd {
namespace kernelspec {

// oneDNN's ONE numerics configuration (ADR-0184 decision 5: a translation sets every numeric knob its vendor
// exposes). Both oneDNN lanes build their vendor objects through this header: the eager primitive helpers
// (platform/mkldnn) take every primitive_attr from oneDnnStrictAttr() / oneDnnConfigureStrictAttr(), and the oneDNN
// Graph lane (graph/cpu/OneDnnGraph*) takes every dnnl::graph::graph from oneDnnStrictGraph(). A primitive_desc or a
// graph built any other way inherits the process-global defaults below and is a defect.
//
// The knobs oneDNN 3.8.1 exposes, and the value this configuration gives each (dnnl.hpp / dnnl_common.hpp /
// dnnl_graph.hpp; doc/programming_model/attributes_*.md):
//   fpmath_mode        strict, apply_to_int = false. strict allows no implicit f32 -> bf16 / f16 / tf32
//                      down-conversion. A default-constructed primitive_attr and a one-argument
//                      dnnl::graph::graph do NOT start at strict: they take the process-global default
//                      (get_fpmath_mode(), which ONEDNN_DEFAULT_FPMATH_MODE or dnnl::set_default_fpmath_mode can set
//                      to bf16 / f16 / tf32 / any). Stating strict on every attr and graph makes the numerics
//                      independent of the process environment. apply_to_int = false keeps an integer primitive from
//                      adding the weight up-conversion that flag requests.
//   accumulation_mode  strict: an f32 accumulator for floating-point primitives (f64 for f64), s32 for integer
//                      primitives, never a src / dst-width partial sum. This is the library default, stated so a
//                      change of default cannot narrow a lane.
//   deterministic      true: the library dispatches only implementations that return the same bits on every run of
//                      the same primitive on one platform. oneDNN 3.8.1's CPU implementations never read the
//                      attribute (their reductions are run-to-run reproducible for a fixed team size); it is part
//                      of the primitive's cache key and verbose line, and the GPU engines dispatch on it.
// The Graph API exposes only fpmath_mode: dnnl::graph::graph(kind, fpmath_mode) and
// dnnl::graph::graph::set_fpmath_mode(mode, apply_to_int). It has no accumulation or deterministic setter, so the
// fpmath mode is the whole graph-side configuration.
//
// Left at the library default on purpose: rounding_mode (environment; the only other value, stochastic, is a
// non-deterministic conversion), and scales / zero points / post-ops / dropout, which carry operation semantics
// rather than numerics.
//
// oneDNN has no user opt-in to a reduced-precision math mode in this tree, so there is no relaxed variant of this
// configuration.

// Applies the configuration to `attr` in place: for an attr that already carries post-ops or other operation
// attributes. Idempotent.
void oneDnnConfigureStrictAttr(dnnl::primitive_attr& attr);

// A new primitive_attr holding exactly the configuration. Start every primitive's attr from this and add the
// operation's own post-ops or scales to it.
dnnl::primitive_attr oneDnnStrictAttr();

// A new graph on `kind` holding the configuration. The only way a dnnl::graph::graph is constructed in this tree,
// disposable probe graphs included: a graph's fpmath mode is inherited by every partition it returns.
dnnl::graph::graph oneDnnStrictGraph(dnnl::engine::kind kind);

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ONEDNN

#endif  // LIBND4J_KERNELSPEC_ONEDNNNUMERICS_H
