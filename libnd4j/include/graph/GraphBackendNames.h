/* ******************************************************************************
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

#ifndef SD_GRAPH_GRAPH_BACKEND_NAMES_H
#define SD_GRAPH_GRAPH_BACKEND_NAMES_H

// Deliberately NOT graph/NativeDynamicShapePlan.h: that header (and the
// GraphBackend singletons it reaches) is heavy and is pulled in by hundreds
// of DSP translation units. ADR-0167's RoutingPolicy registry (system/config/)
// needs only the compiled-in backend NAME strings to validate
// nd4j.dsp.opBackendPriority rules at set() time -- it never needs to resolve,
// rank or invoke a backend.
//
// There is exactly ONE list of the graph backends an artifact registers: the
// catalog table below, defined next to the code that turns it into a plan's
// candidate chain (NativeDynamicShapePlan_segments.cpp,
// NativeDynamicShapePlan::getGraphBackendCandidates()). Both the candidate
// chain and compiledInGraphBackendNames() are derived from that one table, so
// the name list used to validate a rule can never disagree with the set of
// backends a plan can actually resolve.

#include <string>
#include <vector>

namespace sd {
namespace graph {

class GraphBackend;

// One row of the graph-backend catalog.
struct GraphBackendCatalogEntry {
  // The GraphBackend::name() of the backend `instance` returns. Compared with
  // the live backend's own name() every time a plan builds its candidate chain
  // (a mismatch throws), so this string cannot drift from the backend class.
  const char* name;
  // The backend singleton. May construct it and run its availability
  // self-check, so name-only consumers must never call it.
  GraphBackend* (*instance)();
  // True when the backend is a candidate only if the plan's backend priority
  // names it (never an implicit tier of the default/AUTO chain).
  bool explicitPriorityOnly;
};

// The catalog for the artifact this translation unit was built for, in catalog
// order (the order the resolver sees as its stable tie-break). Built on demand:
// the rows are compile-time (`HAVE_*`/`SD_*`) selections, so the content never
// changes within a process, and an on-demand build keeps this header free of
// any static-initialization-order dependency.
std::vector<GraphBackendCatalogEntry> graphBackendCatalogEntries();

// Every GraphBackend::name() string in graphBackendCatalogEntries(), instance
// free: no backend is constructed, so this is safe to call while validating a
// rule string at Environment construction. A name here is "compiled into this
// artifact"; whether the backend is also AVAILABLE and RESOLVABLE for a plan's
// execution mode is decided per plan by getGraphBackendCandidates(), and a rule
// naming a backend that is not a candidate of the plan fails closed at
// admission naming exactly that.
std::vector<std::string> compiledInGraphBackendNames();

}  // namespace graph
}  // namespace sd

#endif  // SD_GRAPH_GRAPH_BACKEND_NAMES_H
