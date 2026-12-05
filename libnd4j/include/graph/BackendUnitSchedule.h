/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_GRAPH_BACKENDUNITSCHEDULE_H
#define LIBND4J_GRAPH_BACKENDUNITSCHEDULE_H

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace graph {

// One unit a backend runs for a segment: a vendor partition, subgraph,
// compiled kernel or native step. A vendor that fuses across slots produces
// units whose slot spans overlap, so slot order alone is not a dependency
// order: a fused unit spanning slots [0-1] can read a tensor that a unit over
// slot 1 alone produces.
struct ScheduledUnit {
  int minSlot = 0;
  int maxSlot = 0;
  std::vector<size_t> consumes;  // tensor ids the unit reads
  std::vector<size_t> produces;  // tensor ids the unit writes
};

// Orders `units` so each one follows the producer of every tensor it reads,
// and follows every unit whose slots all precede its own: two slots can share
// an output buffer (the shape pre-pass's in-place alias) with no tensor edge
// between them. Ready units run in (minSlot, index) order. Fills `order` with
// unit indices and returns "", or returns why no order exists.
inline std::string scheduleUnits(const std::vector<ScheduledUnit>& units, std::vector<int>& order) {
  const size_t n = units.size();
  order.clear();
  std::unordered_map<size_t, size_t> producer;
  for (size_t u = 0; u < n; ++u)
    for (size_t id : units[u].produces) {
      const auto placed = producer.emplace(id, u);
      if (!placed.second && placed.first->second != u)
        return "tensor " + std::to_string(id) + " is written by units " + std::to_string(placed.first->second) +
               " and " + std::to_string(u);
    }

  std::vector<std::vector<char>> before(n, std::vector<char>(n, 0));
  for (size_t u = 0; u < n; ++u) {
    for (size_t id : units[u].consumes) {
      const auto it = producer.find(id);
      if (it != producer.end() && it->second != u) before[it->second][u] = 1;
    }
    for (size_t v = 0; v < n; ++v)
      if (v != u && units[v].maxSlot < units[u].minSlot) before[v][u] = 1;
  }

  std::vector<int> pending(n, 0);
  for (size_t v = 0; v < n; ++v)
    for (size_t u = 0; u < n; ++u) pending[u] += before[v][u];

  std::vector<char> done(n, 0);
  order.reserve(n);
  for (size_t step = 0; step < n; ++step) {
    size_t next = n;
    for (size_t u = 0; u < n; ++u) {
      if (done[u] || pending[u] != 0) continue;
      if (next == n || units[u].minSlot < units[next].minSlot) next = u;
    }
    if (next == n) {
      order.clear();
      return "units over overlapping slot spans depend on each other in a cycle";
    }
    done[next] = 1;
    order.push_back(static_cast<int>(next));
    for (size_t u = 0; u < n; ++u)
      if (before[next][u]) --pending[u];
  }
  return "";
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_BACKENDUNITSCHEDULE_H
