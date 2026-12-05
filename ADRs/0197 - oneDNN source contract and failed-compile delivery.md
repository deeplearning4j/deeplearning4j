# ADR 0197: oneDNN source contract and failed-compile delivery

## Status

Proposed (2026-11-26). Coordinator ruling ef3d80a3 (P2): patch the pinned oneDNN rather than bump it, since no
release fixes it.

## Context

libnd4j builds oneDNN 3.8.1 from its release archive (`cmake/Dependencies.cmake`, `onednn_external`). In
`src/common/cache_utils.hpp`, `cache_t::get_or_create` (:73-111) publishes the creator's promise through `get_or_add`
before `create()` runs. When `create()` throws (a `dnnl::error` from a C++ `primitive_desc` that a Graph backend
compile builds), the promise is destroyed unfulfilled. Every waiter, and every later compile of the same partition
key, then reads `std::future_error` "Broken promise" instead of the library's error. The poisoned entry stays in the
cache, and `remove_if_invalidated` would itself throw from `value.get()`. The k9 witness showed this on onednn_graph
strided cells. Upstream main has the same code (`cache_utils.hpp` get_or_create :74-111), and neither
`graph/interface/partition.cpp` compile nor `dnnl_partition_impl.cpp` compile catches the exception.

## Decision

- `cmake/patch_onednn.cmake` is the `PATCH_COMMAND` of `onednn_external`. It follows `patch_openvino.cmake`'s
  conventions:
  - a digest re-check;
  - a pinned-version check;
  - an integrity-checked baseline;
  - external-edit refusal;
  - fail-closed unknown or ambiguous anchors;
  - publish only after every anchor validates.
- The patch gives a `create()` that throws a delivery path: `set_exception(std::current_exception())`, then the
  entry is dropped, then the original exception is rethrown. `remove_if_invalidated` treats an exception-holding future
  as invalidated. Every waiter gets the original error, and a recompile of the key runs `create()` again.
- The script's SHA256 is part of the oneDNN dependency-cache key (`source-patch=<digest>`). An artifact built
  without the patch is never reused.
- Witness: `OneDnnGraphCompileFailureDeliveryTest`, over the inventory report's
  `ONEDNN_GRAPH_COMPILE_FAILURE` lines. One failing Select is compiled twice under one key, and a valid Select under
  another key.

## Consequences

- A oneDNN version bump must re-validate every anchor. The script fails the build until it does.
- The patch changes a widely included header, so the first build after it rebuilds oneDNN.
