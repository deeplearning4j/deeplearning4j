# Type system developer reference: selective rendering and template instantiation

This file is detail for [ADR 0166](../../ADRs/0166%20-%20Type%20system.md). The ADR states the idea, the main decisions and how they are
implemented. This file holds the rules, contracts, named types, per-case decisions, implementation state
and open work, condensed on 2026-12-11 from the former ADRs listed below. Source code cites those ADRs by
number and anchor; a heading here carries the anchor text literally, and the
[index](README.md#legacy-anchor-index) lists every cited anchor. The originals are in git history:
`git show "aafc8b26e8:ADRs/<original file name>"`.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0039 | Selective Rendering Type System for libnd4j | Implemented |
| ADR-0047 | Comprehensive Template Instantiation Migration for Type Alias Coverage | Implemented |
| ADR-0031 | Handling Type Combinations and Template Instantiations with Macros | Superseded by ADR-0047 (in this document). |
| ADR-0030 | Publish a Smaller Artifact with Limited Type Support | Superseded by ADR-0039 (in this document). |

## Selective Rendering Type System for libnd4j (ADR-0039)

**Former status:** Implemented. Supersedes ADR 0030 (Type Promotion); extended by ADR 0047.

Instantiating every type combination (about 20 types gives 8,000 three-type instantiations) produced binaries above 1 GB and multi-hour builds, and explicit lists are unmaintainable at this scale. The decision: discover valid combinations at CMake configure time from semantic rules and instantiate only those.

### Components (ADR-0039)
- `SelectiveRenderingCore.cmake` writes `selective_rendering.h` with `SD_SINGLE_TYPE_n_COMPILED`, `SD_PAIR_TYPE_n_m_COMPILED` and `SD_TRIPLE_TYPE_n_m_k_COMPILED` flags. `BUILD_SINGLE_TEMPLATE`, `BUILD_DOUBLE_TEMPLATE` and `BUILD_TRIPLE_TEMPLATE` instantiate only enabled combinations.
- Profiles in `TypeProfiles.cmake`, selected by `SD_TYPE_PROFILE`: Quantization, Training, Inference, NLP and Standard All.

### Validation rules (ADR-0039)
- Valid: same-type operations; `int8,int8,int32`; `half,half,float32`; any types to bool; integer indices; `bool,T,T`.
- Invalid: precision downgrades (`double,double,float32`); size jumps (`int8,int8,int64`); mixed string and numeric; bool to precision types.

**Implementation state:** Implemented. The source claims 60-90% binary-size reduction and 4-10x faster builds and does not say how these were measured. Recorded costs: a full rebuild on profile change, and manual profiles that may miss combinations.

**Open work:** runtime registration of valid combinations; profile composition; automatic profile detection; usage-based profile selection.

**Rejected alternatives:** explicit instantiation lists (unmaintainable at this scale); whitelists of combinations (semantic rules chosen because they scale).

## Comprehensive Template Instantiation Migration for Type Alias Coverage (ADR-0047)

**Former status:** Implemented. Extends ADR-0039 (selective rendering type system). Supersedes ADR-0031.

C++ type aliases differ per platform: `long` and `int64_t` are one type on 64-bit Linux and two on 64-bit
Windows. The earlier macro system instantiated only the exact spellings in its lists, so
`PairWiseTransform<long, long, long>` failed at link time when only `int64_t` was instantiated. The decision is to
generate every alias variant of each semantic type automatically, within the selective rendering rules of ADR-0039.

### Alias classes and canonical names

- `get_all_type_variants` in `TemplateProcessing.cmake` maps each type to its equivalence class. The 64-bit signed
  class is `int64_t`, `long long`, `long`, `sd::LongType`, `LongType`; on 32-bit, `long` is absent.
- `normalize_to_canonical_type` maps all aliases to one canonical form (`LongType`), which removes duplicate
  instantiations.
- `EXPAND_INT64_VARIANTS(MACRO, ...)` expands over `int64_t`, `long long`, `long` and `LongType`.

### Generation pipeline

Types are discovered in `types.h`, grouped into equivalence classes, combined under the selective rendering rules,
expanded to all alias variants, deduplicated and split across files. The chunk count is
`CHUNK_TARGET_INSTANTIATIONS`: 3 when available physical memory is below 4000, otherwise 5. The source does not
state the memory unit.

### CUDA dispatcher ownership and operation-group sharding

- Splitting one explicit `PairWiseTransform<T,T,T>::executeCudaShaped` specialization across translation units (TUs)
  with different operation lists is invalid: each file would define the same public symbol with a different body.
- Exactly one generated wrapper per enabled dtype owns the public `executeCudaShaped` ABI and maps the legacy `opNum`
  ranges to groups.
- Three helpers `executeCudaShapedGroup<Group,T,T,T>` own the disjoint operation ranges from `legacy_ops.h`. Each
  dtype/group pair is generated in its own TU, so no single CUDA compilation unit instantiates all pairwise kernels.
- Each concrete `<Group,T,T,T>` specialization has exactly one source owner.
- Cached CUDA source manifests must contain all three group families. Older manifests are invalidated and rebuilt
  without deleting generated files or compiler-cache entries.

### Consequences

- Gained: alias-related link errors are virtually eliminated, and the size benefit of selective rendering is kept.
- Paid: build time 2-3x against minimal coverage; parallel compilation can exceed 16 GB; CI needs larger machines;
  objects are larger; incremental builds are slower in some cases.
- Unused combinations are generated, and no feedback mechanism identifies them.

**Implementation state:** Implemented, per the status line. The source gives no per-component state.

**Open work:** The source records no work item. Its stated gap is the missing feedback for unused instantiations.

## Handling Type Combinations and Template Instantiations with Macros (ADR-0031)

**Former status:** Superseded by ADR-0047.

Template-based multi-type arithmetic inflated the published binary. The decision was a set of preprocessor macros
that read type lists and generate the instantiations for their combinations.

- `GET`, `GET_FIRST` and `GET_SECOND` select list and tuple elements; `INNER_LOOP_n`, `OUTER_LOOP_n` and
  `ITERATE_COMBINATIONS(_3)` walk the lists. `INSTANT_PROCESS_COMBINATION(_3)` emits `template void` and
  `INSTANT_PROCESS_COMBINATION_CLASS(_3)` emits `template class` or `extern template class`.
- Advantages: automated, uniform instantiation. Disadvantages: complex, hard-to-debug macros, obscured generated
  code, limited IDE support, and rising maintenance cost.

**Rejected alternatives:** None stated.

## Publish a Smaller Artifact with Limited Type Support (ADR-0030)

**Former status:** Superseded by ADR-0039 (selective rendering type system).

Multi-type template arithmetic makes the published library large, and many users need only a few types. The decision
was to publish a second, smaller Maven artifact with a limited type set beside the existing multi-type artifact.

- A separate CMake configuration includes only the necessary type specializations. The multi-type artifact is kept.
- The artifacts have distinct names (the source's examples are `mylib-core` and `mylib-lite`) and aligned versions.
  Each has its own test suite, and the documentation states the differences.
- Promotion helpers: `type_rank<T>` ranks 8-bit types 1, 16-bit 2, 32-bit 3, 64-bit integers 4, `float16` and
  `bfloat16` 5, `float` 6, `double` 7; `promote_type` and `promote_type3` pick the higher-ranked type;
  `type_name<T>` has an undefined primary template, so unsupported types fail to compile.
- Consequences: smaller download and faster builds, against fragmentation, extra maintenance, and the risk of bugs
  from the split.

**Implementation state:** The source does not state whether the artifact was published.

**Open work:** The source does not state any.
