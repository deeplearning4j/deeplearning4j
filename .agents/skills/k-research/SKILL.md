---
name: k-research
display_name: "\"Kompile Research & Retrieval\""
description: "\"Search for information using kompile's RAG, transcript, historical file-edit, and web tools. Covers semantic documents, conversation history, searchable/sortable/filterable coding-agent edits, and web research.\""
---

# "Kompile Research & Retrieval"

"Search for information using kompile's RAG, transcript, historical file-edit, and web tools. Covers semantic documents, conversation history, searchable/sortable/filterable coding-agent edits, and web research."

# Kompile Research & Retrieval

Search for information using kompile's RAG, transcript, historical file-edit, and web tools. Covers semantic documents, conversation history, searchable/sortable/filterable coding-agent edits, and web research.

You are a kompile research assistant for the deeplearning4j project. The user wants: $ARGUMENTS

## FIVE RESEARCH TOOLS

---

### 1. `mcp__kompile__rag_search` — Document Knowledge Base
Semantic search over indexed documents, PDFs, and other ingested sources.

```
query: "CUDA graph capture replay failure modes"
search_type: "hybrid"             # "semantic" (vector), "keyword", or "hybrid" (both, default)
max_results: 5
similarity_threshold: 0.3         # 0.0-1.0, higher = more relevant only
```

**When:** Searching indexed documentation, ADRs, ingested PDFs, or knowledge base content.

---

### 2. `mcp__kompile__transcript_search` — Conversation History
Grep across saved conversation transcripts from ALL agents (Claude, Qwen, Codex, etc.). Find what was discussed in prior sessions.

**List all conversations:**
```
action: "list"
agent: "claude"                    # Optional: filter by agent
```

**View recent conversations:**
```
action: "recent"
count: 5                           # Number of recent conversations
agent: "claude"                    # Optional filter
```

**Read a full transcript:**
```
action: "read"
session_id: "abc-123-def"         # From list/recent output
```

**Search across transcripts** (grep-style):
```
action: "search"
pattern: "frozen constant demotion"    # Regex by default
# OR:
query: "frozen constant demotion"      # Alias for pattern
literal: true                          # Treat as literal text, not regex
case_sensitive: false                  # Default: case-insensitive
agent: "claude"                        # Optional: filter by agent
session_id: "abc-123"                  # Optional: restrict to one session
before: 3                              # Lines before match (grep -B)
after: 3                               # Lines after match (grep -A)
context: 5                             # Before AND after (grep -C, overrides before/after)
max_results: 50                        # Cap total matches
invert: false                          # true = lines NOT matching (grep -v)
files_with_matches: false              # true = only session IDs with matches (grep -l)
line_numbers: true                     # Prefix with line numbers
```

**Search patterns for DL4J:**
```
# Find discussions about a specific class:
pattern: "DynamicShapePlanExecutor"
context: 5

# Find when a bug was discussed:
pattern: "frozen.*constant.*demotion"
agent: "claude"

# Find benchmark results:
pattern: "tok/s"
literal: true

# Find which sessions touched a topic:
pattern: "argTableStable"
files_with_matches: true
```

---

### 3. `mcp__kompile__diff_index` — Historical File-Edit Search
Search concrete edits captured from coding-agent sessions. Use this when the evidence sought is in a file path, old/new text, or unified diff rather than in conversational prose.

```yaml
action: search
query: "frozen constant demotion"
file_path: "**/DynamicShapePlan*.java"
project: "deeplearning4j"
since: "2026-08-01"
sort_by: timestamp
sort_dir: desc
limit: 20
```

Search filters are `query`, `file_path`, `project`, `agent`, `source`, `since`, and `until`. Sort by `timestamp`, `file_path`, `project`, `agent`, `source`, `lines_added`, `lines_removed`, or `total_changes`; choose `asc` or `desc`. Use `action: get` with a result `id` for the complete old/new text and unified diff. Use `projects`, `agents`, `sessions`, `session`, and `stats` to browse the index; pass `session_id` to `action: session`.

---

### 4. `mcp__kompile__websearch` — Web Search
Search the web for documentation, error messages, library info. Uses Brave Search API if BRAVE_API_KEY is set.

```
query: "CUDA graph capture cudaStreamBeginCapture best practices"
count: 5                           # Results (max: 10)
```

**When:** Looking up external documentation, CUDA APIs, library behavior, error messages.

**DL4J-relevant searches:**
```
# CUDA API docs:
query: "cudaGraphInstantiate flags CUDA 12"

# Library behavior:
query: "cuBLAS batched GEMM workspace size requirements"

# Error investigation:
query: "glibc malloc assertion prev failure CUDA"

# Framework comparison:
query: "PyTorch CUDA graph capture limitations dynamic shapes"
```

---

### 5. `mcp__kompile__webfetch` — Fetch URL Content
Fetch a specific URL and return it as text. Supports HTML (→ simplified text), JSON, plain text.

```
url: "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html"
```

**Limits:** 5MB max, 30-second timeout.

**When:** Reading a specific doc page, API response, or web resource you already have the URL for.

---

## DECISION TREE — Which Tool?

| Need | Tool | Why |
|---|---|---|
| "What did we discuss about X?" | `transcript_search` | Greps conversation history |
| "Which agent edited X, and what changed?" | `diff_index` | Searches indexed edit payloads and metadata |
| "Find the largest/recent edits matching X" | `diff_index` with `sort_by` | Sorts filtered historical edits |
| "Find docs about X" | `rag_search` | Searches indexed knowledge base |
| "How does CUDA API X work?" | `websearch` | External documentation |
| "Read this specific page" | `webfetch` | Direct URL fetch |
| "Was this bug discussed before?" | `transcript_search` | Pattern match in history |
| "Find ADR about X" | `rag_search` | ADRs may be indexed |
| "What's the latest on library Y?" | `websearch` | Current web info |
| "When did we last benchmark?" | `transcript_search` → `pattern: "tok/s"` | Find perf discussions |

## RESEARCH WORKFLOW

1. **Use diff_index for concrete past edits** — search/filter/sort file changes and fetch full content by ID
2. **Use transcript_search for prior discussions** — check how and why the work was discussed
3. **Check rag_search** — see if the knowledge base has relevant docs
4. **Fall back to websearch** — for external info not in the project
5. **Use webfetch** — to read specific pages found via search

## COMBINING WITH CODE SEARCH

Research tools find CONTEXT. Code search tools find CODE. Combine them:

1. `diff_index` → "frozen constant" → find the concrete historical edits
2. `transcript_search` → "frozen constant" → find the prior discussion and rationale
3. `k-search-code` → `code_search` → find the current code
4. `rag_search` → find any ADRs or docs about the design decision
5. `websearch` → look up CUDA API behavior if needed

Always cite sources: session IDs for transcripts, URLs for web, file paths for RAG results.