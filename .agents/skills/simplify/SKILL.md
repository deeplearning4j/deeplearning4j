---
name: simplify
display_name: Simplify
description: Refactor and simplify recent changes
---

# Simplify

Refactor and simplify recent changes

Review and simplify recent code changes. $ARGUMENTS

Follow these steps:
1. Run `git diff` to see current changes (or `git diff HEAD~1` if no uncommitted changes)
2. Read the changed files to understand context
3. Look for opportunities to:
   - Remove unnecessary complexity or over-engineering
   - Eliminate dead code or unused imports
   - Simplify control flow (reduce nesting, early returns)
   - Replace verbose patterns with idiomatic alternatives
   - Consolidate duplicate logic
   - Remove unnecessary abstractions
4. Apply the simplifications using edit tools
5. Verify the changes don't break anything (check for compilation/syntax errors)

Keep changes focused — only simplify, don't add new features or restructure.
