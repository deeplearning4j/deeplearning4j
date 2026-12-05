/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// The einsum equation decode, free of shape-info and runtime types: the
// parsed/resolved subscripts every consumer shares (native's shape function
// and helper in einsum_shape.h / impl/einsum.cpp, and every lane's
// kernelspec::EinsumContract). Kept apart from einsum_shape.h so the lowering
// headers that need only the equation do not include helpers/shape.h.
#ifndef LIBND4J_HELPERS_EINSUM_SEMANTICS_H
#define LIBND4J_HELPERS_EINSUM_SEMANTICS_H

#include <system/common.h>

#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

struct EinsumEquation {
  std::vector<std::string> inputSubs;
  std::string outputSub;
  bool hasExplicitOutput = false;
  // Populated only by resolveEinsumEquation (never by parseEinsumEquation,
  // which has no ellipsis awareness): the fresh, synthesized label
  // characters standing in for each operand's "..." (numpy/ONNX einsum
  // right-aligned broadcast dims). Every downstream consumer (einsumOutputShape
  // in einsum_shape.h, helpers::einsum in impl/einsum.cpp, kernelspec::EinsumContract) uses
  // this set to know which labels may legally broadcast size-1-vs-N across
  // operands; every other (explicit) label must still match exactly.
  std::set<char> ellipsisLabels;
};

SD_INLINE EinsumEquation parseEinsumEquation(const std::string& equation) {
  EinsumEquation parsed;

  std::string normalized;
  for (char character : equation) {
    if (character != ' ') normalized += character;
  }

  const auto arrowPosition = normalized.find("->");
  std::string inputPart;
  if (arrowPosition != std::string::npos) {
    inputPart = normalized.substr(0, arrowPosition);
    parsed.outputSub = normalized.substr(arrowPosition + 2);
    parsed.hasExplicitOutput = true;
  } else {
    inputPart = normalized;
  }

  std::istringstream inputStream(inputPart);
  std::string token;
  while (std::getline(inputStream, token, ',')) {
    parsed.inputSubs.push_back(token);
  }

  if (!parsed.hasExplicitOutput) {
    std::map<char, int> labelCounts;
    for (const auto& subscript : parsed.inputSubs) {
      for (char label : subscript) {
        ++labelCounts[label];
      }
    }
    for (const auto& entry : labelCounts) {
      if (entry.second == 1) parsed.outputSub += entry.first;
    }
    parsed.hasExplicitOutput = true;
  }

  return parsed;
}

// numpy/ONNX einsum ellipsis resolution, the single canonical decode every
// caller that used to re-parse the raw equation text itself (native's own
// shape function in einsum_shape.h, helpers::einsum in impl/einsum.cpp, and every lane's
// kernelspec::EinsumContract decode) now goes through instead. Superset of
// parseEinsumEquation: an equation with no "..." resolves identically to it.
//
// Each operand's (at most one) "..." stands for that operand's "extra" dims
// not named by an explicit label -- `operandRanks[i] - (subscript length - 3)`
// of them. Ellipsis dims are right-aligned across operands (numpy
// broadcasting: align from the right, narrower operands are implicitly
// padded with leading size-1 dims) and get fresh, synthesized single-char
// labels that occur nowhere else in the original equation text, spliced in at
// the exact position "..." appeared. The implicit-output rule (no "->") lists
// the ellipsis dims first (in their canonical right-aligned order), then every
// singleton (appears-exactly-once-overall) explicit label in sorted order --
// exactly parseEinsumEquation's own rule, restricted to non-ellipsis labels.
// A '.' that is not part of exactly one complete "..." in its own subscript is
// always a THROW, never silently treated as an ordinary one-off label.
//
// This function decides WHICH characters stand in for each operand's
// ellipsis; it does NOT decide per-axis broadcast extents (size-1 vs N) across
// operands sharing a resolved ellipsis label -- that requires the operands'
// real sizes, decided downstream (einsumOutputShape in einsum_shape.h; impl/einsum.cpp's
// broadcastEllipsisOperands; kernelspec::EinsumContract, which also has real
// shapes available since every lane already compiles one plan per concrete,
// frozen shape).
SD_LIB_EXPORT EinsumEquation resolveEinsumEquation(const std::string& equation,
                                                    const std::vector<int>& operandRanks);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_EINSUM_SEMANTICS_H
