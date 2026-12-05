/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// ADR-0194 section 6d (rulings 912b5dc8, 093fef56): the emission identity of a compiled program, the one
// serialization of a compilation's central source ABI (SlotDescriptor, as compilationSlotDescriptor projects it, so a
// runtime IArg or tArg enters only as its class) that every artifact cache compiling from that ABI keys on, instead
// of a backend-local copy of the same walk.
//
// The walk writes canonical BYTES (EmissionBytes). Its consumers:
//  - NNAPI's compilation cache (NnapiGraphBackend.cpp): ContentDigest256 (CalibratedContraction.h, four FNV-1a lanes,
//    NOT SHA-256) over the bytes. That digest streams bytes, so a digest of the bytes equals the digest the walk's
//    old mixValue/mixString sequence produced.
//  - The CPU-MLIR eager helper cache (mlirUtils.cpp): the bytes themselves are the key, found by their SHA-256.
//  - Level Zero (LevelZeroReplayHandle.cpp): the bytes open its program identity; its cache keys derive from their
//    SHA-256.
// SegmentEmissionIdentity.h (graph/dispatch) stays the 64-bit identity the Triton/Hexagon process-wide segment caches
// combine with the plan shape key.
//
// v4 (ruling 093fef56 R-4) is v3 (NNAPI's mixCompilationDescriptor, moved verbatim in k11) plus one extension block
// per descriptor: the fields v3 never stated that a program can depend on (priorOutputInputs, each operand's empty
// flag and keyed-value state, the optional-output mask, the input view relations, the caller-resolved row). The
// build coverage report's NNAPI_IDENTITY lines carry the v4 digest and, as v3=, the digest of the same bytes with the
// extension blocks removed under the v3 prefix (CompilationIdentity::v3AuditHex), which must equal the k11 golden.
//
// Program identity names (R-1): no identity, cache key or intern key holds a KernelSpec's ADDRESS. A program is named
// by programIdentityName: a registered or transient row by its own name, every other program by the name its owner
// registered (registerProgramIdentity). Unknown programs THROW; there is no fallback.

#ifndef LIBND4J_KERNELSPEC_EMISSION_IDENTITY_H
#define LIBND4J_KERNELSPEC_EMISSION_IDENTITY_H

#include <graph/GraphBackend.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// The identity prefix the walk opens with, and the k11 (v3) one the audit digest restates.
inline constexpr const char* kCompilationIdentityPrefix = "nnapi-central-compilation-descriptor-v4";
inline constexpr const char* kCompilationIdentityV3Prefix = "nnapi-central-compilation-descriptor-v3";

// Canonical identity bytes.
class SD_LIB_HIDDEN EmissionBytes {
 public:
  void append(const void* data, size_t bytes);
  // The object representation of `value` (ContentDigest256::mixValue's stream).
  template <typename T>
  void value(const T& value) {
    append(&value, sizeof(value));
  }
  // `text`'s bytes, then one 0xff byte (ContentDigest256::mixString's stream).
  void terminated(const std::string& text);
  // `text`'s length (size_t), then its bytes: unambiguous for any content.
  void sized(const std::string& text);
  const std::string& bytes() const { return bytes_; }
  size_t size() const { return bytes_.size(); }

 private:
  std::string bytes_;
};

// Appends `descriptor`'s complete central source ABI (the v4 walk): every operand's role, types, order, id, shape,
// strides and known values, every argument list, the flags, the epilogue record and the fused chain (the v3 fields),
// then the v4 extension block. Serialization only: canonicalization is owned by KernelSpec, and no operation or
// mutable scalar ordinal is interpreted here.
SD_LIB_HIDDEN void appendCompilationDescriptor(EmissionBytes& out, const SlotDescriptor& descriptor);

// The identity of one compiled segment [startSlot, endSlot]: the versioned prefix, the slot range, then each slot's
// compilation descriptor in slot order (add() once per slot, startSlot first).
class SD_LIB_HIDDEN CompilationIdentity {
 public:
  CompilationIdentity(int startSlot, int endSlot);
  void add(const SlotDescriptor& compiled);
  const std::string& bytes() const { return bytes_.bytes(); }
  // ContentDigest256 over bytes(): NNAPI's compilation identity.
  std::string hex() const;
  // SHA-256 over bytes() (helpers/ContentDigest.h).
  std::string sha256() const;
  // ContentDigest256 over bytes() under kCompilationIdentityV3Prefix with every extension block removed: what the v3
  // walk produced for the same descriptors. The k12 golden audit (NNAPI_IDENTITY v3=).
  std::string v3AuditHex() const;

 private:
  EmissionBytes bytes_;
  // [begin, end) of each added descriptor's extension block in bytes().
  std::vector<std::pair<size_t, size_t>> extensions_;
};

// The identity name of `program`: a registered or transient row's own name (resolvedRowByName answers that row for
// it), else the name its owner registered. THROWs for a null program and for one neither holds: nothing may key a
// program by its address. Defined in RowDispatchSelect.cpp.
SD_LIB_HIDDEN std::string programIdentityName(const KernelSpec* program);

// Records `identity` as `program`'s name. The owner keeps `program` for the life of the process. THROWs when
// `identity` is a registered or transient row's name, when another program holds it, or when `program` already has
// another name. Defined in RowDispatchSelect.cpp.
SD_LIB_HIDDEN void registerProgramIdentity(const KernelSpec* program, const std::string& identity);

// Empty when `record` (what a compiled artifact bakes) bakes nothing `declared` (what the key it is stored under
// distinguishes) does not, over rows of `ranks`; else the first (row, axis, extent|stride) it bakes beyond, by name.
// A cache publishes an artifact only when this is empty (ADR-0194 section 6d).
SD_LIB_HIDDEN std::string bakedBeyondDeclaration(const graph::BakedExtentDeclaration& record,
                                                 const graph::BakedExtentDeclaration& declared,
                                                 const std::vector<int>& ranks);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EMISSION_IDENTITY_H
