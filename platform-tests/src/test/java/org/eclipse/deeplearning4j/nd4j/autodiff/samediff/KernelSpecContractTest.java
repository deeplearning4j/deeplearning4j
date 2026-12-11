/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.OpSignature;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * KernelSpec op-contract gate: {@code Nd4j.getNativeOps().kernelSpecContractReport()} must parse
 * into {@link KernelSpecContract} for every row the native {@code KernelSpecRegistry} carries,
 * {@link KernelSpecContract#outputType} must agree with the native {@code outputRule} for sample
 * dtypes of every same-input-type signature, and the set of row names the JSON contract carries
 * must equal the set {@code formatKernelSpecCatalogReport} (an independent native code path over
 * the same registry) reports.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelSpecContractTest {

  // Minimal name-only extraction from KernelSpecConsistency.cpp's formatKernelSpecCatalogReport
  // ("spec name=\"x\" ..." / "opRow name=\"x\" ..."), independent of KernelSpecContract's own
  // JSON walk (NativeOps_dsp_shared.cpp's buildKernelSpecContractJson) -- comparing the two name
  // sets is a real cross-check of two separate native code paths over the same registry, not a
  // tautology. KernelSpecCatalogConsistencyTest's SPEC_ROW/OP_ROW patterns parse every field of
  // the same lines; this test only needs the name.
  private static final Pattern ROW_NAME =
      Pattern.compile("^(?:spec|opRow) name=\"((?:[^\"\\\\]|\\\\.)*)\"", Pattern.MULTILINE);

  @Test
  public void everyNativeRowParsesIntoAJavaContract() {
    NativeOps nativeOps = Nd4j.getNativeOps();
    assertTrue(
        nativeOps.kernelSpecCatalogRegistrationIssueCount() >= 0,
        "KernelSpec builtin registration and its check must succeed before the contract is parsed");

    Map<String, KernelSpecContract> contracts = KernelSpecContract.allContracts();
    assertFalse(contracts.isEmpty(), "expected at least one KernelSpec contract to parse");

    Set<String> contractNames = new HashSet<>();
    for (KernelSpecContract c : contracts.values()) contractNames.add(c.getName());
    assertTrue(
        contractNames.size() > 50, "suspiciously few distinct KernelSpec rows parsed: " + contractNames.size());

    for (KernelSpecContract c : contracts.values()) {
      assertNotNull(c.getIdentity(), c.getName() + ": identity");
      assertNotNull(c.getCategory(), c.getName() + ": category");
      assertNotNull(c.getSignatures(), c.getName() + ": signatures");
      assertNotNull(c.getScalars(), c.getName() + ": scalars");
      assertNotNull(c.getIArgs(), c.getName() + ": iArgs");
      assertNotNull(c.getLiteralIntInputs(), c.getName() + ": literalIntInputs");
      for (OpSignature sig : c.getSignatures()) {
        assertNotNull(sig.getOutputRule(), c.getName() + ": signature outputRule");
        assertNotNull(sig.getCompute(), c.getName() + ": signature compute");
        for (Set<DataType> positionMask : sig.getInputs()) {
          assertFalse(positionMask.isEmpty(), c.getName() + ": a declared input position accepts no dtype");
        }
      }
    }
  }

  @Test
  public void contractRowNameSetMatchesTheIndependentCatalogReport() {
    // The spec/opRow lines are the inventory section (KernelSpecRegistry::indexReport), static: the batch may share it.
    String catalogReport = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY);
    Set<String> fromCatalogReport = new HashSet<>();
    Matcher m = ROW_NAME.matcher(catalogReport);
    while (m.find()) fromCatalogReport.add(unescape(m.group(1)));
    assertFalse(fromCatalogReport.isEmpty(), "no 'spec name=' / 'opRow name=' lines found in the catalog report");

    Set<String> fromContract = new HashSet<>();
    for (KernelSpecContract c : KernelSpecContract.allContracts().values()) fromContract.add(c.getName());

    assertEquals(
        fromCatalogReport,
        fromContract,
        "KernelSpecContract's row-name set must equal formatKernelSpecCatalogReport's (both walk "
            + "KernelSpecRegistry::all(), independently)");
  }

  @Test
  public void outputTypeAgreesWithNativeForSameInputTypeSignatures() {
    NativeOps nativeOps = Nd4j.getNativeOps();
    int sameInputSignaturesChecked = 0;
    for (KernelSpecContract c : KernelSpecContract.allContracts().values()) {
      for (OpSignature sig : c.getSignatures()) {
        if (!sig.isSameInputTypes() || sig.getInputs().isEmpty()) continue;

        DataType sample = commonSampleDtype(sig);
        if (sample == null) continue; // no dtype common to every declared position; skip defensively
        sameInputSignaturesChecked++;

        DataType[] inputs = new DataType[sig.getInputs().size()];
        Arrays.fill(inputs, sample);

        DataType javaResult = KernelSpecContract.outputType(c.getName(), inputs);

        int nativeCode = nativeOps.kernelSpecResolveOutputTypeCode(c.getName(), toCodes(inputs), inputs.length);
        if (nativeCode < 0) continue; // the native oracle could not resolve this row/dtype either
        DataType nativeResult = DataType.fromInt(nativeCode);

        assertEquals(
            nativeResult,
            javaResult,
            () -> c.getName() + ": outputType() disagrees with native for sample dtype " + sample);
      }
    }
    assertTrue(
        sameInputSignaturesChecked > 50,
        "suspiciously few sameInputTypes signatures checked: " + sameInputSignaturesChecked);
  }

  /**
   * Gap 1 regression: a genuinely mixed-dtype call (two DIFFERENT input dtypes, each individually
   * valid at its own position of a {@code sameInputTypes == false} signature whose output mask
   * has more than one member -- i.e. a promoting binary op, derived structurally from the
   * contract itself, never a hand-maintained op-name list) must resolve an output at least as
   * wide as the ADR-0166 {@code DataType#resultType} join of the two inputs. Narrowing to
   * whichever input happens to be an output-mask member (ignoring that the other input differs)
   * is exactly the bug this guards against. Cross-checks the same call against the multi-input
   * native resolver ({@code NativeOps#kernelSpecResolveOutputTypeCode}'s {@code int[]} overload).
   */
  @Test
  public void outputTypeNeverNarrowsForMixedDtypePromotingBinarySignatures() {
    NativeOps nativeOps = Nd4j.getNativeOps();
    int checked = 0;
    for (KernelSpecContract c : KernelSpecContract.allContracts().values()) {
      for (OpSignature sig : c.getSignatures()) {
        if (sig.isSameInputTypes() || sig.isSameAsInput0() || sig.getInputs().size() != 2) continue;
        if (!sig.getPredicateInputs().isEmpty() || !sig.getIndexInputs().isEmpty()) continue;
        if (sig.getOutput().size() <= 1) continue; // a fixed output type: nothing to narrow

        DataType[] mixed = pickMixedPair(sig.getInputs().get(0), sig.getInputs().get(1));
        if (mixed == null) continue; // this signature's two position masks share only one dtype
        checked++;

        DataType javaResult = KernelSpecContract.outputType(c.getName(), mixed);
        DataType expectedJoin = mixed[0].resultType(mixed[1]);
        assertEquals(
            javaResult,
            javaResult.resultType(expectedJoin),
            () ->
                c.getName()
                    + ": outputType("
                    + mixed[0]
                    + ", "
                    + mixed[1]
                    + ") = "
                    + javaResult
                    + " is narrower than the ADR-0166 join "
                    + expectedJoin);

        int nativeCode = nativeOps.kernelSpecResolveOutputTypeCode(c.getName(), toCodes(mixed), mixed.length);
        if (nativeCode >= 0) {
          assertEquals(
              DataType.fromInt(nativeCode),
              javaResult,
              () ->
                  c.getName()
                      + ": outputType() disagrees with the multi-input native resolver for "
                      + Arrays.toString(mixed));
        }
      }
    }
    assertTrue(checked > 0, "no mixed-dtype, non-sameInputTypes, non-fixed-output signature found to check");
  }

  /**
   * Gap 2 regression: {@code NativeOps#kernelSpecCoverageCensusReport}'s JSON cells and {@code
   * NativeOps#kernelSpecCatalogReport}'s own {@code COVERAGE} lines are two renderings of the
   * SAME admission census, so their cell counts and content must agree exactly. Re-derives the
   * dtype-short-name/cause+detail text an independent, by-hand regex match on the raw report
   * would see (reusing {@link LaneUnderTest#coverageDtypeCode}, the one existing Java short-name
   * table) and compares it against {@link KernelSpecContract#allCoverageCells} as a set, so a
   * drift in either rendering (a missing cell, a swapped field, a mis-split cause/detail) fails
   * this test instead of silently disagreeing between {@link KernelSpecContract#coverage} and
   * {@code LaneUnderTest}'s old regex.
   */
  @Test
  public void coverageCensusJsonMatchesTextReportExactly() {
    Pattern coveragePattern =
        Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) "
                + "(CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(.*)$",
            Pattern.MULTILINE);
    Set<String> fromText = new HashSet<>();
    // COVERAGE cells are a static section (a pure function of rows, lane tables and device profiles,
    // KernelLaneCoverage.cpp's coverage cell cache), never the per-JVM COVERAGE_OBSERVED evidence.
    Matcher m = coveragePattern.matcher(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE));
    while (m.find()) {
      fromText.add(
          m.group(1) + ' ' + m.group(2) + ' ' + m.group(3) + ' ' + m.group(4) + " [" + m.group(5).trim() + "]");
    }
    assertFalse(fromText.isEmpty(), "no 'COVERAGE' lines found in the catalog report");

    Set<String> fromJson = new HashSet<>();
    // The batch's shared census when two or more consumer classes run (ADR-0202 Decision 6); native otherwise.
    SharedCatalogReport.useSharedCoverageCensus();
    for (KernelSpecContract.CoverageCell cell : KernelSpecContract.allCoverageCells()) {
      // The text line's token, derived from the typed fields: the dtype's code, and for a row whose output type
      // is a call argument "<DTYPE>><TARGET>". The JSON's own `key` must spell the same token.
      String dtypeShort = cell.getTargetDtype() == null ? LaneUnderTest.coverageDtypeCode(cell.getDtype())
          : LaneUnderTest.coverageKeyToken(cell.getDtype(), cell.getTargetDtype());
      assertEquals(dtypeShort, cell.getKey(), "census JSON key of " + cell.getEngine() + ' ' + cell.getRow());
      String cause = cell.getCause();
      String detail = cell.getDetail();
      String combined = cause.isEmpty() ? detail : (detail.isEmpty() ? cause : cause + " " + detail);
      fromJson.add(
          cell.getEngine() + ' ' + cell.getRow() + ' ' + dtypeShort + ' ' + cell.getVerdict() + " [" + combined
              + "]");
    }

    assertEquals(
        fromText.size(), fromJson.size(), "coverage JSON cell count must equal the text report's COVERAGE line count");
    if (!fromText.equals(fromJson)) {
      List<String> onlyInText = new ArrayList<>();
      for (String s : fromText) {
        if (!fromJson.contains(s) && onlyInText.size() < 10) onlyInText.add(s);
      }
      List<String> onlyInJson = new ArrayList<>();
      for (String s : fromJson) {
        if (!fromText.contains(s) && onlyInJson.size() < 10) onlyInJson.add(s);
      }
      assertEquals(
          fromText,
          fromJson,
          "coverage JSON cells must equal the text report's COVERAGE lines exactly -- two renderings of one census; "
              + "onlyInText(sample)=" + onlyInText + " onlyInJson(sample)=" + onlyInJson);
    }
  }

  /**
   * @return {@code {a, b}} with {@code a} from {@code maskA} and {@code b} a DIFFERENT dtype from
   *     {@code maskB}, or {@code null} when every member of {@code maskB} equals {@code a} (no
   *     genuinely mixed pair exists for the two masks).
   */
  private static DataType[] pickMixedPair(Set<DataType> maskA, Set<DataType> maskB) {
    if (maskA.isEmpty() || maskB.isEmpty()) return null;
    DataType a = maskA.iterator().next();
    for (DataType candidate : maskB) {
      if (candidate != a) return new DataType[] {a, candidate};
    }
    return null;
  }

  private static DataType commonSampleDtype(OpSignature sig) {
    if (sig.getInputs().get(0).isEmpty()) return null;
    Set<DataType> common = EnumSet.copyOf(sig.getInputs().get(0));
    for (Set<DataType> positionMask : sig.getInputs()) common.retainAll(positionMask);
    return common.isEmpty() ? null : common.iterator().next();
  }

  private static int[] toCodes(DataType[] values) {
    int[] codes = new int[values.length];
    for (int i = 0; i < values.length; i++) codes[i] = values[i].toInt();
    return codes;
  }

  private static String unescape(String quoted) {
    return quoted.replace("\\\"", "\"").replace("\\\\", "\\");
  }
}
