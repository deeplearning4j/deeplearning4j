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

// ADR-0202: the catalog inventory's native identity-mask lines. This header is
// internal: only KernelLaneCoverage.cpp (the definition) and
// NativeOps_dsp_shared.cpp (kernelSpecCatalogInventoryReport) include it, so
// a change here recompiles two translation units, not every KernelLaneCoverage.h
// includer.

#ifndef LIBND4J_KERNELSPEC_NATIVE_IDENTITY_MASK_REPORT_H
#define LIBND4J_KERNELSPEC_NATIVE_IDENTITY_MASK_REPORT_H

#include <string>

namespace sd {
namespace kernelspec {

// The native denominator, then one line per native identity, in
// nativeCoverageIdentities() order:
//   COVERAGE_DENOMINATOR <primary> <legacy> <total>
//   COVERAGE_NATIVE <key> LEGACY|DECLARABLE <primary> <cpu> <cuda> <mask|-> <row|->
// Each line comes from the coverage section's own renderer
// (coverageDenominatorLine; coverageNativeLine over nativeIdentityFacts), so
// these are the coverage section's COVERAGE_DENOMINATOR and COVERAGE_NATIVE
// lines byte for byte. They are read off the op registry and the KernelSpec
// rows; no lane is swept.
std::string formatNativeIdentityMaskLines();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NATIVE_IDENTITY_MASK_REPORT_H
