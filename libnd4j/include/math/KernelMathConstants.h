/* ******************************************************************************
 * Copyright (c) 2026
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_KERNEL_MATH_CONSTANTS_H
#define LIBND4J_KERNEL_MATH_CONSTANTS_H

#include <system/common.h>

namespace sd {
namespace math {
namespace kernel {

// Scalar math shared by native helpers and KernelSpec expressions. The legacy
// SELU_ALPHA / SELU_LAMBDA macros alias these declarations. Token sampler
// sentinels remain in helpers/token_sample_semantics.h and DataTypeUtils.
constexpr double kPi = 3.14159265358979323846;
constexpr double kSeluAlpha = 1.6732632423543772848170429916717;
constexpr double kSeluLambda = 1.0507009873554804934193349852946;
constexpr double kFastGeluScale = 1.702;
constexpr float kFastGeluScaleF32 = static_cast<float>(kFastGeluScale);
constexpr double kTanhGeluCubic = 0.044715;
constexpr double kSqrtTwoOverPi = 0.79788456080286535587989211986876;
constexpr double kHalfMax = 65504.0;
// Preserve FLOAT_MAX_VALUE's historical DOUBLE decimal, which is not the
// same double as widening the exact FLOAT maximum (mask arithmetic uses it).
constexpr double kFloatMaxApprox = 3.4028235E38;
// common.h owns the historical FLOAT cutoffs; do not widen the decimal first.
constexpr float kStabilizeCutoff = SD_MAX_CUTFOFF;
constexpr double kHalfLogTwoPi = 0.91893853320467274178032973640562;
// Preserve native digamma's deliberately truncated Euler constant.
constexpr double kNegativeEulerGamma = -0.577215664901532;
constexpr long double kLog2E = 1.442695040888963407359924681001892137L;
constexpr long double kLn2 = 0.693147180559945309417232121458176568L;

// Exact factorials through 18! fit in binary64's integer precision. Keep the
// final division in double for algorithms originally authored as 1.0 / n!;
// reproducible exp instead retains its original long-double literals below.
SD_HOST_DEVICE constexpr double reciprocalFactorial(int n) {
  double denominator = 1.0;
  for (int k = 2; k <= n; ++k) denominator *= k;
  return 1.0 / denominator;
}

// Primitive log/atan/trigonometric reduction tables. These are math-primitive
// data, never backend op recipes. The raw arrays also bind to emitter ArrayRef
// APIs without adapting or re-declaring their values. Horner arrays descend.
constexpr double kSqrtTwo = 1.41421356237309504880;
constexpr double kPiOverTwo = kPi * 0.5;
constexpr double kHalfLn2 = static_cast<double>(kLn2) * 0.5;
constexpr double kTwoOverPi = 6.36619772367581382433e-01;
constexpr double kPiOverTwoParts[4] = {
    1.57079632673412561417e+00, 6.07710050630396597660e-11,
    2.02226624871116645580e-21, 8.47842766036889956997e-32};
constexpr double kLogLn2HiF32 = 6.9313812256e-01;
constexpr double kLogLn2LoF32 = 9.0580006145e-06;
constexpr double kLogEvenF64[3] = {
    1.531383769920937332e-01, 2.222219843214978396e-01, 3.999999999940941908e-01};
constexpr double kLogOddF64[4] = {
    1.479819860511658591e-01, 1.818357216161805012e-01,
    2.857142874366239149e-01, 6.666666666666735130e-01};
constexpr double kLogEvenF32[2] = {0.24279078841209411621, 0.40000972151756286621};
constexpr double kLogOddF32[2] = {0.28498786687850952148, 0.66666662693023681641};
constexpr double kAtanHiF64[4] = {
    4.63647609000806093515e-01, 7.85398163397448278999e-01,
    9.82793723247329054082e-01, 1.57079632679489655800e+00};
constexpr double kAtanLoF64[4] = {
    2.26987774529616870924e-17, 3.06161699786838301793e-17,
    1.39033110312309984516e-17, 6.12323399573676603587e-17};
constexpr double kAtanEvenF64[6] = {
    1.62858201153657823623e-02, 4.97687799461593236017e-02,
    6.66107313738753120669e-02, 9.09088713343650656196e-02,
    1.42857142725034663711e-01, 3.33333333333329318027e-01};
constexpr double kAtanOddF64[5] = {
    -3.65315727442169155270e-02, -5.83357013379057348645e-02,
    -7.69187620504482999495e-02, -1.11111104054623557880e-01,
    -1.99999999998764832476e-01};
constexpr double kAtanHiF32[4] = {
    4.6364760399e-01, 7.8539812565e-01, 9.8279368877e-01, 1.5707962513e+00};
constexpr double kAtanLoF32[4] = {
    5.0121582440e-09, 3.7748947079e-08, 3.4473217170e-08, 7.5497894159e-08};
constexpr double kAtanEvenF32[3] = {6.1687607318e-02, 1.4253635705e-01, 3.3333328366e-01};
constexpr double kAtanOddF32[2] = {-1.0648017377e-01, -1.9999158382e-01};

// A literal table that can be copied to a constexpr automatic variable in a
// host/device helper. Runtime CUDA indices then address that local copy, not
// host-only static storage. No allocation or standard-library device methods.
template <typename T, int N>
struct CoefficientTable {
  T values[N];
  SD_HOST_DEVICE constexpr T operator[](int i) const { return values[i]; }
};

// ln2 hi/lo splits for Cody-Waite-style log and exp reductions (math/LogarithmCompositions.h, KernelExprMath.h /
// .cpp). Width 64 is fdlibm e_exp.c / e_log.c's split: k * kLn2HiF64 is exact for every reachable |k|. Width 32 is
// musl logf's coarser split: hi is rounded to 12 significant bits past the binary point (0x3f317200), so k *
// kLn2HiF32 stays exact at float precision.
constexpr double kLn2HiF64 = 6.93147180369123816490e-01;
constexpr double kLn2LoF64 = 1.90821492927058770002e-10;
constexpr double kLn2HiF32 = 6.93145751953125e-01;
constexpr double kLn2LoF32 = 1.428606765330187045e-06;

// 1 / ln(10) and 1 / ln(2) as unevaluated binary64 sums hi + lo (ADR-0196): the heads are M_LOG10E and M_LOG2E,
// and the tails the binary64 nearest the residuals.
constexpr double kLog10EHiF64 = 0.43429448190325182765;
constexpr double kLog10ELoF64 = 1.0983196502167651e-17;
constexpr double kLog2EHiF64 = 1.44269504088896340736;
constexpr double kLog2ELoF64 = 2.0355273740931033e-17;

// The log reduction coefficients above as tables a device function can copy and index (ADR-0196: the native leaf
// runs on CUDA). Built from the arrays' own elements, so the two cannot diverge; same highest-first order.
constexpr CoefficientTable<double, 3> kLogEvenF64Table = {{kLogEvenF64[0], kLogEvenF64[1], kLogEvenF64[2]}};
constexpr CoefficientTable<double, 4> kLogOddF64Table = {
    {kLogOddF64[0], kLogOddF64[1], kLogOddF64[2], kLogOddF64[3]}};

// composeLogarithmDoubleFloat's (binary32 ln as double-float) constants, ADR-0196 Finding A. z in [0x3f330000,
// 2 * 0x3f330000) splits into kLogDoubleFloatTableSize subintervals; subinterval i holds the z whose bits lie in
// [0x3f330000 + i 2^19, 0x3f330000 + (i + 1) 2^19).
//   - kLogDoubleFloatInverse[i]: 1/c for the subinterval's centre c, i.e. 2 / (low + high) rounded to 12 significant
//     bits, except exactly 1 for the subinterval holding 1 (i = 9), so ln a keeps full relative precision near a = 1.
//   - kLogDoubleFloatLogHi[i] / kLogDoubleFloatLogLo[i]: -ln(1/c) as binary32 hi + lo (hi = float(-ln(1/c)),
//     lo = float(-ln(1/c) - hi)). i = 9 is -0.0 / +0.0, the bits the original derivation produced.
// They were computed on the host in binary64 (std::frexp / std::ldexp / std::nearbyint / std::log) until ADR-0196
// pinned them, because a device leaf cannot call a host library and a different libm must not change a bit. The
// pinned values equal that derivation bit for bit (glibc's log is correctly rounded at all 16 points; project script
// log-double-float-table). logarithmTableSelfCheck (KernelExprMath.h) re-derives them on every host as a blocking
// catalog check.
constexpr int kLogDoubleFloatTableBits = 4;
constexpr int kLogDoubleFloatTableSize = 1 << kLogDoubleFloatTableBits;
constexpr CoefficientTable<double, kLogDoubleFloatTableSize> kLogDoubleFloatInverse = {{
    0x1.662p+0, 0x1.572p+0, 0x1.496p+0, 0x1.3cap+0, 0x1.30ep+0, 0x1.25ep+0, 0x1.1bcp+0, 0x1.124p+0,
    0x1.096p+0, 0x1p+0, 0x1.e58p-1, 0x1.ca4p-1, 0x1.b2p-1, 0x1.9c2p-1, 0x1.886p-1, 0x1.768p-1}};
constexpr CoefficientTable<double, kLogDoubleFloatTableSize> kLogDoubleFloatLogHi = {{
    -0x1.57c2f6p-2, -0x1.2bf288p-2, -0x1.021164p-2, -0x1.b34886p-3, -0x1.65d5eap-3, -0x1.1a93b8p-3,
    -0x1.a58b6p-4, -0x1.1a0fbap-4, -0x1.26a32ap-5, -0x0p+0, 0x1.b35ddap-5, 0x1.c6494ap-4,
    0x1.527e5ep-3, 0x1.bc6968p-3, 0x1.107e4p-2, 0x1.403d08p-2}};
constexpr CoefficientTable<double, kLogDoubleFloatTableSize> kLogDoubleFloatLogLo = {{
    0x1.89f5bep-27, 0x1.9df65p-29, -0x1.52521cp-27, 0x1.fba2fcp-28, 0x1.8cf0eep-29, 0x1.5e84f8p-30,
    -0x1.856464p-29, -0x1.bf8a52p-32, -0x1.0da5eep-30, 0x0p+0, -0x1.29d154p-31, 0x1.720c54p-31,
    0x1.286d64p-29, 0x1.2bb99p-29, 0x1.2ac3ep-28, 0x1.b3a9e8p-28}};
// Taylor tail of ln(1 + r) past r^2 / 2, divided by r^3: r^3 (1/3 - r/4 + ... - r^5/8), highest degree first, for
// composeLogarithmDoubleFloat's |r| < 0.031.
constexpr CoefficientTable<double, 6> kLogDoubleFloatTail = {
    {-1.0 / 8.0, 1.0 / 7.0, -1.0 / 6.0, 1.0 / 5.0, -1.0 / 4.0, 1.0 / 3.0}};

// Ascending degree order. Degree 9 and degree 18 use the SAME prefix; the long
// double source literals and native AccT casts must not change. In particular,
// the native final two add(1, multiply(r, p)) steps remain separate roundings.
constexpr CoefficientTable<long double, 19> kExpCoefficients = {{
    1.0L, 1.0L, 0.5L, 1.6666666666666666667e-1L, 4.1666666666666666664e-2L,
    8.3333333333333333332e-3L, 1.3888888888888888889e-3L, 1.9841269841269841270e-4L,
    2.4801587301587301584e-5L, 2.7557319223985892511e-6L, 2.7557319223985890653e-7L,
    2.5052108385441718775e-8L, 2.0876756987868098979e-9L, 1.6059043836821614599e-10L,
    1.1470745597729724714e-11L, 7.6471637318198164759e-13L, 4.7794773323873852974e-14L,
    2.8114572543455207632e-15L, 1.5619206968586226462e-16L}};
constexpr int kExpFloatDegree = 9;
constexpr int kExpDoubleDegree = 18;

// Cody rational Gamma approximation on (0,12), sd_gamma's middle branch (templatemath.h).
// Keep numerator/denominator folds and the following shift recurrence ordered.
constexpr CoefficientTable<double, 8> kGammaNumerator = {{
    -1.71618513886549492533811E+0, 2.47656508055759199108314E+1,
    -3.79804256470945635097577E+2, 6.29331155312818442661052E+2,
    8.66966202790413211295064E+2, -3.14512729688483675254357E+4,
    -3.61444134186911729807069E+4, 6.64561438202405440627855E+4}};
constexpr CoefficientTable<double, 8> kGammaDenominator = {{
    -3.08402300119738975254353E+1, 3.15350626979604161529144E+2,
    -1.01515636749021914166146E+3, -3.10777167157231109440444E+3,
    2.25381184209801510330112E+4, 4.75584627752788110767815E+3,
    -1.34659959864969306392456E+5, -1.15132259675553483497211E+5}};

// lgamma for x > 0 (templatemath.h's lgammaPositiveCore, KernelExprMath.cpp's composeLgammaPositive): the break
// points and coefficients of fdlibm 5.3's e_lgamma_r.c 1.3 (__ieee754_lgamma_r), whose notice follows verbatim.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
//
// fdlibm compares the high word of x; each bound below is the first double of that high word, so `x < bound` /
// `x >= bound` is fdlibm's comparison exactly (0.9's `ix <= 0x3feccccc` is `x < 0x1.ccccdp-1`).
constexpr double kLgammaTiny = 0x1p-70;                // ix < 0x3b900000: -log(x)
constexpr double kLgammaBelowOneSplit = 0x1.ccccdp-1;  // ix <= 0x3feccccc: -log(x) plus a body about 1
constexpr double kLgammaBelowOneUpper = 0x1.76944p-1;  // ix >= 0x3FE76944: body 0 in 1 - x
constexpr double kLgammaBelowOneLower = 0x1.da661p-3;  // ix >= 0x3FCDA661: body 1 in x - (tc - 1), else body 2 in x
constexpr double kLgammaBelowTwoUpper = 0x1.bb4c3p+0;  // ix >= 0x3FFBB4C3: body 0 in 2 - x
constexpr double kLgammaBelowTwoLower = 0x1.3b4c4p+0;  // ix >= 0x3FF3B4C4: body 1 in x - tc, else body 2 in x - 1
constexpr double kLgammaRecurrenceEnd = 8.0;           // ix < 0x40200000: [2, 3) rational plus the product recurrence
constexpr double kLgammaAsymptoticEnd = 0x1p+58;       // ix < 0x43900000: the asymptotic series, else x (log x - 1)
constexpr double kLgammaTc = 1.46163214496836224576e+00;   // the minimum of Gamma on (0, inf)
constexpr double kLgammaTf = -1.21486290535849611461e-01;  // lgamma(tc)
constexpr double kLgammaTt = -3.63867699703950536541e-18;  // -(tail of tf)
// Body 0: a0..a11. Body 1: t0..t14. Body 2: u0..u5 over 1 + v1..v5. [2, 3): s0..s6 over 1 + r1..r6.
// Asymptotic: w0..w6. Each table is in fdlibm's index order; the Horner nesting is the evaluator's.
constexpr CoefficientTable<double, 12> kLgammaFdlibmA = {{
    7.72156649015328655494e-02, 3.22467033424113591611e-01, 6.73523010531292681824e-02, 2.05808084325167332806e-02,
    7.38555086081402883957e-03, 2.89051383673415629091e-03, 1.19270763183362067845e-03, 5.10069792153511336608e-04,
    2.20862790713908385557e-04, 1.08011567247583939954e-04, 2.52144565451257326939e-05, 4.48640949618915160150e-05}};
constexpr CoefficientTable<double, 15> kLgammaFdlibmT = {{
    4.83836122723810047042e-01, -1.47587722994593911752e-01, 6.46249402391333854778e-02, -3.27885410759859649565e-02,
    1.79706750811820387126e-02, -1.03142241298341437450e-02, 6.10053870246291332635e-03, -3.68452016781138256760e-03,
    2.25964780900612472250e-03, -1.40346469989232843813e-03, 8.81081882437654011382e-04, -5.38595305356740546715e-04,
    3.15632070903625950361e-04, -3.12754168375120860518e-04, 3.35529192635519073543e-04}};
constexpr CoefficientTable<double, 6> kLgammaFdlibmU = {{
    -7.72156649015328655494e-02, 6.32827064025093366517e-01, 1.45492250137234768737e+00, 9.77717527963372745603e-01,
    2.28963728064692451092e-01, 1.33810918536787660377e-02}};
// v1..v5 (fdlibm numbers them from 1).
constexpr CoefficientTable<double, 5> kLgammaFdlibmV = {{
    2.45597793713041134822e+00, 2.12848976379893395361e+00, 7.69285150456672783825e-01, 1.04222645593369134254e-01,
    3.21709242282423911810e-03}};
constexpr CoefficientTable<double, 7> kLgammaFdlibmS = {{
    -7.72156649015328655494e-02, 2.14982415960608852501e-01, 3.25778796408930981787e-01, 1.46350472652464452805e-01,
    2.66422703033638609560e-02, 1.84028451407337715652e-03, 3.19475326584100867617e-05}};
// r1..r6.
constexpr CoefficientTable<double, 6> kLgammaFdlibmR = {{
    1.39200533467621045958e+00, 7.21935547567138069525e-01, 1.71933865632803078993e-01, 1.86459191715652901344e-02,
    7.77942496381893596434e-04, 7.32668430744625636189e-06}};
constexpr CoefficientTable<double, 7> kLgammaFdlibmW = {{
    4.18938533204672725052e-01, 8.33333333333329678849e-02, -2.77777777728775536470e-03, 7.93650558643019558500e-04,
    -5.95187557450339963135e-04, 8.36339918996282139126e-04, -1.63092934096575273989e-03}};

// lgamma for x < 0 near its zeros and between them (templatemath.h's lgammaNegativePiece, KernelExprMath.cpp's
// composeLgammaNegativePieces). This project's own data, derived from mpmath (50+ digits) by the registered script
// lgamma_negative_cover (args "2:21" 2.0 24 tables 3.0); not taken from any libm. Elsewhere below 0 the reflection
// log(pi / |x sin(pi x)|) - lgamma(-x) is within 2 ulp; a piece covers each run of x in (-22, -2) where it is not.
//
// A piece is the Taylor expansion of lgamma about its centre c = centreHi + centreLo (centreLo the tail of c), in
// d = (x - centreHi) - centreLo: value = valueHi + (valueLo + (-poleTerm + d (b1 + d (b2 + ... + d b_degree)))),
// with valueHi + valueLo = lgamma(c) (0 for a piece centred on a zero of lgamma). A piece within 0.05 of the pole p
// of Gamma it sits next to (splitsPole) expands lgamma(x) + log|x - p| and subtracts the pole term
// log|(x - p) / poleOffset|, poleOffset = c - p: log1p(d / poleOffset) while |d / poleOffset| <= kLgammaNegativePoleNear,
// else log((x - p) / poleOffset) through the exact x - p (log1p(d / poleOffset) cancels 1 ulp from the pole). From
// k = 17 on, a zero is within half an ulp of the integer: those pieces centre on centreHi = p exactly, with the zero's
// offset in centreLo = poleOffset. A pole-free piece has poleOffset = pole = 0. Pieces ascend by low and do not overlap.
constexpr double kLgammaNegativePoleNear = 0.5;
constexpr int kLgammaNegativeMaxDegree = 24;
constexpr int kLgammaNegativePieceCount = 57;
struct LgammaNegativePiece {
  double low;
  double high;
  double centreHi;
  double centreLo;
  double poleOffset;
  double pole;
  double valueHi;
  double valueLo;
  bool splitsPole;
  int degree;
  double coefficients[kLgammaNegativeMaxDegree];  // b1..b_degree, zero past the degree
};
constexpr LgammaNegativePiece kLgammaNegativePieces[kLgammaNegativePieceCount] = {
    // root in (-22, -21), nearest pole -21, degree 6
    {-0x1.50158265fafdap+4, -0x1.5000000000001p+4, -0x1.5000000000000p+4, -0x1.71b8ef6dcf572p-66, -0x1.71b8ef6dcf572p-66, -0x1.5000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.88b8e93fd3b1dp+1, 0x1.9f26949ddea26p+0, -0x1.79dd8906ebfe7p-12, 0x1.1512099f997c0p-1, -0x1.f59ba62a9cc64p-23, 0x1.5b40ca93babfep-2}},
    // root in (-21, -20), nearest pole -21, degree 6
    {-0x1.4ffffffffffffp+4, -0x1.4fea7ef6ba320p+4, -0x1.5000000000000p+4, 0x1.71b8ef6dcf572p-66, 0x1.71b8ef6dcf572p-66, -0x1.5000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.88b8e93fd3b1dp+1, 0x1.9f26949ddea26p+0, -0x1.79dd8906ebfe5p-12, 0x1.1512099f997c0p-1, -0x1.f59ba62a9c0a3p-23, 0x1.5b40ca93babfep-2}},
    // root in (-21, -20), nearest pole -20, degree 6
    {-0x1.4015818154eb4p+4, -0x1.4000000000001p+4, -0x1.4000000000000p+4, -0x1.e542ba4020225p-62, -0x1.e542ba4020225p-62, -0x1.4000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.82a087b9bb505p+1, 0x1.9edc46d46fc25p+0, -0x1.9f9b652efc49ep-12, 0x1.1511de7d794e4p-1, -0x1.2f62b39b27f92p-22, 0x1.5b40ca7258293p-2}},
    // root in (-20, -19), nearest pole -20, degree 6
    {-0x1.3ffffffffffffp+4, -0x1.3fea5ef4bda7bp+4, -0x1.4000000000000p+4, 0x1.e542ba4020225p-62, 0x1.e542ba4020225p-62, -0x1.4000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.82a087b9bb505p+1, 0x1.9edc46d46fc25p+0, -0x1.9f9b652efc47dp-12, 0x1.1511de7d794e4p-1, -0x1.2f62b39b20427p-22, 0x1.5b40ca7258293p-2}},
    // root in (-20, -19), nearest pole -19, degree 6
    {-0x1.3016d4947252fp+4, -0x1.3000000000001p+4, -0x1.3000000000000p+4, -0x1.2f49b46814157p-57, -0x1.2f49b46814157p-57, -0x1.3000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.7c3a215354e9ep+1, 0x1.9e8a5b4f5109fp+0, -0x1.cb4c34b6d622ap-12, 0x1.1511aa0fb3780p-1, -0x1.727e921e48f70p-22, 0x1.5b40ca459aea3p-2}},
    // root in (-19, -18), nearest pole -19, degree 6
    {-0x1.2ffffffffffffp+4, -0x1.2fea79df830f7p+4, -0x1.3000000000000p+4, 0x1.2f49b46814157p-57, 0x1.2f49b46814157p-57, -0x1.3000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.7c3a215354e9ep+1, 0x1.9e8a5b4f5109fp+0, -0x1.cb4c34b6d5f9ap-12, 0x1.1511aa0fb3780p-1, -0x1.727e921daeb0ep-22, 0x1.5b40ca459aea3p-2}},
    // root in (-19, -18), nearest pole -18, degree 8
    {-0x1.2047ae147ae14p+4, -0x1.2000000000001p+4, -0x1.2000000000000p+4, -0x1.6827863b97d95p-53, -0x1.6827863b97d95p-53, -0x1.2000000000000p+4, 0x0p+0, 0x0p+0, true, 8,
     {0x1.757d7fa42c7e1p+1, 0x1.9e2f962b267d9p+0, -0x1.fe419e59f5004p-12, 0x1.151169b148fadp-1, -0x1.c939117378503p-22, 0x1.5b40ca08be371p-2, -0x1.44d89934d072dp-31, 0x1.010b36af1d0c1p-2}},
    // root in (-18, -17), nearest pole -18, degree 8
    {-0x1.1ffffffffffffp+4, -0x1.1fb851eb851ecp+4, -0x1.2000000000000p+4, 0x1.6827863b97d9ap-53, 0x1.6827863b97d9ap-53, -0x1.2000000000000p+4, 0x0p+0, 0x0p+0, true, 8,
     {0x1.757d7fa42c7e3p+1, 0x1.9e2f962b267d9p+0, -0x1.fe419e59f1f4bp-12, 0x1.151169b148fadp-1, -0x1.c9391168051bep-22, 0x1.5b40ca08be371p-2, -0x1.44d8829ad92cap-31, 0x1.010b36af1d0c1p-2}},
    // root in (-18, -17), nearest pole -17, degree 6
    {-0x1.101587a86429bp+4, -0x1.1000000000001p+4, -0x1.1000000000001p+4, 0x1.ab4e23f3d4bbcp-51, -0x1.952c77030ad11p-49, -0x1.1000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.6e610ddd100b1p+1, 0x1.9dca73673321ep+0, -0x1.1d1825ae0627cp-11, 0x1.151119c8624d8p-1, -0x1.1d6faa1bb114fp-21, 0x1.5b40c9b48ee97p-2}},
    // root in (-17, -16), nearest pole -17, degree 6
    {-0x1.0ffffffffffffp+4, -0x1.0fea5ef4bda7bp+4, -0x1.0ffffffffffffp+4, -0x1.ab4e23f3d49f1p-51, 0x1.952c77030ad84p-49, -0x1.1000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.6e610ddd100dap+1, 0x1.9dca73673321ep+0, -0x1.1d1825adeabf8p-11, 0x1.151119c8624d8p-1, -0x1.1d6fa9b4a43e0p-21, 0x1.5b40c9b48ee97p-2}},
    // root in (-17, -16), nearest pole -16, degree 6
    {-0x1.001a6dc56baf8p+4, -0x1.0000000000001p+4, -0x1.000000000000dp+4, -0x1.cfe7ce6768509p-50, -0x1.ae7f3e733b428p-45, -0x1.0000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.66d98655886f1p+1, 0x1.9d591113eeeccp+0, -0x1.40aa720083a7ap-11, 0x1.1510b5587bc16p-1, -0x1.690f39c9a8b2ap-21, 0x1.5b40c93deefe0p-2}},
    // root in (-16, -15), nearest pole -16, degree 6
    {-0x1.fffffffffffffp+3, -0x1.ffbf5a3a9a3bbp+3, -0x1.fffffffffffe5p+3, -0x1.80c18cc43ea26p-53, 0x1.ae7f3e733bc16p-45, -0x1.0000000000000p+4, 0x0p+0, 0x0p+0, true, 6,
     {0x1.66d98655889a8p+1, 0x1.9d591113eeeccp+0, -0x1.40aa71feb1bbep-11, 0x1.1510b5587bc16p-1, -0x1.690f32f1ce6f0p-21, 0x1.5b40c93deefe0p-2}},
    // root in (-16, -15), nearest pole -15, degree 6
    {-0x1.e02b109f5654dp+3, -0x1.e000000000001p+3, -0x1.e0000000001aep+3, -0x1.fcf9ccde87210p-51, -0x1.ae7f3e7337a1dp-41, -0x1.e000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.5ed986558729bp+1, 0x1.9cd91113eeed3p+0, -0x1.6b551cb8d4b3fp-11, 0x1.151035587bc16p-1, -0x1.cf75d382f3f94p-21, 0x1.5b40c89344536p-2}},
    // root in (-15, -14), nearest pole -15, degree 6
    {-0x1.dffffffffffffp+3, -0x1.dfd4f8d95e15fp+3, -0x1.dfffffffffe52p+3, 0x1.fcf9ccfd8867ep-51, 0x1.ae7f3e733f622p-41, -0x1.e000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.5ed9865589dffp+1, 0x1.9cd91113eeec5p+0, -0x1.6b551c9bb604ep-11, 0x1.151035587bc16p-1, -0x1.cf7566054ff52p-21, 0x1.5b40c89344536p-2}},
    // root in (-15, -14), nearest pole -14, degree 6
    {-0x1.c02b5d8013383p+3, -0x1.c000000000001p+3, -0x1.c000000001939p+3, -0x1.d2a2f4a73af63p-51, -0x1.93974a8bd29cfp-37, -0x1.c000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.5650fdccebac8p+1, 0x1.9c476e602a1e8p+0, -0x1.9f1d2fecc9857p-11, 0x1.150f8fa50da76p-1, -0x1.2e6f5dec6817bp-20, 0x1.5b40c797e47aap-2}},
    // root in (-14, -13), nearest pole -14, degree 6
    {-0x1.bffffffffffffp+3, -0x1.bfd4ddee98ca7p+3, -0x1.bffffffffe6c7p+3, 0x1.d2a30f3dae0fbp-51, 0x1.93974a8c3cf6cp-37, -0x1.c000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.5650fdcd144c0p+1, 0x1.9c476e602a0f3p+0, -0x1.9f1d2e37fe497p-11, 0x1.150f8fa50da75p-1, -0x1.2e6c28be1c4afp-20, 0x1.5b40c797e47aap-2}},
    // root in (-14, -13), nearest pole -13, degree 6
    {-0x1.a02bcaf80f7eap+3, -0x1.a000000000001p+3, -0x1.a000000016124p+3, -0x1.84e03341ee8ddp-51, -0x1.612461380cd08p-33, -0x1.a000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.4d2c6b82bf80cp+1, 0x1.9ba03f5af11a8p+0, -0x1.decd9e87849f2p-11, 0x1.150eb5484ac04p-1, -0x1.9256d9d750254p-20, 0x1.5b40c61b9d7e5p-2}},
    // root in (-13, -12), nearest pole -13, degree 6
    {-0x1.9ffffffffffffp+3, -0x1.9fc985f06f694p+3, -0x1.9fffffffe9edcp+3, 0x1.84f40342d001cp-51, 0x1.6124613d00d0bp-33, -0x1.a000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.4d2c6b84f7533p+1, 0x1.9ba03f5af022dp+0, -0x1.decd86a47a2aep-11, 0x1.150eb5484abeep-1, -0x1.9229f14f5c206p-20, 0x1.5b40c61b9d7e5p-2}},
    // root in (-13, -12), nearest pole -12, degree 8
    {-0x1.8083e425aee64p+3, -0x1.8000000000001p+3, -0x1.800000011eed9p+3, 0x1.19d5307e1fb5ep-53, -0x1.1eed8ee62acf8p-29, -0x1.8000000000000p+3, 0x0p+0, 0x0p+0, true, 8,
     {0x1.4353cdeb9ebf0p+1, 0x1.9ade5a9f225e2p+0, -0x1.172cfbd02ad41p-10, 0x1.150d8f92eb9d4p-1, -0x1.11fe4db157c1ep-19, 0x1.5b40c3ca67b9ap-2, -0x1.6422c63ad0dacp-27, 0x1.010b36a92f62ap-2}},
    // root in (-12, -11), nearest pole -12, degree 8
    {-0x1.7ffffffffffffp+3, -0x1.7f346dc5d6388p+3, -0x1.7ffffffee1127p+3, -0x1.ce1f7906b30f5p-54, 0x1.1eed8f18f0438p-29, -0x1.8000000000000p+3, 0x0p+0, 0x0p+0, true, 8,
     {0x1.4353ce0866d9ep+1, 0x1.9ade5a9f13b35p+0, -0x1.172c608d0b790p-10, 0x1.150d8f92eb855p-1, -0x1.10da663f984aap-19, 0x1.5b40c3ca67b97p-2, -0x1.1026e0cd8abcep-29, 0x1.010b36a92f62ap-2}},
    // root in (-12, -11), nearest pole -11, degree 8
    {-0x1.60c8b43958106p+3, -0x1.6000000000001p+3, -0x1.6000000d7322ap+3, -0x1.8aecb2d37ff52p-51, -0x1.ae6454c576597p-26, -0x1.6000000000000p+3, 0x0p+0, 0x0p+0, true, 8,
     {0x1.38a922a307258p+1, 0x1.99facc669f6cdp+0, -0x1.49c1b3b5b126fp-10, 0x1.150bfb07dc8dfp-1, -0x1.8424978cac210p-19, 0x1.5b40c00b7cf06p-2, -0x1.03b530b129299p-24, 0x1.010b36a430da8p-2}},
    // root in (-11, -10), nearest pole -11, degree 6
    {-0x1.5ffffffffffffp+3, -0x1.5fd34479657b3p+3, -0x1.5ffffff28cdd4p+3, 0x1.c9924a65aa486p-53, 0x1.ae64583932495p-26, -0x1.6000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.38a923fba91f7p+1, 0x1.99facc65cf896p+0, -0x1.49ba6c9ad9629p-10, 0x1.150bfb07dafd4p-1, -0x1.7675be5d7b6f1p-19, 0x1.5b40c00b7cec6p-2}},
    // root in (-11, -10), nearest pole -10, degree 6
    {-0x1.402ecc75d864cp+3, -0x1.4000000000001p+3, -0x1.40000093f2777p+3, -0x1.927b45d95e154p-52, -0x1.27e4eee649ed1p-22, -0x1.4000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.2d06333293148p+1, 0x1.98ebfd14d45dfp+0, -0x1.8b8cb791b9002p-10, 0x1.1509be13e32e1p-1, -0x1.379e1a2f2216ep-18, 0x1.5b40b9bb3ba42p-2}},
    // root in (-10, -9), nearest pole -10, degree 8
    {-0x1.3ffffffffffffp+3, -0x1.3f45a1cac0830p+3, -0x1.3fffff6c0d7c0p+3, 0x1.197cea8c42d7dp-51, 0x1.27e50808cbe75p-22, -0x1.4000000000000p+3, 0x0p+0, 0x0p+0, true, 8,
     {0x1.2d0641f7c0b84p+1, 0x1.98ebfd0a1e4ddp+0, -0x1.8b3caa1002fbfp-10, 0x1.1509be13ca705p-1, -0x1.d8b8e213b921ep-19, 0x1.5b40b9bb3b582p-2, 0x1.1fb60b7a21251p-21, 0x1.010b369a2f2f6p-2}},
    // root in (-10, -9), nearest pole -9, degree 8
    {-0x1.20810624dd2f2p+3, -0x1.2000000000001p+3, -0x1.200005c7768fbp+3, -0x1.b5b610ffb70d4p-54, -0x1.71dda3ec36b6cp-19, -0x1.2000000000000p+3, 0x0p+0, 0x0p+0, true, 8,
     {0x1.20392429c44cbp+1, 0x1.97a44f3c7d767p+0, -0x1.e4568e0c14054p-10, 0x1.1506773885d1dp-1, -0x1.883e56692e76ap-17, 0x1.5b40ae8cd6d53p-2, -0x1.75819d08ec0c1p-18, 0x1.010b3685df871p-2}},
    // root in (-9, -8), nearest pole -9, degree 10
    {-0x1.1ffffffffffffp+3, -0x1.1ee703afb7e91p+3, -0x1.1ffffa3884bd0p+3, -0x1.ff90c9d2ae925p-53, 0x1.71ded0bf801bdp-19, -0x1.2000000000000p+3, 0x0p+0, 0x0p+0, true, 10,
     {0x1.2039b767311acp+1, 0x1.97a44eb9b4e9dp+0, -0x1.e1361072ee467p-10, 0x1.1506773715362p-1, -0x1.fec299979c39cp-22, 0x1.5b40ae8cd1726p-2, 0x1.713efabacd9abp-18, 0x1.010b3685df7dbp-2, 0x1.723981e5f4bb6p-18, 0x1.9a01e388200cep-3}},
    // root in (-9, -8), nearest pole -8, degree 12
    {-0x1.02573eab367a2p+3, -0x1.0000000000001p+3, -0x1.000034028b3f9p+3, -0x1.f60cb3cec1cedp-52, -0x1.a01459fc9f60dp-16, -0x1.0000000000000p+3, 0x0p+0, 0x0p+0, true, 12,
     {0x1.11fdf6403b368p+1, 0x1.960fc6d25f64cp+0, -0x1.345ab699b6d39p-9, 0x1.150178ce03d3fp-1, -0x1.f6bba0a78bd17p-15, 0x1.5b4099ca897eap-2, -0x1.a24b08c5066d7p-15, 0x1.010b36b20178fp-2, -0x1.a07f579d05bf4p-15, 0x1.9a01e46cca350p-3, -0x1.a02e9324c83f1p-15, 0x1.556ad744ff37ap-3}},
    // root in (-8, -7), nearest pole -8, degree 6
    {-0x1.fffffffffffffp+2, -0x1.ffa13c024150bp+2, -0x1.ffff97f8159cfp+2, -0x1.e54f415a91586p-55, 0x1.a01fa98c3c356p-16, -0x1.0000000000000p+3, 0x0p+0, 0x0p+0, true, 6,
     {0x1.12031e45f8cb1p+1, 0x1.960fc1151518dp+0, -0x1.2648c2582e2f1p-9, 0x1.150178b9d88acp-1, 0x1.57e6c02cf5ca4p-15, 0x1.5b4099ca2f658p-2}},
    // root in (-8, -7), nearest pole -7, degree 8
    {-0x1.c0ce703afb7e8p+2, -0x1.c000000000001p+2, -0x1.c0033fdedfe1fp+2, 0x1.20bb7d2324678p-52, -0x1.9fef6ff0f5be9p-13, -0x1.c000000000000p+2, 0x0p+0, 0x0p+0, true, 8,
     {0x1.01ec063d8b323p+1, 0x1.940fe3821eb07p+0, -0x1.bae799de1b571p-9, 0x1.14f97fe47b15ap-1, -0x1.b77a2196083edp-12, 0x1.5b40816654d7fp-2, -0x1.a1c47845a6941p-12, 0x1.010b4d9b02877p-2}},
    // root in (-7, -6), nearest pole -7, degree 6
    {-0x1.bffffffffffffp+2, -0x1.bf765fd8adabap+2, -0x1.bffcbf76b86f0p+2, 0x1.853b29347b806p-57, 0x1.a044a3c880185p-13, -0x1.c000000000000p+2, 0x0p+0, 0x0p+0, true, 6,
     {0x1.021512691609cp+1, 0x1.940fa897d8224p+0, -0x1.4a5b34efff42dp-9, 0x1.14f97eddcf07fp-1, 0x1.9727f68b551f4p-12, 0x1.5b408167be496p-2}},
    // root in (-7, -6), nearest pole -6, degree 8
    {-0x1.810301da54719p+2, -0x1.8000000000001p+2, -0x1.8016b25897c8dp+2, 0x1.27e0f49a4ba72p-54, -0x1.6b25897c8ced8p-10, -0x1.8000000000000p+2, 0x0p+0, 0x0p+0, true, 8,
     {0x1.de520e595d9c2p+0, 0x1.917481c282d03p+0, -0x1.c56dc7c2bca4bp-8, 0x1.14ed20caf47e4p-1, -0x1.750c2a0b1e1e4p-9, 0x1.5b439923e0befp-2, -0x1.6cace542d8088p-9, 0x1.010fbc9b50356p-2}},
    // root in (-6, -5), nearest pole -6, degree 8
    {-0x1.7ffffffffffffp+2, -0x1.7efcde53788bcp+2, -0x1.7fe92f591f40dp+2, -0x1.7dd4ed62cbd32p-52, 0x1.6d0a6e0bf2a09p-10, -0x1.8000000000000p+2, 0x0p+0, 0x0p+0, true, 8,
     {0x1.e08d03b56ed40p+0, 0x1.91725e8baa807p+0, -0x1.dc9f52b51b779p-11, 0x1.14ed176a3dc2ap-1, 0x1.6fc5cb092dbc6p-9, 0x1.5b43a23633072p-2, 0x1.6e7f731c2ce66p-9, 0x1.010fc8bc1db9dp-2}},
    // root in (-6, -5), nearest pole -5, degree 10
    {-0x1.42aa64c2f837bp+2, -0x1.4000000000001p+2, -0x1.4086a57f0b6d9p+2, -0x1.95262b72ca9cap-55, -0x1.0d4afe16db219p-7, -0x1.4000000000000p+2, 0x0p+0, 0x0p+0, true, 10,
     {0x1.ae39c1fb52be3p+0, 0x1.8dfbffa392dafp+0, -0x1.7ccbf310a8157p-6, 0x1.14ffdd8c144b1p-1, -0x1.12f522e10f46fp-6, 0x1.5bbba052879c9p-2, -0x1.0e9f698f94937p-6, 0x1.01aac90cc3e50p-2, -0x1.0de50be87aa5dp-6, 0x1.9b87d490f96a6p-3}},
    // root in (-5, -4), nearest pole -5, degree 13
    {-0x1.3ffffffffffffp+2, -0x1.3afb7e90ff973p+2, -0x1.3f7577a6eeafdp+2, 0x1.5de5eab7f12cfp-53, 0x1.1510b222a0657p-7, -0x1.4000000000000p+2, 0x0p+0, 0x0p+0, true, 13,
     {0x1.bb7ead068cb81p+0, 0x1.8deaecb1b44a5p+0, 0x1.a442703259639p-7, 0x1.1501ec1270324p-1, 0x1.1921ffc0358b1p-6, 0x1.5bc2e4e5a68d5p-2, 0x1.166b63b360fb2p-6, 0x1.01b422f26b6dcp-2, 0x1.15b43796e0ec5p-6, 0x1.9b9eaf6c3aa1ap-3, 0x1.15a6199550f6bp-6, 0x1.5752c1593b004p-3, 0x1.15c6b287a5cb2p-6}},
    // root in (-5, -4), nearest pole -4, degree 13
    {-0x1.06f4f0d844d01p+2, -0x1.0056d5cfaacdap+2, -0x1.0284e78599581p+2, 0x1.e78c1e9e43cfep-53, -0x1.4273c2ccac062p-5, -0x1.0000000000000p+2, 0x0p+0, 0x0p+0, true, 13,
     {0x1.629a20aa6854cp+0, 0x1.8a4ef90ed8703p+0, -0x1.7f6f92c4013e1p-4, 0x1.18afa07cacf20p-1, -0x1.4c0a16aaada81p-4, 0x1.667dcaaed7055p-2, -0x1.49d46724fa6a7p-4, 0x1.0f8a7a4ae4e1cp-2, -0x1.4c0bd28f3a75ep-4, 0x1.bda16b7049d0fp-3, -0x1.4fbc36c84273cp-4, 0x1.7fcddf3df2d9ep-3, -0x1.5454c27001586p-4}},
    // root in (-4, -3), nearest pole -4, degree 15
    {-0x1.ff8a0902de00cp+1, -0x1.ef64e5ec10ee3p+1, -0x1.fa471547c2fe5p+1, -0x1.70d4561291237p-56, 0x1.6e3aae0f406bdp-5, -0x1.0000000000000p+2, 0x0p+0, 0x0p+0, true, 15,
     {0x1.a4b8bccdefc90p+0, 0x1.8a28880247c1ap+0, 0x1.6ce6691c0062ep-4, 0x1.19d85f48d1bf5p-1, 0x1.79435ecd7b5e4p-4, 0x1.69cadac15a005p-2, 0x1.7899b238ac481p-4, 0x1.13d262fc4c786p-2, 0x1.7c3a0d489cdf1p-4, 0x1.c83ab544c9623p-3, 0x1.81c1747e0d308p-4, 0x1.8c86ce1f25512p-3, 0x1.8893f44b3bd47p-4, 0x1.64d541cb5745bp-3, 0x1.9092d0e22005fp-4}},
    // mid in (-4, -3), nearest pole -4, degree 11
    {-0x1.eee978d4fdf3bp+1, -0x1.ed810624dd2f1p+1, -0x1.ee353f7ced916p+1, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.ee629d9fc5df1p-1, 0x1.841b1eb75d06dp-55, false, 11,
     {-0x1.5064e9cdac200p+2, 0x1.b795a91b44785p+4, -0x1.ef3a092d110fap+6, 0x1.4f2c4db62973cp+9, -0x1.e1c23bdcbc0a3p+11, 0x1.691174363dbb7p+14, -0x1.164f1dd6b6000p+17, 0x1.b5fcd7b365b48p+19, -0x1.5e1c1e97848e1p+22, 0x1.1b5cc0065e53ep+25, -0x1.cf50284840f37p+27}},
    // mid in (-4, -3), nearest pole -3, degree 20
    {-0x1.afa3b41664372p+1, -0x1.a29d5554574fep+1, -0x1.a92084b55dc38p+1, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.cbe4a22b9798ap-1, -0x1.87c47754fe537p-55, false, 20,
     {0x1.a8d8901d32248p+1, 0x1.b068735e6faddp+2, 0x1.21e4d95433c56p+3, 0x1.8c444178801d9p+4, 0x1.c869680b29838p+5, 0x1.3271bbfdb9106p+7, 0x1.91f49c3cb6a1cp+8, 0x1.13cfae5e1d47ap+10, 0x1.7c18a7d20c6d9p+11, 0x1.0aa36bbf6ebb2p+13, 0x1.78e528cc97c6dp+14, 0x1.0cebf8750571ap+16, 0x1.8238778ab543fp+17, 0x1.1711b26c944c3p+19, 0x1.954e589b6a04fp+20, 0x1.27a7c07599026p+22, 0x1.b104719f38331p+23, 0x1.3e345af84dd60p+25, 0x1.d51ccccaf06cfp+26, 0x1.5ac17bb3b8a45p+28}},
    // mid in (-4, -3), nearest pole -3, degree 21
    {-0x1.a29d5554574fdp+1, -0x1.98250e7beaa04p+1, -0x1.9d6131e820f81p+1, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.0e0e4a9d0484dp-1, 0x1.f75c112ed2267p-55, false, 21,
     {0x1.392c607f24da8p+2, 0x1.6608ecf115d65p+3, 0x1.af71527c56497p+4, 0x1.6bbe334ea7d67p+6, 0x1.3943c64f8daeep+8, 0x1.1d29850597eabp+10, 0x1.09f8e6dd34e46p+12, 0x1.fb193ad364473p+13, 0x1.eaea8fc9a4109p+15, 0x1.e13de6d9d23a2p+17, 0x1.dc822bf051926p+19, 0x1.dbc20bed219eap+21, 0x1.de5440731c57ep+23, 0x1.e3c6f00888cf5p+25, 0x1.ebcbd2e5726e3p+27, 0x1.f62e1e0d73045p+29, 0x1.0165aa4ed2636p+32, 0x1.08c75fa6dfbf5p+34, 0x1.1137262dcc91dp+36, 0x1.1ab437ed4d2cbp+38, 0x1.254154aad33aap+40}},
    // mid in (-4, -3), nearest pole -3, degree 12
    {-0x1.98250e7beaa03p+1, -0x1.95ea8af84f111p+1, -0x1.9707ccba1cd8ap+1, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.0351fee9db0ddp-2, 0x1.f9be70cc49f03p-57, false, 12,
     {0x1.9090ff48db167p+2, 0x1.110c13583e677p+4, 0x1.c643ae1aee918p+5, 0x1.de89664174b54p+7, 0x1.090b4e4db25c9p+10, 0x1.330ff4b3c312dp+12, 0x1.6da5c4ff53a24p+14, 0x1.bc8f50fb782ecp+16, 0x1.12880754a6ecap+19, 0x1.574e852729432p+21, 0x1.b1a5b8ff5a5c5p+23, 0x1.1429b65dc7247p+26}},
    // root in (-4, -3), nearest pole -3, degree 22
    {-0x1.95ea8af84f110p+1, -0x1.90bf28bf0c329p+1, -0x1.9260dbc9e59afp+1, -0x1.f717cd335a7b3p-53, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, false, 22,
     {0x1.f20a65f2fac55p+2, 0x1.9d4d2977150efp+4, 0x1.c1137124d5c5bp+6, 0x1.267203d776b0ep+9, 0x1.99a6337da39ddp+11, 0x1.293c3f78d3bdbp+14, 0x1.bb97aa0b71e45p+16, 0x1.51ea3345f5349p+19, 0x1.057f65c64b21bp+22, 0x1.99c8650e3a38bp+24, 0x1.44520c3a4bb84p+27, 0x1.02d2219647af7p+30, 0x1.9ffcd984abdd5p+32, 0x1.50494b0fb07d3p+35, 0x1.113fdd5c69526p+38, 0x1.be0a490c4df0cp+40, 0x1.6d79c294fad34p+43, 0x1.2c80a95baf903p+46, 0x1.efb0bc8c60f24p+48, 0x1.99f734dc99d8bp+51, 0x1.53ea7bed84bfap+54, 0x1.1a79da764eef5p+57}},
    // mid in (-4, -3), nearest pole -3, degree 15
    {-0x1.90bf28bf0c328p+1, -0x1.8e3d2747d33e7p+1, -0x1.8f7e28036fb88p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.8528320d46381p-3, -0x1.e25ebdfafebcfp-57, false, 15,
     {0x1.24ca6fc4e6d3cp+3, 0x1.1d7cc03b6cbaep+5, 0x1.776485b307b04p+7, 0x1.235c4e104beb5p+10, 0x1.e12a904ae8cdcp+12, 0x1.9e1df89a319c6p+15, 0x1.6e931cac14574p+18, 0x1.4b41001eb481dp+21, 0x1.30166517cdb31p+24, 0x1.1aa36ec5e12fcp+27, 0x1.095b16f656552p+30, 0x1.f66985b11eab2p+32, 0x1.def2a3896a865p+35, 0x1.cb4c099aa9611p+38, 0x1.bab6127bff8b7p+41}},
    // mid in (-4, -3), nearest pole -3, degree 20
    {-0x1.8e3d2747d33e6p+1, -0x1.8a36560a8d8afp+1, -0x1.8c39bea93064bp+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.cd59142854f6cp-2, -0x1.ad9f62cc0458cp-56, false, 20,
     {0x1.6df8acbe6f2e6p+3, 0x1.c2c43a139a43bp+5, 0x1.7e5627088b1d9p+8, 0x1.7793b584ef733p+11, 0x1.8924d49c91183p+14, 0x1.acc571708efaap+17, 0x1.e0fb750b33a40p+20, 0x1.136577b43adeep+24, 0x1.405fa2938959bp+27, 0x1.795ae7c22a885p+30, 0x1.c0f600768b401p+33, 0x1.0d4d8af053d01p+37, 0x1.4555998303e27p+40, 0x1.8b5cfdb5b5549p+43, 0x1.e2ee0e065379ep+46, 0x1.284326a964490p+50, 0x1.6cebb279c5cfbp+53, 0x1.c30d218497eb6p+56, 0x1.179e548391c9bp+60, 0x1.5ba60b4ab9b00p+63}},
    // mid in (-4, -3), nearest pole -3, degree 21
    {-0x1.8a36560a8d8aep+1, -0x1.8709a891ac03fp+1, -0x1.889fff4e1cc77p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.a7d6310eaf37bp-1, 0x1.7a2ad0995bfc5p-56, false, 21,
     {0x1.fc960a7662915p+3, 0x1.be919a947b30ap+6, 0x1.1056a013c397ep+10, 0x1.7afac46740be2p+13, 0x1.193369ecf8336p+17, 0x1.b2b529151e02dp+20, 0x1.599b3f9539707p+24, 0x1.187e1664c81cbp+28, 0x1.ce8507c989c7bp+31, 0x1.821a94e99d9f7p+35, 0x1.4591a03a0db18p+39, 0x1.14d0003bbcfbdp+43, 0x1.da01dcf4b51c5p+46, 0x1.984155ebe269cp+50, 0x1.616d5b3b20aabp+54, 0x1.33540f0c370dfp+58, 0x1.0c4a56b171454p+62, 0x1.d60c7d72a344fp+65, 0x1.9d0a84f72182fp+69, 0x1.6bf49b63de1a6p+73, 0x1.4181c9275639dp+77}},
    // mid in (-4, -3), nearest pole -3, degree 7
    {-0x1.8709a891ac03ep+1, -0x1.84e219652bd3dp+1, -0x1.85f5e0fb6bebep+1, 0x0p+0, -0x1.7d783edafaf80p-5, -0x1.8000000000000p+1, 0x1.384ae763a7f98p+0, 0x1.4974bbcb35d98p-55, true, 7,
     {0x1.1da736d841d16p+0, 0x1.830da3dc890fcp+0, -0x1.d4eecae9a4667p-4, 0x1.19d8061b79a97p-1, -0x1.8b2935772a622p-4, 0x1.6b02183661563p-2, -0x1.891fa63fbaf3ep-4}},
    // mid in (-3, -2), nearest pole -3, degree 8
    {-0x1.7c369d0369d03p+1, -0x1.7940dbfc96107p+1, -0x1.7abbbc7ffff05p+1, 0x0p+0, 0x1.5110e00003ec0p-5, -0x1.8000000000000p+1, 0x1.73fea74011ce2p+0, -0x1.167bfc1e1df7cp-57, true, 8,
     {0x1.61403bca2ffd0p+0, 0x1.81c220374a7bap+0, 0x1.36d562f06c3f0p-4, 0x1.1884dd58ace04p-1, 0x1.599b5b088dc96p-4, 0x1.677fd7ee6fe97p-2, 0x1.594f2481bd4fcp-4, 0x1.10e74bca7444cp-2}},
    // mid in (-3, -2), nearest pole -3, degree 23
    {-0x1.7940dbfc96106p+1, -0x1.75bb429becb19p+1, -0x1.777e0f4c41610p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.026b33fd11593p+0, 0x1.1b8086f8ae930p-54, false, 23,
     {-0x1.b2d95c07532b1p+3, 0x1.cac9a2cc97b95p+6, -0x1.1bc768d44d976p+10, 0x1.90561891d6715p+13, -0x1.2d25ce427ae9cp+17, 0x1.d7f7dbe3dae08p+20, -0x1.7c687ee685cdbp+24, 0x1.38ff8d017c8a4p+28, -0x1.059f184f5ce81p+32, 0x1.bad29c21175c3p+35, -0x1.7a8c5669fa7edp+39, 0x1.464cb5f51a3ccp+43, -0x1.1b3ac0f780052p+47, 0x1.ee9d9754e9014p+50, -0x1.b21949fe95fb8p+54, 0x1.7eafe6c264e62p+58, -0x1.52aff1f609348p+62, 0x1.2cc983bf7e43fp+66, -0x1.0bf4886435220p+70, 0x1.debd76402cf21p+73, -0x1.acbd8fe5b37d4p+77, 0x1.80d5e155b9accp+81, -0x1.5a2446e5d8737p+85}},
    // mid in (-3, -2), nearest pole -3, degree 24
    {-0x1.75bb429becb18p+1, -0x1.6fd69c9b20001p+1, -0x1.72c8ef9b8658dp+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.3fd3fed07d015p-1, 0x1.c72e8210bfc8cp-58, false, 24,
     {-0x1.03c22b499fa01p+3, 0x1.8389b342a8ae6p+5, -0x1.2eae9c2311ac5p+8, 0x1.131f67af5530bp+11, -0x1.0a67c184a4c64p+14, 0x1.0ccb149fa0cf0p+17, -0x1.16f224c5026dfp+20, 0x1.27838b376f75bp+23, -0x1.3e08fab2b8167p+26, 0x1.5a8d13ccf161ep+29, -0x1.7d7034d96713fp+32, 0x1.a756158302ad1p+35, -0x1.d91f3831dd105p+38, 0x1.09f47a770c50ap+42, -0x1.2c88e39332bb3p+45, 0x1.55206ccb96e07p+48, -0x1.84b8388ab3151p+51, 0x1.bc7d99360aac2p+54, -0x1.fdd63cb0f0cc2p+57, 0x1.2535088677a6bp+61, -0x1.521792e93dfbfp+64, 0x1.86bbeff6c4095p+67, -0x1.c481f5294b149p+70, 0x1.068519037a013p+74}},
    // mid in (-3, -2), nearest pole -3, degree 21
    {-0x1.6fd69c9b20000p+1, -0x1.68edf37d6f5d1p+1, -0x1.6c62480c47ae9p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.3f766c0944b87p-2, -0x1.b592864ba2666p-58, false, 21,
     {-0x1.334b21716f7b8p+2, 0x1.6dd81633b4cf1p+4, -0x1.71148deb3c672p+6, 0x1.c5e92ff542453p+8, -0x1.27b4ce906374ep+11, 0x1.921201b5d1426p+13, -0x1.19168f7116197p+16, 0x1.913a579ca6a8cp+18, -0x1.22e6b6bfe35a4p+21, 0x1.ab18a27e25d53p+23, -0x1.3cb1cf08e404bp+26, 0x1.d993709f31e7cp+28, -0x1.648fe17d29e50p+31, 0x1.0e0effb11fd16p+34, -0x1.9b2e2aff3da46p+36, 0x1.3a6bb64e64c71p+39, -0x1.e2bf4dbe888d6p+41, 0x1.73e1803f2cb46p+44, -0x1.1f5cd65382f97p+47, 0x1.bd56fbf85545ep+49, -0x1.59f279318d310p+52}},
    // mid in (-3, -2), nearest pole -3, degree 16
    {-0x1.68edf37d6f5d0p+1, -0x1.64357fe206185p+1, -0x1.6691b9afbababp+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.125975cc1f64dp-3, 0x1.b10758b322b4fp-63, false, 16,
     {-0x1.94fbb8a056d3bp+1, 0x1.c989d9d85aec5p+3, -0x1.503fbab881b79p+5, 0x1.42711ec1d3d5dp+7, -0x1.42c59ad2fe847p+9, 0x1.52d2cf01d3557p+11, -0x1.6d53ecae94b70p+13, 0x1.9243a938fdcffp+15, -0x1.c1ed33e58dcb7p+17, 0x1.fd89c186c87e9p+19, -0x1.236fc730166f0p+22, 0x1.502904afff07ep+24, -0x1.86755cf9c006bp+26, 0x1.c83a0ec7b75a7p+28, -0x1.0be743ed43bf1p+31, 0x1.3c09e067aa241p+33}},
    // mid in (-3, -2), nearest pole -3, degree 11
    {-0x1.64357fe206184p+1, -0x1.62319fbbe85ccp+1, -0x1.63338fcef73a8p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.ead41d92de0efp-5, -0x1.f7ec2257d7fb5p-59, false, 11,
     {-0x1.3e855ffbb1d26p+1, 0x1.7193d4ea034a0p+3, -0x1.cb5d014e3c1f9p+4, 0x1.89a69c4ddfac7p+6, -0x1.5a43cb3c2a0d3p+8, 0x1.4170bffd97dd3p+10, -0x1.31e6a8f25ae13p+12, 0x1.297bc652ed427p+14, -0x1.25ce49ea6df05p+16, 0x1.25d36302241b4p+18, -0x1.28ce7cb0c5a27p+20}},
    // root in (-3, -2), nearest pole -3, degree 23
    {-0x1.62319fbbe85cbp+1, -0x1.59904f78b7678p+1, -0x1.5fb410a1bd901p+1, 0x1.a19a96d2e6f85p-54, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, false, 23,
     {-0x1.ea12da904b18cp+0, 0x1.3267f3c265a52p+3, -0x1.4185ac30c8bf2p+4, 0x1.f504accc9f19bp+5, -0x1.8588458207eacp+7, 0x1.4373f7cc709b3p+9, -0x1.12239bdd6c013p+11, 0x1.dba65e27421c4p+12, -0x1.a2d2504d7e987p+14, 0x1.7581739ee6087p+16, -0x1.506c65fad617ep+18, 0x1.318ef724f780ep+20, -0x1.17767260da07ap+22, 0x1.011e34454c6c3p+24, -0x1.db8b9e6a8c538p+25, 0x1.b9bab1f9b6834p+27, -0x1.9bed47276f3fdp+29, 0x1.81780ebc26f0ep+31, -0x1.69d3c3d06ea2ap+33, 0x1.54943182b9752p+35, -0x1.4161becbaa4abp+37, 0x1.2ff4c046bf0d3p+39, -0x1.2012017bae3e2p+41}},
    // mid in (-3, -2), nearest pole -3, degree 24
    {-0x1.59904f78b7677p+1, -0x1.457ef9174f21dp+1, -0x1.4f87a4480344ap+1, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.e36343bf02c09p-4, 0x1.5b0a0688536afp-60, false, 24,
     {-0x1.dd6b34f237fccp-4, 0x1.64625a91f9c56p+2, -0x1.34bb594a13db9p+2, 0x1.bea69d7ecb178p+3, -0x1.78d0024d8f3d0p+4, 0x1.dbad86f742245p+5, -0x1.efde8dbad5ec4p+6, 0x1.2d4d489b02f1cp+8, -0x1.56fdceb987d38p+9, 0x1.9f4ba4161ee28p+10, -0x1.ecdf236f8c781p+11, 0x1.2c5af27e41de2p+13, -0x1.6c89f952d3d42p+14, 0x1.c01bfce894eabp+15, -0x1.13af9bafa8f7ep+17, 0x1.559771b6693bdp+18, -0x1.a8422f3f0f05ep+19, 0x1.08a0f3ff8af04p+21, -0x1.4af42f29c41d1p+22, 0x1.9f3260a55986ep+23, -0x1.0509fa8a508fep+25, 0x1.490665da73512p+26, -0x1.9f8b1ae9dc0b2p+27, 0x1.06ea6a1f5038ep+29}},
    // root in (-3, -2), nearest pole -2, degree 23
    {-0x1.457ef9174f21cp+1, -0x1.34f69f4edf200p+1, -0x1.3a7fc9600f86cp+1, -0x1.55f64f98af8d0p-55, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, false, 23,
     {0x1.83fe966af535fp+0, 0x1.36eebb002f55dp+2, 0x1.694a6058a7858p+0, 0x1.1718d7ca09e5bp+3, 0x1.7339fe04b2764p+2, 0x1.8d32f682aa0bdp+4, 0x1.809f04ee6e0fap+4, 0x1.48eaa81657361p+6, 0x1.9297adb2def5ap+6, 0x1.286fb8cbaebb3p+8, 0x1.a92e0a5de4bf8p+8, 0x1.1a9d4d8c62a7fp+10, 0x1.c4cd2594e7015p+10, 0x1.18737ec8c5674p+12, 0x1.e602879652df6p+12, 0x1.1eacaecbf98b0p+14, 0x1.06bcea0337924p+15, 0x1.2bb10938de2a6p+16, 0x1.1dffffc809619p+17, 0x1.3ec86cf132b64p+18, 0x1.39440a7cdc431p+19, 0x1.57beb97e7a3d9p+20, 0x1.59187d933121fp+21}},
    // mid in (-3, -2), nearest pole -2, degree 15
    {-0x1.34f69f4edf1ffp+1, -0x1.2ce77f16f34a0p+1, -0x1.30ef0f32e9350p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.2152402296a94p-3, -0x1.186853ae13adep-57, false, 15,
     {0x1.23fed3cf4a5dep+1, 0x1.60484c0cd8fd5p+2, 0x1.25a9edf4a23b5p+2, 0x1.b158f67081be0p+3, 0x1.64a68cd08cecep+4, 0x1.c364d4e30b835p+5, 0x1.ce33a37fd7851p+6, 0x1.17e35c0239ebep+8, 0x1.3a470d2465d2bp+9, 0x1.7a0541fa076f5p+10, 0x1.bb82dfbff1a71p+11, 0x1.0c11dc3bb473bp+13, 0x1.41fc7f53aeb22p+14, 0x1.8848276bfdb92p+15, 0x1.ddeb9b2f56fafp+16}},
    // mid in (-3, -2), nearest pole -2, degree 22
    {-0x1.2ce77f16f349fp+1, -0x1.1f3f8f02e1160p+1, -0x1.2613870cea300p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.831365515f769p-2, 0x1.22a2df2955f78p-57, false, 22,
     {0x1.ad69afe744dd3p+1, 0x1.dcdea7bce9152p+2, 0x1.79038519a19f8p+3, 0x1.08b381c534e2fp+5, 0x1.52f1e955ebaaap+6, 0x1.e3eedf8c6fb77p+7, 0x1.59b5aeda3819bp+9, 0x1.fe34decd749c0p+10, 0x1.7c94c8bc214b8p+12, 0x1.200aaa4b6ed7bp+14, 0x1.b805611e43570p+15, 0x1.5305d09c19818p+17, 0x1.06fdcf5867640p+19, 0x1.9a7aa96b07dfcp+20, 0x1.41f920dfa6a32p+22, 0x1.fb5caea3b03b4p+23, 0x1.915046162cfbbp+25, 0x1.3e88beb0fed35p+27, 0x1.fb397c3d911b5p+28, 0x1.94f77ead984e6p+30, 0x1.44227cbc1c0cap+32, 0x1.0406c9fff9f4ap+34}},
    // mid in (-3, -2), nearest pole -2, degree 16
    {-0x1.1f3f8f02e115fp+1, -0x1.196b2dbd19424p+1, -0x1.1c555e5ffd2c2p+1, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.5dc03973c72bcp-1, 0x1.9ba75c1f72ca2p-56, false, 16,
     {0x1.315ed51b6ca24p+2, 0x1.7adff521a1a55p+3, 0x1.e2690c74e2df8p+4, 0x1.a3dc816aaf8b9p+6, 0x1.77b4c574d72e2p+8, 0x1.626700875c6d3p+10, 0x1.56d6e23716a9cp+12, 0x1.52de35e296479p+14, 0x1.542d1f6a0b4eep+16, 0x1.59c8661e26933p+18, 0x1.630668153da9ep+20, 0x1.6f8dd26402f35p+22, 0x1.7f2f7d58a3307p+24, 0x1.91dc1fb471cbep+26, 0x1.a79b01a505ba8p+28, 0x1.c08572da3a8a6p+30}},
};

// Euler-Maclaurin zeta correction: (2k)! / B2k, shared with polygamma's
// composed zeta. Native casts each DOUBLE literal to its own T before use.
constexpr double kZetaMachep = 1.11022302462515654042e-16;
constexpr CoefficientTable<double, 12> kZetaCoefficients = {{
    12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9,
    7.47242496e10, -2.950130727918164224e12, 1.1646782814350067249e14,
    -4.5979787224074726105e15, 1.8152105401943546773e17, -7.1661652561756670113e18}};

template <typename T>
SD_HOST_DEVICE SD_INLINE CoefficientTable<T, 12> zetaCoefficients() {
  constexpr auto c = kZetaCoefficients;
  return {{T(c[0]), T(c[1]), T(c[2]), T(c[3]), T(c[4]), T(c[5]),
           T(c[6]), T(c[7]), T(c[8]), T(c[9]), T(c[10]), T(c[11])}};
}

// Division is in T, NOT in double followed by a narrowing cast. This preserves
// native digamma's float/double evaluation, including the reciprocal rounding.
template <typename T>
SD_HOST_DEVICE constexpr CoefficientTable<T, 7> digammaCoefficients() {
  return {{-T(1) / 12, T(1) / 120, -T(1) / 252, T(1) / 240,
           -T(5) / 660, T(691) / 32760, -T(1) / 12}};
}

}  // namespace kernel
}  // namespace math
}  // namespace sd
#endif  // LIBND4J_KERNEL_MATH_CONSTANTS_H
