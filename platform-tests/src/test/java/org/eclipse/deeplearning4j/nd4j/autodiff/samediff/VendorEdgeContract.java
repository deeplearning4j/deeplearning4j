/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The declared vendor edges of a DELEGATE row ({@code libnd4j/include/graph/kernelspec/VendorEdgeFacts.h}, the
 * vendor-op ruling of 2026-11-28): what a vendor primitive computes differently from native, stated on the mapping
 * that names the call instead of overwritten by a fix-up after it. The facts reach a test only through the catalog
 * inventory's {@code COVERAGE_DELEGATION_EDGE <device> <row> <kind> <lo> <hi> <loInclusive> <hiInclusive>
 * <gradient> <operand> <storage> <figure> <source>} lines ({@code storage} is {@code ANY} or the one output storage
 * the fact holds for). {@link #accepts} is {@code vendorEdgeAccepts} line for line, so a
 * parity test and the native helper sweep accept exactly the same elements.
 *
 * <p>A fact reads one output element through the value {@code x} its {@link Operand} names: the leading operand at
 * the element's own index ({@code INPUT0}; a gradient fact also reads the incoming gradient {@code g}), native's own
 * result for the element ({@code NATIVE_OUTPUT}), or the vendor's maximum over the element's reduction line
 * ({@code ROW_MAX}), the call's second operand under right-aligned broadcasting ({@code INPUT1}, prelu's alpha), or
 * the value an unfused vendor activation read ({@code PRE_ACTIVATION}, a matmul region's own result before it).
 * A caller without the value a fact reads applies no such fact.
 * Its band holds {@code (float) x}. Outside the band the element is held to the caller's own rule.
 *
 * <p>A band endpoint or the figure may name a parameter of the call ({@link Param}: the line prints its name in that
 * field): one mapping serves every clamp bound pair and every alpha. {@link #resolve} fixes them from the call's own
 * {@link CallParams}, and a fact that still names one accepts nothing, so a caller that cannot state the call's
 * parameters holds those elements to its own rule.
 */
public final class VendorEdgeContract {
    private VendorEdgeContract() {
    }

    private static final Pattern EDGE = Pattern.compile(
            "^COVERAGE_DELEGATION_EDGE (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) ([01]) ([01]) ([01]) (\\S+) (\\S+) (\\S+) (\\S+)$",
            Pattern.MULTILINE);

    /** VendorEdgeFacts.h's VendorEdgeKind. */
    public enum Kind {
        NAN_NOT_PROPAGATED, SIGNED_ZERO, FLUSH_TO_ZERO, ABSOLUTE, OVERFLOW_CAP, BOUNDARY_PICK, PARAMETER_ROUNDING,
        NONFINITE_GRADIENT, NONFINITE_ROW_MAX, CLAMP_NAN_PICK, NONFINITE_OPERAND, FLUSHED_FACTOR
    }

    /** VendorEdgeFacts.h's VendorEdgeOperand: the value a fact reads as {@code x}. */
    public enum Operand {
        INPUT0, NATIVE_OUTPUT, ROW_MAX, INPUT1, PRE_ACTIVATION
    }

    /** VendorEdgeFacts.h's VendorEdgeParam: what a band endpoint or the figure holds. */
    public enum Param {
        VALUE, CLAMP_LOW, CLAMP_HIGH, ACTIVATION_ALPHA
    }

    /**
     * VendorEdgeFacts.h's VendorEdgeCallParams: the parameters of one call a fact may name, as the native resolver
     * states them (DerivedDelegationHelper.cpp's vendorEdgeCallParams). The bounds are rounded to the call's storage
     * type, the value native compares against, and the alpha is a FLOAT32 value. NaN: the call carries no such
     * parameter.
     */
    public static final class CallParams {
        /** A call that carries no parameter. */
        public static final CallParams NONE = new CallParams(Double.NaN, Double.NaN, Double.NaN);

        public final double clampLow;
        public final double clampHigh;
        public final double activationAlpha;

        public CallParams(double clampLow, double clampHigh, double activationAlpha) {
            this.clampLow = clampLow;
            this.clampHigh = clampHigh;
            this.activationAlpha = activationAlpha;
        }

        /** A clamp call's bounds {@code lo} and {@code hi} as {@code storage} holds them. */
        public static CallParams clamp(DataType storage, double lo, double hi) {
            return new CallParams(storageRound(storage, lo), storageRound(storage, hi), Double.NaN);
        }

        /** A leaky call's {@code alpha} at FLOAT32, as the vendor applies it. */
        public static CallParams alpha(double alpha) {
            return new CallParams(Double.NaN, Double.NaN, (double) (float) alpha);
        }

        /**
         * The parameters native's descriptor reads off a call of declarable {@code op} over {@code storage}
         * (EpilogueDescriptor.cpp's clamp and leaky forms), for the ops whose rows declare facts at them: relu's
         * threshold t as the one-sided clamp [t, +inf), relu6's [cutoff, 6], hardtanh's [-1, 1], clipbyvalue's
         * bounds (its tArgs, or its two scalar bound inputs), the gradients' fixed intervals, lrelu's alpha
         * (default 0.01, lrelu.cpp) and elu's (default 1, elu.cpp). {@link #NONE} for any other op.
         */
        public static CallParams ofDeclarableOp(String op, DataType storage, double[] tArgs, INDArray[] inputs) {
            final double[] t = tArgs == null ? new double[0] : tArgs;
            switch (op) {
                case "relu":
                    return clamp(storage, t.length > 0 ? t[0] : 0.0, Double.POSITIVE_INFINITY);
                case "relu6":
                    return clamp(storage, t.length > 0 ? t[0] : 0.0, 6.0);
                case "relu6_bp":
                    return clamp(storage, 0.0, 6.0);
                case "hardtanh":
                case "hardtanh_bp":
                    return clamp(storage, -1.0, 1.0);
                case "clipbyvalue":
                    if (t.length >= 2) return clamp(storage, t[0], t[1]);
                    if (inputs != null && inputs.length >= 3 && inputs[1] != null && inputs[2] != null) {
                        return clamp(storage, inputs[1].getDouble(0), inputs[2].getDouble(0));
                    }
                    return NONE;
                case "lrelu":
                case "lrelu_bp":
                    return alpha(t.length > 0 ? t[0] : 0.01);
                case "elu":
                case "elu_bp":
                    return alpha(t.length > 0 ? t[0] : 1.0);
                default:
                    return NONE;
            }
        }

        /** {@link #ofDeclarableOp(String, DataType, double[], INDArray[])} with boxed tArgs. */
        public static CallParams ofDeclarableOp(String op, DataType storage, Double[] tArgs, INDArray[] inputs) {
            final double[] t = new double[tArgs == null ? 0 : tArgs.length];
            for (int i = 0; i < t.length; i++) t[i] = tArgs[i];
            return ofDeclarableOp(op, storage, t, inputs);
        }

        public double value(Param param) {
            switch (param) {
                case CLAMP_LOW:
                    return clampLow;
                case CLAMP_HIGH:
                    return clampHigh;
                case ACTIVATION_ALPHA:
                    return activationAlpha;
                default:
                    return Double.NaN;
            }
        }
    }

    /** {@code value} rounded to {@code storage} (a float type) and read back: KernelExprEmitter's roundToStorage. */
    static double storageRound(DataType storage, double value) {
        switch (storage) {
            case DOUBLE:
                return value;
            case FLOAT:
                return (double) (float) value;
            default:
                return Nd4j.scalar(value).castTo(storage).getDouble(0);
        }
    }

    /** One {@code COVERAGE_DELEGATION_EDGE} line. */
    public static final class Fact {
        public final String device;
        public final String row;
        public final Kind kind;
        public final double bandLo;
        public final double bandHi;
        public final boolean loInclusive;
        public final boolean hiInclusive;
        public final boolean gradient;
        public final Operand operand;
        /** The one output storage the fact holds for; {@code null}: every storage. */
        public final DataType storage;
        public final double figure;
        public final String source;
        /** The call parameter each band endpoint or the figure holds ({@link Param#VALUE}: the value above). */
        public final Param bandLoParam;
        public final Param bandHiParam;
        public final Param figureParam;

        Fact(String device, String row, Kind kind, double bandLo, double bandHi, boolean loInclusive,
             boolean hiInclusive, boolean gradient, Operand operand, DataType storage, double figure,
             String source) {
            this(device, row, kind, bandLo, bandHi, loInclusive, hiInclusive, gradient, operand, storage, figure, source,
                    Param.VALUE, Param.VALUE, Param.VALUE);
        }

        Fact(String device, String row, Kind kind, double bandLo, double bandHi, boolean loInclusive,
             boolean hiInclusive, boolean gradient, Operand operand, DataType storage, double figure,
             String source, Param bandLoParam, Param bandHiParam, Param figureParam) {
            this.device = device;
            this.row = row;
            this.kind = kind;
            this.bandLo = bandLo;
            this.bandHi = bandHi;
            this.loInclusive = loInclusive;
            this.hiInclusive = hiInclusive;
            this.gradient = gradient;
            this.operand = operand;
            this.storage = storage;
            this.figure = figure;
            this.source = source;
            this.bandLoParam = bandLoParam;
            this.bandHiParam = bandHiParam;
            this.figureParam = figureParam;
        }

        @Override
        public String toString() {
            return device + "/" + row + " " + kind + " " + (loInclusive ? "[" : "(")
                    + (bandLoParam == Param.VALUE ? String.valueOf(bandLo) : bandLoParam.name()) + ", "
                    + (bandHiParam == Param.VALUE ? String.valueOf(bandHi) : bandHiParam.name())
                    + (hiInclusive ? "]" : ")") + (gradient ? " g" : "") + " of " + operand
                    + (storage == null ? "" : " for " + storage) + " figure="
                    + (figureParam == Param.VALUE ? String.valueOf(figure) : figureParam.name())
                    + " (" + source + ")";
        }
    }

    /** The parameter a line's lo / hi / figure field names, or {@code null} when the field is a number. */
    private static Param paramToken(String token) {
        for (Param param : Param.values()) {
            if (param != Param.VALUE && param.name().equals(token)) return param;
        }
        return null;
    }

    /** A line's lo / hi / figure field: {@code unset} (the field's default) when it names a parameter. */
    private static double valueToken(String token, double unset) {
        return paramToken(token) == null ? Double.parseDouble(token) : unset;
    }

    private static Param paramOf(String token) {
        final Param param = paramToken(token);
        return param == null ? Param.VALUE : param;
    }

    /** Whether {@code fact} still names a call parameter (VendorEdgeFacts.h's vendorEdgeUnresolved). */
    public static boolean unresolved(Fact fact) {
        return fact.bandLoParam != Param.VALUE || fact.bandHiParam != Param.VALUE || fact.figureParam != Param.VALUE;
    }

    /**
     * VendorEdgeFacts.h's vendorEdgeResolve: {@code fact} at the call's own {@code params}, or {@code null} when the
     * call carries a parameter the fact names (NaN) or the resolved band is empty -- the fact does not hold for the
     * call. A fact that names no parameter is returned as it is.
     */
    public static Fact resolve(Fact fact, CallParams params) {
        if (!unresolved(fact)) return fact;
        final double lo = fact.bandLoParam == Param.VALUE ? fact.bandLo : params.value(fact.bandLoParam);
        final double hi = fact.bandHiParam == Param.VALUE ? fact.bandHi : params.value(fact.bandHiParam);
        final double figure = fact.figureParam == Param.VALUE ? fact.figure : params.value(fact.figureParam);
        if (Double.isNaN(lo) || Double.isNaN(hi) || Double.isNaN(figure) || lo > hi) return null;
        return new Fact(fact.device, fact.row, fact.kind, lo, hi, fact.loInclusive, fact.hiInclusive, fact.gradient,
                fact.operand, fact.storage, figure, fact.source);
    }

    /** Every fact {@code report} declares for ({@code device}, {@code row}), in report order. */
    public static List<Fact> facts(String device, String row, String report) {
        final List<Fact> out = new ArrayList<>();
        final Matcher m = EDGE.matcher(report);
        while (m.find()) {
            if (!m.group(1).equals(device) || !m.group(2).equals(row)) continue;
            out.add(new Fact(device, row, Kind.valueOf(m.group(3)),
                    valueToken(m.group(4), Double.NEGATIVE_INFINITY), valueToken(m.group(5), Double.POSITIVE_INFINITY),
                    "1".equals(m.group(6)), "1".equals(m.group(7)), "1".equals(m.group(8)), Operand.valueOf(m.group(9)),
                    "ANY".equals(m.group(10)) ? null : DataType.valueOf(m.group(10)), valueToken(m.group(11), 0.0),
                    m.group(12), paramOf(m.group(4)), paramOf(m.group(5)), paramOf(m.group(11))));
        }
        return Collections.unmodifiableList(out);
    }

    /** VendorEdgeFacts.h's vendorEdgeUnit: the dtype's ULP at magnitude 1, 0.0 for a dtype no fact is stated for. */
    public static double unit(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return Math.scalb(1.0, -52);
            case FLOAT:
                return Math.scalb(1.0, -23);
            case HALF:
                return Math.scalb(1.0, -10);
            case BFLOAT16:
                return Math.scalb(1.0, -7);
            default:
                return 0.0;
        }
    }

    /** VendorEdgeFacts.h's vendorEdgeUlpAt: one ULP of {@code dtype} at {@code value}. */
    public static double ulpAt(DataType dtype, double value) {
        final double u = unit(dtype);
        if (u == 0.0 || value == 0.0 || !Double.isFinite(value)) return 0.0;
        return u * Math.scalb(1.0, Math.getExponent(value));
    }

    /** VendorEdgeFacts.h's vendorEdgeBandHolds. */
    public static boolean bandHolds(Fact fact, double x) {
        if (Double.isNaN(x)) return false;
        final double f = (double) (float) x;
        final boolean aboveLo = fact.loInclusive ? f >= fact.bandLo : f > fact.bandLo;
        final boolean belowHi = fact.hiInclusive ? f <= fact.bandHi : f < fact.bandHi;
        return aboveLo && belowHi;
    }

    /**
     * VendorEdgeFacts.h's vendorEdgeAccepts: whether {@code fact} accepts (native {@code expected}, vendor
     * {@code actual}) of an output stored as {@code dtype}, at the value {@code x} its operand names and incoming
     * gradient {@code g} (NaN when the call has none).
     */
    public static boolean accepts(Fact fact, DataType dtype, double x, double g, double expected, double actual) {
        if (unresolved(fact)) return false;
        if (fact.storage != null && fact.storage != dtype) return false;
        if (fact.kind == Kind.NAN_NOT_PROPAGATED) return Double.isNaN(x);
        if (fact.kind == Kind.NONFINITE_ROW_MAX || fact.kind == Kind.NONFINITE_OPERAND) return !Double.isFinite(x);
        if (fact.kind == Kind.CLAMP_NAN_PICK) {
            return Double.isNaN(x) && !Double.isNaN(actual)
                    && (actual == fact.figure || Math.abs(actual - fact.figure) <= ulpAt(dtype, fact.figure));
        }
        if (!bandHolds(fact, x)) return false;
        switch (fact.kind) {
            case SIGNED_ZERO:
                return expected == 0.0 && actual == 0.0;
            case FLUSH_TO_ZERO:
                return actual == 0.0 && Double.isFinite(expected) && Math.abs(expected) <= fact.figure;
            case ABSOLUTE: {
                if (!Double.isFinite(expected) || !Double.isFinite(actual)) return false;
                double scale = Math.max(1.0, Math.abs(x));
                if (fact.gradient) {
                    if (!Double.isFinite(g)) return false;
                    scale *= Math.abs(g);
                }
                return Math.abs(actual - expected) <= fact.figure * Math.scalb(1.0, -23) * scale
                        + ulpAt(dtype, expected);
            }
            case OVERFLOW_CAP:
                return !Double.isNaN(expected) && !Double.isNaN(actual)
                        && (Math.copySign(1.0, expected) == Math.copySign(1.0, actual))
                        && Math.abs(expected) >= fact.figure && Math.abs(actual) >= fact.figure;
            case BOUNDARY_PICK: {
                if (!fact.gradient || !Double.isFinite(g)) return false;
                if (actual == 0.0) return true;
                final double interior = g * fact.figure;
                return Math.abs(actual - interior) <= ulpAt(dtype, interior);
            }
            case PARAMETER_ROUNDING:
                if (!Double.isFinite(expected) || !Double.isFinite(actual)) return false;
                return Math.abs(actual - expected) <= fact.figure * unit(dtype) * Math.abs(expected)
                        + ulpAt(dtype, expected);
            case NONFINITE_GRADIENT:
                return fact.gradient && !Double.isFinite(g);
            case FLUSHED_FACTOR: {
                if (!fact.gradient && Double.isInfinite(x)) {
                    return Double.isNaN(actual) && Double.isInfinite(expected);
                }
                if (actual != 0.0 || !Double.isFinite(expected)) return false;
                double scale = Math.max(1.0, Math.abs(x));
                if (fact.gradient) {
                    if (!Double.isFinite(g)) return false;
                    scale *= Math.abs(g);
                }
                return Math.abs(expected) <= fact.figure * scale;
            }
            default:
                return false;
        }
    }

    /**
     * The value {@code fact} reads as {@code x}: {@code input0} (the leading operand at the element's index, NaN when
     * the call has none one-to-one with the output), native's {@code expected}, or the line's {@code rowMax} (NaN when
     * the caller folds no line).
     */
    public static double operandValue(Fact fact, double input0, double rowMax, double expected) {
        return operandValue(fact, input0, Double.NaN, rowMax, expected);
    }

    /** {@link #operandValue(Fact, double, double, double)} with the second operand's broadcast element {@code input1}. */
    public static double operandValue(Fact fact, double input0, double input1, double rowMax, double expected) {
        return operandValue(fact, input0, input1, rowMax, Double.NaN, expected);
    }

    /**
     * {@link #operandValue(Fact, double, double, double, double)} with the element's {@code preActivation} (NaN when
     * the caller holds none).
     */
    public static double operandValue(Fact fact, double input0, double input1, double rowMax, double preActivation,
                                      double expected) {
        switch (fact.operand) {
            case NATIVE_OUTPUT:
                return expected;
            case ROW_MAX:
                return rowMax;
            case INPUT1:
                return input1;
            case PRE_ACTIVATION:
                return preActivation;
            default:
                return input0;
        }
    }

    /**
     * The first of {@code facts} that accepts the pair, or {@code null} when none does. Each fact reads its own
     * operand ({@link #operandValue}); a NaN operand the caller has no value for reads as NaN, which only
     * NAN_NOT_PROPAGATED and NONFINITE_ROW_MAX accept, so a caller without the value must not pass a fact that reads
     * it.
     */
    public static Fact acceptedBy(List<Fact> facts, DataType dtype, double input0, double g, double rowMax,
                                  double expected, double actual) {
        for (Fact fact : facts) {
            // No second operand and no pre-activation: an INPUT1 or PRE_ACTIVATION fact is not applied (its NaN would
            // read as a non-finite operand or a NaN the vendor's clamp picked a bound for).
            if (fact.operand == Operand.INPUT1 || fact.operand == Operand.PRE_ACTIVATION) continue;
            if (accepts(fact, dtype, operandValue(fact, input0, rowMax, expected), g, expected, actual)) return fact;
        }
        return null;
    }

    /**
     * {@link #acceptedBy(List, DataType, double, double, double, double, double)} for a caller that also holds the
     * second operand's element under broadcasting, {@code input1}: an INPUT1 fact reads it.
     */
    public static Fact acceptedBy(List<Fact> facts, DataType dtype, double input0, double input1, double g,
                                  double rowMax, double expected, double actual) {
        for (Fact fact : facts) {
            // No pre-activation: a PRE_ACTIVATION fact is not applied.
            if (fact.operand == Operand.PRE_ACTIVATION) continue;
            if (accepts(fact, dtype, operandValue(fact, input0, input1, rowMax, expected), g, expected, actual)) {
                return fact;
            }
        }
        return null;
    }

    /**
     * {@link #acceptedBy(List, DataType, double, double, double, double, double, double)} for a caller that also holds
     * the value an unfused vendor activation read for the element, {@code preActivation}: a PRE_ACTIVATION fact reads
     * it.
     */
    public static Fact acceptedBy(List<Fact> facts, DataType dtype, double input0, double input1, double g,
                                  double rowMax, double preActivation, double expected, double actual) {
        for (Fact fact : facts) {
            if (accepts(fact, dtype, operandValue(fact, input0, input1, rowMax, preActivation, expected), g, expected,
                    actual)) {
                return fact;
            }
        }
        return null;
    }
}
