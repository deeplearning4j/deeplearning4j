/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j;

import java.util.function.Supplier;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The native kernel as a test's reference: the body runs with platform helpers off, so an eager op
 * executes its own native functor (for Exp, simdOps::Exp = sd_exp = libm expf) and not a vendor
 * delegation.
 *
 * <p>Since 2026-11-25 an approximate vendor route is never declined (NumericsPermission.h). An
 * approximateTranscendental flag is a report for parity tests, not an admission gate, so with
 * helpers on an eager legacy Exp, Sigmoid, Swish/SiLU, GELU, Mish, SoftPlus, LogSigmoid or ELU on
 * nd4j-native runs oneDNN's eltwise polynomial on its trusted band (onednnPrimitives.cpp, the
 * per-activation fixups). That is the production route. A test that means "what native computes"
 * and compares bit for bit must compute its reference here.
 *
 * <p>A test that really checks the production eager route compares against native with the row's
 * declared delegation bound (COVERAGE_DELEGATION_ULP), never bit-exact, and does not use this class.
 * KernelCatalogReference.nativePrimitiveReferenceOutputs keeps its own helpers-off scope (it also
 * turns DSP off).
 */
public final class NativeKernelReference {

    private NativeKernelReference() {
    }

    /** {@code body}'s value, computed with platform helpers off; the previous setting is restored. */
    public static <T> T compute(Supplier<T> body) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(false);
        try {
            return body.get();
        } finally {
            environment.allowHelpers(previous);
        }
    }

    /** Runs {@code body} with platform helpers off; the previous setting is restored. */
    public static void run(Runnable body) {
        compute(() -> {
            body.run();
            return null;
        });
    }
}
