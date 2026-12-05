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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Shared probes for delegation parity tests (ADR-0159 item E): toggling the process-wide helper switch, and proving
 * from native op timing whether a platform helper (derived delegation or hand-written) actually executed for an op.
 * A parity test that only compares helper-on against helper-off output cannot tell "the vendor computed it
 * correctly" from "the vendor row never resolved and native ran twice"; every admission assertion goes through
 * {@link #helperRan}. The decline reader ({@link #latestDecline}) is
 * public: the eager oneDNN alias and perf tests live in the {@code nd4j.ops} package.
 */
public final class DelegationHelperProbe {

    private DelegationHelperProbe() {
    }

    static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    static boolean buildDeclares(String flag) {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), flag);
    }

    /**
     * Runs {@code body} with native op timing and returns whether ANY helper executed for {@code op}, on any
     * engine. Engine-blind: a vendor parity test must use {@link #helperRanOn} so another engine's helper (MLIR,
     * oneDNN) is never credited as the vendor's.
     */
    static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.anyHelperRan(op, body);
    }

    /** Whether a helper registered on {@code engine} (a {@link HelperEngineTiming} constant) executed {@code op}. */
    static boolean helperRanOn(String op, String engine, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, engine, body);
    }

    /**
     * The latest admission decline of the {@code device} helper for registered row {@code row}, read from the
     * COVERAGE_DELEGATION_DECLINE line (DerivedDelegationHelper.h delegationLastDeclines) of that one row's sweep
     * report: "count=N reason", or "none recorded" when the helper never declined the row. {@code device} is the
     * token the helper's DeviceProfile names ("oneDNN", "acl", "Accelerate", "MPS"); a legacy transform's row is
     * named {@code <family>/<functor>} (transform_strict/Exp). The row sweep, not the catalog report: the catalog
     * puts every row through every lane (minutes, and gigabytes) to print a line that is read off a table.
     */
    public static String latestDecline(String device, String row) {
        Matcher decline = Pattern.compile("^COVERAGE_DELEGATION_DECLINE " + Pattern.quote(device) + " \\S+ "
                + Pattern.quote(row) + " (.*)$", Pattern.MULTILINE)
                .matcher(Nd4j.getNativeOps().kernelSpecRowSweepReport(row));
        return decline.find() ? decline.group(1) : "none recorded";
    }

    private static final Pattern DECLINE_COUNT = Pattern.compile("^count=(\\d+)");

    /** The count in a {@link #latestDecline} result: "count=N reason" is N, "none recorded" is zero. */
    public static long declineCountOf(String latestDecline) {
        Matcher count = DECLINE_COUNT.matcher(latestDecline);
        return count.find() ? Long.parseLong(count.group(1)) : 0L;
    }

    /**
     * How many calls the {@code device} helper has declined for {@code row}, zero when none is recorded. A test
     * that asserts the reason of its own decline reads this before and after the call, so a reason left by an
     * earlier call is never read as the call's own.
     */
    public static long declineCount(String device, String row) {
        return declineCountOf(latestDecline(device, row));
    }
}
