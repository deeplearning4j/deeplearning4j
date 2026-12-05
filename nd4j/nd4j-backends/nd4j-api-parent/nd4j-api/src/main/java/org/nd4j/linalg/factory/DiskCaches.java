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

package org.nd4j.linalg.factory;

import lombok.Getter;
import org.nd4j.autodiff.samediff.execution.DspPlanDiskCache;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Size report and purge controls for every persistent disk cache (ADR 0115,
 * ADR 0093): the DSP plan cache (this JVM) and every native tier the loaded
 * backend artifact owns (Vulkan SPIR-V entries and driver pipeline binaries,
 * Triton kernels and dumps, DSP replay artifacts).
 *
 * <p>An entry is <em>stale</em> when this runtime can never serve it again:
 * another cache or lowering ABI, another native build, a device or driver no
 * longer present, a leftover temp file, or a diagnostic dump nothing reads.
 * Purging stale entries never costs a recompile.</p>
 *
 * <pre>
 *   System.out.println(DiskCaches.formatReport(10));
 *   long freed = DiskCaches.purge(DiskCaches.ALL, DiskCaches.SCOPE_STALE, null);
 * </pre>
 */
public final class DiskCaches {

    /** Every tier. */
    public static final String ALL = "all";
    /** Remove every entry of the selected tiers. */
    public static final String SCOPE_ALL = "all";
    /** Remove only entries this runtime can never serve. */
    public static final String SCOPE_STALE = "stale";
    /** Remove the entries recording exactly the given op. */
    public static final String SCOPE_OP = "op";

    private DiskCaches() {}

    /** One cache entry: the files a single cached artifact occupies. */
    @Getter
    public static final class Entry {
        private final String key;
        private final String op;
        private final long bytes;
        private final String staleReason;
        private final List<String> files;

        public Entry(String key, String op, long bytes, String staleReason, List<String> files) {
            this.key = key;
            this.op = op == null ? "" : op;
            this.bytes = bytes;
            this.staleReason = staleReason == null ? "" : staleReason;
            this.files = files;
        }

        public boolean isStale() {
            return !staleReason.isEmpty();
        }
    }

    /** Disk usage of one op within a tier. */
    @Getter
    public static final class OpUsage {
        private final String op;
        private final long entries;
        private final long bytes;
        private final long staleBytes;

        public OpUsage(String op, long entries, long bytes, long staleBytes) {
            this.op = op;
            this.entries = entries;
            this.bytes = bytes;
            this.staleBytes = staleBytes;
        }
    }

    /** Disk usage of one cache tier. */
    @Getter
    public static final class Tier {
        private final String name;
        private final List<String> directories;
        private final long entries;
        private final long bytes;
        private final long staleEntries;
        private final long staleBytes;
        /** reason -> {entries, bytes} */
        private final Map<String, long[]> staleByReason;
        /** Largest ops first. */
        private final List<OpUsage> topOps;

        public Tier(String name, List<String> directories, long entries, long bytes, long staleEntries,
                    long staleBytes, Map<String, long[]> staleByReason, List<OpUsage> topOps) {
            this.name = name;
            this.directories = directories;
            this.entries = entries;
            this.bytes = bytes;
            this.staleEntries = staleEntries;
            this.staleBytes = staleBytes;
            this.staleByReason = staleByReason;
            this.topOps = topOps;
        }
    }

    /**
     * Disk usage of every tier.
     *
     * @param topOps largest ops listed per tier; negative lists every op
     */
    public static List<Tier> report(int topOps) {
        List<Tier> tiers = new ArrayList<>();
        tiers.add(summarize(DspPlanDiskCache.TIER, DspPlanDiskCache.cacheDirectories(),
                DspPlanDiskCache.inventory(), topOps));
        String nativeReport = NativeOpsHolder.getInstance().getDeviceNativeOps().nativeDiskCacheReport(topOps);
        tiers.addAll(parseNativeReport(nativeReport));
        return tiers;
    }

    /** Human-readable table of {@link #report(int)}. */
    public static String formatReport(int topOps) {
        StringBuilder sb = new StringBuilder();
        long total = 0;
        long totalStale = 0;
        for (Tier tier : report(topOps)) {
            total += tier.getBytes();
            totalStale += tier.getStaleBytes();
            sb.append(String.format(Locale.ROOT, "%-24s %8d entries %10s (%10s stale)  %s%n", tier.getName(),
                    tier.getEntries(), humanBytes(tier.getBytes()), humanBytes(tier.getStaleBytes()),
                    String.join(";", tier.getDirectories())));
            for (Map.Entry<String, long[]> reason : tier.getStaleByReason().entrySet()) {
                sb.append(String.format(Locale.ROOT, "    stale %-28s %8d entries %10s%n", reason.getKey(),
                        reason.getValue()[0], humanBytes(reason.getValue()[1])));
            }
            for (OpUsage op : tier.getTopOps()) {
                sb.append(String.format(Locale.ROOT, "    op    %-28s %8d entries %10s (%10s stale)%n", abbreviate(op.getOp()),
                        op.getEntries(), humanBytes(op.getBytes()), humanBytes(op.getStaleBytes())));
            }
        }
        sb.append(String.format(Locale.ROOT, "%-24s %10s (%10s stale)%n", "TOTAL", humanBytes(total),
                humanBytes(totalStale)));
        return sb.toString();
    }

    /**
     * Remove cache entries.
     *
     * @param tier   a tier name from {@link #report(int)}, or {@link #ALL}
     * @param scope  {@link #SCOPE_ALL}, {@link #SCOPE_STALE} or {@link #SCOPE_OP}
     * @param opName the op scope {@link #SCOPE_OP} removes; ignored otherwise
     * @return bytes removed
     * @throws IllegalArgumentException for an unknown tier or scope, or scope op without an op
     */
    public static long purge(String tier, String scope, String opName) {
        if (!SCOPE_ALL.equals(scope) && !SCOPE_STALE.equals(scope) && !SCOPE_OP.equals(scope)) {
            throw new IllegalArgumentException("Unknown disk-cache purge scope '" + scope
                    + "' (expected all, stale or op)");
        }
        if (SCOPE_OP.equals(scope) && (opName == null || opName.isEmpty())) {
            throw new IllegalArgumentException("Disk-cache purge scope 'op' needs an op name");
        }
        if (tier == null || tier.isEmpty()) {
            throw new IllegalArgumentException("Disk-cache purge needs a tier name or 'all'");
        }
        long removed = 0;
        if (ALL.equals(tier) || DspPlanDiskCache.TIER.equals(tier)) {
            removed += DspPlanDiskCache.purge(scope, opName);
        }
        if (!DspPlanDiskCache.TIER.equals(tier)) {
            long nativeRemoved = NativeOpsHolder.getInstance().getDeviceNativeOps()
                    .purgeNativeDiskCache(tier, scope, opName == null ? "" : opName);
            if (nativeRemoved < 0) {
                throw new IllegalArgumentException("Unknown disk-cache tier '" + tier + "'");
            }
            removed += nativeRemoved;
        }
        return removed;
    }

    /**
     * Command-line control over the loaded backend's caches:
     * <pre>
     *   report [topOps]              print {@link #formatReport(int)} (default 10)
     *   purge &lt;tier|all&gt; &lt;all|stale|op&gt; [op]
     *                                remove entries, then print the bytes freed and the new report
     * </pre>
     * Tiers owned by another backend artifact (Vulkan tiers under the CPU
     * backend, for one) are not visible; run it with that backend loaded.
     */
    public static void main(String[] args) {
        // Load the backend (and with it the native artifact whose tiers are reported).
        Nd4j.getBackend();
        if (args.length == 0 || "report".equals(args[0])) {
            int topOps = args.length > 1 ? Integer.parseInt(args[1]) : 10;
            System.out.print(formatReport(topOps));
            return;
        }
        if ("purge".equals(args[0]) && (args.length == 3 || args.length == 4)) {
            long freed = purge(args[1], args[2], args.length == 4 ? args[3] : null);
            System.out.println("DISK_CACHE_PURGED tier=" + args[1] + " scope=" + args[2] + " bytes=" + freed
                    + " (" + humanBytes(freed) + ")");
            System.out.print(formatReport(10));
            return;
        }
        throw new IllegalArgumentException("Usage: DiskCaches report [topOps] | "
                + "DiskCaches purge <tier|all> <all|stale|op> [op]");
    }

    /** Aggregate Java-side entries the same way the native report does. */
    public static Tier summarize(String name, List<String> directories, List<Entry> entries, int topOps) {
        long bytes = 0;
        long staleBytes = 0;
        long staleEntries = 0;
        Map<String, long[]> staleByReason = new LinkedHashMap<>();
        Map<String, long[]> byOp = new HashMap<>();
        for (Entry e : entries) {
            bytes += e.getBytes();
            long[] op = byOp.computeIfAbsent(e.getOp().isEmpty() ? "<none>" : e.getOp(), k -> new long[3]);
            op[0] += 1;
            op[1] += e.getBytes();
            if (e.isStale()) {
                staleBytes += e.getBytes();
                staleEntries += 1;
                op[2] += e.getBytes();
                long[] reason = staleByReason.computeIfAbsent(e.getStaleReason(), k -> new long[2]);
                reason[0] += 1;
                reason[1] += e.getBytes();
            }
        }
        List<OpUsage> ops = new ArrayList<>();
        for (Map.Entry<String, long[]> op : byOp.entrySet()) {
            ops.add(new OpUsage(op.getKey(), op.getValue()[0], op.getValue()[1], op.getValue()[2]));
        }
        ops.sort((a, b) -> Long.compare(b.getBytes(), a.getBytes()));
        if (topOps >= 0 && ops.size() > topOps) ops = new ArrayList<>(ops.subList(0, topOps));
        return new Tier(name, directories, entries.size(), bytes, staleEntries, staleBytes, staleByReason, ops);
    }

    /** Parse the native DISK_CACHE_* lines (see NativeOps#nativeDiskCacheReport). */
    public static List<Tier> parseNativeReport(String report) {
        Map<String, Map<String, String>> tierFields = new LinkedHashMap<>();
        Map<String, Map<String, long[]>> stale = new HashMap<>();
        Map<String, List<OpUsage>> ops = new HashMap<>();
        if (report != null) {
            for (String line : report.split("\n")) {
                if (line.isEmpty()) continue;
                String[] parts = line.split("\t");
                Map<String, String> fields = new HashMap<>();
                for (int i = 1; i < parts.length; i++) {
                    int eq = parts[i].indexOf('=');
                    if (eq > 0) fields.put(parts[i].substring(0, eq), parts[i].substring(eq + 1));
                }
                String tier = fields.get("tier");
                if (tier == null) continue;
                switch (parts[0]) {
                    case "DISK_CACHE_TIER":
                        tierFields.put(tier, fields);
                        break;
                    case "DISK_CACHE_STALE":
                        stale.computeIfAbsent(tier, k -> new LinkedHashMap<>()).put(fields.get("reason"),
                                new long[]{parseLong(fields.get("entries")), parseLong(fields.get("bytes"))});
                        break;
                    case "DISK_CACHE_OP":
                        ops.computeIfAbsent(tier, k -> new ArrayList<>()).add(new OpUsage(fields.get("op"),
                                parseLong(fields.get("entries")), parseLong(fields.get("bytes")),
                                parseLong(fields.get("staleBytes"))));
                        break;
                    default:
                        break;
                }
            }
        }
        List<Tier> tiers = new ArrayList<>();
        for (Map.Entry<String, Map<String, String>> t : tierFields.entrySet()) {
            Map<String, String> f = t.getValue();
            String dirs = f.getOrDefault("dirs", "");
            List<String> directories = new ArrayList<>();
            for (String d : dirs.split(";")) {
                if (!d.isEmpty()) directories.add(d);
            }
            tiers.add(new Tier(t.getKey(), directories, parseLong(f.get("entries")), parseLong(f.get("bytes")),
                    parseLong(f.get("staleEntries")), parseLong(f.get("staleBytes")),
                    stale.getOrDefault(t.getKey(), Collections.emptyMap()),
                    ops.getOrDefault(t.getKey(), Collections.emptyList())));
        }
        return tiers;
    }

    /** Long op labels (a DSP plan's requested-output set) shortened for the table; report() keeps them whole. */
    private static String abbreviate(String op) {
        final int max = 72;
        if (op == null || op.length() <= max) return op;
        return op.substring(0, max) + "...(" + op.length() + " chars)";
    }

    private static long parseLong(String value) {
        if (value == null || value.isEmpty()) return 0;
        return Long.parseLong(value);
    }

    private static String humanBytes(long bytes) {
        if (bytes < 1024) return bytes + " B";
        double v = bytes;
        String[] units = {"KiB", "MiB", "GiB", "TiB"};
        int u = -1;
        do {
            v /= 1024.0;
            u++;
        } while (v >= 1024.0 && u < units.length - 1);
        return String.format(Locale.ROOT, "%.1f %s", v, units[u]);
    }
}
