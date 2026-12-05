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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * ADR-0194 phase-4 EXTENT_IN_IDENTITY witness (coordinator ruling 5f7c7d8f). It reads the {@code ARTIFACT_CACHE}
 * events that libnd4j's {@code graph/dispatch/ArtifactCacheWitness.h} records in the DSP_DIAG(JIT) ring, one per
 * artifact-cache lookup and tier:
 * <pre>
 * ARTIFACT_CACHE engine=&lt;e&gt; seg[&lt;s&gt;-&lt;e&gt;] &lt;HIT|MISS&gt; tier=&lt;memory|disk&gt; scope=&lt;segment|shared&gt;
 *     identity=&lt;key&gt; artifact=&lt;hex|-&gt; shapeTable=&lt;0|1|-&gt; family=&lt;..&gt; [reason=&lt;why&gt;]
 * </pre>
 * {@code family} is the members' stage form: the RowProgramKind name, except {@code MAP_FOLD} for a MAP with a
 * folding output (ruling d50ace7d(ii)), so {@code CPU_MLIR:MAP} and {@code CPU_MLIR:MAP_FOLD} gate apart.
 * {@code identity} is the key the lookup used. {@code artifact} is that key with every plan- and segment-instance
 * field left out (the per-lane list is in the header). It is the one thing a row's own sample and its swept
 * alternative can share.
 *
 * <p>A case's lookup site is (engine, tier, scope, segment range). Its first lookup is the compiling call's. The row's
 * own sample records its sites under the sample key: lane, row, dtype cell and layout. A swept alternative
 * ({@code row@alt<i>} / {@code row@form<name>}) compares the first lookup at each of its sites with the primary's at
 * the same site, and prints one line per site:
 * <pre>
 * EXTENT_IDENTITY &lt;LANE&gt; &lt;row&gt; &lt;set&gt; &lt;family&gt; &lt;tier&gt; scope=&lt;s&gt; engine=&lt;e&gt; seg[&lt;s&gt;-&lt;e&gt;]
 *     primary=&lt;artifact|absent&gt; alt=&lt;artifact&gt; shapeTable=&lt;0|1|-&gt; hit=&lt;0|1&gt; gate=&lt;FAILING|-&gt; verdict=&lt;V&gt;
 * </pre>
 * The verdicts:
 * <ul>
 *   <li>CLOSED: the artifacts are equal. One artifact serves both extents, so the extent is not in its identity.</li>
 *   <li>OPEN: the artifacts differ. The lane builds a separate artifact per extent.</li>
 *   <li>SHARED_MISS: the artifacts are equal, but the alternative MISSed a shared cache. The cache is not serving, which
 *       is a finding.</li>
 *   <li>UNMEASURABLE: either side's artifact is {@code -}. A delegation lane or mlx names nothing to compare, and that
 *       is never a pass.</li>
 *   <li>UNMEASURED: {@code primary=absent}. The row's own sample did not run this site in this JVM.</li>
 *   <li>COLLISION: a HIT whose identity this JVM already saw carrying a different artifact. The cache served an entry
 *       made from other content under the same key.</li>
 * </ul>
 * A COLLISION fails the case whatever the gate says, and is printed for a row's own sample too (set {@code -}). An
 * OPEN verdict fails the case only when its {@code <LANE>:<family>} is in the caller's failing set
 * ({@link KernelSpecLaneRowParityTest#EXTENT_IDENTITY_FAILING}). {@code coverage_ledger.py ops} counts the lines per
 * (lane, family, set, tier).
 *
 * <p>The witness only reads the ring. It runs no lookup and computes no identity of its own.
 */
final class ExtentIdentityWitness {

    /** One ARTIFACT_CACHE event, read up to its family (a MISS's {@code reason=} is free text and is not needed). */
    static final Pattern EVENT = Pattern.compile(
            "ARTIFACT_CACHE engine=([A-Za-z0-9_]+) seg\\[(-?\\d+)-(-?\\d+)\\] (HIT|MISS) tier=(memory|disk) "
                    + "scope=(segment|shared) identity=(\\S+) artifact=(\\S+) shapeTable=(0|1|-) "
                    + "family=([A-Za-z0-9_]+|-)");

    /** One artifact-cache lookup, as its event names it. */
    static final class Lookup {
        final String engine;
        final String segment;
        final boolean hit;
        final String tier;
        final String scope;
        final String identity;
        final String artifact;
        final String shapeTable;
        final String family;

        Lookup(Matcher m) {
            engine = m.group(1);
            segment = "seg[" + m.group(2) + "-" + m.group(3) + "]";
            hit = "HIT".equals(m.group(4));
            tier = m.group(5);
            scope = m.group(6);
            identity = m.group(7);
            artifact = m.group(8);
            shapeTable = m.group(9);
            family = m.group(10);
        }

        /** The lookup site: which cache, at which tier, for which segment range. */
        String site() {
            return engine + " " + tier + " " + scope + " " + segment;
        }

        /** Whether the lane named an artifact to compare ("-": a delegation lane or mlx). */
        boolean measurable() {
            return !"-".equals(artifact);
        }
    }

    /** One lookup site of a case: its first lookup, the family and shapeTable its events name, and any collision. */
    static final class Site {
        Lookup first;
        String family = "-";
        String shapeTable = "-";
        boolean collided;
    }

    /**
     * The artifact each lookup identity carried when this JVM first saw it, keyed by engine, tier, scope and identity.
     * A later HIT on the same identity with another artifact is a COLLISION.
     */
    private static final Map<String, String> ARTIFACT_BY_IDENTITY = new ConcurrentHashMap<>();
    /** Each row sample's sites, keyed by its sample key. Used to compare the sample's swept alternatives. */
    private static final Map<String, Map<String, Site>> PRIMARY_SITES = new ConcurrentHashMap<>();

    private ExtentIdentityWitness() {
    }

    /** Every ARTIFACT_CACHE event in {@code diagnostics}, in ring order. */
    static List<Lookup> lookupsOf(String diagnostics) {
        List<Lookup> lookups = new ArrayList<>();
        if (diagnostics == null) return lookups;
        Matcher m = EVENT.matcher(diagnostics);
        while (m.find()) lookups.add(new Lookup(m));
        return lookups;
    }

    /**
     * Witnesses one EMIT case's lookups. The case's diagnostics are the ring read after its pinned calls.
     * {@code extentSet} is null for the row's own sample. {@code sampleKey} names the sample the alternative is
     * compared with. Returns the case's failures: every COLLISION, and every OPEN site whose {@code <lane>:<family>} is
     * in {@code failingFamilies}.
     */
    static List<String> witness(String lane, String row, String extentSet, String sampleKey, String diagnostics,
                                Set<String> failingFamilies) {
        Map<String, Site> sites = new LinkedHashMap<>();
        List<String> failures = new ArrayList<>();
        for (Lookup lookup : lookupsOf(diagnostics)) {
            Site site = sites.computeIfAbsent(lookup.site(), k -> new Site());
            if (site.first == null) site.first = lookup;
            // A hit served before the lane dispatches names no program (family/shapeTable "-"). The miss that
            // built the entry names it.
            if ("-".equals(site.family) && !"-".equals(lookup.family)) site.family = lookup.family;
            if ("-".equals(site.shapeTable) && !"-".equals(lookup.shapeTable)) site.shapeTable = lookup.shapeTable;
            if (!lookup.measurable()) continue;
            String identityKey = lookup.engine + "|" + lookup.tier + "|" + lookup.scope + "|" + lookup.identity;
            String stored = ARTIFACT_BY_IDENTITY.putIfAbsent(identityKey, lookup.artifact);
            if (lookup.hit && stored != null && !stored.equals(lookup.artifact)) {
                site.collided = true;
                failures.add("COLLISION at " + lookup.site() + ": HIT on identity=" + lookup.identity + " with artifact="
                        + lookup.artifact + ", but this JVM first looked that identity up with artifact=" + stored);
            }
        }

        if (extentSet == null) {
            PRIMARY_SITES.put(sampleKey, sites);
            for (Site site : sites.values())
                if (site.collided) print(lane, row, "-", site.family, site, site.first.artifact, "-", false, "COLLISION");
            return failures;
        }

        Map<String, Site> primary = PRIMARY_SITES.get(sampleKey);
        for (Map.Entry<String, Site> entry : sites.entrySet()) {
            Site site = entry.getValue();
            Lookup alt = site.first;
            Site primarySite = primary == null ? null : primary.get(entry.getKey());
            String family = !"-".equals(site.family) || primarySite == null ? site.family : primarySite.family;
            String verdict;
            if (site.collided) {
                verdict = "COLLISION";
            } else if (primarySite == null) {
                verdict = "UNMEASURED";
            } else if (!alt.measurable() || !primarySite.first.measurable()) {
                verdict = "UNMEASURABLE";
            } else if (alt.artifact.equals(primarySite.first.artifact)) {
                verdict = "shared".equals(alt.scope) && !alt.hit ? "SHARED_MISS" : "CLOSED";
            } else {
                verdict = "OPEN";
            }
            boolean gated = failingFamilies.contains(lane + ":" + family);
            print(lane, row, extentSet, family, site, primarySite == null ? "absent" : primarySite.first.artifact,
                    alt.artifact, gated, verdict);
            if (gated && "OPEN".equals(verdict))
                failures.add("OPEN at " + alt.site() + " for gated family " + lane + ":" + family + ": " + extentSet
                        + " built artifact=" + alt.artifact + ", the row's own sample artifact="
                        + primarySite.first.artifact);
        }
        return failures;
    }

    private static void print(String lane, String row, String extentSet, String family, Site site, String primary,
                              String alt, boolean gated, String verdict) {
        Lookup first = site.first;
        System.out.println("EXTENT_IDENTITY " + lane + " " + row + " " + extentSet + " " + family + " " + first.tier
                + " scope=" + first.scope + " engine=" + first.engine + " " + first.segment + " primary=" + primary
                + " alt=" + alt + " shapeTable=" + site.shapeTable + " hit=" + (first.hit ? 1 : 0) + " gate="
                + (gated ? "FAILING" : "-") + " verdict=" + verdict);
    }
}
