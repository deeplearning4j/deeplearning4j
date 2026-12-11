/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.nd4j.ggml.architecture;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Piece tests for the gated-delta head-order facts the qwen-gdn-fixes unit landed
 * (LLaMAArchitecture, same package for the package-private gathers). The two gathers are the
 * whole semantics of the value-head orders and the fused {@code ssm_ba} row split: a grouped
 * GGUF's value head h reads stored row h (identity), a tiled GGUF's stored position
 * {@code k + r * n_k} holds grouped head {@code k * g + r}, and the fused {@code ssm_ba} holds
 * grouped head {@code k * g + r}'s beta at row {@code k * 2g + r} and its alpha at row
 * {@code k * 2g + g + r}.
 *
 * <p>The unequal-head validations (a GROUPED declaration whose value-head count is not a
 * multiple of the key-head count, a TILED declaration on an equal-head model) live in
 * {@code buildGDNAttention}'s own argument checks and fire at graph build. The full-model
 * comparison is the GgufReferenceLogitsTest rows this unit's report lists (qwen3 / qwen35 /
 * qwen against {@code llamacpp_reference_logits.py}), post-build.
 */
class GdnHeadOrderPieceTest {

    /** Equal heads: the tiled and grouped orders coincide (identity). */
    @Test
    void groupedOrderIsTheIdentity() {
        // Equal heads: tiled-to-grouped is the identity.
        assertArrayEquals(identity(4), LLaMAArchitecture.tiledToGroupedHeadGather(4, 4));
        // 16 key / 32 value heads (g = 2): grouped head k*2+r reads tiled stored position k + r*16.
        int[] expected = new int[32];
        for (int h = 0; h < 32; h++) {
            expected[h] = (h / 2) + (h % 2) * 16;
        }
        assertArrayEquals(expected, LLaMAArchitecture.tiledToGroupedHeadGather(32, 16));
    }

    /** TILED: stored position k + r * n_k holds grouped head k * g + r. */
    @Test
    void tiledOrderReordersIntoTheGroupedHeads() {
        // 4 key / 8 value heads (g = 2): grouped [k0r0, k0r1, k1r0, k1r1, k2r0, k2r1, k3r0, k3r1]
        // reads tiled positions [0, 4, 1, 5, 2, 6, 3, 7].
        assertArrayEquals(new int[] {0, 4, 1, 5, 2, 6, 3, 7},
                LLaMAArchitecture.tiledToGroupedHeadGather(8, 4));
        // 2 key / 6 value heads (g = 3): grouped [k0r0, k0r1, k0r2, k1r0, k1r1, k1r2]
        // reads tiled positions [0, 2, 4, 1, 3, 5].
        assertArrayEquals(new int[] {0, 2, 4, 1, 3, 5},
                LLaMAArchitecture.tiledToGroupedHeadGather(6, 2));
    }

    /** The fused ssm_ba split: beta rows first half of each key head's 2g-row block, alpha second. */
    @Test
    void ssmBaRowsSplitBetaAndAlphaPerKeyHead() {
        // 4 key / 8 value heads (g = 2): grouped head k*2+r reads beta row k*4+r and
        // alpha row k*4+2+r.
        assertArrayEquals(new int[] {0, 1, 4, 5, 8, 9, 12, 13},
                LLaMAArchitecture.ssmBaRowGather(8, 4, false));
        assertArrayEquals(new int[] {2, 3, 6, 7, 10, 11, 14, 15},
                LLaMAArchitecture.ssmBaRowGather(8, 4, true));
        // 2 key / 6 value heads (g = 3): beta rows k*6+r, alpha rows k*6+3+r.
        assertArrayEquals(new int[] {0, 1, 2, 6, 7, 8},
                LLaMAArchitecture.ssmBaRowGather(6, 2, false));
        assertArrayEquals(new int[] {3, 4, 5, 9, 10, 11},
                LLaMAArchitecture.ssmBaRowGather(6, 2, true));
    }

    /** The two splits disagree (a beta row is never an alpha row), so mixing them up is observable. */
    @Test
    void betaAndAlphaSplitsAreDisjoint() {
        int[] beta = LLaMAArchitecture.ssmBaRowGather(8, 4, false);
        int[] alpha = LLaMAArchitecture.ssmBaRowGather(8, 4, true);
        for (int b : beta) {
            for (int a : alpha) {
                assertTrue(b != a, "beta row " + b + " collides with alpha row " + a);
            }
        }
    }

    private static int[] identity(int n) {
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) ids[i] = i;
        return ids;
    }
}
