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

package org.eclipse.deeplearning4j.llm.generation.speculative;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * Tree-structured verification for speculative decoding via attention mask manipulation.
 *
 * <p>Instead of verifying a single linear chain of speculative tokens, tree attention
 * verifies multiple candidate branches in a single forward pass by constructing a
 * tree-shaped attention mask. This allows the target model to evaluate multiple
 * speculation hypotheses simultaneously, increasing the probability of accepting at
 * least one long branch.</p>
 *
 * <h2>How it works</h2>
 * <p>Given a token tree where each node can have multiple children (candidate next tokens),
 * we flatten the tree into a sequence and build a custom attention mask that encodes the
 * tree structure:</p>
 * <pre>
 *            root
 *           /    \
 *         A        B
 *        / \        |
 *       C   D       E
 *
 * Flattened: [root, A, B, C, D, E]
 * Attention mask (1=attend, 0=masked):
 *   root: [1, 0, 0, 0, 0, 0]  -- root attends to itself
 *   A:    [1, 1, 0, 0, 0, 0]  -- A attends to root and A
 *   B:    [1, 0, 1, 0, 0, 0]  -- B attends to root and B
 *   C:    [1, 1, 0, 1, 0, 0]  -- C attends to root, A, and C
 *   D:    [1, 1, 0, 0, 1, 0]  -- D attends to root, A, and D
 *   E:    [1, 0, 1, 0, 0, 1]  -- E attends to root, B, and E
 * </pre>
 *
 * <p>After the forward pass, we verify each path from root to leaf and select the
 * longest accepted path. This is more efficient than running separate forward passes
 * for each branch.</p>
 *
 * <h2>Usage with speculative decoding</h2>
 * <ol>
 *   <li>Draft model generates a tree of candidate tokens (e.g., top-2 at each position)</li>
 *   <li>TreeAttentionVerifier flattens the tree and builds the attention mask</li>
 *   <li>Target model runs one forward pass with the tree mask</li>
 *   <li>Verifier checks all paths and returns the longest accepted path</li>
 * </ol>
 *
 * @author Eclipse Deeplearning4j Contributors
 * @see Speculator
 * @see DraftModelSpeculator
 */
@Slf4j
public class TreeAttentionVerifier {

    /**
     * A node in the speculative token tree.
     *
     * <p>Each node holds a candidate token ID and references to its children
     * (alternative next-token predictions). The root node typically holds the
     * last verified token from the previous generation step.</p>
     */
    public static class TreeNode {
        @Getter
        private final int tokenId;

        @Getter
        private final int flatIndex;

        @Getter
        private final TreeNode parent;

        @Getter
        private final List<TreeNode> children;

        @Getter
        private final int depth;

        public TreeNode(int tokenId, int flatIndex, TreeNode parent, int depth) {
            this.tokenId = tokenId;
            this.flatIndex = flatIndex;
            this.parent = parent;
            this.children = new ArrayList<>();
            this.depth = depth;
        }

        /**
         * Add a child node to this node.
         *
         * @param childTokenId the candidate token ID for the child
         * @param childFlatIndex the position in the flattened sequence
         * @return the newly created child node
         */
        public TreeNode addChild(int childTokenId, int childFlatIndex) {
            TreeNode child = new TreeNode(childTokenId, childFlatIndex, this, this.depth + 1);
            children.add(child);
            return child;
        }

        /** Whether this node is a leaf (has no children). */
        public boolean isLeaf() {
            return children.isEmpty();
        }
    }

    /**
     * Result of tree-structured verification.
     */
    public static class TreeVerificationResult {
        /** The longest accepted path of token IDs (excluding root). */
        @Getter
        private final int[] acceptedTokens;

        /** The correction token at the first rejection point. */
        @Getter
        private final int correctionToken;

        /** Total number of nodes in the tree that were evaluated. */
        @Getter
        private final int totalNodesEvaluated;

        /** Number of distinct root-to-leaf paths in the tree. */
        @Getter
        private final int totalPaths;

        public TreeVerificationResult(int[] acceptedTokens, int correctionToken,
                                      int totalNodesEvaluated, int totalPaths) {
            this.acceptedTokens = acceptedTokens;
            this.correctionToken = correctionToken;
            this.totalNodesEvaluated = totalNodesEvaluated;
            this.totalPaths = totalPaths;
        }
    }

    /**
     * Build a tree attention mask for a flattened token tree.
     *
     * <p>The mask encodes tree structure so that each node attends only to its ancestors
     * and itself. Combined with the existing past KV cache attention, this allows all
     * branches to be evaluated in one forward pass.</p>
     *
     * @param root the root node of the token tree
     * @param treeSize total number of nodes in the tree (including root)
     * @param pastSeqLen length of existing KV cache (past tokens to attend to)
     * @return attention mask of shape {@code [1, 1, treeSize, pastSeqLen + treeSize]},
     *         FLOAT dtype, with {@link ModelIOConfig#MASK_FILL} for masked positions
     */
    public static INDArray buildTreeAttentionMask(TreeNode root, int treeSize, long pastSeqLen) {
        long totalLen = pastSeqLen + treeSize;
        float[] maskData = new float[(int) (treeSize * totalLen)];

        // Initialize all tree positions as masked
        Arrays.fill(maskData, ModelIOConfig.MASK_FILL);

        // For each node, unmask its ancestors and itself (in the tree portion)
        // and all past KV positions
        List<TreeNode> flatNodes = new ArrayList<>(treeSize);
        flattenTree(root, flatNodes);

        for (TreeNode node : flatNodes) {
            int queryIdx = node.getFlatIndex();
            int rowOffset = (int) (queryIdx * totalLen);

            // Attend to all past KV cache positions
            for (int k = 0; k < pastSeqLen; k++) {
                maskData[rowOffset + k] = 0.0f;
            }

            // Attend to self
            maskData[rowOffset + (int) pastSeqLen + queryIdx] = 0.0f;

            // Attend to all ancestors
            TreeNode ancestor = node.getParent();
            while (ancestor != null) {
                maskData[rowOffset + (int) pastSeqLen + ancestor.getFlatIndex()] = 0.0f;
                ancestor = ancestor.getParent();
            }
        }

        return Nd4j.createFromArray(maskData).reshape(1, 1, treeSize, totalLen);
    }

    /**
     * Build a position ID tensor for tree-structured positions.
     *
     * <p>Each node in the tree has a position equal to {@code pastSeqLen + depth},
     * since nodes at the same tree depth are at the same logical sequence position
     * (they represent alternative tokens for the same step).</p>
     *
     * @param root the root node of the token tree
     * @param treeSize total number of nodes
     * @param pastSeqLen length of existing KV cache
     * @return position IDs of shape {@code [1, treeSize]}, LONG dtype
     */
    public static INDArray buildTreePositionIds(TreeNode root, int treeSize, long pastSeqLen) {
        long[] posIds = new long[treeSize];
        List<TreeNode> flatNodes = new ArrayList<>(treeSize);
        flattenTree(root, flatNodes);

        for (TreeNode node : flatNodes) {
            posIds[node.getFlatIndex()] = pastSeqLen + node.getDepth();
        }

        return Nd4j.createFromArray(posIds).reshape(1, treeSize);
    }

    /**
     * Flatten the flattened token sequence from the tree (for embedding lookup).
     *
     * @param root the root node
     * @param treeSize total number of nodes
     * @return array of token IDs in flattened order
     */
    public static int[] flattenTokenIds(TreeNode root, int treeSize) {
        int[] tokenIds = new int[treeSize];
        List<TreeNode> flatNodes = new ArrayList<>(treeSize);
        flattenTree(root, flatNodes);

        for (TreeNode node : flatNodes) {
            tokenIds[node.getFlatIndex()] = node.getTokenId();
        }

        return tokenIds;
    }

    /**
     * Verify all paths in the token tree against the target model's logits.
     *
     * <p>For each root-to-leaf path, checks how many tokens the target model agrees
     * with via greedy decoding. Returns the longest accepted path.</p>
     *
     * @param root the root node of the token tree
     * @param treeSize total number of nodes
     * @param logits target model logits, shape {@code [1, treeSize, vocabSize]}
     * @return the verification result with the longest accepted path
     */
    public static TreeVerificationResult verifyTree(TreeNode root, int treeSize, INDArray logits) {
        // Collect all root-to-leaf paths
        List<List<TreeNode>> paths = new ArrayList<>();
        collectPaths(root, new ArrayList<>(), paths);

        // Greedy selection follows the native token_sample contract: a fully masked row yields the
        // no-candidate id V. V never matches a tree token (acceptance stops there) and the chosen
        // path's correction/bonus is checked once, below, before it is returned.
        final long vocabSize = logits.size(logits.rank() - 1);
        int bestAccepted = -1;
        int[] bestTokens = new int[0];
        long bestCorrectionToken = -1;

        for (List<TreeNode> path : paths) {
            // path[0] is the root; path[1..] are the speculative tokens to verify
            int accepted = 0;
            long correctionToken = -1;

            for (int i = 0; i < path.size() - 1; i++) {
                TreeNode current = path.get(i);
                TreeNode next = path.get(i + 1);

                // The logits at current's position predict the next token
                long modelToken = greedyTokenAtPosition(logits, current.getFlatIndex());

                if (modelToken == next.getTokenId()) {
                    accepted++;
                } else {
                    correctionToken = modelToken;
                    break;
                }
            }

            // If all tokens in path accepted, correction comes from the last node's logits
            if (correctionToken < 0 && path.size() > 1) {
                TreeNode lastNode = path.get(path.size() - 1);
                correctionToken = greedyTokenAtPosition(logits, lastNode.getFlatIndex());
            } else if (correctionToken < 0) {
                correctionToken = greedyTokenAtPosition(logits, root.getFlatIndex());
            }

            if (accepted > bestAccepted) {
                bestAccepted = accepted;
                bestCorrectionToken = correctionToken;

                // Build accepted token array (path[1] through path[accepted], excluding root)
                bestTokens = new int[accepted];
                for (int i = 0; i < accepted; i++) {
                    bestTokens[i] = path.get(i + 1).getTokenId();
                }
            }
        }

        if (bestAccepted < 0) {
            bestAccepted = 0;
            bestCorrectionToken = greedyTokenAtPosition(logits, root.getFlatIndex());
        }

        int correction = SampledTokenContract.requireCandidate(
                bestCorrectionToken, vocabSize, "TreeAttentionVerifier", bestAccepted);
        return new TreeVerificationResult(bestTokens, correction, treeSize, paths.size());
    }

    /** Default DFlash2 pair weight for alternate candidate ranking (Basalt PR #5325). */
    public static final double DEFAULT_SPARE_ROW_PAIR_WEIGHT = 0.6;
    /** Default per-step depth discount (10% per extra step, Basalt PR #5325). */
    public static final double DEFAULT_SPARE_ROW_DEPTH_DISCOUNT = 0.9;

    /** Ranked 2nd-choice alternate branch candidate for a spare verify row. */
    public static final class SpareRowCandidate {
        @Getter private final int forkPos;
        @Getter private final int altTokenId;
        @Getter private final double score;

        public SpareRowCandidate(int forkPos, int altTokenId, double score) {
            this.forkPos = forkPos;
            this.altTokenId = altTokenId;
            this.score = score;
        }
    }

    /**
     * Select the best 2nd-choice alternate branch to pack into a spare verify row, using Basalt
     * PR #5325's {@code 0.6} pair weight and {@code 0.9^depth} (10%/step) discount.
     *
     * @return the highest-scoring valid alternate candidate, or {@code null} if none differs from primary
     */
    public static SpareRowCandidate selectBestAlternate(int[] primaryDraftIds,
                                                        int[] altTokenIds,
                                                        double[] altProbs,
                                                        double pairWeight,
                                                        double depthDiscount) {
        if (primaryDraftIds == null || altTokenIds == null || altProbs == null) {
            return null;
        }
        int len = Math.min(primaryDraftIds.length, Math.min(altTokenIds.length, altProbs.length));
        SpareRowCandidate best = null;
        double discount = 1.0;
        for (int pos = 0; pos < len; pos++) {
            int altTok = altTokenIds[pos];
            if (altTok >= 0 && altTok != primaryDraftIds[pos] && altProbs[pos] > 0.0) {
                double score = pairWeight * altProbs[pos] * discount;
                if (best == null || score > best.score) {
                    best = new SpareRowCandidate(pos, altTok, score);
                }
            }
            discount *= depthDiscount;
        }
        return best;
    }

    /** Complete 2-branch spare-row verification plan (tree, mask, positions, and row mapping). */
    public static final class SpareRowPlan {
        @Getter private final TreeNode root;
        @Getter private final int treeSize;
        @Getter private final int[] primaryDraftIds;
        @Getter private final int forkPos;
        @Getter private final int altTokenId;
        @Getter private final int altRowIndex;
        @Getter private final int[] flatTokenIds;
        @Getter private final INDArray attentionMask;
        @Getter private final INDArray positionIds;

        public SpareRowPlan(TreeNode root, int treeSize, int[] primaryDraftIds, int forkPos,
                            int altTokenId, int altRowIndex, int[] flatTokenIds,
                            INDArray attentionMask, INDArray positionIds) {
            this.root = root;
            this.treeSize = treeSize;
            this.primaryDraftIds = primaryDraftIds.clone();
            this.forkPos = forkPos;
            this.altTokenId = altTokenId;
            this.altRowIndex = altRowIndex;
            this.flatTokenIds = flatTokenIds;
            this.attentionMask = attentionMask;
            this.positionIds = positionIds;
        }

        public void close() {
            if (attentionMask != null && !attentionMask.wasClosed()) attentionMask.close();
            if (positionIds != null && !positionIds.wasClosed()) positionIds.close();
        }
    }

    /** Result of verifying a {@link SpareRowPlan}, including exact committed flat row indices. */
    public static final class SpareRowVerificationResult {
        @Getter private final int[] acceptedTokens;
        @Getter private final int correctionToken;
        @Getter private final boolean usedAlternateBranch;
        /** Flat window row indices accepted (for KV compaction &amp; accepted-row-only indexer defer). */
        @Getter private final int[] acceptedFlatRowIndices;

        public SpareRowVerificationResult(int[] acceptedTokens, int correctionToken,
                                          boolean usedAlternateBranch, int[] acceptedFlatRowIndices) {
            this.acceptedTokens = acceptedTokens;
            this.correctionToken = correctionToken;
            this.usedAlternateBranch = usedAlternateBranch;
            this.acceptedFlatRowIndices = acceptedFlatRowIndices;
        }
    }

    /**
     * Build a Basalt PR #5325 spare-row 2-branch verification plan.
     *
     * <p>Flat row layout: {@code [0] = root}, {@code [1..L] = primaryDraftIds[0..L-1]},
     * {@code [L+1] = altTokenId} attached as a child of node {@code forkPos}. The spare row shares
     * logical position {@code pastSeqLen + forkPos + 1} with primary row {@code forkPos + 1} and
     * attends strictly to {@code pastKV} + ancestors {@code [0..forkPos]} + itself.</p>
     */
    public static SpareRowPlan buildSpareRowTwoBranchPlan(int rootTokenId,
                                                          int[] primaryDraftIds,
                                                          int forkPos,
                                                          int altTokenId,
                                                          long pastSeqLen) {
        if (primaryDraftIds == null || primaryDraftIds.length == 0) {
            throw new IllegalArgumentException("primaryDraftIds must be non-empty");
        }
        if (forkPos < 0 || forkPos >= primaryDraftIds.length) {
            throw new IllegalArgumentException("forkPos out of range: " + forkPos);
        }
        int L = primaryDraftIds.length;
        TreeNode root = new TreeNode(rootTokenId, 0, null, 0);
        TreeNode cur = root;
        TreeNode forkParent = (forkPos == 0) ? root : null;
        for (int i = 0; i < L; i++) {
            cur = cur.addChild(primaryDraftIds[i], i + 1);
            if (i + 1 == forkPos) {
                forkParent = cur;
            }
        }
        int altRowIndex = L + 1;
        forkParent.addChild(altTokenId, altRowIndex);
        int treeSize = L + 2;

        INDArray mask = buildTreeAttentionMask(root, treeSize, pastSeqLen);
        INDArray posIds = buildTreePositionIds(root, treeSize, pastSeqLen);
        int[] flatIds = flattenTokenIds(root, treeSize);
        return new SpareRowPlan(root, treeSize, primaryDraftIds, forkPos, altTokenId, altRowIndex, flatIds, mask, posIds);
    }

    /**
     * Greedy spare-row 2-branch verification: target evaluates once per step along primary; if the
     * primary draft disagrees at {@code forkPos} and target's greedy pick equals {@code altTokenId},
     * switches cleanly to {@code altRowIndex} and extracts the bonus token from {@code altRowIndex}
     * without running an extra forward pass.
     */
    public static SpareRowVerificationResult verifySpareRowTwoBranch(SpareRowPlan plan, INDArray logits) {
        final long vocabSize = logits.size(logits.rank() - 1);
        int[] primary = plan.getPrimaryDraftIds();
        int L = primary.length;
        int forkPos = plan.getForkPos();
        int altTok = plan.getAltTokenId();
        int altRow = plan.getAltRowIndex();

        List<Integer> accepted = new ArrayList<>(L + 1);
        List<Integer> committedRows = new ArrayList<>(L + 2);
        boolean usedAlt = false;
        long bonusOrCorrection = -1;

        for (int pos = 0; pos < L; pos++) {
            committedRows.add(pos);
            long modelToken = greedyTokenAtPosition(logits, pos);
            if (modelToken == primary[pos]) {
                accepted.add(primary[pos]);
            } else if (pos == forkPos && modelToken == altTok) {
                accepted.add(altTok);
                committedRows.add(altRow);
                bonusOrCorrection = greedyTokenAtPosition(logits, altRow);
                usedAlt = true;
                break;
            } else {
                bonusOrCorrection = modelToken;
                break;
            }
        }
        if (bonusOrCorrection < 0) {
            committedRows.add(L);
            bonusOrCorrection = greedyTokenAtPosition(logits, L);
        }

        int correction = SampledTokenContract.requireCandidate(
                bonusOrCorrection, vocabSize, "TreeAttentionVerifier.spareRow", accepted.size());
        return new SpareRowVerificationResult(
                accepted.stream().mapToInt(Integer::intValue).toArray(),
                correction,
                usedAlt,
                committedRows.stream().mapToInt(Integer::intValue).toArray());
    }

    /**
     * Lossless stochastic spare-row 2-branch verification (Leviathan/Chen rejection sampling).
     * Target draws ONCE at the first rejection; if that rejection occurs at {@code forkPos} and the
     * drawn residual token equals {@code altTokenId}, immediately promotes {@code altRowIndex} and
     * samples the bonus token from {@code targetProbs[altRowIndex]} using {@code altBonusUniform}.
     */
    public static SpareRowVerificationResult verifySpareRowTwoBranchSampled(SpareRowPlan plan,
                                                                            INDArray targetProbs,
                                                                            INDArray primaryDraftProbs,
                                                                            double[] acceptUniforms,
                                                                            double residualUniform,
                                                                            double altBonusUniform) {
        int[] primary = plan.getPrimaryDraftIds();
        int L = primary.length;
        int vocab = (int) targetProbs.size(targetProbs.rank() - 1);
        int forkPos = plan.getForkPos();
        int altTok = plan.getAltTokenId();
        int altRow = plan.getAltRowIndex();

        List<Integer> accepted = new ArrayList<>(L + 1);
        List<Integer> committedRows = new ArrayList<>(L + 2);
        boolean usedAlt = false;
        int correction = -1;

        for (int pos = 0; pos < L; pos++) {
            committedRows.add(pos);
            int dTok = primary[pos];
            double p = readProb(targetProbs, pos, dTok);
            double q = primaryDraftProbs != null ? readProb(primaryDraftProbs, pos, dTok) : 1.0;
            double ratio = q > 0.0 ? Math.min(1.0, p / q) : (p > 0.0 ? 1.0 : 0.0);
            if (acceptUniforms[pos] < ratio) {
                accepted.add(dTok);
            } else {
                // Draw once from normalized residual max(0, p - q)
                int drawn = drawResidual(targetProbs, primaryDraftProbs, pos, dTok, vocab, residualUniform);
                if (pos == forkPos && drawn == altTok) {
                    accepted.add(altTok);
                    committedRows.add(altRow);
                    correction = drawRow(targetProbs, altRow, vocab, altBonusUniform);
                    usedAlt = true;
                } else {
                    correction = drawn;
                }
                break;
            }
        }
        if (correction < 0) {
            committedRows.add(L);
            correction = drawRow(targetProbs, L, vocab, residualUniform);
        }

        return new SpareRowVerificationResult(
                accepted.stream().mapToInt(Integer::intValue).toArray(),
                correction,
                usedAlt,
                committedRows.stream().mapToInt(Integer::intValue).toArray());
    }

    private static double readProb(INDArray probs, int row, int tokenId) {
        if (probs.rank() == 3) {
            return probs.getDouble(0, row, tokenId);
        }
        return probs.getDouble(row, tokenId);
    }

    private static int drawRow(INDArray probs, int row, int vocab, double u) {
        double total = 0.0;
        for (int v = 0; v < vocab; v++) {
            double w = Math.max(0.0, readProb(probs, row, v));
            total += w;
        }
        if (total <= 0.0) return 0;
        double target = u * total;
        double running = 0.0;
        int lastPos = 0;
        for (int v = 0; v < vocab; v++) {
            double w = Math.max(0.0, readProb(probs, row, v));
            if (w > 0.0) {
                lastPos = v;
                running += w;
                if (running >= target) return v;
            }
        }
        return lastPos;
    }

    private static int drawResidual(INDArray targetProbs, INDArray draftProbs,
                                    int row, int rejectedDraftTok, int vocab, double u) {
        double total = 0.0;
        for (int v = 0; v < vocab; v++) {
            double p = Math.max(0.0, readProb(targetProbs, row, v));
            double q = draftProbs != null ? Math.max(0.0, readProb(draftProbs, row, v)) : (v == rejectedDraftTok ? 1.0 : 0.0);
            double r = Math.max(0.0, p - q);
            total += r;
        }
        if (total <= 0.0) {
            return drawRow(targetProbs, row, vocab, u);
        }
        double target = u * total;
        double running = 0.0;
        int lastPos = 0;
        for (int v = 0; v < vocab; v++) {
            double p = Math.max(0.0, readProb(targetProbs, row, v));
            double q = draftProbs != null ? Math.max(0.0, readProb(draftProbs, row, v)) : (v == rejectedDraftTok ? 1.0 : 0.0);
            double r = Math.max(0.0, p - q);
            if (r > 0.0) {
                lastPos = v;
                running += r;
                if (running >= target) return v;
            }
        }
        return lastPos;
    }

    /** Default Strata PR #12041 DFlash-2 Tree-16 calibration parameters ({@code beta=0.5, tau=1.5}). */
    public static final float DEFAULT_DFLASH_BETA = 0.5f;
    public static final float DEFAULT_DFLASH_TAU = 1.5f;
    public static final int DEFAULT_DFLASH_TREE_BUDGET = 16;

    /**
     * Build a calibrated DFlash-2 candidate token tree up to {@code maxTreeNodes} (default Tree-16)
     * using temperature-calibrated log-probabilities and depth decay {@code beta} (Strata PR #12041:
     * {@code beta=0.5, tau=1.5}).
     *
     * <p>Each step {@code d = 0..stepLogits.length-1} provides draft logits for depth {@code d + 1}.
     * At every step, logits are temperature-scaled by {@code 1 / tau} into log-probabilities and the
     * top {@code maxBranchPerStep} tokens are expanded via a best-first frontier ordered by cumulative
     * calibrated path score {@code parentScore + (beta^depth) * logP(tok | tau)} until
     * {@code maxTreeNodes} total nodes (including root) are allocated.</p>
     *
     * @param rootTokenId      last verified token ID at flat index 0
     * @param stepLogits       per-step draft logits {@code [numSteps][vocabSize]}
     * @param maxTreeNodes     maximum total tree nodes including root (e.g. 16 for Tree-16)
     * @param maxBranchPerStep maximum candidate children considered per expanded node (e.g. 4)
     * @param beta             depth decay factor in {@code (0, 1]} (default {@code 0.5f})
     * @param tau              calibration temperature {@code > 0} (default {@code 1.5f})
     * @return built tree result ready for {@link #buildTreeAttentionMask} and {@link #verifyTree}
     */
    public static TreeBuildResult buildCalibratedCandidateTree(
            int rootTokenId,
            float[][] stepLogits,
            int maxTreeNodes,
            int maxBranchPerStep,
            float beta,
            float tau) {
        if (maxTreeNodes < 1) {
            throw new IllegalArgumentException("maxTreeNodes must be >= 1, got " + maxTreeNodes);
        }
        if (tau <= 0.0f) {
            throw new IllegalArgumentException("tau must be > 0, got " + tau);
        }
        if (beta <= 0.0f || beta > 1.0f) {
            throw new IllegalArgumentException("beta must be in (0, 1], got " + beta);
        }
        TreeNode root = new TreeNode(rootTokenId, 0, null, 0);
        if (stepLogits == null || stepLogits.length == 0 || maxTreeNodes == 1) {
            return new TreeBuildResult(root, 1);
        }

        int numSteps = stepLogits.length;
        int branchCap = Math.max(1, maxBranchPerStep);
        int[][] topIds = new int[numSteps][];
        double[][] topLogProbs = new double[numSteps][];

        for (int s = 0; s < numSteps; s++) {
            float[] row = stepLogits[s];
            if (row == null || row.length == 0) {
                topIds[s] = new int[0];
                topLogProbs[s] = new double[0];
                continue;
            }
            int k = Math.min(branchCap, row.length);
            double maxScaled = Double.NEGATIVE_INFINITY;
            for (float v : row) {
                double sv = v / (double) tau;
                if (sv > maxScaled) {
                    maxScaled = sv;
                }
            }
            double sumExp = 0.0;
            for (float v : row) {
                sumExp += Math.exp((v / (double) tau) - maxScaled);
            }
            double logZ = maxScaled + Math.log(Math.max(sumExp, 1e-30));

            int[] bestTok = new int[k];
            double[] bestLp = new double[k];
            Arrays.fill(bestTok, -1);
            Arrays.fill(bestLp, Double.NEGATIVE_INFINITY);
            for (int v = 0; v < row.length; v++) {
                double lp = (row[v] / (double) tau) - logZ;
                if (lp > bestLp[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && lp > bestLp[pos - 1]) {
                        bestLp[pos] = bestLp[pos - 1];
                        bestTok[pos] = bestTok[pos - 1];
                        pos--;
                    }
                    bestLp[pos] = lp;
                    bestTok[pos] = v;
                }
            }
            topIds[s] = bestTok;
            topLogProbs[s] = bestLp;
        }

        final class FrontierCandidate {
            final TreeNode parent;
            final int tokenId;
            final int stepIdx;
            final double score;

            FrontierCandidate(TreeNode parent, int tokenId, int stepIdx, double score) {
                this.parent = parent;
                this.tokenId = tokenId;
                this.stepIdx = stepIdx;
                this.score = score;
            }
        }

        PriorityQueue<FrontierCandidate> frontier = new PriorityQueue<>(
                Comparator.comparingDouble((FrontierCandidate c) -> c.score).reversed()
                        .thenComparingInt(c -> c.stepIdx)
                        .thenComparingInt(c -> c.tokenId));

        for (int i = 0; i < topIds[0].length; i++) {
            if (topIds[0][i] >= 0) {
                frontier.add(new FrontierCandidate(root, topIds[0][i], 0, topLogProbs[0][i]));
            }
        }

        int nextFlatIdx = 1;
        while (nextFlatIdx < maxTreeNodes && !frontier.isEmpty()) {
            FrontierCandidate best = frontier.poll();
            TreeNode child = best.parent.addChild(best.tokenId, nextFlatIdx++);
            int nextStep = best.stepIdx + 1;
            if (nextStep < numSteps && topIds[nextStep].length > 0) {
                double depthWeight = Math.pow(beta, nextStep);
                for (int i = 0; i < topIds[nextStep].length; i++) {
                    if (topIds[nextStep][i] >= 0) {
                        double childScore = best.score + depthWeight * topLogProbs[nextStep][i];
                        frontier.add(new FrontierCandidate(child, topIds[nextStep][i], nextStep, childScore));
                    }
                }
            }
        }

        return new TreeBuildResult(root, nextFlatIdx);
    }

    /** Convenience overload using Strata PR #12041 defaults ({@code Tree-16, branch=4, beta=0.5, tau=1.5}). */
    public static TreeBuildResult buildCalibratedCandidateTree(int rootTokenId, float[][] stepLogits) {
        return buildCalibratedCandidateTree(
                rootTokenId, stepLogits, DEFAULT_DFLASH_TREE_BUDGET, 4, DEFAULT_DFLASH_BETA, DEFAULT_DFLASH_TAU);
    }

    /**
     * Build a simple token tree from a draft model's top-k predictions at each depth.
     *
     * <p>Creates a balanced tree where each node has {@code branchFactor} children,
     * up to {@code maxDepth} levels deep. The token IDs at each position come from
     * the provided predictions array.</p>
     *
     * @param rootTokenId the root token ID (last verified token)
     * @param predictions predicted tokens, shape {@code [maxDepth][branchFactor]}
     * @param maxDepth maximum tree depth
     * @param branchFactor number of children per node
     * @return a pair of (root node, total tree size)
     */
    public static TreeBuildResult buildBalancedTree(
            int rootTokenId, int[][] predictions, int maxDepth, int branchFactor) {

        int nextFlatIndex = 0;
        TreeNode root = new TreeNode(rootTokenId, nextFlatIndex++, null, 0);

        List<TreeNode> currentLevel = new ArrayList<>();
        currentLevel.add(root);

        for (int depth = 0; depth < maxDepth && depth < predictions.length; depth++) {
            List<TreeNode> nextLevel = new ArrayList<>();
            int numBranches = Math.min(branchFactor, predictions[depth].length);

            for (TreeNode parent : currentLevel) {
                for (int b = 0; b < numBranches; b++) {
                    TreeNode child = parent.addChild(predictions[depth][b], nextFlatIndex++);
                    nextLevel.add(child);
                }
            }
            currentLevel = nextLevel;
        }

        return new TreeBuildResult(root, nextFlatIndex);
    }

    /**
     * Result of building a token tree.
     */
    public static class TreeBuildResult {
        @Getter
        private final TreeNode root;

        @Getter
        private final int treeSize;

        public TreeBuildResult(TreeNode root, int treeSize) {
            this.root = root;
            this.treeSize = treeSize;
        }
    }

    // ========== Internal Helpers ==========

    /**
     * Flatten the tree into a list in flat-index order.
     */
    private static void flattenTree(TreeNode node, List<TreeNode> result) {
        // Ensure the list is large enough
        while (result.size() <= node.getFlatIndex()) {
            result.add(null);
        }
        result.set(node.getFlatIndex(), node);

        for (TreeNode child : node.getChildren()) {
            flattenTree(child, result);
        }
    }

    /**
     * Collect all root-to-leaf paths in the tree.
     */
    private static void collectPaths(TreeNode node, List<TreeNode> currentPath, List<List<TreeNode>> allPaths) {
        currentPath.add(node);

        if (node.isLeaf()) {
            allPaths.add(new ArrayList<>(currentPath));
        } else {
            for (TreeNode child : node.getChildren()) {
                collectPaths(child, currentPath, allPaths);
            }
        }

        currentPath.remove(currentPath.size() - 1);
    }

    /**
     * Contract greedy token from logits at a specific flat position ({@code V} when that row is
     * fully masked; see {@link SamplerUtils#greedyToken}).
     */
    private static long greedyTokenAtPosition(INDArray logits, int position) {
        INDArray posLogits;
        if (logits.rank() == 3) {
            posLogits = logits.get(NDArrayIndex.point(0), NDArrayIndex.point(position), NDArrayIndex.all());
        } else if (logits.rank() == 2) {
            posLogits = logits.get(NDArrayIndex.point(position), NDArrayIndex.all());
        } else {
            posLogits = logits;
        }
        return SamplerUtils.greedyToken(posLogits);
    }
}
