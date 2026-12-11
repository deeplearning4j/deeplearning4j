/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.OpaqueNDArray;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Strict admission/build/replay gate: a native ordered slot is NOT a passing lane result. */
class GpuOrderTestSharedContract {
    private static final class Case {
        final LaneUnderTest lane;
        final String op;
        final DataType dtype;
        final int n;
        final boolean flag;
        final int view;
        /** top_k / in_top_k's k (ignored by the sorts). */
        final int k;
        /** The witness group a phase-2 case belongs to (edge, topk, scale); empty for the base matrix. */
        final String group;
        Case(LaneUnderTest lane, String op, DataType dtype, int n, boolean flag, int view) {
            this(lane, op, dtype, n, flag, view, Math.min(n, 3), "");
        }
        Case(LaneUnderTest lane, String op, DataType dtype, int n, boolean flag, int view, int k, String group) {
            this.lane=lane; this.op=op; this.dtype=dtype; this.n=n; this.flag=flag; this.view=view; this.k=k;
            this.group=group;
        }
        public String toString() {
            String base = lane+":"+op+":"+dtype+":"+n+":"+flag+":view"+view;
            if (op.equals("top_k") || op.equals("in_top_k")) base += ":k"+k;
            return group.isEmpty() ? base : base+":"+group;
        }
    }
    static Stream<Case> cases() {
        List<Case> result = new ArrayList<>();
        String[] sorts = {"legacy_sort", "legacy_sort_tad", "legacy_sort_by_key", "legacy_sort_by_value",
                "legacy_sort_tad_by_key", "legacy_sort_tad_by_value"};
        DataType[] types = {DataType.BOOL, DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
                DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64,
                DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
                LaneUnderTest.PTX, LaneUnderTest.VULKAN}) {
            for (DataType type : types) for (String sort : sorts)
                for (boolean descending : new boolean[]{false,true})
                    for (int view=0;view<4;view++)
                        for (int n : new int[]{1,3,8,33,1025})
                            if (!(sort.equals("legacy_sort") && view == 1 && n > 1))
                                result.add(new Case(lane,sort,type,n,descending,view));
            for (DataType type : types)
                for (boolean sorted : new boolean[]{false,true})
                    for (int view=0;view<4;view++)
                        result.add(new Case(lane,"top_k",type,33,sorted,view));
            for (DataType type : new DataType[]{DataType.FLOAT,DataType.DOUBLE,DataType.HALF,DataType.BFLOAT16})
                for (int view=0;view<4;view++)
                    result.add(new Case(lane,"in_top_k",type,33,true,view));
        }
        return result.stream();
    }
    /** Every executor that runs the ORDER templates (the bitonic program switch reaches each of them). */
    private static final LaneUnderTest[] ORDER_PROGRAM_LANES = {LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX, LaneUnderTest.VULKAN, LaneUnderTest.LEVEL_ZERO, LaneUnderTest.CPU_MLIR,
            LaneUnderTest.HEXAGON};
    /** CPU_MLIR plus one launch-list lane per backend: the n=65,536 scale cell's lanes. */
    private static final LaneUnderTest[] ORDER_SCALE_LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.NVRTC,
            LaneUnderTest.VULKAN, LaneUnderTest.LEVEL_ZERO};
    /** top_k sizes that are not powers of two: an index network padded to a power of two must never surface its
     *  sentinel, whatever k cuts the sorted prefix at. */
    private static final int[] ORDER_NON_POWER_OF_TWO_K = {5, 100, 999};
    /**
     * The ORDER phase-2 witness (the bitonic ruling's list): n=1000 edge keys (NaN, +inf, -0.0 and dense
     * duplicates from {@link #keys}) through the sorts at every float storage, top_k unsorted and sorted at k that
     * are not powers of two, and legacy_sort at n=65,536 on CPU_MLIR plus one launch-list lane per backend.
     */
    static Stream<Case> programSwitchCases() {
        List<Case> result = new ArrayList<>();
        String[] sorts = {"legacy_sort", "legacy_sort_tad", "legacy_sort_by_key"};
        DataType[] floats = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
        for (LaneUnderTest lane : ORDER_PROGRAM_LANES) {
            for (DataType type : floats) for (String sort : sorts)
                for (boolean descending : new boolean[]{false, true})
                    for (int view : new int[]{0, 2})
                        result.add(new Case(lane, sort, type, 1000, descending, view, 3, "edge"));
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                for (int k : ORDER_NON_POWER_OF_TWO_K)
                    for (boolean sorted : new boolean[]{false, true})
                        for (int view : new int[]{0, 2})
                            result.add(new Case(lane, "top_k", type, 1000, sorted, view, k, "topk"));
        }
        for (LaneUnderTest lane : ORDER_SCALE_LANES)
            result.add(new Case(lane, "legacy_sort", DataType.FLOAT, 65_536, false, 0, 3, "scale"));
        return result.stream();
    }
    private static SDVariable[] sortOutputs(SameDiff sd, String op, SDVariable x, SDVariable p,
                                             boolean descending) {
        switch (op) {
            case "legacy_sort": return new LegacySort(sd, x, descending).outputVariables();
            case "legacy_sort_tad": return new LegacySortTad(sd, x, descending, 1).outputVariables();
            case "legacy_sort_by_key": return new LegacySortByKey(sd, x, p, descending).outputVariables();
            case "legacy_sort_by_value": return new LegacySortByValue(sd, p, x, descending).outputVariables();
            case "legacy_sort_tad_by_key":
                return new LegacySortTadByKey(sd, x, p, descending, 1).outputVariables();
            case "legacy_sort_tad_by_value":
                return new LegacySortTadByValue(sd, p, x, descending, 1).outputVariables();
            default: throw new IllegalArgumentException("Unknown sort op: " + op);
        }
    }
    private static INDArray view(INDArray x,int view) {
        if (view==0) return x;
        if (view==1) return x.dup('f');
        INDArray parent=Nd4j.zeros(x.dataType(),x.size(0)+2,x.size(1)*2+3);
        INDArray z=parent.get(NDArrayIndex.interval(1,1+x.size(0)),
                NDArrayIndex.interval(1,view==2?1:2,1+(view==2?x.size(1):2*x.size(1))));
        z.assign(x);
        return z;
    }
    private static INDArray keys(Case c,int iteration) {
        INDArray x=Nd4j.create(c.dtype,2,c.n);
        for (int r=0;r<2;r++) for (int j=0;j<c.n;j++) {
            double value=((j*7+r*3+iteration)%5);
            if (c.dtype == DataType.BOOL) {
                value = ((j * 7 + r * 3 + iteration) & 1);
            } else if (c.dtype.isFPType()) {
                if (j%11==0) value=Double.NaN;
                else if (j%13==0) value=Double.POSITIVE_INFINITY;
                else if (j%17==0) value=-0.0;
            }
            x.putScalar(new long[]{r,j},value);
        }
        return view(x,c.view);
    }
    private static boolean before(double a,long ia,double b,long ib,boolean descending) {
        boolean an=Double.isNaN(a),bn=Double.isNaN(b);
        if (an!=bn) return descending?an:bn;
        if (!an && a!=b) return descending?a>b:a<b;
        return ia<ib;
    }
    private static INDArray[] oracle(Case c,INDArray x,INDArray payload,INDArray targets) {
        boolean sort=!c.op.equals("top_k")&&!c.op.equals("in_top_k");
        boolean tad=c.op.contains("tad") || !sort;
        int rows=tad?2:1,n=tad?c.n:2*c.n,k=c.k;
        if(c.op.equals("in_top_k")) {
            INDArray z=Nd4j.create(DataType.BOOL,2);
            for(int r=0;r<2;r++) {
                long t=targets.getLong(r); int count=0;
                if(t>=0&&t<n) for(int j=0;j<n;j++)
                    if(before(x.getDouble(r,j),j,x.getDouble(r,t),t,true)) count++;
                z.putScalar(r,t>=0&&t<n&&count<k?1:0);
            }
            return new INDArray[]{z};
        }
        INDArray values=Nd4j.create(c.dtype,sort?x.shape():new long[]{2,k});
        INDArray indices=sort?Nd4j.create(DataType.INT64,x.shape()):Nd4j.create(DataType.INT64,2,k);
        for(int r=0;r<rows;r++) {
            Integer[] order=new Integer[n];
            for(int j=0;j<n;j++) order[j]=j;
            final int row=r;
            Arrays.sort(order,(a,b)-> {
                double av=tad?x.getDouble(row,a):x.getDouble(a/c.n,a%c.n);
                double bv=tad?x.getDouble(row,b):x.getDouble(b/c.n,b%c.n);
                return a.equals(b)?0:before(av,a,bv,b,sort?c.flag:true)?-1:1;
            });
            int selected=sort?n:k;
            if(!sort&&!c.flag) Arrays.sort(order,0,k);
            for(int j=0;j<selected;j++) {
                int from=order[j],sr=tad?r:from/c.n,sc=tad?from:from%c.n;
                int dr=tad?r:j/c.n,dc=tad?j:j%c.n;
                values.putScalar(new long[]{dr,dc},x.getDouble(sr,sc));
                indices.putScalar(new long[]{dr,dc},sort?payload.getLong(sr,sc):from);
            }
        }
        if(!sort) return new INDArray[]{values,indices};
        if(!c.op.contains("by_")) return new INDArray[]{values};
        return c.op.endsWith("by_value")?new INDArray[]{indices,values}:new INDArray[]{values,indices};
    }
    static Stream<LaneUnderTest> orderLanes() {
        return Stream.of(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN);
    }
    @ParameterizedTest(name="tensor-k/rank3/{0}")
    @MethodSource("orderLanes")
    void tensorKAndRankThreeAreRealLanePrograms(LaneUnderTest lane) {
        lane.requireRunnable();
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restore = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 1, 2, 33);
            SDVariable k = sd.constant("k", Nd4j.scalar(3));
            SDVariable[] z = new TopK(sd, x, k, false).outputVariables();
            String[] names = {z[0].name(), z[1].name()};
            sd.setOutputs(names);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Case c = new Case(lane, "top_k", DataType.DOUBLE, 33, false, 0);
            Map<String, INDArray> feed = new HashMap<>();
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, "ORDER rank3 tensor k")) {
                for (int iteration = 0; iteration < 4; iteration++) {
                    INDArray values = keys(c, iteration);
                    INDArray[] expected = oracle(c, values, null, null);
                    feed.put("x", values.reshape(1, 2, 33));
                    try {
                        sd.output(feed, names);
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("top_k"), "ORDER rank3 tensor k");
                    }
                    if (iteration == 0) {
                        assertTrue(lane.selectForPlan(sd.dsp(), "ORDER rank3 tensor k").isEmpty());
                        DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                                () -> sd.output(feed, names).get(names[0]), "ORDER rank3 tensor k");
                    }
                    Map<String, INDArray> actual = sd.output(feed, names);
                    for (int output = 0; output < names.length; output++) {
                        assertArrayEquals(new long[]{1, 2, 3}, actual.get(names[output]).shape());
                        assertArrayEquals(expected[output].dup('c').data().asBytes(),
                                actual.get(names[output]).dup('c').data().asBytes());
                    }
                    lane.assertEmittedInLane(sd.dsp(), "top_k", DspDiagnostics.getJsonReport(), "ORDER rank3 tensor k");
                }
            }
        } finally { InferenceSession.setDynamicShapePlanEnabled(previous); restore.run(); }
    }
    @ParameterizedTest(name="exact-i64/{0}")
    @MethodSource("orderLanes")
    void keysAboveDoublePrecisionKeepExactOrder(LaneUnderTest lane) {
        lane.requireRunnable();
        long[] raw = {Long.MAX_VALUE, 9007199254740993L, 9007199254740992L,
                Long.MIN_VALUE, -1L, 0L, Long.MAX_VALUE, 9007199254740993L};
        for (DataType dtype : new DataType[]{DataType.INT64, DataType.UINT64}) {
            boolean previous = InferenceSession.isDynamicShapePlanEnabled();
            Runnable restore = lane.applyEnvironment();
            try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                    DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                DspDiagnostics.clear();
                SDVariable x = sd.placeHolder("x", dtype, 1, raw.length);
                SDVariable p = sd.placeHolder("p", DataType.INT64, 1, raw.length);
                SDVariable[] z = new LegacySortByKey(sd, x, p, true).outputVariables();
                String[] names = {z[0].name(), z[1].name()};
                sd.setOutputs(names); sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true); sd.setDspNativeAutoCompileEnabled(true);
                Integer[] order = new Integer[raw.length];
                for (int i = 0; i < order.length; i++) order[i] = i;
                Arrays.sort(order, (a, b) -> {
                    int key = dtype == DataType.UINT64 ? Long.compareUnsigned(raw[b], raw[a]) : Long.compare(raw[b], raw[a]);
                    return key == 0 ? Integer.compare(a, b) : key;
                });
                long[] expectedKeys = new long[raw.length], expectedIndices = new long[raw.length];
                for (int i = 0; i < raw.length; i++) { expectedKeys[i] = raw[order[i]]; expectedIndices[i] = order[i]; }
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("x", Nd4j.createFromArray(raw).castTo(dtype).reshape(1, raw.length));
                feed.put("p", Nd4j.arange(raw.length).castTo(DataType.INT64).reshape(1, raw.length));
                try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, "exact 64-bit ORDER")) {
                    try {
                        sd.output(feed, names);
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("legacy_sort_by_key"), "exact 64-bit ORDER");
                    }
                    assertTrue(lane.selectForPlan(sd.dsp(), "exact 64-bit ORDER").isEmpty());
                    DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(), () -> sd.output(feed, names).get(names[0]), "exact 64-bit ORDER");
                    Map<String, INDArray> actual = sd.output(feed, names);
                    assertArrayEquals(Nd4j.createFromArray(expectedKeys).castTo(dtype).data().asBytes(),
                            actual.get(names[0]).dup('c').data().asBytes());
                    assertArrayEquals(expectedIndices, actual.get(names[1]).dup('c').data().asLong());
                    lane.assertEmittedInLane(sd.dsp(), "legacy_sort_by_key", DspDiagnostics.getJsonReport(), "exact 64-bit ORDER");
                }
            } finally { InferenceSession.setDynamicShapePlanEnabled(previous); restore.run(); }
        }
    }
    @Test
    void nativeTadSortScratchUsesLogicalNotPhysicalOffsets() {
        // The view's backing array holds 9*47 physical elements, but the view-sized
        // vidx scratch allocation holds only 3*11 entries. Physical scratch addressing
        // would overflow that allocation and corrupt the second and third TAD.
        // A CUDA native regression: it runs in the nd4j-cuda batch, where a missing device FAILS (never a skip).
        assumeTrue("cuda".equals(Nd4j.getBackend().getBackendId()), "CUDA native TAD scratch regression: nd4j-cuda batch only");
        assertTrue(Nd4j.backends().isCudaAvailable(), "the nd4j-cuda batch has no CUDA device for the TAD scratch regression");
        for(boolean descending:new boolean[]{false,true}) for(boolean byValue:new boolean[]{false,true}) {
            int rows=3,n=11;
            INDArray keyParent=Nd4j.zeros(DataType.FLOAT,9,47);
            INDArray valParent=Nd4j.zeros(DataType.INT64,9,47);
            INDArray keys=keyParent.get(NDArrayIndex.interval(1,2,7),NDArrayIndex.interval(2,3,35));
            INDArray vals=valParent.get(NDArrayIndex.interval(1,2,7),NDArrayIndex.interval(2,3,35));
            double[] line={2,1,2,Double.NaN,0,1,2,Double.NaN,0,2,1};
            for(int r=0;r<rows;r++) for(int j=0;j<n;j++) {
                keys.putScalar(new long[]{r,j},line[j]);
                vals.putScalar(new long[]{r,j},j);
            }
            Integer[] order=new Integer[n];
            for(int j=0;j<n;j++) order[j]=j;
            Arrays.sort(order,(a,b)->a.equals(b)?0:before(line[a],a,line[b],b,descending)?-1:1);
            try(OpaqueNDArray k=OpaqueNDArray.fromINDArrayUncached(keys);
                OpaqueNDArray v=OpaqueNDArray.fromINDArrayUncached(vals);
                OpaqueNDArray dims=OpaqueNDArray.fromINDArrayUncached(Nd4j.createFromArray(1L))) {
                if(byValue) Nd4j.getNativeOps().sortTadByValue(null,v,k,dims,descending);
                else Nd4j.getNativeOps().sortTadByKey(null,k,v,dims,descending);
            }
            Nd4j.getExecutioner().commit();
            INDArray foundKeys=keys.dup('c'),foundVals=vals.dup('c');
            for(int r=0;r<rows;r++) for(int j=0;j<n;j++) {
                assertEquals(order[j].longValue(),foundVals.getLong(r,j),"stable original position");
                double actual=foundKeys.getDouble(r,j),expected=line[order[j]];
                assertTrue(Double.isNaN(expected)?Double.isNaN(actual):actual==expected,"view sort key");
            }
        }
    }
    @ParameterizedTest(name="{0}")
    @MethodSource("cases")
    void gpuOrderLaneIsExact(Case c) {
        assertLaneExact(c);
    }
    /** {@link #programSwitchCases()}, each through the same strict lane gate as {@link #gpuOrderLaneIsExact}. */
    @ParameterizedTest(name="{0}")
    @MethodSource("programSwitchCases")
    void orderProgramSwitchWitness(Case c) {
        assertLaneExact(c);
    }
    /** The lane pinned before its first compile, admitted, executed in the lane and byte-exact against the oracle. */
    private static void assertLaneExact(Case c) {
        c.lane.requireRunnable();
        boolean previous=InferenceSession.isDynamicShapePlanEnabled();
        Runnable restore=c.lane.applyEnvironment();
        try(SameDiff sd=SameDiff.create();
            DspDiagnostics.Scope diagnostics=DspDiagnostics.scope(
                    DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable x=sd.placeHolder("x",c.dtype,2,c.n);
            SDVariable p=sd.placeHolder("p",DataType.INT64,2,c.n);
            SDVariable t=sd.placeHolder("t",DataType.INT64,2);
            SDVariable[] outputs;
            if(c.op.equals("top_k")) outputs=new TopK(sd,x,c.k,c.flag).outputVariables();
            else if(c.op.equals("in_top_k")) outputs=new InTopK(sd,x,t,c.k).outputVariables();
            else {
                outputs=sortOutputs(sd,c.op,x,p,c.flag);
            }
            String[] names=new String[outputs.length];
            for(int i=0;i<names.length;i++) names[i]=outputs[i].name();
            sd.setOutputs(names);
            // The lane's own mode (FORCED_MODE_AUDIT lanes are selected by it; LaneUnderTest#pinBeforeFirstCompile and
            // #selectForPlan are no-ops for them), else the plan runs AUTO and never reaches the lane under test.
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String,INDArray> feed=new HashMap<>();
            try(LaneUnderTest.LanePin pin=c.lane.pinBeforeFirstCompile(sd,c.toString())) {
                for(int iteration=0;iteration<4;iteration++) {
                    INDArray data=keys(c,iteration);
                    INDArray payload=view(Nd4j.arange(2*c.n).castTo(DataType.INT64).reshape(2,c.n),c.view);
                    INDArray target=Nd4j.createFromArray(iteration%2==0?0L:-1L,(long)c.n-1);
                    feed.put("x",data);feed.put("p",payload);feed.put("t",target);
                    INDArray[] expected=oracle(c,data,payload,target);
                    try {
                        sd.output(feed,names);
                    } catch(RuntimeException failure) {
                        throw pin.attributed(failure,LaneUnderTest.declarableRoutingKey(c.op),c.toString());
                    }
                    if(iteration==0) {
                        assertTrue(c.lane.selectForPlan(sd.dsp(),c.toString()).isEmpty(),"ORDER lane declined: "+c);
                        DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                                ()->sd.output(feed,names).get(names[0]),c.toString());
                    }
                    Map<String,INDArray> actual=sd.output(feed,names);
                    for(int i=0;i<names.length;i++) {
                        assertEquals(expected[i].dataType(),actual.get(names[i]).dataType(),c.toString());
                        assertArrayEquals(expected[i].dup('c').data().asBytes(),
                                actual.get(names[i]).dup('c').data().asBytes(),c+" output "+i+" iteration "+iteration);
                    }
                    c.lane.assertEmittedInLane(sd.dsp(),c.op,DspDiagnostics.getJsonReport(),c.toString());
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previous);
            restore.run();
        }
    }
}
