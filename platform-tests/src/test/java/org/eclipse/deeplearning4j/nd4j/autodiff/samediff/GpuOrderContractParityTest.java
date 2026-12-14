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
class GpuOrderContractParityTest {
    private static final class Case {
        final LaneUnderTest lane;
        final String op;
        final DataType dtype;
        final int n;
        final boolean flag;
        final int view;
        Case(LaneUnderTest lane, String op, DataType dtype, int n, boolean flag, int view) {
            this.lane=lane; this.op=op; this.dtype=dtype; this.n=n; this.flag=flag; this.view=view;
        }
        public String toString() { return lane+":"+op+":"+dtype+":"+n+":"+flag+":view"+view; }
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
            for (DataType type : types) if (type != DataType.BOOL)
                for (boolean sorted : new boolean[]{false,true})
                    for (int view=0;view<4;view++)
                        result.add(new Case(lane,"top_k",type,33,sorted,view));
            for (DataType type : new DataType[]{DataType.FLOAT,DataType.DOUBLE,DataType.HALF,DataType.BFLOAT16})
                for (int view=0;view<4;view++)
                    result.add(new Case(lane,"in_top_k",type,33,true,view));
        }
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
            double value=c.dtype==DataType.BOOL?((j*7+r*3+iteration)&1):((j*7+r*3+iteration)%5);
            if (c.dtype.isFPType()) {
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
        int rows=tad?2:1,n=tad?c.n:2*c.n,k=Math.min(c.n,3);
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
    @Test
    void nativeTadSortScratchUsesLogicalNotPhysicalOffsets() {
        // This view spans 9*47 physical elements; native TAD scratch addressing must size
        // its allocation to that physical extent, not the 3*11 logical extent -- sizing it
        // to the logical extent corrupts the allocation in the second and third TAD.
        assumeTrue(Nd4j.backends().isCudaAvailable(),"CUDA native TAD scratch regression");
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
        c.lane.requireRunnable();
        boolean previous=InferenceSession.isDynamicShapePlanEnabled();
        Runnable restore=c.lane.applyEnvironment();
        try(SameDiff sd=SameDiff.create();
            DspDiagnostics.Scope diagnostics=DspDiagnostics.scope(
                    DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT
                            | c.lane.proofDiagnosticCategories())) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            SDVariable x=sd.placeHolder("x",c.dtype,2,c.n);
            SDVariable p=sd.placeHolder("p",DataType.INT64,2,c.n);
            SDVariable t=sd.placeHolder("t",DataType.INT64,2);
            SDVariable[] outputs;
            if(c.op.equals("top_k")) outputs=new TopK(sd,x,Math.min(c.n,3),c.flag).outputVariables();
            else if(c.op.equals("in_top_k")) outputs=new InTopK(sd,x,t,Math.min(c.n,3)).outputVariables();
            else {
                outputs=sortOutputs(sd,c.op,x,p,c.flag);
            }
            String[] names=new String[outputs.length];
            for(int i=0;i<names.length;i++) names[i]=outputs[i].name();
            sd.setOutputs(names);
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
