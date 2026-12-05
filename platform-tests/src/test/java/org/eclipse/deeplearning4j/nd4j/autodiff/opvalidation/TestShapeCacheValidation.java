package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.ShapeCacheKey;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Create;
import org.nd4j.linalg.api.ops.impl.shape.CreateView;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.BinCount;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSum;
import org.nd4j.linalg.api.ops.random.impl.Range;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.common.tests.tags.NativeTag;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for shape calculation caching across all op types.
 * Validates correctness (cache hit returns right shape) and invalidation
 * (changed inputs produce new shapes). Also benchmarks cache hit speedup.
 */
@NativeTag
@Tag("shape-cache")
public class TestShapeCacheValidation extends BaseOpValidation {

    // ========== DynamicCustomOp: value-dependent ops ==========

    @Test
    public void testCreateOpCacheInvalidation() {
        // 'create' derives output shape from input VALUES, not shapes.
        // This was the exact op that broke: same input shape [2] but different values.
        DynamicCustomOp createOp = DynamicCustomOp.builder("create")
                .addInputs(Nd4j.createFromArray(new long[]{2, 5}))
                .addIntegerArguments(99L, (long) DataType.FLOAT.toInt(), 99L, (long) DataType.FLOAT.toInt())
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, Nd4j.createFromArray(new long[]{2, 5}));
        oc1.setIArguments(99L, (long) DataType.FLOAT.toInt(), 99L, (long) DataType.FLOAT.toInt());

        List<DataBuffer> shapes1 = createOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty(), "Should compute shapes for create [2,5]");

        // Now change VALUES but keep same input shape [2]
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.createFromArray(new long[]{3, 7}));
        oc2.setIArguments(99L, (long) DataType.FLOAT.toInt(), 99L, (long) DataType.FLOAT.toInt());

        List<DataBuffer> shapes2 = createOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty(), "Should compute shapes for create [3,7]");

        // Shapes must differ since values differ — use assertNotSame to check it's not the cached List
        assertNotSame(shapes1, shapes2,
                "create op: different input values must invalidate cache (different List instance)");
    }

    @Test
    public void testCreateOpJavaWrapperCacheInvalidation() {
        // Test using the actual Create Java wrapper class
        Create createOp = new Create(Nd4j.createFromArray(new long[]{4, 8}), 'c', false, DataType.FLOAT);

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, Nd4j.createFromArray(new long[]{4, 8}));
        oc1.setIArguments((long) 'c', (long) DataType.FLOAT.toInt());
        oc1.setBArguments(false);

        List<DataBuffer> shapes1 = createOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty(), "Create op should produce shapes for [4,8]");

        // Same values — should cache hit
        List<DataBuffer> shapes1b = createOp.calculateOutputShape(oc1);
        assertSame(shapes1, shapes1b, "Create op: same values must cache hit");

        // Different values, same input shape [2]
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.createFromArray(new long[]{6, 10}));
        oc2.setIArguments((long) 'c', (long) DataType.FLOAT.toInt());
        oc2.setBArguments(false);

        List<DataBuffer> shapes2 = createOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty(), "Create op should produce shapes for [6,10]");
        assertNotSame(shapes1, shapes2, "Create op: different values must invalidate cache");
    }

    @Test
    public void testCreateOpVLMDecodeScenario() {
        // Simulates the exact VLM pipeline scenario that originally broke:
        // Prefill: create([1, 348]) -> output shape [1, 348]
        // Decode step 1: create([1, 349]) -> output shape [1, 349]
        // Both inputs have shape [2] (LONG), but different values.
        Create createOp = new Create(Nd4j.createFromArray(new long[]{1, 348}), 'c', false, DataType.FLOAT);

        // Prefill step
        OpContext ocPrefill = Nd4j.getExecutioner().buildContext();
        ocPrefill.setInputArray(0, Nd4j.createFromArray(new long[]{1, 348}));
        ocPrefill.setIArguments((long) 'c', (long) DataType.FLOAT.toInt());
        ocPrefill.setBArguments(false);

        List<DataBuffer> prefillShapes = createOp.calculateOutputShape(ocPrefill);
        assertFalse(prefillShapes.isEmpty());

        // Decode step 1 — same shape [2] but value 349 instead of 348
        OpContext ocDecode = Nd4j.getExecutioner().buildContext();
        ocDecode.setInputArray(0, Nd4j.createFromArray(new long[]{1, 349}));
        ocDecode.setIArguments((long) 'c', (long) DataType.FLOAT.toInt());
        ocDecode.setBArguments(false);

        List<DataBuffer> decodeShapes = createOp.calculateOutputShape(ocDecode);
        assertFalse(decodeShapes.isEmpty());

        // CRITICAL: must NOT return stale cached shape
        assertNotSame(prefillShapes, decodeShapes,
                "VLM decode scenario: create([1,349]) must not return cached create([1,348]) shapes");
    }

    @Test
    public void testCreateViewCacheInvalidation() {
        // create_view derives shape from index values passed as inputs
        INDArray base = Nd4j.ones(DataType.FLOAT, 4, 6, 8);

        // Index encoding: [type, size, stride, offset, inclusive]
        // ALL_TYPE=2 means keep the whole dimension
        INDArray allIndex = Nd4j.createFromArray(new long[]{2, 1, 1, 0, 1}); // all()
        // INTERVAL_TYPE=1 means slice a range
        INDArray interval1 = Nd4j.createFromArray(new long[]{1, 3, 1, 0, 1}); // [0:3]
        INDArray interval2 = Nd4j.createFromArray(new long[]{1, 5, 1, 0, 1}); // [0:5]

        CreateView viewOp = new CreateView(base, new INDArray[]{allIndex, interval1, allIndex});

        // First call with interval [0:3] on dim 1
        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, base);
        oc1.setInputArray(1, allIndex);
        oc1.setInputArray(2, interval1);  // [0:3]
        oc1.setInputArray(3, allIndex);

        List<DataBuffer> shapes1 = viewOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty(), "create_view should produce shapes");

        // Same call — cache hit
        List<DataBuffer> shapes1b = viewOp.calculateOutputShape(oc1);
        assertSame(shapes1, shapes1b, "create_view: same inputs must cache hit");

        // Different interval [0:5] on dim 1 — same input shapes but different values
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, base);
        oc2.setInputArray(1, allIndex);
        oc2.setInputArray(2, interval2);  // [0:5]
        oc2.setInputArray(3, allIndex);

        List<DataBuffer> shapes2 = viewOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty(), "create_view should produce shapes for different interval");
        assertNotSame(shapes1, shapes2,
                "create_view: different index values must invalidate cache");
    }

    @Test
    public void testReshapeOpCacheInvalidation() {
        // reshape reads target shape from input[1] values
        INDArray input = Nd4j.ones(DataType.FLOAT, 2, 6);

        DynamicCustomOp reshapeOp = DynamicCustomOp.builder("reshape")
                .addInputs(input, Nd4j.createFromArray(new long[]{3, 4}))
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, input);
        oc1.setInputArray(1, Nd4j.createFromArray(new long[]{3, 4}));

        List<DataBuffer> shapes1 = reshapeOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty());

        // Same input shapes, different reshape target values
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, input);
        oc2.setInputArray(1, Nd4j.createFromArray(new long[]{4, 3}));

        List<DataBuffer> shapes2 = reshapeOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty());

        assertNotSame(shapes1, shapes2,
                "reshape op: different target shape values must invalidate cache");
    }

    @Test
    public void testDynamicOpCacheHitWithSameInputs() {
        // When inputs are truly identical (same shapes AND values), cache should hit
        INDArray input = Nd4j.ones(DataType.FLOAT, 2, 6);
        INDArray shape = Nd4j.createFromArray(new long[]{3, 4});

        DynamicCustomOp reshapeOp = DynamicCustomOp.builder("reshape")
                .addInputs(input, shape)
                .build();

        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, input);
        oc.setInputArray(1, shape);

        List<DataBuffer> shapes1 = reshapeOp.calculateOutputShape(oc);

        // Call again with same context — should be a cache hit (same List instance)
        long start = System.nanoTime();
        List<DataBuffer> shapes2 = reshapeOp.calculateOutputShape(oc);
        long cacheTime = System.nanoTime() - start;

        assertSame(shapes1, shapes2,
                "Same inputs should return same cached List instance");
        System.out.println("DynamicCustomOp cache hit time: " + (cacheTime / 1000) + " us");
    }

    @Test
    public void testGatherOpAxisViaIArgs() {
        // gather uses iArgs for axis — changing iArgs must invalidate cache
        INDArray input = Nd4j.ones(DataType.FLOAT, 3, 4, 5);
        INDArray indices = Nd4j.createFromArray(new int[]{0, 2});

        DynamicCustomOp gatherOp = DynamicCustomOp.builder("gather")
                .addInputs(input, indices)
                .addIntegerArguments(0L)  // axis=0
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, input);
        oc1.setInputArray(1, indices);
        oc1.setIArguments(0L);  // axis=0

        List<DataBuffer> shapes1 = gatherOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty());

        // Change axis to 1
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, input);
        oc2.setInputArray(1, indices);
        oc2.setIArguments(1L);  // axis=1

        List<DataBuffer> shapes2 = gatherOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty());

        assertNotSame(shapes1, shapes2,
                "gather op: different axis iArg must invalidate cache");
    }

    @Test
    public void testConcatOpAxisChange() {
        // concat uses iArgs for axis
        INDArray a = Nd4j.ones(DataType.FLOAT, 2, 3);
        INDArray b = Nd4j.ones(DataType.FLOAT, 2, 3);

        DynamicCustomOp concatOp = DynamicCustomOp.builder("concat")
                .addInputs(a, b)
                .addIntegerArguments(0L)
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, a);
        oc1.setInputArray(1, b);
        oc1.setIArguments(0L);  // concat on axis 0

        List<DataBuffer> shapes1 = concatOp.calculateOutputShape(oc1);

        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, a);
        oc2.setInputArray(1, b);
        oc2.setIArguments(1L);  // concat on axis 1

        List<DataBuffer> shapes2 = concatOp.calculateOutputShape(oc2);

        assertNotSame(shapes1, shapes2,
                "concat: different axis must invalidate cache");
    }

    @Test
    public void testConcatMixedEmptyInputProducesNonEmptyShape() {
        INDArray emptyKv = Nd4j.emptyWithShape(new long[]{1, 3, 0, 64}, DataType.FLOAT);
        INDArray currentKv = Nd4j.ones(DataType.FLOAT, 1, 3, 82, 64);
        Concat concatOp = new Concat(2, emptyKv, currentKv);

        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, emptyKv);
        oc.setInputArray(1, currentKv);
        oc.setIArguments(2L);

        List<DataBuffer> shapes = concatOp.calculateOutputShape(oc);
        long[] shapeInfo = shapes.get(0).asLong();
        assertFalse(Shape.isEmpty(shapeInfo),
                "concat(empty KV cache, current KV) must produce a materialized output");
        assertArrayEquals(new long[]{1, 3, 82, 64}, Shape.shape(shapeInfo));
    }

    @Test
    public void testDynamicShapeCacheDistinguishesEmptyDescriptor() {
        long[] inputShape = {1, 3, 82, 64};
        INDArray emptyA = Nd4j.emptyWithShape(inputShape, DataType.FLOAT);
        INDArray emptyB = Nd4j.emptyWithShape(inputShape, DataType.FLOAT);
        INDArray fullA = Nd4j.ones(DataType.FLOAT, inputShape);
        INDArray fullB = Nd4j.ones(DataType.FLOAT, inputShape);
        Concat concatOp = new Concat(2, emptyA, emptyB);

        OpContext emptyContext = Nd4j.getExecutioner().buildContext();
        emptyContext.setInputArray(0, emptyA);
        emptyContext.setInputArray(1, emptyB);
        emptyContext.setIArguments(2L);
        List<DataBuffer> emptyShapes = concatOp.calculateOutputShape(emptyContext);
        assertTrue(Shape.isEmpty(emptyShapes.get(0).asLong()));

        OpContext fullContext = Nd4j.getExecutioner().buildContext();
        fullContext.setInputArray(0, fullA);
        fullContext.setInputArray(1, fullB);
        fullContext.setIArguments(2L);
        List<DataBuffer> fullShapes = concatOp.calculateOutputShape(fullContext);
        assertNotSame(emptyShapes, fullShapes,
                "EMPTY descriptor state must invalidate the DynamicCustomOp shape cache");
        assertFalse(Shape.isEmpty(fullShapes.get(0).asLong()));
        assertArrayEquals(new long[]{1, 3, 164, 64}, Shape.shape(fullShapes.get(0).asLong()));
    }

    @Test
    public void testInPlaceFlagAffectsSignature() {
        // In-place vs not-in-place: use identity (registered custom op)
        INDArray input = Nd4j.ones(DataType.FLOAT, 3, 4);

        DynamicCustomOp op1 = DynamicCustomOp.builder("identity")
                .addInputs(input)
                .build();
        op1.setInplaceCall(false);

        DynamicCustomOp op2 = DynamicCustomOp.builder("identity")
                .addInputs(input)
                .build();
        op2.setInplaceCall(true);

        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, input);

        // Both should compute shapes without error
        List<DataBuffer> shapes1 = op1.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op2.calculateOutputShape(oc);
        assertFalse(shapes1.isEmpty());
        assertFalse(shapes2.isEmpty());
    }

    // ========== BaseScalarOp ==========

    @Test
    public void testScalarOpShapeCache() {
        INDArray x = Nd4j.ones(DataType.FLOAT, 4, 5);

        ScalarAdd op = new ScalarAdd(x, 1.0);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        assertFalse(shapes1.isEmpty());

        // Second call — cache hit
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "ScalarOp: identical inputs should return cached instance");

        // Different shape — cache miss
        INDArray x2 = Nd4j.ones(DataType.FLOAT, 3, 7);
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, x2);

        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertFalse(shapes3.isEmpty());
        assertNotSame(shapes1, shapes3, "ScalarOp: different input shape should invalidate cache");
    }

    // ========== BaseScalarBoolOp ==========

    @Test
    public void testScalarBoolOpShapeCache() {
        INDArray x = Nd4j.ones(DataType.FLOAT, 4, 5);
        ScalarGreaterThan op = new ScalarGreaterThan(x, 0.5);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        assertFalse(shapes1.isEmpty());

        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "ScalarBoolOp: cache hit");

        INDArray x2 = Nd4j.ones(DataType.FLOAT, 6, 2);
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, x2);
        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertNotSame(shapes1, shapes3, "ScalarBoolOp: cache miss on different shape");
    }

    // ========== BaseTransformSameOp ==========

    @Test
    public void testTransformSameOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 3, 4);
        Abs op = new Abs(x);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "TransformSameOp: cache hit");

        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.rand(DataType.FLOAT, 5, 6));
        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertNotSame(shapes1, shapes3, "TransformSameOp: cache miss");
    }

    // ========== BaseTransformStrictOp ==========

    @Test
    public void testTransformStrictOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 3, 4);
        Exp op = new Exp(x);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "TransformStrictOp: cache hit");

        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.rand(DataType.FLOAT, 7, 2));
        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertNotSame(shapes1, shapes3, "TransformStrictOp: cache miss");
    }

    // ========== BaseTransformFloatOp ==========

    @Test
    public void testTransformFloatOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 3, 4).addi(0.1);
        Sqrt op = new Sqrt(x);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "TransformFloatOp: cache hit");
    }

    // ========== BaseTransformBoolOp ==========

    @Test
    public void testTransformBoolOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 3);
        IsFinite op = new IsFinite(x);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "TransformBoolOp: cache hit");
    }

    // ========== BaseTransformAnyOp ==========

    @Test
    public void testTransformAnyOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 3);
        Assign op = new Assign(x);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "TransformAnyOp: cache hit");
    }

    // ========== BaseReduceFloatOp ==========

    @Test
    public void testReduceFloatOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 3, 4, 5);
        Mean op = new Mean(x, 1);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "ReduceFloatOp: cache hit");

        // Same shape — cache hit (same shape signature)
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.rand(DataType.FLOAT, 3, 4, 5));
        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertSame(shapes1, shapes3, "ReduceFloatOp: same shape+dtype = cache hit");

        // Different shape — cache miss (dimensions differ so output shape differs)
        OpContext oc3 = Nd4j.getExecutioner().buildContext();
        oc3.setInputArray(0, Nd4j.rand(DataType.FLOAT, 6, 7, 8));
        List<DataBuffer> shapes4 = op.calculateOutputShape(oc3);
        assertNotSame(shapes1, shapes4, "ReduceFloatOp: different dims = cache miss");

        // Different rank — also cache miss
        OpContext oc4 = Nd4j.getExecutioner().buildContext();
        oc4.setInputArray(0, Nd4j.rand(DataType.FLOAT, 6, 7));
        List<DataBuffer> shapes5 = op.calculateOutputShape(oc4);
        assertNotSame(shapes1, shapes5, "ReduceFloatOp: different rank = cache miss");
    }

    // ========== BaseReduceSameOp ==========

    @Test
    public void testReduceSameOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 5);
        Sum op = new Sum(x, 0);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "ReduceSameOp: cache hit");
    }

    // ========== BaseReduceLongOp ==========

    @Test
    public void testReduceLongOpShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 4, 5);
        CountNonZero op = new CountNonZero(x, 0);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "ReduceLongOp: cache hit");
    }

    // ========== BaseIndexAccumulation ==========

    @Test
    public void testIndexAccumulationShapeCache() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 3, 4);
        FirstIndex op = new FirstIndex(x, Conditions.greaterThan(0.5), 1);
        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, x);

        List<DataBuffer> shapes1 = op.calculateOutputShape(oc);
        List<DataBuffer> shapes2 = op.calculateOutputShape(oc);
        assertSame(shapes1, shapes2, "IndexAccumulation: cache hit");

        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.rand(DataType.FLOAT, 5, 6, 7));
        List<DataBuffer> shapes3 = op.calculateOutputShape(oc2);
        assertNotSame(shapes1, shapes3, "IndexAccumulation: different rank = cache miss");
    }

    // ========== Benchmark: cache hit vs miss ==========

    @Test
    public void testShapeCacheBenchmark() {
        int warmup = 100;
        int iterations = 1000;

        // --- DynamicCustomOp benchmark (native JNI) ---
        INDArray input = Nd4j.rand(DataType.FLOAT, 8, 64, 256);
        DynamicCustomOp softmax = DynamicCustomOp.builder("softmax")
                .addInputs(input)
                .addIntegerArguments(-1L)
                .build();

        OpContext oc = Nd4j.getExecutioner().buildContext();
        oc.setInputArray(0, input);
        oc.setIArguments(-1L);

        // Warmup
        for (int i = 0; i < warmup; i++) {
            softmax.calculateOutputShape(oc);
        }

        // Benchmark (all should be cache hits after first)
        long start = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            softmax.calculateOutputShape(oc);
        }
        long dynamicCached = System.nanoTime() - start;
        System.out.println("DynamicCustomOp (softmax) " + iterations + " cache hits: "
                + (dynamicCached / 1000) + " us total, " + (dynamicCached / iterations) + " ns/call");

        // --- BaseTransformSameOp benchmark (Java-side) ---
        INDArray x = Nd4j.rand(DataType.FLOAT, 8, 64, 256);
        Abs absOp = new Abs(x);
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, x);

        for (int i = 0; i < warmup; i++) {
            absOp.calculateOutputShape(oc2);
        }

        start = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            absOp.calculateOutputShape(oc2);
        }
        long baseOpCached = System.nanoTime() - start;
        System.out.println("BaseTransformSameOp (abs) " + iterations + " cache hits: "
                + (baseOpCached / 1000) + " us total, " + (baseOpCached / iterations) + " ns/call");

        // --- ScalarOp benchmark ---
        ScalarAdd addOp = new ScalarAdd(x, 1.0);
        OpContext oc3 = Nd4j.getExecutioner().buildContext();
        oc3.setInputArray(0, x);

        for (int i = 0; i < warmup; i++) {
            addOp.calculateOutputShape(oc3);
        }

        start = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            addOp.calculateOutputShape(oc3);
        }
        long scalarCached = System.nanoTime() - start;
        System.out.println("ScalarAdd " + iterations + " cache hits: "
                + (scalarCached / 1000) + " us total, " + (scalarCached / iterations) + " ns/call");
    }

    // ========== Exact-key regression: SameDiff-graph end-to-end (InferenceSession's own
    // outputShapeCache feeding DynamicCustomOp's per-instance cache, the way these bugs actually
    // manifest through sd.output() -- not a direct, isolated calculateOutputShape(OpContext) call)
    // ==========

    @Test
    public void testReshapeShapeCacheSameDiffGraphCollisionRepro() {
        // Root cause: the OLD shape-cache key folded every shape-tensor value into a running
        // h = h*31 + v. [3,62] and [2,93] both reshape the SAME 186-element source array
        // (3*62 == 2*93 == 186) AND fold to the identical old signature: with B the accumulator
        // state just before the 2-element values loop (identical for both calls below -- same op
        // instance, same input shape/dtype, so only the shape-tensor VALUES differ):
        //   [3,62]: h = (B*31+3)*31+62 = B*961 + 3*31+62 = B*961 + 155
        //   [2,93]: h = (B*31+2)*31+93 = B*961 + 2*31+93 = B*961 + 155
        // identical. Under the pre-fix code the SECOND sd.output() call below would have hit the
        // FIRST call's cached [3,62] output shape instead of genuinely recomputing [2,93] -- a
        // silent wrong answer, not a crash (both are valid reshapes of the same source, so no
        // native size-mismatch would even catch it). ShapeCacheKey compares the exact long[]
        // value array via Arrays.equals, which correctly sees {3,62} != {2,93}, so this must
        // recompute.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 186);
            SDVariable targetShape = sd.placeHolder("shape", DataType.LONG, 2);
            SDVariable[] out = new Reshape(sd, x, targetShape).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            INDArray data = Nd4j.linspace(DataType.FLOAT, 1, 186, 1);

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", data);
            feeds1.put("shape", Nd4j.createFromArray(3L, 62L));
            INDArray out1 = sd.output(feeds1, "out").get("out");
            assertArrayEquals(new long[]{3, 62}, out1.shape(), "first reshape call must produce [3,62]");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", data);
            feeds2.put("shape", Nd4j.createFromArray(2L, 93L));
            INDArray out2 = sd.output(feeds2, "out").get("out");
            assertArrayEquals(new long[]{2, 93}, out2.shape(),
                    "second reshape call must produce the genuinely different shape [2,93], not "
                            + "the stale [3,62] the old polynomial signature would have returned "
                            + "for this colliding value pair");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testUniqueFloatContentChangeShapeCache() {
        // unique's output LENGTH depends on the distinct-value COUNT in the actual FLOAT content,
        // not on shape alone. The old per-instance cache's value-hash loop only ever read
        // INT/LONG/INT8/INT16 inputs via getLong() -- a FLOAT input contributed NOTHING to the old
        // signature, so two calls with the same input SHAPE but different FLOAT content were
        // UNCONDITIONALLY a stale cache hit (not merely a rare 31-polynomial collision: every pair
        // of different-content FLOAT calls collided, deterministically). unique carries
        // OpTraits.DATA_DEPENDENT, so it must now bypass this cache entirely (see
        // DynamicCustomOp.calculateOutputShape's dataDependent check) and always recompute from
        // native -- "unique on float data", the primary use case the coordinator called out as
        // not theoretical.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4);
            SDVariable[] out = new Unique(sd, x).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1.0f, 2.0f, 2.0f, 3.0f));
            INDArray unique1 = sd.output(feeds1, "out").get("out");
            assertEquals(3, unique1.length(), "first call: 3 distinct FLOAT values");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(5.0f, 5.0f, 5.0f, 5.0f));
            INDArray unique2 = sd.output(feeds2, "out").get("out");
            assertEquals(1, unique2.length(),
                    "second call: all 4 values are identical (5.0) -- must recompute to 1 "
                            + "distinct value, not reuse the stale 3-distinct-value cached shape");
            assertEquals(5.0, unique2.getDouble(0), 1e-6);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testUniqueDoubleContentChangeShapeCache() {
        // Same regression as testUniqueFloatContentChangeShapeCache, DOUBLE dtype: getLong()
        // truncation was never even the issue for DOUBLE on the old path (the dtype filter
        // excluded it before truncation could matter) -- the old signature simply never read
        // DOUBLE values at all.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 4);
            SDVariable[] out = new Unique(sd, x).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1.0, 2.0, 2.0, 3.0));
            INDArray unique1 = sd.output(feeds1, "out").get("out");
            assertEquals(3, unique1.length(), "first call: 3 distinct DOUBLE values");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(5.0, 5.0, 5.0, 5.0));
            INDArray unique2 = sd.output(feeds2, "out").get("out");
            assertEquals(1, unique2.length(),
                    "second call: all 4 values are identical (5.0) -- must recompute to 1 "
                            + "distinct value, not reuse the stale 3-distinct-value cached shape");
            assertEquals(5.0, unique2.getDouble(0), 1e-9);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testUniqueWithCountsFloatContentChangeShapeCache() {
        // unique_with_counts shares unique's DATA_DEPENDENT bypass; same FLOAT regression.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4);
            SDVariable[] out = new UniqueWithCounts(sd, x).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1.0f, 2.0f, 2.0f, 3.0f));
            assertEquals(3, sd.output(feeds1, "out").get("out").length(), "first call: 3 distinct");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(5.0f, 5.0f, 5.0f, 5.0f));
            assertEquals(1, sd.output(feeds2, "out").get("out").length(),
                    "unique_with_counts must also recompute, not reuse the stale cached shape");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testListDiffFloatContentChangeShapeCache() {
        // listdiff's output LENGTH depends on how many of x's elements are absent from y, which
        // depends on the actual FLOAT content of both -- never read by the old value-hash loop.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2);
            SDVariable[] out = new ListDiff(sd, x, y).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f));
            feeds1.put("y", Nd4j.createFromArray(2.0f, 4.0f));
            INDArray diff1 = sd.output(feeds1, "out").get("out");
            assertArrayEquals(new float[]{1.0f, 3.0f, 5.0f}, diff1.toFloatVector(), 1e-6f);

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(2.0f, 4.0f, 6.0f, 8.0f, 10.0f));
            feeds2.put("y", Nd4j.createFromArray(2.0f, 4.0f));
            INDArray diff2 = sd.output(feeds2, "out").get("out");
            assertArrayEquals(new float[]{6.0f, 8.0f, 10.0f}, diff2.toFloatVector(), 1e-6f,
                    "second call must recompute from the genuinely different FLOAT content, not "
                            + "reuse the stale [1,3,5] cached from the first call");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testListDiffDoubleContentChangeShapeCache() {
        // Same regression as testListDiffFloatContentChangeShapeCache, DOUBLE dtype.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 5);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 2);
            SDVariable[] out = new ListDiff(sd, x, y).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1.0, 2.0, 3.0, 4.0, 5.0));
            feeds1.put("y", Nd4j.createFromArray(2.0, 4.0));
            INDArray diff1 = sd.output(feeds1, "out").get("out");
            assertArrayEquals(new double[]{1.0, 3.0, 5.0}, diff1.toDoubleVector(), 1e-9);

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(2.0, 4.0, 6.0, 8.0, 10.0));
            feeds2.put("y", Nd4j.createFromArray(2.0, 4.0));
            INDArray diff2 = sd.output(feeds2, "out").get("out");
            assertArrayEquals(new double[]{6.0, 8.0, 10.0}, diff2.toDoubleVector(), 1e-9,
                    "second call must recompute from the genuinely different DOUBLE content, not "
                            + "reuse the stale [1,3,5] cached from the first call");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ========== Originally-targeted scenario (KernelSpecLaneRowParityTest TRITON/listdiff|
    // unique|unique_with_counts/INT/EMIT, CUDA batches w9/w10): INT-dtype inputs, same shape
    // across sd.output() calls, different content. Covered here as a fast, dedicated unit test
    // rather than relying solely on that much larger sweep for this specific regression. ==========

    @Test
    public void testListDiffIntContentChangeShapeCache() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.INT, 5);
            SDVariable y = sd.placeHolder("y", DataType.INT, 2);
            SDVariable[] out = new ListDiff(sd, x, y).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1, 2, 3, 4, 5));
            feeds1.put("y", Nd4j.createFromArray(2, 4));
            INDArray diff1 = sd.output(feeds1, "out").get("out");
            assertArrayEquals(new int[]{1, 3, 5}, diff1.toIntVector());

            // Same shapes, different content: y now covers different elements of x, so the
            // genuinely correct result differs in VALUE from the first call.
            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(1, 2, 3, 4, 5));
            feeds2.put("y", Nd4j.createFromArray(1, 2));
            INDArray diff2 = sd.output(feeds2, "out").get("out");
            assertArrayEquals(new int[]{3, 4, 5}, diff2.toIntVector(),
                    "second call must recompute from the genuinely different INT content, not "
                            + "reuse a stale cached shape/result from the first call");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testUniqueIntContentChangeShapeCache() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.INT, 4);
            SDVariable[] out = new Unique(sd, x).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1, 2, 2, 3));
            assertEquals(3, sd.output(feeds1, "out").get("out").length(), "first call: 3 distinct");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(5, 5, 5, 5));
            assertEquals(1, sd.output(feeds2, "out").get("out").length(),
                    "unique (INT): must recompute to 1 distinct value, not reuse stale 3");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testUniqueWithCountsIntContentChangeShapeCache() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.INT, 4);
            SDVariable[] out = new UniqueWithCounts(sd, x).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(1, 2, 2, 3));
            assertEquals(3, sd.output(feeds1, "out").get("out").length(), "first call: 3 distinct");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(5, 5, 5, 5));
            assertEquals(1, sd.output(feeds2, "out").get("out").length(),
                    "unique_with_counts (INT): must recompute to 1 distinct value, not reuse stale 3");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testShapeValueControlInputsComeFromTheNativeDescriptor() {
        boolean[] noBArgs = new boolean[0];
        // reshape declares input 1, its target shape: tiny integral values there key the cache.
        assertTrue(OpTraits.isShapeValueControlInput("reshape", 1, 2, 0, noBArgs, DataType.LONG, 2));
        // The data operand is never a control input, whatever its size.
        assertFalse(OpTraits.isShapeValueControlInput("reshape", 0, 2, 0, noBArgs, DataType.FLOAT, 4));
        assertFalse(OpTraits.isShapeValueControlInput("reshape", 0, 2, 0, noBArgs, DataType.FLOAT, 1 << 20));
        // range declares start/limit/delta: a tiny REAL tensor at a declared index is control.
        assertTrue(OpTraits.isShapeValueControlInput("range", 1, 3, 0, noBArgs, DataType.FLOAT, 1));
        // matmul declares no shape-value inputs: a tiny REAL operand is payload.
        assertFalse(OpTraits.isShapeValueControlInput("matmul", 1, 2, 0, noBArgs, DataType.FLOAT, 1));
    }

    @Test
    public void testShapeCacheKeyReadsControlValuesNotPayload() {
        INDArray target = Nd4j.createFromArray(4L, 8L);
        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, Nd4j.rand(DataType.FLOAT, 32));
        oc1.setInputArray(1, target);
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, Nd4j.rand(DataType.FLOAT, 32));
        oc2.setInputArray(1, target);
        assertEquals(ShapeCacheKey.fromOpContext("reshape", oc1, false, null, true),
                ShapeCacheKey.fromOpContext("reshape", oc2, false, null, true),
                "reshape: the data operand's content must not enter the key");

        OpContext oc3 = Nd4j.getExecutioner().buildContext();
        oc3.setInputArray(0, oc1.getInputArray(0));
        oc3.setInputArray(1, Nd4j.createFromArray(8L, 4L));
        assertNotEquals(ShapeCacheKey.fromOpContext("reshape", oc1, false, null, true),
                ShapeCacheKey.fromOpContext("reshape", oc3, false, null, true),
                "reshape: the target shape's values must enter the key");
    }
    // ========== W12: segment_sum / bincount OP_TRAIT_DYNAMIC_OUTPUT_SIZE regression, range
    // OP_TRAIT_VALUE_DEPENDENT_SHAPE cacheability. DynamicCustomOp.calculateOutputShape's and
    // InferenceSession's shape-cache bypass gate was switched from the broad
    // OpTraits.DATA_DEPENDENT ("output VALUES depend on input data", true of ~90 ops including
    // reshape/range/create_view) to the narrow OpTraits.DYNAMIC_OUTPUT_SIZE ("output SIZE depends
    // on runtime data", true of where/unique/segment_sum/confusion_matrix/bincount/
    // dynamic_partition/dynamic_stitch/compat_string_split/etc.). These tests cover both ends of
    // that switch: ops that must now stay bypassed (segment_sum, bincount) and an op that must
    // now become cacheable (range). ==========

    @Test
    public void testSegmentSumContentChangeShapeCacheDirect() {
        // segment_sum's output dim0 (numOfClasses) is read from idxSegments' own LAST element
        // (max id + 1) -- idxSegments is sized like the main input, never a tiny shape-value
        // control -- so OP_TRAIT_DYNAMIC_OUTPUT_SIZE must keep this out of the per-instance
        // shape cache regardless of input SHAPE equality.
        INDArray data = Nd4j.ones(DataType.FLOAT, 6);
        INDArray ids1 = Nd4j.createFromArray(new int[]{0, 0, 1, 1, 2, 2});

        DynamicCustomOp segOp = DynamicCustomOp.builder("segment_sum")
                .addInputs(data, ids1)
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, data);
        oc1.setInputArray(1, ids1);

        List<DataBuffer> shapes1 = segOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty());
        assertArrayEquals(new long[]{3}, Shape.shape(shapes1.get(0).asLong()),
                "3 segments (ids 0,1,2) -> dim0 = 3");

        // Same input SHAPE [6] but different content: now only 2 distinct ids.
        INDArray ids2 = Nd4j.createFromArray(new int[]{0, 0, 0, 0, 1, 1});
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, data);
        oc2.setInputArray(1, ids2);

        List<DataBuffer> shapes2 = segOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty());
        assertArrayEquals(new long[]{2}, Shape.shape(shapes2.get(0).asLong()),
                "2 segments (ids 0,1) -> dim0 = 2, must not reuse the stale 3-segment cached shape");
        assertNotSame(shapes1, shapes2,
                "segment_sum: different segment-id content must invalidate cache (DYNAMIC_OUTPUT_SIZE)");
    }

    @Test
    public void testSegmentSumContentChangeShapeCacheSameDiffGraph() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable data = sd.placeHolder("data", DataType.FLOAT, 6);
            SDVariable ids = sd.placeHolder("ids", DataType.INT32, 6);
            SDVariable[] out = new SegmentSum(sd, data, ids).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("data", Nd4j.ones(DataType.FLOAT, 6));
            feeds1.put("ids", Nd4j.createFromArray(new int[]{0, 0, 1, 1, 2, 2}));
            INDArray out1 = sd.output(feeds1, "out").get("out");
            assertEquals(3, out1.length(), "3 distinct segment ids (0,1,2) -> length 3");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("data", Nd4j.ones(DataType.FLOAT, 6));
            feeds2.put("ids", Nd4j.createFromArray(new int[]{0, 0, 0, 0, 1, 1}));
            INDArray out2 = sd.output(feeds2, "out").get("out");
            assertEquals(2, out2.length(),
                    "2 distinct segment ids (0,1) -> length 2, must not reuse the stale length-3 "
                            + "cached shape through InferenceSession's own shape cache");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testBincountContentChangeShapeCacheDirect() {
        // bincount's output length is seeded from argMax(values)+1 -- a scan of the FULL input,
        // never a tiny control -- so OP_TRAIT_DYNAMIC_OUTPUT_SIZE must keep this out of the
        // per-instance shape cache regardless of input SHAPE equality.
        INDArray values1 = Nd4j.createFromArray(new int[]{0, 1, 2});
        DynamicCustomOp bcOp = DynamicCustomOp.builder("bincount")
                .addInputs(values1)
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, values1);
        List<DataBuffer> shapes1 = bcOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty());
        assertArrayEquals(new long[]{3}, Shape.shape(shapes1.get(0).asLong()), "max value 2 -> 3 bins");

        // Same input SHAPE [3] but different content: max value is now 5.
        INDArray values2 = Nd4j.createFromArray(new int[]{0, 1, 5});
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, values2);
        List<DataBuffer> shapes2 = bcOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty());
        assertArrayEquals(new long[]{6}, Shape.shape(shapes2.get(0).asLong()),
                "max value 5 -> 6 bins, must not reuse the stale 3-bin cached shape");
        assertNotSame(shapes1, shapes2,
                "bincount: different value content must invalidate cache (DYNAMIC_OUTPUT_SIZE)");
    }

    @Test
    public void testBincountContentChangeShapeCacheSameDiffGraph() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.INT32, 3);
            SDVariable[] out = new BinCount(sd, x, null, null, null, DataType.INT64).outputVariables();
            sd.updateVariableNameAndReference(out[0], "out");
            sd.setOutputs("out");

            Map<String, INDArray> feeds1 = new LinkedHashMap<>();
            feeds1.put("x", Nd4j.createFromArray(new int[]{0, 1, 2}));
            INDArray out1 = sd.output(feeds1, "out").get("out");
            assertEquals(3, out1.length(), "max value 2 -> 3 bins");

            Map<String, INDArray> feeds2 = new LinkedHashMap<>();
            feeds2.put("x", Nd4j.createFromArray(new int[]{0, 1, 5}));
            INDArray out2 = sd.output(feeds2, "out").get("out");
            assertEquals(6, out2.length(),
                    "max value 5 -> 6 bins, must not reuse the stale 3-bin cached shape through "
                            + "InferenceSession's own shape cache");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @Test
    public void testRangeFloatValueChangeShapeCache() {
        // range's shape depends on ceil((limit-start)/delta) from FLOAT start/limit/delta --
        // small rank-1 shape-value-control scalars declared via setShapeValueInputs({0,1,2}).
        // OpTraits.DATA_DEPENDENT (NOT DYNAMIC_OUTPUT_SIZE) must leave this cacheable: identical
        // float values must cache-hit, and different float values must still produce the
        // correct, different-length shape rather than a stale cached one.
        INDArray start = Nd4j.scalar(0.0f);
        INDArray limit1 = Nd4j.scalar(5.0f);
        INDArray delta = Nd4j.scalar(1.0f);

        DynamicCustomOp rangeOp = DynamicCustomOp.builder("range")
                .addInputs(start, limit1, delta)
                .build();

        OpContext oc1 = Nd4j.getExecutioner().buildContext();
        oc1.setInputArray(0, start);
        oc1.setInputArray(1, limit1);
        oc1.setInputArray(2, delta);

        List<DataBuffer> shapes1 = rangeOp.calculateOutputShape(oc1);
        assertFalse(shapes1.isEmpty());
        assertArrayEquals(new long[]{5}, Shape.shape(shapes1.get(0).asLong()), "range(0,5,1) -> length 5");

        // Identical float values (fresh OpContext, same underlying values) must cache-hit.
        OpContext oc1b = Nd4j.getExecutioner().buildContext();
        oc1b.setInputArray(0, start);
        oc1b.setInputArray(1, limit1);
        oc1b.setInputArray(2, delta);
        List<DataBuffer> shapes1b = rangeOp.calculateOutputShape(oc1b);
        assertSame(shapes1, shapes1b,
                "range: identical float start/limit/delta values must cache hit now that "
                        + "OP_TRAIT_DATA_DEPENDENT no longer bypasses the shape cache");

        // Different limit value (same input SHAPES, all scalars) must invalidate and recompute.
        INDArray limit2 = Nd4j.scalar(9.0f);
        OpContext oc2 = Nd4j.getExecutioner().buildContext();
        oc2.setInputArray(0, start);
        oc2.setInputArray(1, limit2);
        oc2.setInputArray(2, delta);
        List<DataBuffer> shapes2 = rangeOp.calculateOutputShape(oc2);
        assertFalse(shapes2.isEmpty());
        assertArrayEquals(new long[]{9}, Shape.shape(shapes2.get(0).asLong()),
                "range(0,9,1) -> length 9, must not reuse the stale length-5 cached shape");
        assertNotSame(shapes1, shapes2,
                "range: different float limit value must invalidate cache");
    }
}
