/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include "mpsUtils.h"
#include <cmath>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {

#ifdef HAVE_MPS
// Same amortization bound as the MPS GEMM helpers (multiply-adds per call).
static constexpr double kMpsMinAttentionWork = static_cast<double>(1LL << 30);

// Both canonical contracts use feature-major Q/K/V and softmax over keys.
// The seven-input contract derives heads from rank-3 projection weights; its
// integer arguments are normalization and returnWeights, never numHeads.
static bool attentionUsable(graph::Context& block, bool projected, NDArray* output, NDArray* weights) {
    if (@available(macOS 12.0, iOS 15.0, *)) {
        if (!block.isUseMPS() || !mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return false;
    } else { return false; }
    const auto version = HelperVersionRegistry::getInstance().getHelperInfo(HelperNames::MPS);
    if (!version.available || !version.versionCompatible ||
        !hasCapability(version.capabilities, HelperCapability::GRAPH_EXECUTION)) return false;
    const int required = projected ? 7 : 3;
    if (block.width() != required && block.width() != required + 1) return false;
    if (block.getIArguments()->size() != 2 || !block.getTArguments()->empty()) return false;
    const auto compatible = [](NDArray* a) {
        return a != nullptr && !a->isEmpty() && a->dataType() == FLOAT32 && a->ordering() == 'c' &&
               isPackedLegacyShape(a->shapeInfo());
    };
    if (!compatible(output) || (INT_ARG(1) != 0 && !compatible(weights))) return false;
    for (int i = 0; i < required; ++i) {
        auto input = block.array(i);
        if (!compatible(input) || input->buffer() == output->buffer() ||
            (weights != nullptr && input->buffer() == weights->buffer())) return false;
    }
    auto q = block.array(0), k = block.array(1), v = block.array(2);
    const auto rank = q->rankOf();
    if (rank != (projected ? 3 : k->rankOf()) || (rank != 3 && rank != 4) ||
        k->rankOf() != rank || v->rankOf() != rank || q->sizeAt(0) != k->sizeAt(0) ||
        q->sizeAt(0) != v->sizeAt(0) || k->sizeAt(-1) != v->sizeAt(-1)) return false;
    const auto batch = q->sizeAt(0), queryCount = q->sizeAt(-1), keyCount = k->sizeAt(-1);
    LongType heads = rank == 4 ? q->sizeAt(1) : 1;
    LongType outFeatures = v->sizeAt(-2);
    if (projected) {
        auto wq = block.array(3), wk = block.array(4), wv = block.array(5), wo = block.array(6);
        if (wq->rankOf() != 3 || wk->rankOf() != 3 || wv->rankOf() != 3 || wo->rankOf() != 2) return false;
        heads = wq->sizeAt(0);
        if (heads != wk->sizeAt(0) || heads != wv->sizeAt(0) || wq->sizeAt(1) != wk->sizeAt(1) ||
            wq->sizeAt(2) != q->sizeAt(1) || wk->sizeAt(2) != k->sizeAt(1) ||
            wv->sizeAt(2) != v->sizeAt(1) || wo->sizeAt(0) != heads * wv->sizeAt(1)) return false;
        outFeatures = wo->sizeAt(1);
    } else if (q->sizeAt(-2) != k->sizeAt(-2) ||
               (rank == 4 && (heads != k->sizeAt(1) || heads != v->sizeAt(1)))) return false;
    const std::vector<LongType> outputShape = (!projected && rank == 4)
        ? std::vector<LongType>{batch, heads, outFeatures, queryCount}
        : std::vector<LongType>{batch, outFeatures, queryCount};
    const std::vector<LongType> weightsShape = (projected || rank == 4)
        ? std::vector<LongType>{batch, heads, keyCount, queryCount}
        : std::vector<LongType>{batch, keyCount, queryCount};
    if (!output->isSameShape(outputShape) || (weights != nullptr && !weights->isSameShape(weightsShape))) return false;
    if (block.width() > required) {
        auto mask = block.array(required);
        if (!mask->isEmpty() && (!compatible(mask) || !mask->isSameShape({batch, keyCount}))) return false;
    }
    // Every run copies Q/K/V (and projections) into the graph and waits for the device, so only
    // attention whose score and value GEMMs are large enough to amortize that is admitted.
    const LongType depth = projected ? block.array(3)->sizeAt(1) : q->sizeAt(-2);
    const LongType valueDepth = projected ? block.array(5)->sizeAt(1) : v->sizeAt(-2);
    const double work = static_cast<double>(batch) * heads * keyCount * queryCount * (depth + valueDepth);
    return work >= static_cast<double>(kMpsMinAttentionWork);
}

static Status attentionMPS(graph::Context& block, bool projected, NDArray* output, NDArray* weights) {
    @autoreleasepool {
      @try {
        auto& manager = mpsUtils::MPSDeviceManager::getInstance();
        MPSGraph* graph = [[MPSGraph alloc] init];
        MPSGraphDevice* device = [MPSGraphDevice deviceWithMTLDevice:manager.getDevice()];
        NSMutableDictionary<MPSGraphTensor*, MPSGraphTensorData*>* feeds = [NSMutableDictionary dictionary];
        const auto tensor = [&](NDArray* array) -> MPSGraphTensor* {
            NSMutableArray<NSNumber*>* dimensions = [NSMutableArray array];
            for (int d = 0; d < array->rankOf(); ++d) [dimensions addObject:@(array->sizeAt(d))];
            MPSGraphTensor* t = [graph placeholderWithShape:dimensions dataType:MPSDataTypeFloat32 name:nil];
            NSData* bytes = [NSData dataWithBytes:array->buffer() length:array->lengthOf() * sizeof(float)];
            feeds[t] = [[MPSGraphTensorData alloc] initWithDevice:device data:bytes shape:dimensions
                dataType:MPSDataTypeFloat32];
            return t;
        };
        MPSGraphTensor* q = tensor(block.array(0));
        MPSGraphTensor* k = tensor(block.array(1));
        MPSGraphTensor* v = tensor(block.array(2));
        const auto batch = block.array(0)->sizeAt(0), queries = block.array(0)->sizeAt(-1);
        if (projected) {
            const auto project = [&](MPSGraphTensor* source, int inputIndex, int weightIndex) -> MPSGraphTensor* {
                auto input = block.array(inputIndex);
                source = [graph reshapeTensor:source withShape:@[@(batch), @1, @(input->sizeAt(1)), @(input->sizeAt(2))] name:nil];
                return [graph matrixMultiplicationWithPrimaryTensor:tensor(block.array(weightIndex))
                    secondaryTensor:source name:nil];
            };
            q = project(q, 0, 3); k = project(k, 1, 4); v = project(v, 2, 5);
        }
        const int rank = projected ? 4 : block.array(0)->rankOf();
        MPSGraphTensor* kt = [graph transposeTensor:k dimension:rank - 2 withDimension:rank - 1 name:nil];
        MPSGraphTensor* scores = [graph matrixMultiplicationWithPrimaryTensor:kt secondaryTensor:q name:nil];
        if (INT_ARG(0) != 0) {
            const auto depth = projected ? block.array(4)->sizeAt(1) : block.array(1)->sizeAt(-2);
            scores = [graph multiplicationWithPrimaryTensor:scores
                secondaryTensor:[graph constantWithScalar:1.0 / std::sqrt(double(depth)) dataType:MPSDataTypeFloat32] name:nil];
        }
        const int maskIndex = projected ? 7 : 3;
        if (block.width() > maskIndex && !block.array(maskIndex)->isEmpty()) {
            auto mask = block.array(maskIndex);
            MPSGraphTensor* m = tensor(mask);
            NSArray<NSNumber*>* shape = rank == 4 ? @[@(batch), @1, @(mask->sizeAt(1)), @1]
                                                  : @[@(batch), @(mask->sizeAt(1)), @1];
            m = [graph reshapeTensor:m withShape:shape name:nil];
            MPSGraphTensor* complement = [graph subtractionWithPrimaryTensor:
                [graph constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:m name:nil];
            MPSGraphTensor* penalty = [graph multiplicationWithPrimaryTensor:complement secondaryTensor:
                [graph constantWithScalar:3.4028235e38 dataType:MPSDataTypeFloat32] name:nil];
            scores = [graph subtractionWithPrimaryTensor:scores secondaryTensor:penalty name:nil];
        }
        MPSGraphTensor* probabilities = [graph softMaxWithTensor:scores axis:rank - 2 name:nil];
        MPSGraphTensor* result = [graph matrixMultiplicationWithPrimaryTensor:v secondaryTensor:probabilities name:nil];
        if (projected) {
            // [B,H,V,Q] -> [B,Q,H,V] -> [B,Q,H*V] -> [B,outFeatures,Q].
            result = [graph transposeTensor:result dimension:1 withDimension:3 name:nil];
            result = [graph transposeTensor:result dimension:2 withDimension:3 name:nil];
            result = [graph reshapeTensor:result withShape:@[@(batch), @(queries), @(block.array(6)->sizeAt(0))] name:nil];
            result = [graph matrixMultiplicationWithPrimaryTensor:result secondaryTensor:tensor(block.array(6)) name:nil];
            result = [graph transposeTensor:result dimension:1 withDimension:2 name:nil];
        }
        NSArray<MPSGraphTensor*>* targets = weights == nullptr ? @[result] : @[result, probabilities];
        NSDictionary<MPSGraphTensor*, MPSGraphTensorData*>* outputs = [graph runWithMTLCommandQueue:
            manager.getCommandQueue() feeds:feeds targetTensors:targets targetOperations:nil];
        if (outputs[result] == nil || (weights != nullptr && outputs[probabilities] == nil))
            THROW_EXCEPTION("MPS attention device execution produced no output");
        [outputs[result].mpsndarray readBytes:output->buffer() strideBytes:nil];
        if (weights != nullptr) [outputs[probabilities].mpsndarray readBytes:weights->buffer() strideBytes:nil];
        return Status::OK;
      } @catch (NSException* error) {
        const char* reason = [[error reason] UTF8String];
        THROW_EXCEPTION(reason == nullptr ? "MPS attention device execution failed" : reason);
      }
    }
    return Status::BAD_ARGUMENTS;
}

PLATFORM_IMPL(dot_product_attention, ENGINE_MPS) {
    return attentionMPS(block, false, OUTPUT_VARIABLE(0), INT_ARG(1) ? OUTPUT_VARIABLE(1) : nullptr);
}
PLATFORM_CHECK(dot_product_attention, ENGINE_MPS) {
    if (block.getIArguments()->size() != 2) return false;
    return attentionUsable(block, false, OUTPUT_VARIABLE(0), INT_ARG(1) ? OUTPUT_VARIABLE(1) : nullptr);
}
PLATFORM_IMPL(multi_head_dot_product_attention, ENGINE_MPS) {
    return attentionMPS(block, true, OUTPUT_VARIABLE(0), INT_ARG(1) ? OUTPUT_VARIABLE(1) : nullptr);
}
PLATFORM_CHECK(multi_head_dot_product_attention, ENGINE_MPS) {
    if (block.getIArguments()->size() != 2) return false;
    return attentionUsable(block, true, OUTPUT_VARIABLE(0), INT_ARG(1) ? OUTPUT_VARIABLE(1) : nullptr);
}
#endif
// No undeclared self/additive-attention registrations.
}  // namespace platforms
}  // namespace ops
}  // namespace sd
