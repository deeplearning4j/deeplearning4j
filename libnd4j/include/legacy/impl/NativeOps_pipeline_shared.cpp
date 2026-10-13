/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

/**
 * NativeOps test hook for the PipelineScheduler's stage-to-stage hand-off (pipelineSchedulerHandoff in
 * NativeOps.h), so platform-tests can drive it on every backend. Backend-neutral: the scheduler and the
 * DataTransferManager it copies through are the per-backend parts.
 */

#include <execution/PipelineScheduler.h>
#include <legacy/NativeOps.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <vector>

// Live OpaqueNDArray count (NativeOpsHelpers_Arrays.cpp); deleteNDArray decrements it.
extern std::atomic<size_t> g_opaqueArrayCount;

using sd::modelparallel::MicroBatch;
using sd::modelparallel::ModelParallelConfig;
using sd::modelparallel::PipelineSchedule;
using sd::modelparallel::PipelineScheduler;
using sd::modelparallel::PipelineStage;

OpaqueNDArray pipelineSchedulerHandoff(OpaqueNDArray source, int srcDevice, int dstDevice, bool gradients) {
  MicroBatch batch;
  try {
    if (source == nullptr) THROW_EXCEPTION("pipelineSchedulerHandoff: the source array is null");

    // Activations flow forward from stage 0 to stage 1; gradients flow backward from stage 1 to stage 0.
    const int producer = gradients ? 1 : 0;
    const int consumer = gradients ? 0 : 1;
    std::vector<PipelineStage> stages(2);
    for (int i = 0; i < 2; i++) stages[i].stageId = i;
    stages[producer].deviceId = srcDevice;
    stages[consumer].deviceId = dstDevice;

    ModelParallelConfig config;
    PipelineScheduler scheduler(config);
    if (!scheduler.initialize(stages)) THROW_EXCEPTION("pipelineSchedulerHandoff: the scheduler did not initialize");

    sd::NDArray* received = nullptr;
    if (gradients) {
      batch.gradOutputs.push_back(source);
      scheduler.sendGradients(producer, consumer, batch);
      scheduler.receiveGradients(producer, consumer, batch);
      if (batch.gradInputs.size() == 1) received = batch.gradInputs[0];
    } else {
      batch.outputs.push_back(source);
      scheduler.sendActivations(producer, consumer, batch);
      scheduler.receiveActivations(producer, consumer, batch);
      if (batch.inputs.size() == 1) received = batch.inputs[0];
    }
    if (received == nullptr) THROW_EXCEPTION("pipelineSchedulerHandoff: the consuming stage received nothing");

    // The caller takes over a cross-device copy from the micro-batch; a same-device hand-off is `source`.
    if (received != source) {
      auto owned = std::find(batch.receivedCopies.begin(), batch.receivedCopies.end(), received);
      if (owned == batch.receivedCopies.end())
        THROW_EXCEPTION("pipelineSchedulerHandoff: the received copy is not owned by the micro-batch");
      batch.receivedCopies.erase(owned);
      g_opaqueArrayCount.fetch_add(1, std::memory_order_relaxed);
    }
    for (auto* copy : batch.receivedCopies) delete copy;
    batch.receivedCopies.clear();
    return received;
  } catch (const std::exception& e) {
    for (auto* copy : batch.receivedCopies) delete copy;
    batch.receivedCopies.clear();
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

int pipelineSchedulerSchedule(int numStages, int numMicroBatches, int schedule, int* out, int capacity) {
  try {
    if (numStages < 1) THROW_EXCEPTION("pipelineSchedulerSchedule: numStages must be at least 1");
    if (numMicroBatches < 1) THROW_EXCEPTION("pipelineSchedulerSchedule: numMicroBatches must be at least 1");
    if (schedule < static_cast<int>(PipelineSchedule::GPIPE) || schedule > static_cast<int>(PipelineSchedule::ASYNC))
      THROW_EXCEPTION("pipelineSchedulerSchedule: unknown schedule");
    if (capacity < 0 || (capacity > 0 && out == nullptr))
      THROW_EXCEPTION("pipelineSchedulerSchedule: invalid output buffer");

    std::vector<PipelineStage> stages(numStages);
    for (int i = 0; i < numStages; i++) stages[i].stageId = i;
    ModelParallelConfig config;
    config.numMicroBatches = numMicroBatches;
    PipelineScheduler scheduler(config);
    if (!scheduler.initialize(stages)) THROW_EXCEPTION("pipelineSchedulerSchedule: the scheduler did not initialize");
    scheduler.setSchedule(static_cast<PipelineSchedule>(schedule));

    const auto& entries = scheduler.getScheduleEntries();
    const int count = static_cast<int>(entries.size());
    const int written = std::min(count, capacity);
    for (int i = 0; i < written; i++) {
      out[4 * i] = entries[i].timeStep;
      out[4 * i + 1] = entries[i].stageId;
      out[4 * i + 2] = entries[i].microBatchId;
      out[4 * i + 3] = entries[i].isForward ? 1 : 0;
    }
    return count;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return -1;
  }
}
