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

#include <graph/kernelspec/MatmulEpilogueBinding.h>

#include <atomic>
#include <map>
#include <mutex>
#include <tuple>

namespace sd {
namespace kernelspec {

namespace {

struct Extent {
  const void* buffer = nullptr;
  LongType offset = 0;
  LongType length = 0;

  bool operator<(const Extent& other) const {
    return std::tie(buffer, offset, length) < std::tie(other.buffer, other.offset, other.length);
  }
};

struct Record {
  EpilogueProducer producer = EpilogueProducer::MATMUL;
  EpilogueDescriptor descriptor;
  NDArray* bias = nullptr;
  NDArray* residual = nullptr;
  int members = 0;
  const void* plan = nullptr;
  int64_t generation = 0;
  bool open = false;
  int consumed = 0;
};

struct Ledger {
  std::mutex mutex;
  std::map<Extent, Record> records;
  std::atomic<int64_t> openOffers{0};
};

Ledger& ledger() {
  static Ledger* instance = new Ledger();  // never destroyed: consulted from teardown paths
  return *instance;
}

bool extentOf(NDArray* array, Extent& extent) {
  if (array == nullptr || array->dataBuffer() == nullptr) return false;
  extent.buffer = array->dataBuffer();
  extent.offset = array->offset();
  extent.length = array->lengthOf();
  return true;
}

}  // namespace

int epilogueChainMembers(const EpilogueDescriptor& offered) {
  return static_cast<int>(epilogueChainOrder(offered).size());
}

int epilogueMemberOrdinal(const EpilogueDescriptor& offered, EpilogueMember role) {
  const std::vector<EpilogueMember> order = epilogueChainOrder(offered);
  for (size_t i = 0; i < order.size(); ++i)
    if (order[i] == role) return static_cast<int>(i) + 1;
  return 0;
}

bool matmulBiasBindable(const NDArray* bias, DataType referenceType, LongType channels) {
  if (bias == nullptr) return false;
  // const_cast: NDArray's own shape/dtype accessors (rankOf/dataType/lengthOf/strideAt) are not
  // const-qualified; none of them mutate the array. Same idiom accelerateUtils.cpp's own
  // denseFloat32/sameOps already use to call them through a const NDArray*.
  NDArray* mutableBias = const_cast<NDArray*>(bias);
  const int rank = mutableBias->rankOf();
  if (rank != 1) return false;
  if (mutableBias->dataType() != referenceType) return false;
  if (mutableBias->lengthOf() != channels) return false;
  return mutableBias->strideAt(rank - 1) == 1;
}

EpilogueOffer::~EpilogueOffer() {
  if (!active_) return;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(Extent{buffer_, offset_, length_});
  if (it != l.records.end()) {
    if (it->second.open) l.openOffers.fetch_sub(1, std::memory_order_relaxed);
    it->second.open = false;
    // Nothing applied: no member needs the record.
    if (it->second.consumed == 0) l.records.erase(it);
  }
  active_ = false;
}

void EpilogueOffer::open(EpilogueProducer producer, const EpilogueDescriptor& descriptor, NDArray* bias,
                         NDArray* output, const void* plan, int64_t generation, NDArray* residual) {
  const int members = epilogueChainMembers(descriptor);
  Extent extent;
  const bool hasResidual = descriptor.residual != EpilogueResidual::NONE;
  if (members <= 0 || (descriptor.bias && bias == nullptr) || (hasResidual && residual == nullptr) ||
      !extentOf(output, extent))
    return;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  Record& record = l.records[extent];
  if (!record.open) l.openOffers.fetch_add(1, std::memory_order_relaxed);
  record.producer = producer;
  record.descriptor = descriptor;
  record.bias = descriptor.bias ? bias : nullptr;
  record.residual = hasResidual ? residual : nullptr;
  record.members = members;
  record.plan = plan;
  record.generation = generation;
  record.open = true;
  record.consumed = 0;
  buffer_ = extent.buffer;
  offset_ = extent.offset;
  length_ = extent.length;
  active_ = true;
}

void EpilogueOffer::reopen() {
  if (!active_) return;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(Extent{buffer_, offset_, length_});
  if (it == l.records.end()) return;
  if (!it->second.open) l.openOffers.fetch_add(1, std::memory_order_relaxed);
  it->second.open = true;
  it->second.consumed = 0;
}

int EpilogueOffer::consumed() const {
  if (!active_) return 0;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(Extent{buffer_, offset_, length_});
  return it == l.records.end() ? 0 : it->second.consumed;
}

void withdrawEpilogue(NDArray* output) {
  Extent extent;
  if (!extentOf(output, extent)) return;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(extent);
  if (it == l.records.end()) return;
  if (it->second.open) l.openOffers.fetch_sub(1, std::memory_order_relaxed);
  l.records.erase(it);
}

bool anyEpilogueOffered() { return ledger().openOffers.load(std::memory_order_relaxed) > 0; }

bool claimEpilogue(EpilogueProducer producer, NDArray* output, EpilogueClaim& claim) {
  if (!anyEpilogueOffered()) return false;
  Extent extent;
  if (!extentOf(output, extent)) return false;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(extent);
  if (it == l.records.end() || it->second.producer != producer || !it->second.open || it->second.consumed != 0)
    return false;
  claim.descriptor = it->second.descriptor;
  claim.bias = it->second.bias;
  claim.residual = it->second.residual;
  claim.members = it->second.members;
  return true;
}

bool epilogueOffered(EpilogueProducer producer, NDArray* output) {
  if (!anyEpilogueOffered()) return false;
  Extent extent;
  if (!extentOf(output, extent)) return false;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(extent);
  return it != l.records.end() && it->second.producer == producer && it->second.open && it->second.consumed == 0;
}

void consumeEpilogue(NDArray* output, int members) {
  Extent extent;
  if (members <= 0 || !extentOf(output, extent)) return;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(extent);
  if (it == l.records.end() || !it->second.open) return;
  it->second.consumed = members < it->second.members ? members : it->second.members;
}

bool epilogueMemberApplied(NDArray* producerOutput, int ordinal, const void* plan, int64_t generation) {
  Extent extent;
  if (ordinal <= 0 || !extentOf(producerOutput, extent)) return false;
  Ledger& l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  auto it = l.records.find(extent);
  if (it == l.records.end()) return false;
  Record& record = it->second;
  // A record of another plan or an earlier execution never applies here.
  if (record.plan != plan || record.generation != generation) return false;
  const bool applied = record.consumed >= ordinal;
  if (ordinal >= record.members && !record.open) l.records.erase(it);
  return applied;
}

}  // namespace kernelspec
}  // namespace sd
