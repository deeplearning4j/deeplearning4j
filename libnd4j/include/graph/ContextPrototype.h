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

//
//  @author raver119@gmail.com
//

#ifndef ND4J_CONTEXT_PROTOTYPE_H
#define ND4J_CONTEXT_PROTOTYPE_H
#include <array/DataType.h>
#include <execution/Engine.h>
#include <execution/ExecutionMode.h>
#include <graph/RandomGenerator.h>
#ifndef __JAVACPP_HACK__
#include <graph/RandomGeneratorDeviceState.h>
#endif
#include <ops/declarable/OpDescriptor.h>
#include <system/env_functions.h>

#include <string>
#include <vector>

#include <config_base.h>

namespace sd {
namespace graph {

class SD_LIB_EXPORT ContextPrototype {
 protected:
  // int ids of the input nodes
  std::vector<std::pair<int, int>> _inputs;
  int _nodeId;
  std::vector<double> _tArgs;
  std::vector<LongType> _iArgs;
  std::vector<bool> _bArgs;
  std::vector<LongType> _axis;
  std::vector<DataType> _dArgs;
#ifndef __JAVACPP_HACK__
  std::vector<std::string> _sArgs;
#endif
  bool _isInplace;

  bool _useMPS = sd::env_isUseMPS();
  bool _useAccelerate = sd::env_isUseAccelerate();

  // opNum for legacy XYZ ops
  int _opNum = -1;
  // The RNG state of this op call. Executioners bind the framework generator (Nd4j.getRandom())
  // to the context for ops that consume random state (OP_TRAIT_STATEFUL, honoring the op's
  // argument gate; bindGraphContextRandomGenerator), so random ops draw from and advance it in
  // place with no state copy in or out; other ops never touch a generator. Stateless seeded
  // draws (dot_product_attention_v2's dropout) take their seed from its node state. There is no
  // separate seed field.
  //
  // On CUDA the generator may also own a device-resident copy (graph/RandomGeneratorDeviceState.h)
  // that captured CUDA graphs read and advance: host reads go through getRng()/randomSeed(), which
  // catch the host value up on demand, and host writes go through setRng()/setRandomGenerator()/
  // setRandomSeed(), which schedule an ordered device write before the next use.
  RandomGenerator _randomGenerator;
  // Non-owning: when set (NativeDynamicShapePlan binds its slot contexts to the framework
  // generator), every accessor below resolves to this generator instead of _randomGenerator, so
  // plan slots draw from and advance the same stream as eager execution.
  RandomGenerator* _boundRandomGenerator = nullptr;

  std::vector<DataType> _dataTypes;

  ops::OpDescriptor* _opDescriptor;
  bool _useONEDNN = sd::env_isUseONEDNN();

  // target engine for execution
  samediff::Engine _engine = samediff::ENGINE_ANY;

  samediff::ExecutionMode _execMode = samediff::ExecutionMode::MODE_UNDEFINED;

 public:
  explicit ContextPrototype(ops::OpDescriptor* opDescriptor = nullptr, int nodeId = 1, bool inPlace = false);
  ~ContextPrototype() { randomStateRelease(&_randomGenerator); }

  int getNodeId();
  int nodeId();

  // this method returns true, if inputs are defined
  bool hasVariablesFilled();

  void setOpDescriptor(ops::OpDescriptor* opDescriptor);

  virtual DataType dataType();
  virtual DataType dataType(int index);
  virtual void setDataType(int index, DataType type);

  bool isInplace();
  void markInplace(bool reallyInplace);

  void pickInput(int input);
  void pickInput(int input, int index);
  void pickInput(std::pair<int, int>& p);
  void fillInputs(std::initializer_list<int> inputs);
  void fillInputs(std::vector<int>& inputs);
  std::vector<std::pair<int, int>>* inputs();

  std::vector<double>* getTArguments();
  std::vector<LongType>* getIArguments();
  const std::vector<LongType>* getIArguments() const;
  std::vector<bool>* getBArguments();
  const std::vector<bool>* getBArguments() const;
  std::vector<DataType>* getDArguments();
#ifndef __JAVACPP_HACK__
  std::vector<std::string>* getSArguments();
#endif
  std::vector<LongType>* getAxis();

  samediff::Engine engine();

  size_t numT();
  size_t numI();
  size_t numB();
  size_t numD();

  std::pair<int, int>* input(int idx);

  int opNum();
  void setOpNum(int opNum);

  bool isUseONEDNN() { return _useONEDNN; }
  void setUseONEDNN(bool useONEDNN) { _useONEDNN = useONEDNN; }

  bool isUseMPS() { return _useMPS; }
  void setUseMPS(bool useMPS) { _useMPS = useMPS; }

  bool isUseAccelerate() { return _useAccelerate; }
  void setUseAccelerate(bool useAccelerate) { _useAccelerate = useAccelerate; }

  /**
   * This method returns number of inputs available in this block
   * @return
   */
  virtual unsigned long width();

  // just a clone
  ContextPrototype* clone();

  template <typename N>
  ContextPrototype* asT();

  // The active generator, as device consumers use it: no host catch-up, so random kernels keep
  // reading the device-resident state without a stream wait (NativeOpExecutioner::execRandom).
  RandomGenerator& randomGenerator() {
    return _boundRandomGenerator != nullptr ? *_boundRandomGenerator : _randomGenerator;
  }
  // Host read of the active generator: brings the host value up to date with any advance made by
  // captured CUDA graph replays first (an on-demand read; a no-op off CUDA or when nothing is ahead).
  RandomGenerator const& getRng() const {
    RandomGenerator& active = const_cast<ContextPrototype*>(this)->randomGenerator();
    randomStateSyncToHost(&active);
    return active;
  }
  // Host writes replace this context's own generator (and drop any plan binding).
  void setRng(RandomGenerator const& anotherRng) {
    _boundRandomGenerator = nullptr;
    _randomGenerator = anotherRng;
    randomStateHostWritten(&_randomGenerator);
  }
  void setRandomGenerator(RandomGenerator const& anotherRng) { setRng(anotherRng); }
  // Seed of a stateless seeded draw = the generator's current node state (the value
  // FlashAttentionHelper::forwardMasked passes to helpers/dropout.h); setRandomSeed sets it.
  uint64_t randomSeed() { return static_cast<uint64_t>(getRng().nodeState()); }
  void setRandomSeed(uint64_t seed) {
    // setSeed replaces the node state and keeps the root state, which never advances (rewindH
    // moves the node state only): the host root is current without a device catch-up.
    RandomGenerator& active = randomGenerator();
    active.setSeed(seed);
    randomStateHostWritten(&active);
  }

#ifndef __JAVACPP_HACK__
  // Plan binding (see _boundRandomGenerator). nullptr restores this context's own generator.
  void bindRandomGenerator(RandomGenerator* generator) {
    _boundRandomGenerator = generator == &_randomGenerator ? nullptr : generator;
  }
  RandomGenerator* boundRandomGenerator() const { return _boundRandomGenerator; }
#endif
};
}  // namespace graph
}  // namespace sd

#endif  // ND4J_CONTEXT_PROTOTYPE_H
