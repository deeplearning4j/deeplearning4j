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

//
// @author raver119@gmail.com
//

#ifndef LIBND4J_CONTEXT_H
#define LIBND4J_CONTEXT_H
#include <system/common.h>
#include <system/PointerValidation.h>
#include <array/NDArray.h>
#include <execution/Engine.h>
#include <graph/ContextPrototype.h>
#include <graph/Variable.h>
#include <graph/VariableSpace.h>
#include <memory/Workspace.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace sd {
namespace graph {
struct GraphCompilationPolicy;

/**
 * This class defines input desired for any given node/operation within graph
 */
class SD_LIB_EXPORT Context : public ContextPrototype {
 protected:
  memory::Workspace* _workspace = nullptr;
  VariableSpace* _variableSpace = nullptr;
  std::pair<LongType, LongType> _executionTime;
  random::RandomBuffer* _rng = nullptr;

  DataType _dataType = FLOAT32;
  // branch for divergent_op
  int _branch = 0;

  // temporary context for standalone ops execution
  LaunchContext* _context = nullptr;

  std::vector<DataType> _dataTypes;

  // fields for fast execution (out-of-graph ops use)
  std::vector<NDArray*> _fastpath_in;
  std::vector<NDArray*> _fastpath_out;
  std::vector<NDArray*> _intermediateResults;
  std::vector<NDArray*> _handles;

  bool _helpersAllowed = true;

  // in some cases we might be able to skip shape function for validation purposes
  bool _shapeFunctionOverride = false;

  // special flag used during conversion from Graph exec to FastPath exec
  bool _forbidFastPath = false;

  // Artifact policy of the plan/session executing this op, borrowed for the
  // duration of that execution. nullptr = standalone op invocation.
  const GraphCompilationPolicy* _compilationPolicy = nullptr;

  // The owning plan's source class of each tensor input, borrowed for the
  // duration of that execution (setInputSourceTypes). nullptr = standalone.
  const int8_t* _inputSourceTypes = nullptr;
  int _numInputSourceTypes = 0;

 public:
  Context(ContextPrototype* prototype, VariableSpace* variableSpace);
  explicit Context(int nodeId, VariableSpace* variableSpace = nullptr);
  Context(int nodeId, VariableSpace* variableSpace, bool isInplace);

  // default destructor
  ~Context();

  // these methods are for execution timing
  void setOuterTime(LongType time);
  void setInnerTime(LongType time);
  LongType getOuterTime();
  LongType getInnerTime();

  DataType dataType() override;

  DataType dataType(int index) override;
  void setDataType(int index, DataType type) override;
  // these methods are related to Workspace abstraction
  bool hasWorkspaceProvided();
  void attachWorkspace(memory::Workspace* workspace);
  void forgetWorkspace();

  // these methods return full-time workspace
  memory::Workspace* getWorkspace();
  memory::Workspace* workspace();
  memory::Workspace* fWorkspace();

  // this method returns workspace for temporary allocations
  memory::Workspace* tWorkspace();

  // this method returns workspace for object allocations
  memory::Workspace* oWorkspace();

  void setVariableSpace(VariableSpace* variableSpace);

  random::RandomBuffer* getRNG();
  void setRNG(random::RandomBuffer* rng);

  void setTargetEngine(samediff::Engine engine);

  VariableSpace* getVariableSpace();

  LaunchContext* launchContext();

  // these fields define, if we can execute specific node in-place, without generating new array

  // these variables are only for Divergent Nodes
  int getBranch();
  void setBranch(int branch);

  /**
   *
   * @return
   */
  Stash* getStash();

  /**
   *
   */
  void trackList(NDArrayList* list);

  /**
   * This method returns variable for a given input index for this block
   * @param idx
   * @return
   */
  Variable* getVariable(int idx);
  Variable* variable(int idx);

  /**
   * This method is shortcut to getVariable(int idx);
   *
   * + it check fastpath for array availability (preferred)
   * @return
   */
  NDArray* getNDArray(int idx);
  NDArray* array(int idx);

  /**
   * An intermediate results
   * is a performance optimization
   * meant for use with backpropagation.
   * There are many ops where a part of the forward
   * pass is used as a component of the backward pass.
   * By storing this in the context
   * it can be passed down to a backward op.
   * @param idx the index of the intermediate result
   * @return
   */
  NDArray *intermediateResult(int idx) {
    if (idx < 0 || idx >= static_cast<int>(_intermediateResults.size())) {
      std::string msg = "intermediateResult: index " + std::to_string(idx) +
                        " out of bounds, size=" + std::to_string(_intermediateResults.size());
      THROW_EXCEPTION(msg.c_str());
    }
    auto result = _intermediateResults[idx];
    if (result == nullptr) {
      std::string msg = "intermediateResult: NDArray at index " + std::to_string(idx) + " is null";
      THROW_EXCEPTION(msg.c_str());
    }
    return result;
  }

  /**
   * Add an intermediate result as described
   * in {@link #intermediateResult(int)}
   * @param array the intermediate result to add
   */
  void addIntermediateResult(NDArray *array) {
        _intermediateResults.push_back(array);
  }



  /**
   * This method returns the number of intermediate results
   * in this context.
   * @return
   */
  int numIntermediates() {
    return _intermediateResults.size();
  }

  bool hasIntermediateResults() {
    return numIntermediates() > 0;
  }

  /**
   * Fetches a variable directly from VariableSpace.
   * @param node the node identifier
   * @param index the output index within the node
   * @return the variable at the specified node and output index
   */
  Variable* variable(int node, int index);
  Variable* variable(std::pair<int, int>& p);
  Variable* variable(std::initializer_list<int> p);

  void pushNDArrayToVariableSpace(int nodeId, int index, NDArray* array, bool removable = true);
  void pushNDArrayToVariableSpace(std::pair<int, int>& pair, NDArray* array, bool removable = true);

  void pushNDArrayListToVariableSpace(int nodeId, int index, NDArrayList* list, bool track = true);
  void pushNDArrayListToVariableSpace(std::pair<int, int>& pair, NDArrayList* list, bool track = true);

  bool isValueAvailable(int idx = 0);

  Variable* ensureVariable(int idx = 0);

  unsigned long width() override;

  unsigned long outputWidth();

  // methods used in java interop
  /**
   * This method checks if Context uses fastpath variable access
   * @return
   */
  bool isFastPath();

  /**
   * Method allows to forbid FastPath execution
   * @param reallyForbid
   */
  void forbidFastPath(bool reallyForbid);


  std::vector<NDArray*>& fastpath_in();
  std::vector<NDArray*>& fastpath_out();



  std::vector<NDArray*>& intermediateResults() {
    return _intermediateResults;
  }

  void pushIntermediateResult(NDArray* array) {
    // Tripwire: capture _context before vector operation
    LaunchContext* contextBefore = _context;

    _intermediateResults.push_back(array);

    // Tripwire: verify _context wasn't corrupted by vector reallocation
    if (_context != contextBefore) {
      THROW_EXCEPTION("Context::pushIntermediateResult: _context was corrupted during vector push_back!");
    }
  }

  /**
   * Clear all intermediate results, deleting the stored NDArray objects.
   * Call this when the backward pass is not needed or when reusing the Context.
   */
  void clearIntermediateResults() {
    // Delete in reverse order (views after their parents)
    for (auto it = _intermediateResults.rbegin(); it != _intermediateResults.rend(); ++it) {
      if (*it != nullptr) {
        delete *it;
      }
    }
    _intermediateResults.clear();
  }

  /**
   * Get the number of intermediate results stored.
   */
  int numIntermediates() const {
    return static_cast<int>(_intermediateResults.size());
  }

  void setIntermediateResult(int idx, NDArray* array) {
    // Tripwire: capture _context before vector operation
    LaunchContext* contextBefore = _context;

    if(static_cast<int>(intermediateResults().size()) <= idx) {
        intermediateResults().resize(idx + 1);
    }

    _intermediateResults[idx] = array;

    // Tripwire: verify _context wasn't corrupted by vector operation
    if (_context != contextBefore) {
      THROW_EXCEPTION("Context::setIntermediateResult: _context was corrupted during vector operation!");
    }
  }

  void setInputArrays(int numArrays,NDArray** array, bool removable = false);

  void setInputArray(int index, NDArray* array, bool removable = false);


  void setOutputArray(int index, NDArray* array, bool removable = false);


  void setOutputArrays(int numArrays,NDArray** array, bool removable = false);

  void setTArguments(double* arguments, int numberOfArguments);
  void setIArguments(LongType* arguments, int numberOfArguments);
  void setBArguments(bool* arguments, int numberOfArguments);
  void setDArguments(DataType* arguments, int numberOfArguments);

  void setTArguments(const std::vector<double>& tArgs);
  void setIArguments(const std::vector<LongType>& tArgs);
  void setBArguments(const std::vector<bool>& tArgs);
  void setDArguments(const std::vector<DataType>& dArgs);

  /**
   * This method purges fastpath in/out contents and releases all the handles.
   *
   * PLEASE NOTE: I/T/B/D args will stay intact
   */
  void clearFastPath();
  void clearFastPathNoSync();

  void setCudaContext(Pointer cudaStream, Pointer reductionPointer, Pointer allocationPointer);

  void allowHelpers(bool reallyAllow);
  bool helpersAllowed();

#ifndef __JAVACPP_HACK__
  /**
   * Artifact policy of the owning plan/session (borrowed; the owner keeps it
   * alive while the op executes and resets it to nullptr afterwards). Backends
   * that lower kernels (Vulkan) honour it so a precompiled-only plan never
   * lowers on demand through slot-by-slot execution. nullptr means a
   * standalone op invocation (GraphCompilationPolicy::standaloneEagerOp()).
   */
  void setCompilationPolicy(const GraphCompilationPolicy* policy) { _compilationPolicy = policy; }
  const GraphCompilationPolicy* compilationPolicy() const { return _compilationPolicy; }

  /**
   * The owning plan's classification of each tensor input (NativeSourceType
   * values, one per width() input), borrowed exactly like the compilation
   * policy: the owner keeps the array alive while the op executes and resets
   * it to nullptr afterwards. SOURCE_CONSTANT marks an input every execution
   * of the plan shares (a graph constant, a frozen-constant slot's output, an
   * external shape control: kernelspec::constantSourceAdmissionReason, the
   * check the plan's own segment description keys values by);
   * SOURCE_PLACEHOLDER marks runtime data (placeholders, variables, computed
   * values). An eager executor that caches the artifact it lowers (Vulkan)
   * binds these instead of its standalone default, so slot-by-slot execution
   * never keys a pipeline on values that change between executions. nullptr
   * means a standalone op invocation.
   */
  void setInputSourceTypes(const int8_t* types, int count) {
    _inputSourceTypes = types;
    _numInputSourceTypes = types == nullptr ? 0 : count;
  }
  const int8_t* inputSourceTypes() const { return _inputSourceTypes; }
  int numInputSourceTypes() const { return _numInputSourceTypes; }
#endif

  void setShapeFunctionOverride(bool reallyOverride);
  bool shapeFunctionOverride();

  samediff::ExecutionMode executionMode();
  void setExecutionMode(samediff::ExecutionMode executionMode);

  bool isTraining();
  bool isInference();

  NDArray* outputArray(int idx);

  SD_PADDED_NEW_DELETE
};
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_BLOCK_H
