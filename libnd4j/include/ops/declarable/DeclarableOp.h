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
// @author raver119@gmail.com
//

#ifndef LIBND4J_DECLARABLE_OPS_H
#define LIBND4J_DECLARABLE_OPS_H
#include <system/common.h>
#include <array/NDArray.h>
#include <array/ResultSet.h>
#include <array/ShapeList.h>
#include <helpers/OpArgsHolder.h>
#include <helpers/helper_hash.h>
#include <ops/declarable/DataTypeAdmission.h>  // CONFIGURABLE_OP_IMPL's shape function (op_boilerplate.h)
#include <ops/declarable/EmptyHandling.h>
#include <ops/declarable/OpDescriptor.h>
#include <types/float16.h>
#include <graph/Context.h>

#include <chrono>
#include <ctime>
#include <mutex>
#include <sstream>

using namespace sd::graph;

namespace sd {
namespace ops {

// Forward declaration for the platform-dispatch family, which is migrated as
// a separate complete ABI slice.
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
class MultiPlatformDispatcher;
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}

#if defined(SD_VULKAN)
// Defined in graph/vulkan/VulkanEagerExecutor.cpp (a Vulkan-only translation
// unit that already has the complete VulkanEagerExecutor definition). Called
// from op_boilerplate.h's SD_DECLARABLE_OP_EXECUTION_IMPL, SD_VULKAN branch:
// routes an *ordinary* op's validateAndExecute() through the same
// descriptor-hash/catalog dispatch DeclarableOp::execute() already uses on
// Vulkan (DeclarableOp.cpp's own SD_VULKAN branch), instead of
// unconditionally throwing -- a genuinely unmapped op gets the catalog's
// clean Status::VALIDATION rejection, and any op the catalog does cover
// actually executes. Declared here, not in op_boilerplate.h: every class
// that expands SD_DECLARABLE_OP_EXECUTION_METHODS derives from DeclarableOp,
// so this header -- which already #includes the real graph/Context.h above,
// no forward declaration -- is always visible at every such call site.
// op_boilerplate.h itself is included by ~1900 TUs, so it neither forward-
// declares Context nor #includes the heavier VulkanEagerExecutor.h.
SD_LIB_HIDDEN sd::Status vulkanRouteOrdinaryOpExecution(sd::LongType opHash, sd::graph::Context& block);
#endif

}  // namespace ops

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
// Forward declaration so VulkanEagerExecutor can be granted friend access
// below. VulkanEagerExecutor is the Vulkan-artifact dispatcher that owns
// descriptor execution (see DeclarableOp::execute()); ops carrying
// OP_TRAIT_NATIVE_HOST_LOOP need it to reach their protected
// validateAndExecute() body directly, mirroring the existing
// MultiPlatformDispatcher friend precedent above.
namespace graph {
class VulkanEagerExecutor;
}  // namespace graph
#endif

namespace ops {

SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

#ifndef __JAVACPP_HACK__
SD_LIB_EXPORT ErrorResult conditionHelper(const char* file, int line, int condition, int argNumber, const char* format,
                                         ...);
#endif

template <typename T>
sd::Status resultHelper(T status, const char* func, const char* file, int line) {
  if (status != sd::Status::OK) {
    const auto typedStatus = static_cast<sd::Status>(status);
    char message[512];
    snprintf(message, sizeof(message),
             "Validation call \"%s\" returned %s (%d) [at %s:%d]",
             func, sd::statusName(typedStatus),
             static_cast<int>(typedStatus), file, line);
#ifndef __JAVACPP_HACK__
    safeSetErrorContext(static_cast<int>(typedStatus), message);
#endif
    fprintf(stderr, "%s\n", message);

    return sd::Status::BAD_INPUT;
  }

  return sd::Status::OK;
}

/**
 * This class is the basic building block of Graph Operations. Any CustomOp out there is built on top of this "abstract"
 * class.
 *
 */
class SD_LIB_EXPORT DeclarableOp {
  friend class ::sd::ops::platforms::MultiPlatformDispatcher;
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // Grants VulkanEagerExecutor access to the protected validateAndExecute()
  // body for ops carrying OP_TRAIT_NATIVE_HOST_LOOP (see OpDescriptor.h).
  // Those ops implement a host-orchestrated control loop around backend-owned
  // plan execution (e.g. autoregressive_decode) that cannot be expressed as a
  // bounded Vulkan catalog/SPIR-V kernel; VulkanEagerExecutor::execute()
  // bypasses the catalog for them and calls validateAndExecute() directly,
  // exactly as CPU/CUDA builds already do for every op.
  friend class ::sd::graph::VulkanEagerExecutor;
#endif

 private:
  std::string _name;

 protected:
  // _registrator and _registered are protected so subclass shape functions
  // (e.g. BroadcastableOp::calculateOutputShape) can call registerTypes() before
  // validateDataTypes to ensure _descriptor->_outputTypes is populated early.
  std::mutex _registrator;
  bool _registered = false;

  OpDescriptor* _descriptor;
  NDArray* _scalar = nullptr;

  virtual void registerTypes();

  /**
   * This method executes this Op, and defined for most of individual ops separately
   */
  virtual sd::Status validateAndExecute(Context& block) = 0;

  /**
   * This method ensures that target variable has enough space for op execution
   *
   * TODO: we want workspaces support right here
   */
  bool allocateResult(Context& block, std::initializer_list<sd::LongType>& shape, char order = 'c');
  bool allocateResult(Context& block, sd::LongType* shape);

  /**
   * This method overwrites existing NDArray or NDArrayList in VariableSpace
   *
   * PLEASE NOTE: This method is dangerous.
   *
   * @param block
   * @param numOutput
   * @param array
   */
  void overwriteResult(Context& block, int outputIdx, NDArray* array);
  void overwriteResult(Context& block, int outputIdx, NDArrayList* list);

  /*
   * This method attaches array to specific Variable, identified by node ID and outputNumber (which is output index for
   * multi-output operations)
   */
  void storeResult(Context& block, int outputNumber, NDArray& array);
  void storeResult(Context& block, int outputNumber, NDArray* array);
  sd::NDArray* getZ(Context& block, int inputId = 0);
  sd::NDArray* getNullifiedZ(Context& block, int inputId = 0);

  /**
   *   This method pre-allocates NDArrays for Op output, in case they are not available at op execution time
   */
  int prepareOutputs(Context& block);

 public:
  // Per-op empty-input contract (EMPTY_SKIP/EMPTY_EXCEPTION/EMPTY_EXECUTE,
  // see EmptyHandling.h), queried outside the class by graph-backend lanes
  // (e.g. MlxIRBuilder's empty-operand bridging) that must bind a zero-size
  // operand the same way this op's own execute() short-circuit does. Public
  // since ADR-0141's trait authority is the op itself (addTraits()-style),
  // not a centralized table.
  virtual samediff::EmptyHandling emptyHandling();

  // True only for classes declared via op_boilerplate.h's
  // DECLARE_CUSTOM_OP_NATIVE_HOST_LOOP/NATIVE_HOST_LOOP_OP_IMPL, whose
  // validateAndExecute() is always the real, directly-defined host body on
  // every backend -- never SD_DECLARABLE_OP_EXECUTION_IMPL's Vulkan stub/
  // hostValidateAndExecute<> template split. This is the declaration-time
  // counterpart to the OP_TRAIT_NATIVE_HOST_LOOP runtime trait
  // (OpDescriptor.h): VulkanEagerExecutor::execute() bypasses the catalog and
  // calls validateAndExecute() directly for any op carrying that trait, which
  // is only safe when this override agrees. OpRegistrator::registerOperation()
  // enforces that the two signals match for every op, once, at registration.
  virtual bool usesNativeHostLoopDispatch() const { return false; }

  // for special cases, like BooleanOps
  DeclarableOp();
  DeclarableOp(const char* name, int numInputs, bool scalar);

  // regular constructors
  DeclarableOp(int numInputs, int numOutputs, const char* opName, bool allowsInplace);
  DeclarableOp(int numInputs, int numOutputs, const char* opName, bool allowsInplace, bool divergent);
  DeclarableOp(int numInputs, int numOutputs, const char* opName, bool allowsInplace, int tArgs, int iArgs);

  // for LogicalOps
  DeclarableOp(const char* name, bool isLogical);

  // default testructor
  virtual ~DeclarableOp();

  // this method returns OpDescriptor, describing this Op instance
  OpDescriptor* getOpDescriptor();

  /**
   * Populate the descriptor metadata declared by this op exactly once.
   * Op registration calls this after the derived object is fully constructed so
   * traits and type constraints are available before first execution.
   */
  void initializeDescriptor();

  virtual sd::Status validateDataTypes(Context& block);

  /**
   *   This method should be available in each implemented Op, and should return Op output shape(s), for a given input
   * shape(s)
   */
  virtual ShapeList* calculateOutputShape(ShapeList* inputShape, sd::graph::Context& block) = 0;

  /**
   * Returns opName
   *
   * @return
   */
  std::string* getOpName();

  /**
   * Returns opHash
   */
  sd::LongType getOpHash();



  /**
   * This method executes given Op
   *
   * @param block
   * @return 0 if OK, error code otherwise
   */
  virtual sd::Status execute(Context* block);

  sd::Status execute(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs);

  template <class T, typename = std::enable_if<DataTypeUtils::scalarTypesForExecution<T>::value>>
  sd::Status execute(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                     std::initializer_list<T> tArgs);

  sd::Status execute(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                     const std::vector<double>& tArgs, const std::vector<sd::LongType>& iArgs,
                     const std::vector<bool>& bArgs = std::vector<bool>(),
                     const std::vector<sd::DataType>& dArgs = std::vector<sd::DataType>(), bool isInplace = false);

  sd::ResultSet evaluate(const std::vector<NDArray*>& inputs);

  template <class T, typename = std::enable_if<DataTypeUtils::scalarTypesForExecution<T>::value>>
  sd::ResultSet evaluate(const std::vector<NDArray*>& inputs, std::initializer_list<T> args);

  sd::ResultSet evaluate(const std::vector<NDArray*>& inputs, const std::vector<double>& tArgs,
                         const std::vector<sd::LongType>& iArgs, const std::vector<bool>& bArgs = std::vector<bool>(),
                         const std::vector<sd::DataType>& dArgs = std::vector<sd::DataType>(), bool isInplace = false);

  sd::Status execute(sd::graph::RandomGenerator& rng, const std::vector<NDArray*>& inputs,
                     const std::vector<NDArray*>& outputs, const std::vector<double>& tArgs,
                     const std::vector<sd::LongType>& iArgs, const std::vector<bool>& bArgs,
                     const std::vector<sd::DataType>& dArgs = std::vector<sd::DataType>(), bool isInplace = false,
                     sd::DataType type = sd::DataType::FLOAT32);

  sd::ResultSet execute(const sd::OpArgsHolder& holder, bool isInplace = false);

  // There methods provide various validation options
  sd::Status validateNonEmptyInput(Context& block);

  // this method checks if all input arrays have equal lengths
  sd::Status validateInputLengthMatch(Context& block);

  // this method checks if all input arrays have the same shapes (orders/strides are NOT checked)
  sd::Status validateInputDimensionsMatch(Context& block);

  // this method check if all input arrays have the same orders
  sd::Status validateOrdersMatch(Context& block);

  // this method checks if all input arrays are 2D
  sd::Status validateInput2D(Context& block);

  // this method checks if all input arrays are 3D
  sd::Status validateInput3D(Context& block);

  // this method checks if all input arrays are 4D
  sd::Status validateInput4D(Context& block);

  // this method checks if all input arrays are ND
  sd::Status validateInputDimensions(Context& block, int rank);

  // this method checks if number of available arguments matches op expectations
  sd::Status validateArguments(Context& block);
  void overwriteResult(Context& block, int outputIdx, NDArray* array, bool remove);
  void traceExecIfNeeded(Context& block);
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_DECLARABLE_OPS_H
