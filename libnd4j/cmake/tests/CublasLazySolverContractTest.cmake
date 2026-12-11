if(NOT DEFINED LIBND4J_SOURCE_DIR OR LIBND4J_SOURCE_DIR STREQUAL "")
    message(FATAL_ERROR "LIBND4J_SOURCE_DIR is required")
endif()

set(_cublas_helper
    "${LIBND4J_SOURCE_DIR}/include/helpers/cuda/cublasHelper.cu")
set(_lup_helper
    "${LIBND4J_SOURCE_DIR}/include/ops/declarable/helpers/cuda/lup.cu")
set(_zluda_runtime
    "${LIBND4J_SOURCE_DIR}/include/execution/ZludaRuntime.h")
get_filename_component(_repository_root "${LIBND4J_SOURCE_DIR}" DIRECTORY)
set(_cuda_zero_handler
    "${_repository_root}/nd4j/nd4j-backends/nd4j-backend-impls/nd4j-cuda-backend-common/src/main/java/org/nd4j/jita/handler/impl/CudaZeroHandler.java")
set(_cuda_context
    "${_repository_root}/nd4j/nd4j-backends/nd4j-backend-impls/nd4j-cuda-backend-common/src/main/java/org/nd4j/linalg/jcublas/context/CudaContext.java")
foreach(_contract_file IN ITEMS
        "${_cublas_helper}" "${_lup_helper}" "${_zluda_runtime}" "${_cuda_zero_handler}" "${_cuda_context}")
    if(NOT EXISTS "${_contract_file}")
        message(FATAL_ERROR "Missing cuSolver contract input: ${_contract_file}")
    endif()
endforeach()

file(READ "${_cublas_helper}" _source)
file(READ "${_lup_helper}" _lup_source)
file(READ "${_zluda_runtime}" _zluda_source)
file(READ "${_cuda_zero_handler}" _java_source)
file(READ "${_cuda_context}" _context_java_source)

string(FIND "${_source}" "_solvers[e] = solver_();" _eager_create)
if(NOT _eager_create EQUAL -1)
    message(FATAL_ERROR
        "CublasHelper constructor eagerly creates cuSolver handles")
endif()

foreach(_required_contract IN ITEMS
        "_solvers.resize(numDevices, nullptr);"
        "void* CublasHelper::solver()"
        "_solvers[deviceId] = solver_();"
        "cusolverDnDestroy(*solverHandle);")
    string(FIND "${_source}" "${_required_contract}" _contract_index)
    if(_contract_index EQUAL -1)
        message(FATAL_ERROR
            "CublasHelper lazy cuSolver contract omitted: ${_required_contract}")
    endif()
endforeach()

foreach(_required_zluda_contract IN ITEMS
        "inline bool supportsCusolver()"
        "if (!zluda::supportsCusolver())"
        "return nullptr;")
    string(FIND "${_zluda_source}
${_source}"
        "${_required_zluda_contract}" _zluda_contract_index)
    if(_zluda_contract_index EQUAL -1)
        message(FATAL_ERROR
            "ZLUDA cuSolver capability contract omitted: ${_required_zluda_contract}")
    endif()
endforeach()

set(_zluda_cholesky_contract
"Status cholesky__(LaunchContext *context, NDArray *input, NDArray *output, bool inplace) {\n#if defined(HAVE_ZLUDA)\n  THROW_EXCEPTION(\"Cholesky factorization requires cuSolver and is not supported by the ZLUDA backend\");\n  // THROW_EXCEPTION is not declared [[noreturn]], so MSVC requires this.\n  return Status::OK;\n#else")
string(FIND "${_lup_source}" "${_zluda_cholesky_contract}"
    _zluda_cholesky_contract_index)
if(_zluda_cholesky_contract_index EQUAL -1)
    message(FATAL_ERROR
        "ZLUDA Cholesky implementation must reject cuSolver and return explicitly for MSVC")
endif()

foreach(_required_java_contract IN ITEMS
        "public cusolverDnHandle_t getSolverHandle()"
        "Pointer handle = nativeOps.lcSolverHandle(lc);"
        "if (handle == null || handle.isNull())")
    string(FIND "${_context_java_source}" "${_required_java_contract}"
        _java_contract_index)
    if(_java_contract_index EQUAL -1)
        message(FATAL_ERROR
            "Java lazy cuSolver contract omitted in CudaContext.java: ${_required_java_contract}")
    endif()
endforeach()

string(FIND "${_java_source}"
    "lcSolverHandle("
    _eager_handler_solver)
if(NOT _eager_handler_solver EQUAL -1)
    message(FATAL_ERROR
        "CudaZeroHandler.java must not eagerly query lcSolverHandle during context initialization")
endif()

message(STATUS "cuSolver lazy-handle contract passed")
