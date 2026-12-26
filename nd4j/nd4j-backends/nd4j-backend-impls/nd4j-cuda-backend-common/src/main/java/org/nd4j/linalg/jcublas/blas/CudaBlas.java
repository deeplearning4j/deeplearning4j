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

package org.nd4j.linalg.jcublas.blas;

import org.nd4j.nativeblas.Nd4jBlas;

/**
 * Implementation of Nd4jBlas for cuBLAS
 *
 * @author saudet
 */
public class CudaBlas extends Nd4jBlas {

    // Standard NVIDIA cuBLAS / cuSOLVER ABI enum constants (stable since CUDA 6.0).
    static final int CUBLAS_STATUS_SUCCESS = 0;
    static final int CUBLAS_STATUS_NOT_INITIALIZED = 1;
    static final int CUBLAS_STATUS_ALLOC_FAILED = 3;
    static final int CUBLAS_STATUS_INVALID_VALUE = 7;
    static final int CUBLAS_STATUS_ARCH_MISMATCH = 8;
    static final int CUBLAS_STATUS_MAPPING_ERROR = 11;
    static final int CUBLAS_STATUS_EXECUTION_FAILED = 13;
    static final int CUBLAS_STATUS_INTERNAL_ERROR = 14;
    static final int CUBLAS_STATUS_NOT_SUPPORTED = 15;
    static final int CUBLAS_STATUS_LICENSE_ERROR = 16;

    static final int CUBLAS_FILL_MODE_LOWER = 0;
    static final int CUBLAS_FILL_MODE_UPPER = 1;

    static final int CUBLAS_DIAG_NON_UNIT = 0;
    static final int CUBLAS_DIAG_UNIT = 1;

    static final int CUBLAS_SIDE_LEFT = 0;
    static final int CUBLAS_SIDE_RIGHT = 1;

    static final int CUBLAS_OP_N = 0;
    static final int CUBLAS_OP_T = 1;
    static final int CUBLAS_OP_C = 2;

    static final int CUBLAS_POINTER_MODE_HOST = 0;
    static final int CUBLAS_POINTER_MODE_DEVICE = 1;

    static final int CUSOLVER_STATUS_SUCCESS = 0;
    static final int CUSOLVER_EIG_MODE_NOVECTOR = 0;
    static final int CUSOLVER_EIG_MODE_VECTOR = 1;

    static int convertStatus(int status) {
        switch (status) {
            case 0:
                return CUBLAS_STATUS_SUCCESS;
            case 1:
                return CUBLAS_STATUS_NOT_INITIALIZED;
            case 3:
                return CUBLAS_STATUS_ALLOC_FAILED;
            case 7:
                return CUBLAS_STATUS_INVALID_VALUE;
            case 8:
                return CUBLAS_STATUS_ARCH_MISMATCH;
            case 11:
                return CUBLAS_STATUS_MAPPING_ERROR;
            case 13:
                return CUBLAS_STATUS_EXECUTION_FAILED;
            case 14:
                return CUBLAS_STATUS_INTERNAL_ERROR;
            case 15:
                return CUBLAS_STATUS_NOT_SUPPORTED;
            case 16:
                return CUBLAS_STATUS_LICENSE_ERROR;
            default:
                return CUBLAS_STATUS_SUCCESS;
        }
    }

    static int convertUplo(int fillMode) {
        switch (fillMode) {
            case 0:
                return CUBLAS_FILL_MODE_LOWER;
            case 1:
                return CUBLAS_FILL_MODE_UPPER;
            default:
                return CUBLAS_FILL_MODE_LOWER;
        }
    }

    static int convertDiag(int diag) {
        switch (diag) {
            case 0:
                return CUBLAS_DIAG_NON_UNIT;
            case 1:
                return CUBLAS_DIAG_UNIT;
            default:
                return CUBLAS_DIAG_NON_UNIT;
        }
    }

    static int convertTranspose(int op) {
        switch (op) {
            case 78:
                return CUBLAS_OP_N;
            case 84:
                return CUBLAS_OP_T;
            case 67:
                return CUBLAS_OP_C;
            default:
                return CUBLAS_OP_N;
        }
    }

    static int convertPointerMode(int pointerMode) {
        switch (pointerMode) {
            case 0:
                return CUBLAS_POINTER_MODE_HOST;
            case 1:
                return CUBLAS_POINTER_MODE_DEVICE;
            default:
                return CUBLAS_POINTER_MODE_HOST;
        }
    }

    static int convertSideMode(int sideMode) {
        switch (sideMode) {
            case 0:
                return CUBLAS_SIDE_LEFT;
            case 1:
                return CUBLAS_SIDE_RIGHT;
            default:
                return CUBLAS_SIDE_LEFT;
        }
    }

    @Override
    public void setMaxThreads(int num) {
        // no-op
    }

    @Override
    public int getMaxThreads() {
        // 0 - cuBLAS
        return 0;
    }

    /**
     * Returns the BLAS library vendor id
     *
     * 1 - CUBLAS
     *
     * @return the BLAS library vendor id
     */
    @Override
    public int getBlasVendorId() {
        return 1;
    }

    @Override
    public boolean logOpenMPBlasThreads() {
        return false;
    }
}
