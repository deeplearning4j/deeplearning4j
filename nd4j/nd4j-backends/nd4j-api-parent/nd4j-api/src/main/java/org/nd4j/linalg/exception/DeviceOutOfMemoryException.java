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

package org.nd4j.linalg.exception;

/**
 * A device could not hold what a call asked to place on it: native returned
 * {@code sd::Status::OUT_OF_MEMORY} ({@code OpStatus.ND4J_STATUS_OUT_OF_MEMORY}).
 * The message is native's own report (which device, how much was needed, the device's memory cap and what it
 * already holds). This is a capacity condition of the caller's configuration, not an executor defect, so it
 * reaches the caller as it is: raise the device's memory cap, free memory on it, or place the work elsewhere.
 */
public class DeviceOutOfMemoryException extends ND4JException {
    public DeviceOutOfMemoryException(String message) {
        super(message);
    }

    public DeviceOutOfMemoryException(String message, Throwable cause) {
        super(message, cause);
    }
}
