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
// Apple Accelerate AXPY (ADR-0159 G18 part 2): the hand PLATFORM_IMPL/PLATFORM_CHECK
// pair is deleted. The same cblas_?axpy / catlas_?axpby recipe is AccelerateAxpyPrimitive
// (acceleratePrimitives.cpp), registered by accelerateOps.cpp's addAxpyRows against the central
// ELEMENTWISE_BINARY/1 IDIOM AXPY region; the scale comes from that region (bound tArg/default or a
// one-element tensor operand), never from a per-op eager decode.
//
