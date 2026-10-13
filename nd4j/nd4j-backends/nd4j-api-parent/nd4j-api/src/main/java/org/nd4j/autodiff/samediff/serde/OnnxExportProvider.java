/*
 *  ******************************************************************************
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

package org.nd4j.autodiff.samediff.serde;

import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.samediff.frameworkimport.onnx.export.OnnxExportConfig;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.util.List;

/**
 * Service-provider interface for exporting a {@link SameDiff} graph to ONNX.
 * <p>
 * nd4j-api cannot depend on the ONNX exporter (it lives in {@code org.eclipse.deeplearning4j:samediff-import-onnx},
 * which depends on nd4j-api), so {@code SameDiff.exportToOnnx(...)} and friends resolve the implementation at
 * run time through {@link java.util.ServiceLoader} via {@link OnnxExportProviders#get()}. Implementations are
 * registered in {@code META-INF/services/org.nd4j.autodiff.samediff.serde.OnnxExportProvider} and must have a public
 * no-argument constructor.
 */
public interface OnnxExportProvider {

    /**
     * Write the ONNX model for {@code sameDiff} to {@code file}. When
     * {@link OnnxExportConfig#isIncludeTrainingState()} is set and the graph has a training configuration, the
     * companion {@code <file>.training} state file is written as well.
     *
     * @throws IllegalStateException if the graph contains operations that cannot be expressed in ONNX
     */
    void export(SameDiff sameDiff, File file, OnnxExportConfig config) throws IOException;

    /**
     * Write the ONNX model for {@code sameDiff} to {@code outputStream} (the stream is not closed).
     *
     * @throws IllegalStateException if the graph contains operations that cannot be expressed in ONNX
     */
    void export(SameDiff sameDiff, OutputStream outputStream, OnnxExportConfig config) throws IOException;

    /**
     * The serialized ONNX ModelProto for {@code sameDiff}.
     *
     * @throws IllegalStateException if the graph contains operations that cannot be expressed in ONNX
     */
    byte[] toBytes(SameDiff sameDiff, OnnxExportConfig config);

    /**
     * Operations of {@code sameDiff} that this provider cannot export with {@code config}, one entry per
     * offending op instance ({@code "opName (instance name): reason"}). Empty when the whole graph is exportable.
     */
    List<String> unsupportedOperations(SameDiff sameDiff, OnnxExportConfig config);
}
