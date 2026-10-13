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

package org.nd4j.samediff.frameworkimport.onnx.export;

import lombok.EqualsAndHashCode;
import lombok.Getter;
import lombok.ToString;

/**
 * Immutable configuration for exporting a {@link org.nd4j.autodiff.samediff.SameDiff} graph to ONNX.
 * <p>
 * This is the single definition of the class: it lives in nd4j-api because the public
 * {@code SameDiff.exportToOnnx(File, OnnxExportConfig)} signature references it, and the exporter
 * implementation (samediff-import-onnx, discovered through
 * {@link org.nd4j.autodiff.samediff.serde.OnnxExportProvider}) consumes it.
 * <p>
 * Instances are immutable; derive variants with {@link #toBuilder()}.
 */
@Getter
@EqualsAndHashCode
@ToString
public final class OnnxExportConfig {

    /** Lowest default-domain opset the exporter emits. Every op encoding (axes inputs, Softmax axis semantics, ...)
     * targets opset 13 or later. */
    public static final long MIN_OPSET_VERSION = 13L;
    /** Lowest IR version able to carry an opset-13 model. */
    public static final long MIN_IR_VERSION = 7L;

    /** Default configuration: opset 13, IR 7, inference graph only. */
    public static final OnnxExportConfig DEFAULT = builder().build();

    /** Default configuration plus the companion {@code .training} state file. */
    public static final OnnxExportConfig WITH_TRAINING = builder().includeTrainingState(true).build();

    /** ONNX default-domain opset version to target. */
    private final long opsetVersion;
    /** ONNX IR version written to the ModelProto. */
    private final long irVersion;
    private final String producerName;
    private final String producerVersion;
    /** Model domain (empty for none). */
    private final String domain;
    private final long modelVersion;
    /** Optional model doc string (null for none). */
    private final String docString;
    /** Whether {@code export(SameDiff, File, ...)} also writes the {@code <file>.training} companion. */
    private final boolean includeTrainingState;
    private final String graphName;

    /** Equivalent to {@link #DEFAULT}. */
    public OnnxExportConfig() {
        this(builder());
    }

    private OnnxExportConfig(Builder builder) {
        if (builder.opsetVersion < MIN_OPSET_VERSION) {
            throw new IllegalArgumentException("ONNX export targets opset >= " + MIN_OPSET_VERSION
                    + " (default domain); requested opset " + builder.opsetVersion);
        }
        if (builder.irVersion < MIN_IR_VERSION) {
            throw new IllegalArgumentException("ONNX export needs IR version >= " + MIN_IR_VERSION
                    + " for opset " + builder.opsetVersion + "; requested IR " + builder.irVersion);
        }
        if (builder.producerName == null || builder.producerVersion == null || builder.domain == null
                || builder.graphName == null) {
            throw new IllegalArgumentException("producerName, producerVersion, domain and graphName must be non-null");
        }
        this.opsetVersion = builder.opsetVersion;
        this.irVersion = builder.irVersion;
        this.producerName = builder.producerName;
        this.producerVersion = builder.producerVersion;
        this.domain = builder.domain;
        this.modelVersion = builder.modelVersion;
        this.docString = builder.docString;
        this.includeTrainingState = builder.includeTrainingState;
        this.graphName = builder.graphName;
    }

    public static Builder builder() {
        return new Builder();
    }

    /** A builder pre-populated with this configuration's values. */
    public Builder toBuilder() {
        return new Builder()
                .opsetVersion(opsetVersion)
                .irVersion(irVersion)
                .producerName(producerName)
                .producerVersion(producerVersion)
                .domain(domain)
                .modelVersion(modelVersion)
                .docString(docString)
                .includeTrainingState(includeTrainingState)
                .graphName(graphName);
    }

    public static final class Builder {
        private long opsetVersion = MIN_OPSET_VERSION;
        private long irVersion = MIN_IR_VERSION;
        private String producerName = "nd4j-samediff";
        private String producerVersion = "1.0.0";
        private String domain = "";
        private long modelVersion = 1L;
        private String docString;
        private boolean includeTrainingState;
        private String graphName = "main";

        private Builder() {
        }

        public Builder opsetVersion(long opsetVersion) {
            this.opsetVersion = opsetVersion;
            return this;
        }

        public Builder irVersion(long irVersion) {
            this.irVersion = irVersion;
            return this;
        }

        public Builder producerName(String producerName) {
            this.producerName = producerName;
            return this;
        }

        public Builder producerVersion(String producerVersion) {
            this.producerVersion = producerVersion;
            return this;
        }

        public Builder domain(String domain) {
            this.domain = domain;
            return this;
        }

        public Builder modelVersion(long modelVersion) {
            this.modelVersion = modelVersion;
            return this;
        }

        public Builder docString(String docString) {
            this.docString = docString;
            return this;
        }

        public Builder includeTrainingState(boolean includeTrainingState) {
            this.includeTrainingState = includeTrainingState;
            return this;
        }

        public Builder graphName(String graphName) {
            this.graphName = graphName;
            return this;
        }

        public OnnxExportConfig build() {
            return new OnnxExportConfig(this);
        }
    }
}
