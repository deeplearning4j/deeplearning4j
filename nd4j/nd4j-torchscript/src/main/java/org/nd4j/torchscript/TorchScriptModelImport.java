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

package org.nd4j.torchscript;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.convert.TorchScriptToSameDiffConverter;
import org.nd4j.torchscript.format.SafetensorsReader;
import org.nd4j.torchscript.format.TorchScriptFormat;
import org.nd4j.torchscript.format.TorchScriptFormatDetector;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptReader;
import org.nd4j.torchscript.ir.PickleParser;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/**
 * Main entry point for TorchScript and Safetensors model import.
 */
@Slf4j
public class TorchScriptModelImport {

    private TorchScriptModelImport() {
        // Utility class
    }

    // ========== Import Methods ==========

    public static SameDiff importModel(String filePath) throws TorchScriptImportException {
        if (filePath == null) {
            throw new TorchScriptImportException("File path must not be null");
        }
        return importModel(new File(filePath));
    }

    public static SameDiff importModel(String filePath, ConversionOptions options)
            throws TorchScriptImportException {
        if (filePath == null) {
            throw new TorchScriptImportException("File path must not be null");
        }
        return importModel(new File(filePath), options);
    }

    public static SameDiff importModel(File file) throws TorchScriptImportException {
        return importModel(file, ConversionOptions.builder().build());
    }

    public static SameDiff importModel(File file, ConversionOptions options)
            throws TorchScriptImportException {
        TorchScriptToSameDiffConverter converter = new TorchScriptToSameDiffConverter(options);
        return converter.convert(file);
    }

    public static SameDiff importModel(InputStream inputStream, TorchScriptFormat format)
            throws TorchScriptImportException {
        return importModel(inputStream, format, ConversionOptions.builder().build());
    }

    public static SameDiff importModel(InputStream inputStream, TorchScriptFormat format,
                                       ConversionOptions options) throws TorchScriptImportException {
        if (inputStream == null) {
            throw new TorchScriptImportException("Input stream must not be null");
        }
        try {
            String extension = TorchScriptFormatDetector.getExtension(format);
            Path tempFile = Files.createTempFile("torchscript_import_", extension);
            try {
                Files.copy(inputStream, tempFile, StandardCopyOption.REPLACE_EXISTING);
                return importModel(tempFile.toFile(), options);
            } finally {
                Files.deleteIfExists(tempFile);
            }
        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to read from input stream", e);
        }
    }

    // ========== Conversion Methods ==========

    public static void convertToSDZ(String modelPath, String sdzPath)
            throws TorchScriptImportException {
        convertToSDZ(new File(modelPath), new File(sdzPath));
    }

    public static void convertToSDZ(String modelPath, String sdzPath, ConversionOptions options)
            throws TorchScriptImportException {
        convertToSDZ(new File(modelPath), new File(sdzPath), options);
    }

    public static void convertToSDZ(File modelFile, File sdzFile)
            throws TorchScriptImportException {
        convertToSDZ(modelFile, sdzFile, ConversionOptions.builder().build());
    }

    public static void convertToSDZ(File modelFile, File sdzFile, ConversionOptions options)
            throws TorchScriptImportException {
        TorchScriptToSameDiffConverter converter = new TorchScriptToSameDiffConverter(options);
        converter.convertToSDZ(modelFile, sdzFile);
    }

    // ========== Inspection Methods ==========

    public static TorchScriptMetadata inspectModel(String filePath)
            throws TorchScriptImportException {
        if (filePath == null) {
            throw new TorchScriptImportException("File path must not be null");
        }
        return inspectModel(new File(filePath));
    }

    public static TorchScriptMetadata inspectModel(File file) throws TorchScriptImportException {
        if (file == null) {
            throw new TorchScriptImportException("File must not be null");
        }
        try {
            TorchScriptFormat format = TorchScriptFormatDetector.detect(file);

            switch (format) {
                case SAFETENSORS:
                    try (SafetensorsReader reader = new SafetensorsReader(file)) {
                        return reader.getMetadata();
                    }
                case TORCHSCRIPT_PT:
                    try (TorchScriptReader reader = new TorchScriptReader(file)) {
                        return reader.getMetadata();
                    }
                case PYTORCH_BIN: {
                    byte[] raw = Files.readAllBytes(file.toPath());
                    PickleParser.parse(raw);
                    return TorchScriptMetadata.builder()
                            .format(TorchScriptFormat.PYTORCH_BIN)
                            .modelName(file.getName())
                            .build();
                }
                default:
                    throw new TorchScriptImportException("Unknown format for file: " + file);
            }
        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to inspect model: " + file, e);
        }
    }

    public static TorchScriptFormat detectFormat(String filePath)
            throws TorchScriptImportException {
        if (filePath == null) {
            throw new TorchScriptImportException("File path must not be null");
        }
        return detectFormat(new File(filePath));
    }

    public static TorchScriptFormat detectFormat(File file) throws TorchScriptImportException {
        if (file == null) {
            throw new TorchScriptImportException("File must not be null");
        }
        try {
            return TorchScriptFormatDetector.detect(file);
        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to detect format: " + file, e);
        }
    }

    public static boolean isSupportedFile(String filePath) {
        return filePath != null && isSupportedFile(new File(filePath));
    }

    public static boolean isSupportedFile(File file) {
        if (file == null) {
            return false;
        }
        try {
            TorchScriptFormat format = TorchScriptFormatDetector.detect(file);
            return format != TorchScriptFormat.UNKNOWN;
        } catch (Exception e) {
            return false;
        }
    }
}
