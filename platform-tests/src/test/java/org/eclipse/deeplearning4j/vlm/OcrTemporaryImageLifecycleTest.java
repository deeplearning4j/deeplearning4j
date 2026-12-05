package org.eclipse.deeplearning4j.vlm;

import org.eclipse.deeplearning4j.vlm.input.ocr.AbstractOCREngine;
import org.eclipse.deeplearning4j.vlm.input.ocr.EasyOCREngine;
import org.eclipse.deeplearning4j.vlm.input.ocr.OCRConfig;
import org.eclipse.deeplearning4j.vlm.input.ocr.OCRException;
import org.eclipse.deeplearning4j.vlm.input.ocr.TesseractOCREngine;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.ResourceLock;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Exercises file ownership without initializing an OCR installation, model or tensor backend. */
@ResourceLock("OCR_TEMP_FILES")
class OcrTemporaryImageLifecycleTest {
    @TempDir Path temporary;

    @Test void easyOcrDeletesPreprocessedFileAfterSuccess() throws Exception { verify(true, true); }
    @Test void easyOcrDeletesPreprocessedFileAfterCommandFailure() throws Exception { verify(true, false); }
    @Test void tesseractDeletesPreprocessedFileAfterSuccess() throws Exception { verify(false, true); }
    @Test void tesseractDeletesPreprocessedFileAfterCommandFailure() throws Exception { verify(false, false); }

    private void verify(boolean easy, boolean success) throws Exception {
        Path executable = success ? Path.of("/bin/true") : temporary.resolve("missing-ocr-executable");
        if (success) assumeTrue(Files.isExecutable(executable), "success fixture needs POSIX true");
        Class<? extends AbstractOCREngine> type = easy ? EasyOCREngine.class : TesseractOCREngine.class;
        Constructor<? extends AbstractOCREngine> constructor = type.getDeclaredConstructor();
        constructor.setAccessible(true);
        AbstractOCREngine engine = constructor.newInstance();
        set(AbstractOCREngine.class, engine, "initialized", true);
        set(type, engine, easy ? "pythonPath" : "tesseractPath", executable.toString());
        if (easy) set(type, engine, "easyocrScript", temporary.resolve("unused-wrapper.py").toFile());
        Path input = temporary.resolve("caller-image.png");
        assertTrue(ImageIO.write(new BufferedImage(2, 2, BufferedImage.TYPE_INT_RGB), "png", input.toFile()));
        byte[] original = Files.readAllBytes(input);
        String prefix = easy ? "easyocr_" : "tesseract_";
        for (boolean preprocess : new boolean[]{true, false}) {
            engine.setConfig(OCRConfig.builder().preprocessImages(preprocess).build());
            Set<Path> before = scratchFiles(prefix);
            if (success) {
                assertNotNull(engine.recognize(input.toFile()));
            } else {
                assertThrows(OCRException.class, () -> engine.recognize(input.toFile()));
            }
            assertArrayEquals(original, Files.readAllBytes(input), "never delete or alter the caller's image");
            assertEquals(before, scratchFiles(prefix), "no preprocessed PNG may survive the operation");
        }
    }

    private static Set<Path> scratchFiles(String prefix) throws Exception {
        try (var files = Files.list(Path.of(System.getProperty("java.io.tmpdir")))) {
            return files.filter(path -> path.getFileName().toString().startsWith(prefix))
                    .collect(Collectors.toSet());
        }
    }

    private static void set(Class<?> owner, Object target, String name, Object value) throws Exception {
        Field field = owner.getDeclaredField(name);
        field.setAccessible(true);
        field.set(target, value);
    }
}
