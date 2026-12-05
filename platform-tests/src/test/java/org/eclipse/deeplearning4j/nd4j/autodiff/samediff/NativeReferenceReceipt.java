/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Collections;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import org.nd4j.linalg.api.buffer.DataType;

/**
 * The libnd4j CPU reference of {@link KernelPrimitiveValueTest}'s native-defined rows, carried from an
 * {@code nd4j-native} JVM to a JVM whose artifact has no libnd4j CPU kernels of its own (ADR 0072, "PJRT CPU
 * oracle").
 *
 * <p>A native-defined row has no closed form: native's own output is the expectation every lane is held to,
 * bit for bit or within the lane's declared bound. In the TPU artifact there is no such native output to ask
 * for: {@code DeclarableOp::execute} runs every op through the descriptor path (KernelSpec, StableHLO, PJRT),
 * eager or in a DSP slot, so "native" there would be the lane compared with itself. This receipt is the
 * honest substitute, the same arrangement as the SRU receipt of {@code StableHloCarriedRegionContractTest}:
 * <ol>
 *   <li>an {@code nd4j-native} JVM runs {@code KernelPrimitiveValueTest#writeNativeReferenceReceipt} with
 *       {@code -Dkernel.primitive.nativeReceipt=<file>} and writes every native-defined row's native output
 *       (dtype, values as raw IEEE bits, exact integer bits);</li>
 *   <li>the TPU-artifact JVM (PJRT CPU oracle or a TPU) runs the harness with the same property and holds the
 *       lane to those values. A run with <em>no receipt configured</em> <b>skips each native-defined row with the
 *       reason</b> instead of comparing the lane to itself: that is the only absence a skip is for. A receipt that
 *       <em>is</em> configured and holds no entry for a row was written from another case table, so it is stale,
 *       and the row <b>fails</b> naming the receipt and the row.</li>
 * </ol>
 * The file is digest-checked, and must name the CPU-native backend and executioner as its producer: a receipt
 * written by the TPU artifact (or any other) is refused, because it would defeat the point.
 */
final class NativeReferenceReceipt {

  /** The system property naming the receipt file (written by an nd4j-native JVM, read by a TPU-artifact JVM). */
  static final String PROPERTY = "kernel.primitive.nativeReceipt";

  /** The only backend/executioner pair a receipt may come from: libnd4j's own CPU kernels. */
  static final String CPU_BACKEND = "org.nd4j.linalg.cpu.nativecpu.backend.CpuBackend";
  static final String CPU_EXECUTIONER = "NATIVE_CPU";

  private static final int MAGIC = 0x4B504E52;
  private static final int VERSION = 1;
  private static final String PRODUCER = "kernel-primitive-native-reference-v1";
  private static final int MAX_BYTES = 256 * 1024 * 1024;

  private static volatile Map<String, Entry> loaded;
  private static volatile String loadedFrom;

  /** One native-defined row's native output. */
  static final class Entry {
    /** The output dtype native produced. */
    final DataType dtype;
    /** The dense C-order output as doubles (what the harness's {@code valuesOf} yields), NaN payloads kept. */
    final double[] values;
    /** The exact integer bits of an integer output (a UINT64 above 2^63 keeps its bits), else null. */
    final long[] longs;

    Entry(DataType dtype, double[] values, long[] longs) {
      this.dtype = dtype;
      this.values = values;
      this.longs = longs;
    }
  }

  private NativeReferenceReceipt() {
  }

  /** Writes {@code entries} as a digest-checked receipt produced by {@code backendClass}/{@code executioner}. */
  static void write(Path path, Map<String, Entry> entries, String backendClass, String executioner)
      throws IOException {
    write(path, entries, backendClass, executioner, PRODUCER);
  }

  /** {@link #write(Path, Map, String, String)} with the producer tag spelled by the caller. */
  static void write(Path path, Map<String, Entry> entries, String backendClass, String executioner,
      String producer) throws IOException {
    ByteArrayOutputStream payloadBytes = new ByteArrayOutputStream();
    try (DataOutputStream out = new DataOutputStream(payloadBytes)) {
      out.writeUTF(producer);
      out.writeUTF(backendClass);
      out.writeUTF(executioner);
      Map<String, Entry> sorted = new TreeMap<>(entries);
      out.writeInt(sorted.size());
      for (Map.Entry<String, Entry> row : sorted.entrySet()) {
        Entry entry = row.getValue();
        out.writeUTF(row.getKey());
        out.writeUTF(entry.dtype.name());
        out.writeInt(entry.values.length);
        for (double value : entry.values) out.writeLong(Double.doubleToRawLongBits(value));
        out.writeBoolean(entry.longs != null);
        if (entry.longs != null) {
          out.writeInt(entry.longs.length);
          for (long bits : entry.longs) out.writeLong(bits);
        }
      }
    }
    byte[] payload = payloadBytes.toByteArray();
    ByteArrayOutputStream fileBytes = new ByteArrayOutputStream();
    try (DataOutputStream out = new DataOutputStream(fileBytes)) {
      out.writeInt(MAGIC);
      out.writeInt(VERSION);
      out.writeInt(payload.length);
      out.writeUTF(sha256(payload));
      out.write(payload);
    }
    Path parent = path.getParent();
    if (parent != null) Files.createDirectories(parent);
    Files.write(path, fileBytes.toByteArray());
  }

  /** Reads and validates a receipt: magic, version, digest, producer, and that the CPU natives wrote it. */
  static Map<String, Entry> read(Path path) throws IOException {
    return read(path, PRODUCER);
  }

  /** {@link #read(Path)} for a receipt whose producer tag is spelled by the caller. */
  static Map<String, Entry> read(Path path, String expectedProducer) throws IOException {
    if (!Files.isRegularFile(path)) fail("The native reference receipt is not a file: " + path);
    long size = Files.size(path);
    if (size <= 0 || size > MAX_BYTES) fail("The native reference receipt has an invalid size " + size + ": " + path);
    byte[] fileBytes = Files.readAllBytes(path);
    byte[] payload;
    try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(fileBytes))) {
      if (in.readInt() != MAGIC) fail("Not a native reference receipt (bad magic): " + path);
      int version = in.readInt();
      if (version != VERSION) fail("Unsupported native reference receipt version " + version + ": " + path);
      int length = in.readInt();
      if (length <= 0 || length > MAX_BYTES) fail("Invalid native reference receipt payload length " + length);
      String digest = in.readUTF();
      payload = new byte[length];
      in.readFully(payload);
      if (in.available() != 0) fail("Trailing bytes after the native reference receipt payload: " + path);
      if (!digest.equals(sha256(payload))) fail("Native reference receipt digest mismatch (corrupt file): " + path);
    }
    Map<String, Entry> entries = new TreeMap<>();
    try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(payload))) {
      String producer = in.readUTF();
      if (!expectedProducer.equals(producer)) {
        fail("Unexpected native reference producer '" + producer + "' (expected '" + expectedProducer + "'): "
            + path);
      }
      String backend = in.readUTF();
      String executioner = in.readUTF();
      if (!CPU_BACKEND.equals(backend) || !CPU_EXECUTIONER.equals(executioner)) {
        fail("The native reference receipt was produced by " + backend + " / " + executioner + ", not by libnd4j's CPU"
            + " kernels (" + CPU_BACKEND + " / " + CPU_EXECUTIONER + "): " + path);
      }
      int count = in.readInt();
      for (int i = 0; i < count; i++) {
        String key = in.readUTF();
        DataType dtype = DataType.valueOf(in.readUTF());
        double[] values = new double[in.readInt()];
        for (int k = 0; k < values.length; k++) values[k] = Double.longBitsToDouble(in.readLong());
        long[] longs = null;
        if (in.readBoolean()) {
          longs = new long[in.readInt()];
          for (int k = 0; k < longs.length; k++) longs[k] = in.readLong();
        }
        entries.put(key, new Entry(dtype, values, longs));
      }
      if (in.available() != 0) fail("Trailing bytes inside the native reference receipt payload: " + path);
    }
    return Collections.unmodifiableMap(entries);
  }

  /**
   * The native reference of one native-defined row, from the receipt named by {@link #PROPERTY}. A run with no
   * receipt configured skips (JUnit assumption) with the reason and the way to produce one: nothing was asked
   * for. A receipt that was configured fails when it is corrupt, came from a non-CPU producer, or holds no entry
   * for the row (it was written from a different case table, so it is stale): the run asked for a native
   * comparison and must not turn into a green run that never made it.
   */
  static Entry require(String rowKey) {
    String property = System.getProperty(PROPERTY);
    assumeTrue(property != null && !property.trim().isEmpty(),
        "this row's expectation is native's own output, and the TPU artifact has no libnd4j CPU kernels (its eager"
            + " path is the StableHLO/PJRT lane), so it is read from a reference produced by an nd4j-native JVM: run"
            + " KernelPrimitiveValueTest#writeNativeReferenceReceipt there with -D" + PROPERTY + "=<file> and pass"
            + " the same -D" + PROPERTY + " to this run");
    Map<String, Entry> receipt = receiptFor(property.trim());
    Entry entry = receipt.get(rowKey);
    if (entry == null) {
      fail("The native reference receipt " + property.trim() + " holds no entry for '" + rowKey + "': it was produced"
          + " from a different case table (it is stale). Regenerate it in an nd4j-native JVM with"
          + " KernelPrimitiveValueTest#writeNativeReferenceReceipt -D" + PROPERTY + "=<file>");
    }
    return entry;
  }

  private static synchronized Map<String, Entry> receiptFor(String property) {
    if (loaded == null || !property.equals(loadedFrom)) {
      try {
        loaded = read(Paths.get(property));
      } catch (IOException failure) {
        fail("The native reference receipt could not be read: " + property + ": " + failure);
      }
      loadedFrom = property;
    }
    return loaded;
  }

  /** The receipt path configured for this run, if any. */
  static Optional<Path> configuredPath() {
    String property = System.getProperty(PROPERTY);
    return property == null || property.trim().isEmpty() ? Optional.empty() : Optional.of(Paths.get(property.trim()));
  }

  private static String sha256(byte[] bytes) {
    try {
      byte[] digest = MessageDigest.getInstance("SHA-256").digest(bytes);
      StringBuilder hex = new StringBuilder(digest.length * 2);
      for (byte b : digest) hex.append(String.format("%02x", b & 0xff));
      return hex.toString();
    } catch (NoSuchAlgorithmException impossible) {
      throw new IllegalStateException("SHA-256 is a required JDK algorithm", impossible);
    }
  }
}
