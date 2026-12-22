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

package org.nd4j.common.resources;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.codec.digest.DigestUtils;
import org.apache.commons.io.FileUtils;
import org.apache.commons.io.IOUtils;
import org.nd4j.common.io.ResumableDownloader;
import org.nd4j.common.util.ArchiveUtils;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.FileLockInterruptionException;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;

@Slf4j
public class Downloader {
    private static final ResumableDownloader SHARED_DOWNLOADER = new ResumableDownloader();
    private static final int MD5_BUFFER_SIZE = 1024 * 1024;
    /**
     * Default connection timeout in milliseconds when using {@link FileUtils#copyURLToFile(URL, File, int, int)}
     */
    public static final int DEFAULT_CONNECTION_TIMEOUT = 60000;
    /**
     * Default read timeout in milliseconds when using {@link FileUtils#copyURLToFile(URL, File, int, int)}
     */
    public static final int DEFAULT_READ_TIMEOUT = 60000;

    private Downloader(){ }

    /**
     * As per {@link #download(String, URL, File, String, int, int, int)} with the connection and read timeouts
     * set to their default values - {@link #DEFAULT_CONNECTION_TIMEOUT} and {@link #DEFAULT_READ_TIMEOUT} respectively
     */
    public static void download(String name, URL url, File f, String targetMD5, int maxTries) throws IOException {
        download(name, url, f, targetMD5, maxTries, DEFAULT_CONNECTION_TIMEOUT, DEFAULT_READ_TIMEOUT);
    }

    /**
     * Download the specified URL to the specified file, and verify that the target MD5 matches
     *
     * @param name              Name (mainly for providing useful exceptions)
     * @param url               URL to download
     * @param f                 Destination file
     * @param targetMD5         Expected MD5 for file
     * @param maxTries          Maximum number of download attempts before failing and throwing an exception
     * @param connectionTimeout connection timeout in milliseconds, as used by {@link FileUtils#copyURLToFile(URL, File, int, int)}
     * @param readTimeout       read timeout in milliseconds, as used by {@link FileUtils#copyURLToFile(URL, File, int, int)}
     * @throws IOException If an error occurs during downloading
     */
    public static void download(String name, URL url, File f, String targetMD5, int maxTries, int connectionTimeout, int readTimeout) throws IOException {
        download(name, url, f, targetMD5, maxTries, 0, connectionTimeout, readTimeout);
    }

    private static void download(String name, URL url, File f, String targetMD5, int maxTries, int attempt, int connectionTimeout, int readTimeout) throws IOException {
        doOrWait(f.getParentFile(), () -> {
            boolean isCorrectFile = f.exists() && f.isFile() && checkMD5OfFile(targetMD5, f);
            if (attempt < maxTries) {
                if(!isCorrectFile) {
                    downloadUrl(url, f, connectionTimeout, readTimeout);
                    if (!checkMD5OfFile(targetMD5, f)) {
                        f.delete();
                        download(name, url, f, targetMD5, maxTries, attempt + 1, connectionTimeout, readTimeout);
                    }
                }
            } else if (!isCorrectFile) {
                //Too many attempts
                throw new IOException("Could not download " + name + " from " + url + "\n properly despite trying " + maxTries
                        + " times, check your connection.");
            }
        });

    }

    private static void downloadUrl(URL url, File f, int connectionTimeout, int readTimeout) throws IOException {
        String protocol = url.getProtocol();
        if ("http".equalsIgnoreCase(protocol) || "https".equalsIgnoreCase(protocol)) {
            URI uri;
            try {
                uri = url.toURI();
            } catch (URISyntaxException e) {
                FileUtils.copyURLToFile(url, f, connectionTimeout, readTimeout);
                return;
            }
            Path dest = f.toPath().toAbsolutePath().normalize();
            Files.deleteIfExists(dest);
            ResumableDownloader.DownloadPolicy policy = ResumableDownloader.DownloadPolicy.builder()
                    .maxAttempts(3)
                    .connectTimeout(Duration.ofMillis(Math.max(1000, connectionTimeout)))
                    .readIdleTimeout(Duration.ofMillis(Math.max(1000, readTimeout)))
                    .attemptTimeout(Duration.ZERO)
                    .maxRedirects(10)
                    .computeSha256(false)
                    .build();
            SHARED_DOWNLOADER.download(
                    ResumableDownloader.DownloadRequest.builder(uri, dest).build(),
                    policy,
                    event -> { },
                    new ResumableDownloader.CancellationHandle());
            return;
        }
        FileUtils.copyURLToFile(url, f, connectionTimeout, readTimeout);
    }

    /**
     * As per {@link #downloadAndExtract(String, URL, File, File, String, int, int, int)} with the connection and read timeouts
     *      * set to their default values - {@link #DEFAULT_CONNECTION_TIMEOUT} and {@link #DEFAULT_READ_TIMEOUT} respectively
     */
    public static void downloadAndExtract(String name, URL url, File f, File extractToDir, String targetMD5, int maxTries) throws IOException {
        downloadAndExtract(name, url, f, extractToDir, targetMD5, maxTries, DEFAULT_CONNECTION_TIMEOUT, DEFAULT_READ_TIMEOUT);
    }

    /**
     * Download the specified URL to the specified file, verify that the MD5 matches, and then extract it to the specified directory.<br>
     * Note that the file must be an archive, with the correct file extension: .zip, .jar, .tar.gz, .tgz or .gz
     *
     * @param name         Name (mainly for providing useful exceptions)
     * @param url          URL to download
     * @param f            Destination file
     * @param extractToDir Destination directory to extract all files
     * @param targetMD5    Expected MD5 for file
     * @param maxTries     Maximum number of download attempts before failing and throwing an exception
     * @param connectionTimeout connection timeout in milliseconds, as used by {@link FileUtils#copyURLToFile(URL, File, int, int)}
     * @param readTimeout       read timeout in milliseconds, as used by {@link FileUtils#copyURLToFile(URL, File, int, int)}
     * @throws IOException If an error occurs during downloading
     */
    public static void downloadAndExtract(String name, URL url, File f, File extractToDir, String targetMD5, int maxTries,
                                          int connectionTimeout, int readTimeout) throws IOException {
        downloadAndExtract(0, maxTries, name, url, f, extractToDir, targetMD5, connectionTimeout, readTimeout);
    }

    private static void downloadAndExtract(int attempt, int maxTries, String name, URL url, File f, File extractToDir,
                                           String targetMD5, int connectionTimeout, int readTimeout) throws IOException {
        doOrWait(f.getParentFile(), () -> {
            boolean isCorrectFile = f.exists() && f.isFile() && checkMD5OfFile(targetMD5, f);
            if (attempt < maxTries) {
                if(!isCorrectFile) {
                    downloadUrl(url, f, connectionTimeout, readTimeout);
                    if (!checkMD5OfFile(targetMD5, f)) {
                        f.delete();
                        downloadAndExtract(attempt + 1, maxTries, name, url, f, extractToDir, targetMD5, connectionTimeout, readTimeout);
                    }
                }
                // try extracting
                try{
                    ArchiveUtils.unzipFileTo(f.getAbsolutePath(), extractToDir.getAbsolutePath(), false);
                } catch (Throwable t){
                    log.warn("Error extracting {} files from file {} - retrying...", name, f.getAbsolutePath(), t);
                    f.delete();
                    downloadAndExtract(attempt + 1, maxTries, name, url, f, extractToDir, targetMD5, connectionTimeout, readTimeout);
                }
            } else if (!isCorrectFile) {
                //Too many attempts
                throw new IOException("Could not download and extract " + name + " from " + url.getPath() + "\n properly despite trying " + maxTries
                        + " times, check your connection. File info:" + "\nTarget MD5: " + targetMD5
                        + "\nHash matches: " + checkMD5OfFile(targetMD5, f) + "\nIs valid file: " + f.isFile());
            }
        });
    }


    /**
     * Check if the  input file is corrupted by
     * verifying the target md5 hash.
     * If corrupted, file is deleted
     * @param inputFile the input file to check
     * @param targetmd5 the target md5 to test
     * @throws IOException
     */
    public static boolean deleteIfCorrupted(File inputFile,String targetmd5) throws IOException {
        if(!checkMD5OfFile(targetmd5, inputFile)) {
            inputFile.delete();
            return true;
        }

        return false;
    }

    /**
     * Check the MD5 of the specified file
     * @param targetMD5 Expected MD5
     * @param file      File to check
     * @return          True if MD5 matches, false otherwise
     */
    public static boolean checkMD5OfFile(String targetMD5, File file) throws IOException {
       if(!file.exists())
           return false;

        if(targetMD5.isEmpty())
           return true;

        try (InputStream in = new BufferedInputStream(Files.newInputStream(file.toPath()), MD5_BUFFER_SIZE)) {
            String trueMd5 = DigestUtils.md5Hex(in);
            return targetMD5.equals(trueMd5);
        }
    }

    private static void doOrWait(File flagDir, IOCallable block) throws IOException {
        boolean waitForFinish = false;
        if(flagDir.exists()){
            final File lockFile = flagDir.toPath().resolve("inProgress.lock").toFile();
            RandomAccessFile flag = new RandomAccessFile(lockFile, "rw");
            while(true) try {
                final FileChannel channel = flag.getChannel();
                try (FileLock lock = channel.lock()) {
                    if(!waitForFinish) block.call();
                } finally {
                    lockFile.delete();
                }
                return;
            }catch(OverlappingFileLockException | FileLockInterruptionException e){
                // file is locked, someone else is already doing the work we want to do.
                // just wait until it is finished, there should be no need to actually do anything
                // once we can acquire that lock
                try {
                    log.debug("Waiting to acquire download lock in dir {}", flagDir.getPath());
                    waitForFinish = true;
                    Thread.sleep(100);
                } catch (InterruptedException ignored) {
                    // noop, we retry to acquire that lock
                }
            }
        }else{
            throw new IOException("Target directory "+flagDir.getPath()+" must exist!");
        }
    }

    @FunctionalInterface
    private interface IOCallable {
        void call() throws IOException;
    }

}
