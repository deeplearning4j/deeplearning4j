// ******************************************************************************
//
// This program and the accompanying materials are made available under the
// terms of the Apache License, Version 2.0 which is available at
// https://www.apache.org/licenses/LICENSE-2.0.
//
// SPDX-License-Identifier: Apache-2.0
// ******************************************************************************

import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Self-contained zero-dependency browser WebGPU + WebAssembly runner for SDX `.sdz` models.
///
/// Uses only Foundation + POSIX sockets (no third-party Swift packages) and serves
/// the auto-bundled `share/sdx-web/` static assets (`index.html`, `sdx-web-host.js`,
/// `pkg/sdx_web_runtime.js`, `pkg/sdx_web_runtime_bg.wasm`) alongside `/model.sdz`.
public final class SdxWebRunner {
    private static let staticRoutes: [String: (rel: String, mime: String)] = [
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/sdx-web-host.js": ("sdx-web-host.js", "application/javascript; charset=utf-8"),
        "/pkg/sdx_web_runtime.js": ("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8"),
        "/pkg/sdx_web_runtime_bg.wasm": ("pkg/sdx_web_runtime_bg.wasm", "application/wasm"),
    ]

    public let host: String
    public let port: UInt16
    public let modelPath: String
    public var url: String { "http://\(host):\(port)/" }

    private let assetsDir: String
    private let tempOwnedDir: URL?
    private var listenFd: Int32 = -1
    private var stopped = false
    private let queue = DispatchQueue(label: "org.nd4j.sdx.web.accept", attributes: .concurrent)

    /// Locate the bundled `sdx-web` static assets directory.
    public static func discoverWebAssetsDir(explicit: String? = nil) throws -> String {
        var candidates: [String] = []
        if let e = explicit, !e.isEmpty { candidates.append(e) }
        if let e = ProcessInfo.processInfo.environment["SDX_WEB_ASSETS_DIR"], !e.isEmpty {
            candidates.append(e)
        }
        if let sdk = ProcessInfo.processInfo.environment["SDX_RUNTIME_HOME"], !sdk.isEmpty {
            candidates.append((sdk as NSString).appendingPathComponent("share/sdx-web"))
        }
        let cwd = FileManager.default.currentDirectoryPath
        candidates.append((cwd as NSString).appendingPathComponent("share/sdx-web"))
        candidates.append((cwd as NSString).appendingPathComponent("libnd4j/include/dsp/runtime/web/www"))

        let fm = FileManager.default
        for dir in candidates {
            let idx = (dir as NSString).appendingPathComponent("index.html")
            let wasm = (dir as NSString).appendingPathComponent("pkg/sdx_web_runtime_bg.wasm")
            if fm.fileExists(atPath: idx) && fm.fileExists(atPath: wasm) {
                return dir
            }
        }
        throw SdxError.nativeStatus(
            code: 6,
            message: "Bundled SDX browser WASM assets not found (set SDX_WEB_ASSETS_DIR). Tried: \(candidates)"
        )
    }

    /// Package a raw `sdxExportWebPlan` directory into an uncompressed (`STORED`) `.sdz` archive.
    public static func packageWebSdz(exportDir: String, outputSdz: String) throws -> String {
        let fm = FileManager.default
        let planPath = (exportDir as NSString).appendingPathComponent("plan.bin")
        guard fm.fileExists(atPath: planPath) else {
            throw SdxError.nativeStatus(code: 6, message: "Export directory missing plan.bin: \(exportDir)")
        }
        let rootURL = URL(fileURLWithPath: exportDir).standardizedFileURL
        var entries: [(String, Data)] = []
        if let enumerator = fm.enumerator(at: rootURL, includingPropertiesForKeys: [.isRegularFileKey]) {
            for case let fileURL as URL in enumerator {
                let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey])
                if values.isRegularFile == true {
                    let rel = fileURL.path.replacingOccurrences(of: rootURL.path + "/", with: "")
                    entries.append((rel, try Data(contentsOf: fileURL)))
                }
            }
        }
        entries.sort { $0.0 < $1.0 }
        if !entries.contains(where: { $0.0 == "manifest.json" }) {
            let manifest = "{\n  \"target\": \"web-wasm-webgpu\",\n  \"plan\": \"plan.bin\"\n}\n".data(using: .utf8)!
            entries.append(("manifest.json", manifest))
        }
        let zipData = Self.buildStoredZip(entries)
        let outURL = URL(fileURLWithPath: outputSdz)
        try fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try zipData.write(to: outURL)
        return outURL.path
    }

    public init(
        modelSdz: String,
        host: String = "127.0.0.1",
        port: UInt16 = 8080,
        assetsDir: String? = nil,
        tempOwnedDir: URL? = nil
    ) throws {
        guard FileManager.default.fileExists(atPath: modelSdz) else {
            throw SdxError.nativeStatus(code: 6, message: "Model .sdz not found: \(modelSdz)")
        }
        self.assetsDir = try Self.discoverWebAssetsDir(explicit: assetsDir)
        self.modelPath = modelSdz
        self.host = host.isEmpty ? "127.0.0.1" : host
        self.tempOwnedDir = tempOwnedDir

        #if canImport(Darwin)
        let sockType = SOCK_STREAM
        #else
        let sockType = Int32(SOCK_STREAM.rawValue)
        #endif
        let fd = socket(AF_INET, sockType, 0)
        guard fd >= 0 else {
            throw SdxError.nativeStatus(code: 6, message: "socket() failed with errno=\(errno)")
        }
        var opt: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        inet_pton(AF_INET, self.host, &addr.sin_addr)

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            DarwinOrGlibcClose(fd)
            throw SdxError.nativeStatus(code: 6, message: "bind(\(self.host):\(port)) failed with errno=\(errno)")
        }
        guard listen(fd, 16) == 0 else {
            DarwinOrGlibcClose(fd)
            throw SdxError.nativeStatus(code: 6, message: "listen() failed with errno=\(errno)")
        }

        var bound = sockaddr_in()
        var boundLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &boundLen)
            }
        }
        self.port = UInt16(bigEndian: bound.sin_port)
        self.listenFd = fd

        queue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    deinit { close() }

    public func close() {
        if stopped { return }
        stopped = true
        if listenFd >= 0 {
            shutdown(listenFd, Int32(SHUT_RDWR))
            DarwinOrGlibcClose(listenFd)
            listenFd = -1
        }
        if let dir = tempOwnedDir {
            try? FileManager.default.removeItem(at: dir)
        }
    }

    private func acceptLoop() {
        while !stopped && listenFd >= 0 {
            let client = accept(listenFd, nil, nil)
            if client < 0 {
                if stopped { break }
                continue
            }
            queue.async { [weak self] in
                self?.handleClient(client)
                DarwinOrGlibcClose(client)
            }
        }
    }

    private func handleClient(_ fd: Int32) {
        var buffer = [UInt8](repeating: 0, count: 8192)
        let n = recv(fd, &buffer, buffer.count, 0)
        guard n > 0 else { return }
        let raw = String(decoding: buffer[0..<n], as: UTF8.self)
        let lines = raw.components(separatedBy: "\r\n")
        guard let first = lines.first else { return }
        let parts = first.split(separator: " ")
        guard parts.count >= 2 else { return }
        let method = String(parts[0])
        let path = String(parts[1]).components(separatedBy: "?").first ?? "/"
        let headOnly = (method == "HEAD")

        if method != "GET" && method != "HEAD" {
            sendResponse(fd, status: "405 Method Not Allowed", mime: "text/plain", body: Data("Method Not Allowed".utf8), headOnly: headOnly)
            return
        }
        if path == "/health" {
            sendResponse(fd, status: "200 OK", mime: "application/json", body: Data("{\"status\":\"ok\"}".utf8), headOnly: headOnly)
            return
        }
        if path == "/model.sdz" {
            if let data = try? Data(contentsOf: URL(fileURLWithPath: modelPath)) {
                sendResponse(fd, status: "200 OK", mime: "application/octet-stream", body: data, headOnly: headOnly, acceptRanges: true)
            } else {
                sendResponse(fd, status: "404 Not Found", mime: "text/plain", body: Data("Not Found".utf8), headOnly: headOnly)
            }
            return
        }
        if let spec = Self.staticRoutes[path] {
            let filePath = (assetsDir as NSString).appendingPathComponent(spec.rel)
            if let data = try? Data(contentsOf: URL(fileURLWithPath: filePath)) {
                sendResponse(fd, status: "200 OK", mime: spec.mime, body: data, headOnly: headOnly)
                return
            }
        }
        sendResponse(fd, status: "404 Not Found", mime: "text/plain", body: Data("Not Found".utf8), headOnly: headOnly)
    }

    private func sendResponse(
        _ fd: Int32,
        status: String,
        mime: String,
        body: Data,
        headOnly: Bool,
        acceptRanges: Bool = false
    ) {
        var header = "HTTP/1.1 \(status)\r\n"
        header += "Content-Type: \(mime)\r\n"
        header += "Content-Length: \(body.count)\r\n"
        if acceptRanges { header += "Accept-Ranges: bytes\r\n" }
        header += "Cache-Control: no-store\r\n"
        header += "Cross-Origin-Opener-Policy: same-origin\r\n"
        header += "Cross-Origin-Embedder-Policy: require-corp\r\n"
        header += "Connection: close\r\n\r\n"
        writeAll(fd, Data(header.utf8))
        if !headOnly && !body.isEmpty {
            writeAll(fd, body)
        }
    }

    private func writeAll(_ fd: Int32, _ data: Data) {
        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var sent = 0
            while sent < rawBuf.count {
                let n = send(fd, base.advanced(by: sent), rawBuf.count - sent, 0)
                if n <= 0 { break }
                sent += n
            }
        }
    }

    private static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for b in data {
            crc ^= UInt32(b)
            for _ in 0..<8 {
                let mask = (crc & 1) == 1 ? UInt32(0xEDB8_8320) : 0
                crc = (crc >> 1) ^ mask
            }
        }
        return ~crc
    }

    private static func appendLE16(_ out: inout Data, _ v: UInt16) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
    }

    private static func appendLE32(_ out: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
    }

    private static func buildStoredZip(_ entries: [(String, Data)]) -> Data {
        var out = Data()
        var central = Data()
        for (name, data) in entries {
            let nameData = Data(name.utf8)
            let offset = UInt32(out.count)
            let crc = crc32(data)
            let len = UInt32(data.count)

            appendLE32(&out, 0x0403_4b50)
            appendLE16(&out, 20); appendLE16(&out, 0); appendLE16(&out, 0)
            appendLE16(&out, 0); appendLE16(&out, 0)
            appendLE32(&out, crc); appendLE32(&out, len); appendLE32(&out, len)
            appendLE16(&out, UInt16(nameData.count)); appendLE16(&out, 0)
            out.append(nameData)
            out.append(data)

            appendLE32(&central, 0x0201_4b50)
            appendLE16(&central, 20); appendLE16(&central, 20)
            appendLE16(&central, 0); appendLE16(&central, 0)
            appendLE16(&central, 0); appendLE16(&central, 0)
            appendLE32(&central, crc); appendLE32(&central, len); appendLE32(&central, len)
            appendLE16(&central, UInt16(nameData.count)); appendLE16(&central, 0); appendLE16(&central, 0)
            appendLE16(&central, 0); appendLE16(&central, 0); appendLE32(&central, 0)
            appendLE32(&central, offset)
            central.append(nameData)
        }
        let cdOffset = UInt32(out.count)
        let cdSize = UInt32(central.count)
        out.append(central)

        let count = UInt16(entries.count)
        appendLE32(&out, 0x0605_4b50)
        appendLE16(&out, 0); appendLE16(&out, 0)
        appendLE16(&out, count); appendLE16(&out, count)
        appendLE32(&out, cdSize); appendLE32(&out, cdOffset)
        appendLE16(&out, 0)
        return out
    }
}

private func DarwinOrGlibcClose(_ fd: Int32) {
    #if canImport(Darwin)
    _ = Darwin.close(fd)
    #elseif canImport(Glibc)
    _ = Glibc.close(fd)
    #endif
}
