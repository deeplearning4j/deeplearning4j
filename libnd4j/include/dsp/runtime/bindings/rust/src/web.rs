//! Self-contained zero-dependency browser WebGPU + WebAssembly runner for SDX `.sdz` models.
//!
//! Uses only the Rust standard library (`std::net::TcpListener`, `std::fs`, `std::thread`)
//! and serves the auto-bundled `share/sdx-web/` static assets (`index.html`,
//! `sdx-web-host.js`, `pkg/sdx_web_runtime.js`, `pkg/sdx_web_runtime_bg.wasm`) plus `/model.sdz`.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Locate the bundled browser runner assets (`index.html` + `pkg/sdx_web_runtime_bg.wasm`).
pub fn discover_web_assets_dir(explicit: Option<&Path>) -> io::Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Some(p) = env::var_os("SDX_WEB_ASSETS_DIR") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(sdk) = env::var_os("SDX_RUNTIME_HOME") {
        candidates.push(PathBuf::from(sdk).join("share").join("sdx-web"));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("sdx-web"));
            candidates.push(dir.join("../share/sdx-web"));
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest.join("../../share/sdx-web"));
    candidates.push(manifest.join("../../web/www"));

    for c in &candidates {
        if c.join("index.html").is_file() && c.join("pkg").join("sdx_web_runtime_bg.wasm").is_file() {
            return Ok(c.clone());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "Bundled SDX browser WASM assets not found (set SDX_WEB_ASSETS_DIR). Tried: {:?}",
            candidates
        ),
    ))
}

/// Package a raw `sdxExportWebPlan` directory into an uncompressed (`STORED`) ZIP64-safe `.sdz`.
///
/// Note: if you also want to carry `.sdnb` shards from an existing `.sdz`, pass `source_sdz`
/// (which preserves every `STORED` `.sdnb` entry without re-compression).
pub fn package_web_sdz(
    export_dir: impl AsRef<Path>,
    output_sdz: impl AsRef<Path>,
) -> io::Result<PathBuf> {
    let export_dir = export_dir.as_ref();
    let output_sdz = output_sdz.as_ref();
    if !export_dir.join("plan.bin").is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Export directory does not contain plan.bin: {}", export_dir.display()),
        ));
    }
    if let Some(parent) = output_sdz.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    collect_files_recursive(export_dir, export_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    if !files.iter().any(|(name, _)| name == "manifest.json") {
        files.push((
            "manifest.json".to_string(),
            b"{\n  \"target\": \"web-wasm-webgpu\",\n  \"plan\": \"plan.bin\"\n}\n".to_vec(),
        ));
    }

    let bytes = build_stored_zip(&files);
    fs::write(output_sdz, bytes)?;
    Ok(output_sdz.to_path_buf())
}

/// Running self-contained browser WebGPU server handle.
pub struct SdxWebRunner {
    addr: SocketAddr,
    model_path: PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    temp_owned_dir: Option<PathBuf>,
}

impl SdxWebRunner {
    /// Start serving `model_sdz` on `host:port` (pass `port = 0` for an ephemeral port).
    pub fn serve(
        model_sdz: impl AsRef<Path>,
        host: &str,
        port: u16,
        assets_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let model_path = model_sdz.as_ref().to_path_buf();
        if !model_path.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Model .sdz not found: {}", model_path.display()),
            ));
        }
        let resolved_assets = discover_web_assets_dir(assets_dir)?;
        let bind_host = if host.is_empty() { "127.0.0.1" } else { host };
        let listener = TcpListener::bind((bind_host, port))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(false)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let model_bg = Arc::new(model_path.clone());
        let assets_bg = Arc::new(resolved_assets);

        let handle = thread::Builder::new()
            .name("sdx-web-http".to_string())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(stream) = incoming {
                        let m = Arc::clone(&model_bg);
                        let a = Arc::clone(&assets_bg);
                        thread::spawn(move || {
                            let _ = handle_client(stream, &m, &a);
                        });
                    }
                }
            })?;

        Ok(Self {
            addr,
            model_path,
            stop,
            handle: Some(handle),
            temp_owned_dir: None,
        })
    }

    /// Package a raw `sdxExportWebPlan` directory and start serving it immediately.
    pub fn serve_export(
        export_dir: impl AsRef<Path>,
        host: &str,
        port: u16,
        assets_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let tmp = env::temp_dir().join(format!(
            "sdx-web-runner-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&tmp)?;
        let packaged = package_web_sdz(export_dir, tmp.join("model-web.sdz"))?;
        let mut runner = Self::serve(packaged, host, port, assets_dir)?;
        runner.temp_owned_dir = Some(tmp);
        Ok(runner)
    }

    pub fn url(&self) -> String {
        format!("http://{}/", self.addr)
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn open_in_browser(&self) -> io::Result<()> {
        let url = self.url();
        #[cfg(target_os = "macos")]
        {
            Command::new("open").arg(&url).spawn()?;
        }
        #[cfg(target_os = "windows")]
        {
            Command::new("cmd").args(["/C", "start", "", &url]).spawn()?;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            Command::new("xdg-open").arg(&url).spawn()?;
        }
        Ok(())
    }

    pub fn close(mut self) {
        self.shutdown_internal();
    }

    fn shutdown_internal(&mut self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            let _ = TcpStream::connect(self.addr);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
            if let Some(dir) = self.temp_owned_dir.take() {
                let _ = fs::remove_dir_all(dir);
            }
        }
    }
}

impl Drop for SdxWebRunner {
    fn drop(&mut self) {
        self.shutdown_internal();
    }
}

fn handle_client(mut stream: TcpStream, model_path: &Path, assets_dir: &Path) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/");

    let mut range_hdr: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("range") {
                range_hdr = Some(v.trim().to_string());
            }
        }
    }

    if method != "GET" && method != "HEAD" {
        return write_bytes(&mut stream, "405 Method Not Allowed", "text/plain", b"Method Not Allowed", method == "HEAD");
    }
    let head_only = method == "HEAD";
    if path == "/health" {
        return write_bytes(&mut stream, "200 OK", "application/json", br#"{"status":"ok"}"#, head_only);
    }
    if path == "/model.sdz" {
        return serve_file_range(&mut stream, model_path, range_hdr.as_deref(), head_only);
    }
    let mapped = match path {
        "/" | "/index.html" => Some(("index.html", "text/html; charset=utf-8")),
        "/sdx-web-host.js" => Some(("sdx-web-host.js", "application/javascript; charset=utf-8")),
        "/pkg/sdx_web_runtime.js" => Some(("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8")),
        "/pkg/sdx_web_runtime_bg.wasm" => Some(("pkg/sdx_web_runtime_bg.wasm", "application/wasm")),
        _ => None,
    };
    if let Some((rel, mime)) = mapped {
        let file = assets_dir.join(rel);
        if file.is_file() {
            let bytes = fs::read(&file)?;
            return write_bytes(&mut stream, "200 OK", mime, &bytes, head_only);
        }
    }
    write_bytes(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Not Found", head_only)
}

fn write_bytes(
    stream: &mut TcpStream,
    status: &str,
    mime: &str,
    body: &[u8],
    head_only: bool,
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {mime}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn serve_file_range(
    stream: &mut TcpStream,
    path: &Path,
    range_hdr: Option<&str>,
    head_only: bool,
) -> io::Result<()> {
    let mut file = File::open(path)?;
    let total = file.metadata()?.len();
    if let Some(hdr) = range_hdr {
        if let Some(spec) = hdr.strip_prefix("bytes=") {
            if let Some((s_str, e_str)) = spec.split_once('-') {
                let start = s_str.trim().parse::<u64>().unwrap_or(0);
                let end = if e_str.trim().is_empty() {
                    total.saturating_sub(1)
                } else {
                    e_str.trim().parse::<u64>().unwrap_or(total.saturating_sub(1)).min(total.saturating_sub(1))
                };
                if start <= end && start < total {
                    let len = end - start + 1;
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         Content-Type: application/octet-stream\r\n\
                         Content-Length: {len}\r\n\
                         Content-Range: bytes {start}-{end}/{total}\r\n\
                         Accept-Ranges: bytes\r\n\
                         Cache-Control: no-store\r\n\
                         Cross-Origin-Opener-Policy: same-origin\r\n\
                         Cross-Origin-Embedder-Policy: require-corp\r\n\
                         Connection: close\r\n\r\n"
                    );
                    stream.write_all(header.as_bytes())?;
                    if !head_only {
                        file.seek(SeekFrom::Start(start))?;
                        let mut limited = file.take(len);
                        io::copy(&mut limited, stream)?;
                    }
                    return stream.flush();
                }
            }
        }
    }
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/octet-stream\r\n\
         Content-Length: {total}\r\n\
         Accept-Ranges: bytes\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        io::copy(&mut file, stream)?;
    }
    stream.flush()
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, Vec<u8>)>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, fs::read(&path)?));
        }
    }
    Ok(())
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let offset = buf.len() as u32;
        let crc = crc32_ieee(data);
        let len = data.len() as u32;

        // Local file header (method 0 = STORED)
        buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = buf.len() as u32;
    let cd_size = central.len() as u32;
    buf.extend_from_slice(&central);

    let count = entries.len() as u16;
    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}
