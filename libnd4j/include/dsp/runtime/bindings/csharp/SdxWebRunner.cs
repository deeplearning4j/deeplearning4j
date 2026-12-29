using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

#nullable enable

namespace Nd4j.Dsp.Runtime
{

/// <summary>
/// Self-contained zero-dependency browser WebGPU + WebAssembly runner for SDX <c>.sdz</c> models.
/// Uses only the .NET BCL (<see cref="HttpListener"/> and <see cref="ZipArchive"/> with
/// <see cref="CompressionLevel.NoCompression"/>) plus the bundled <c>share/sdx-web/</c> assets.
/// </summary>
public sealed class SdxWebRunner : IDisposable
{
    private static readonly Dictionary<string, (string RelPath, string ContentType)> StaticRoutes =
        new(StringComparer.Ordinal)
        {
            ["/"] = ("index.html", "text/html; charset=utf-8"),
            ["/index.html"] = ("index.html", "text/html; charset=utf-8"),
            ["/sdx-web-host.js"] = ("sdx-web-host.js", "application/javascript; charset=utf-8"),
            ["/pkg/sdx_web_runtime.js"] = ("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8"),
            ["/pkg/sdx_web_runtime_bg.wasm"] = ("pkg/sdx_web_runtime_bg.wasm", "application/wasm"),
        };

    private readonly HttpListener _listener;
    private readonly Thread _worker;
    private readonly string _host;
    private readonly int _port;
    private readonly string _modelPath;
    private readonly string _assetsDir;
    private readonly string? _tempOwnedDir;
    private volatile bool _stopped;

    private SdxWebRunner(
        HttpListener listener,
        string host,
        int port,
        string modelPath,
        string assetsDir,
        string? tempOwnedDir)
    {
        _listener = listener;
        _host = host;
        _port = port;
        _modelPath = modelPath;
        _assetsDir = assetsDir;
        _tempOwnedDir = tempOwnedDir;
        _worker = new Thread(ServeLoop) { IsBackground = true, Name = "sdx-web-http" };
        _worker.Start();
    }

    public string Url => $"http://{_host}:{_port}/";
    public int Port => _port;
    public string ModelPath => _modelPath;

    /// <summary>Locate the auto-bundled <c>sdx-web</c> static assets directory.</summary>
    public static string DiscoverWebAssetsDir(string? explicitDir = null)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(explicitDir)) candidates.Add(explicitDir!);
        var envAssets = Environment.GetEnvironmentVariable("SDX_WEB_ASSETS_DIR");
        if (!string.IsNullOrWhiteSpace(envAssets)) candidates.Add(envAssets!);
        var sdkHome = Environment.GetEnvironmentVariable("SDX_RUNTIME_HOME");
        if (!string.IsNullOrWhiteSpace(sdkHome))
            candidates.Add(Path.Combine(sdkHome!, "share", "sdx-web"));

        var baseDir = AppContext.BaseDirectory;
        candidates.Add(Path.Combine(baseDir, "sdx-web"));
        candidates.Add(Path.GetFullPath(Path.Combine(baseDir, "..", "share", "sdx-web")));
        candidates.Add(Path.GetFullPath(Path.Combine(baseDir, "..", "..", "share", "sdx-web")));
        candidates.Add(Path.GetFullPath(Path.Combine(baseDir, "..", "..", "web", "www")));

        foreach (var dir in candidates)
        {
            if (File.Exists(Path.Combine(dir, "index.html")) &&
                File.Exists(Path.Combine(dir, "pkg", "sdx_web_runtime_bg.wasm")))
            {
                return Path.GetFullPath(dir);
            }
        }

        throw new DirectoryNotFoundException(
            "Bundled SDX browser WASM assets not found (set SDX_WEB_ASSETS_DIR). Tried: " +
            string.Join(", ", candidates));
    }

    /// <summary>
    /// Package a raw <c>sdxExportWebPlan</c> directory (and optional source <c>.sdz</c> with
    /// <c>.sdnb</c> weight shards) into an uncompressed (<c>STORED</c>) browser-ready <c>.sdz</c>.
    /// </summary>
    public static string PackageWebSdz(string exportDir, string outputSdz, string? sourceSdz = null)
    {
        var planPath = Path.Combine(exportDir, "plan.bin");
        if (!File.Exists(planPath))
            throw new FileNotFoundException("Export directory does not contain plan.bin", planPath);

        var parent = Path.GetDirectoryName(Path.GetFullPath(outputSdz));
        if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);

        var written = new HashSet<string>(StringComparer.Ordinal);
        using (var fs = new FileStream(outputSdz, FileMode.Create, FileAccess.ReadWrite, FileShare.None))
        using (var zout = new ZipArchive(fs, ZipArchiveMode.Create, leaveOpen: false))
        {
            if (!string.IsNullOrEmpty(sourceSdz) && File.Exists(sourceSdz))
            {
                using var zin = ZipFile.OpenRead(sourceSdz);
                foreach (var entry in zin.Entries)
                {
                    if (entry.FullName.EndsWith(".sdnb", StringComparison.Ordinal) && written.Add(entry.FullName))
                    {
                        var dst = zout.CreateEntry(entry.FullName, CompressionLevel.NoCompression);
                        using var srcStream = entry.Open();
                        using var dstStream = dst.Open();
                        srcStream.CopyTo(dstStream);
                    }
                }
            }

            foreach (var file in Directory.EnumerateFiles(exportDir, "*", SearchOption.AllDirectories))
            {
                var rel = Path.GetRelativePath(exportDir, file).Replace('\\', '/');
                if (written.Add(rel))
                {
                    var dst = zout.CreateEntry(rel, CompressionLevel.NoCompression);
                    using var srcStream = File.OpenRead(file);
                    using var dstStream = dst.Open();
                    srcStream.CopyTo(dstStream);
                }
            }

            if (written.Add("manifest.json"))
            {
                var dst = zout.CreateEntry("manifest.json", CompressionLevel.NoCompression);
                using var dstStream = dst.Open();
                var manifest = Encoding.UTF8.GetBytes("{\n  \"target\": \"web-wasm-webgpu\",\n  \"plan\": \"plan.bin\"\n}\n");
                dstStream.Write(manifest, 0, manifest.Length);
            }
        }
        return Path.GetFullPath(outputSdz);
    }

    public static SdxWebRunner Serve(
        string modelSdz,
        string host = "127.0.0.1",
        int port = 8080,
        string? assetsDir = null)
    {
        return StartInternal(modelSdz, host, port, assetsDir, null);
    }

    public static SdxWebRunner ServeExport(
        string exportDir,
        string? sourceSdz = null,
        string host = "127.0.0.1",
        int port = 8080,
        string? assetsDir = null)
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "sdx-web-runner-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        var packaged = PackageWebSdz(exportDir, Path.Combine(tempDir, "model-web.sdz"), sourceSdz);
        return StartInternal(packaged, host, port, assetsDir, tempDir);
    }

    public static SdxWebRunner ServeContext(
        SdxContext context,
        string? sourceSdz = null,
        string host = "127.0.0.1",
        int port = 8080,
        bool allowF16 = false,
        bool allowSubgroups = false,
        string? assetsDir = null)
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "sdx-web-runner-" + Guid.NewGuid().ToString("N"));
        var exportDir = Path.Combine(tempDir, "export");
        Directory.CreateDirectory(exportDir);
        context.ExportWebPlan(exportDir, allowF16, allowSubgroups);
        var packaged = PackageWebSdz(exportDir, Path.Combine(tempDir, "model-web.sdz"), sourceSdz);
        return StartInternal(packaged, host, port, assetsDir, tempDir);
    }

    private static SdxWebRunner StartInternal(
        string modelSdz,
        string host,
        int port,
        string? assetsDir,
        string? tempOwnedDir)
    {
        if (!File.Exists(modelSdz))
            throw new FileNotFoundException("Model .sdz not found", modelSdz);
        var resolvedAssets = DiscoverWebAssetsDir(assetsDir);
        var bindHost = string.IsNullOrWhiteSpace(host) ? "127.0.0.1" : host;
        var actualPort = port == 0 ? PickFreePort() : port;

        var listener = new HttpListener();
        listener.Prefixes.Add($"http://{bindHost}:{actualPort}/");
        listener.Start();
        return new SdxWebRunner(
            listener, bindHost, actualPort, Path.GetFullPath(modelSdz), resolvedAssets, tempOwnedDir);
    }

    private static int PickFreePort()
    {
        var tcp = new TcpListener(IPAddress.Loopback, 0);
        try
        {
            tcp.Start();
            return ((IPEndPoint)tcp.LocalEndpoint).Port;
        }
        finally
        {
            tcp.Stop();
        }
    }

    public bool OpenInBrowser()
    {
        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                Process.Start(new ProcessStartInfo("cmd", $"/c start \"\" \"{Url}\"") { CreateNoWindow = true });
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
                Process.Start("open", Url);
            else
                Process.Start("xdg-open", Url);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private void ServeLoop()
    {
        while (!_stopped)
        {
            HttpListenerContext ctx;
            try
            {
                ctx = _listener.GetContext();
            }
            catch
            {
                break;
            }
            ThreadPool.QueueUserWorkItem(_ => HandleRequest(ctx));
        }
    }

    private void HandleRequest(HttpListenerContext ctx)
    {
        var req = ctx.Request;
        var resp = ctx.Response;
        try
        {
            resp.Headers["Cache-Control"] = "no-store";
            resp.Headers["Cross-Origin-Opener-Policy"] = "same-origin";
            resp.Headers["Cross-Origin-Embedder-Policy"] = "require-corp";

            var method = req.HttpMethod;
            var headOnly = string.Equals(method, "HEAD", StringComparison.OrdinalIgnoreCase);
            if (!headOnly && !string.Equals(method, "GET", StringComparison.OrdinalIgnoreCase))
            {
                WriteBytes(resp, 405, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Method Not Allowed"), false);
                return;
            }

            var path = req.Url?.AbsolutePath ?? "/";
            if (path == "/health")
            {
                WriteBytes(resp, 200, "application/json", Encoding.UTF8.GetBytes("{\"status\":\"ok\"}"), headOnly);
                return;
            }
            if (path == "/model.sdz")
            {
                ServeModelWithRange(req, resp, headOnly);
                return;
            }
            if (StaticRoutes.TryGetValue(path, out var spec))
            {
                var file = Path.Combine(_assetsDir, spec.RelPath);
                if (File.Exists(file))
                {
                    WriteBytes(resp, 200, spec.ContentType, File.ReadAllBytes(file), headOnly);
                    return;
                }
            }
            WriteBytes(resp, 404, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Not Found"), headOnly);
        }
        catch
        {
            // Ignore client disconnects.
        }
        finally
        {
            try { resp.Close(); } catch { }
        }
    }

    private void ServeModelWithRange(HttpListenerRequest req, HttpListenerResponse resp, bool headOnly)
    {
        var fi = new FileInfo(_modelPath);
        var total = fi.Length;
        long start = 0;
        long end = total - 1;
        var status = 200;

        var range = req.Headers["Range"];
        if (!string.IsNullOrEmpty(range) && range!.StartsWith("bytes=", StringComparison.Ordinal))
        {
            var spec = range.Substring("bytes=".Length).Trim();
            var dash = spec.IndexOf('-');
            if (dash >= 0)
            {
                var sPart = spec.Substring(0, dash).Trim();
                var ePart = spec.Substring(dash + 1).Trim();
                var parsedStart = string.IsNullOrEmpty(sPart) ? 0L : (long.TryParse(sPart, out var s) ? s : -1L);
                var parsedEnd = string.IsNullOrEmpty(ePart) ? total - 1 : (long.TryParse(ePart, out var e) ? Math.Min(e, total - 1) : -1L);
                if (parsedStart >= 0 && parsedStart <= parsedEnd && parsedStart < total)
                {
                    start = parsedStart;
                    end = parsedEnd;
                    status = 206;
                    resp.Headers["Content-Range"] = $"bytes {start}-{end}/{total}";
                }
            }
        }

        var len = total == 0 ? 0L : (end - start + 1);
        resp.StatusCode = status;
        resp.ContentType = "application/octet-stream";
        resp.Headers["Accept-Ranges"] = "bytes";
        resp.ContentLength64 = len;
        if (headOnly || len == 0) return;

        using var fs = new FileStream(_modelPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        fs.Seek(start, SeekOrigin.Begin);
        var buf = new byte[65536];
        var remaining = len;
        while (remaining > 0)
        {
            var toRead = (int)Math.Min(buf.Length, remaining);
            var n = fs.Read(buf, 0, toRead);
            if (n <= 0) break;
            resp.OutputStream.Write(buf, 0, n);
            remaining -= n;
        }
    }

    private static void WriteBytes(
        HttpListenerResponse resp, int status, string contentType, byte[] body, bool headOnly)
    {
        resp.StatusCode = status;
        resp.ContentType = contentType;
        resp.ContentLength64 = body.Length;
        if (!headOnly) resp.OutputStream.Write(body, 0, body.Length);
    }

    public void Dispose()
    {
        if (_stopped) return;
        _stopped = true;
        try { _listener.Stop(); } catch { }
        try { _listener.Close(); } catch { }
        if (_tempOwnedDir != null && Directory.Exists(_tempOwnedDir))
        {
            try { Directory.Delete(_tempOwnedDir, recursive: true); } catch { }
        }
    }
}

}
