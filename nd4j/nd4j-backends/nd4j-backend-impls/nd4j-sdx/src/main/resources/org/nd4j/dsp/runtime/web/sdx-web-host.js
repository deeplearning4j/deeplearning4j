// Self-contained browser host glue for sdx-web-runtime (bundled in ./pkg/).
import init, { SdxWebRunner } from './pkg/sdx_web_runtime.js';

const statusEl = document.getElementById('status');
const gpuBadge = document.getElementById('gpuBadge');
const modelUrlInput = document.getElementById('modelUrl');
const loadUrlBtn = document.getElementById('loadUrlBtn');
const fileInput = document.getElementById('sdzFile');
const runBtn = document.getElementById('runBtn');

let wasmInitialized = false;
let runner = null;
let summary = null;

function setStatus(msg) {
  statusEl.textContent = msg;
}

function log(msg) {
  statusEl.textContent += `\n${msg}`;
}

async function ensureInit() {
  const origin = window.location?.origin || 'this origin';
  const port = window.location?.port || '8081';
  if (window.isSecureContext === false) {
    gpuBadge.textContent = 'Insecure HTTP origin';
    gpuBadge.className = 'badge err';
    throw new Error(
      `WebGPU blocked by insecure HTTP origin (${origin}): browsers only expose navigator.gpu on HTTPS or http://localhost. `
      + `Run 'kompile web --https' (or 'tailscale serve https / http://127.0.0.1:${port}'), open http://localhost:${port}, `
      + `or allow ${origin} in chrome://flags/#unsafely-treat-insecure-origin-as-secure.`
    );
  }
  if (!navigator.gpu) {
    gpuBadge.textContent = 'WebGPU disabled in browser flags';
    gpuBadge.className = 'badge err';
    throw new Error(
      `Secure context OK (${origin}), but navigator.gpu is disabled in Chrome on this OS/GPU. `
      + `Check chrome://gpu and enable chrome://flags/#enable-unsafe-webgpu + chrome://flags/#enable-vulkan `
      + `(Linux / AMD APU Mesa RADV), then relaunch Chrome.`
    );
  }
  const hwAdapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }))
    || (await navigator.gpu.requestAdapter({ powerPreference: 'low-power' }))
    || (await navigator.gpu.requestAdapter());
  const adapter = hwAdapter || (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
  if (!adapter) {
    gpuBadge.textContent = 'No WebGPU adapter';
    gpuBadge.className = 'badge err';
    let renderer = '';
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      const dbg = gl && gl.getExtension('WEBGL_debug_renderer_info');
      renderer = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '').trim() : '';
    } catch { /* ignore */ }
    const rendererNote = renderer ? ` WebGL renderer: ${renderer}.` : '';
    throw new Error(
      `Secure context OK (${origin}) and navigator.gpu is exposed, but requestAdapter() returned null `
      + `(high-performance, low-power, default, and fallback all returned null).${rendererNote} `
      + `Check chrome://gpu; on Linux AMD APUs verify Mesa RADV Vulkan + chrome://flags/#enable-vulkan + #enable-unsafe-webgpu + #ignore-gpu-blocklist.`
    );
  }
  gpuBadge.textContent = hwAdapter ? 'WebGPU available' : 'WebGPU (fallback adapter)';
  gpuBadge.className = 'badge ok';
  if (!wasmInitialized) {
    await init({ module_or_path: new URL('./pkg/sdx_web_runtime_bg.wasm', import.meta.url) });
    wasmInitialized = true;
  }
}

async function loadFromBytes(bytes, label = 'model.sdz', planEntry = 'plan.bin') {
  setStatus(`Loading ${label} (${bytes.byteLength.toLocaleString()} bytes)...`);
  runBtn.disabled = true;
  await ensureInit();
  const t0 = performance.now();
  runner = await SdxWebRunner.from_sdz_bytes(bytes, planEntry);
  const t1 = performance.now();
  summary = JSON.parse(runner.plan_summary_json());
  log(`Initialized WebGPU session in ${(t1 - t0).toFixed(1)} ms`);
  log(JSON.stringify(summary, null, 2));
  runBtn.disabled = false;
  return summary;
}

async function loadFromRangeReader(totalLen, readRange, label = 'model.sdz', planEntry = 'plan.bin') {
  setStatus(`Streaming ${label} (${(totalLen / (1024 * 1024)).toFixed(1)} MB) into WebGPU...`);
  runBtn.disabled = true;
  await ensureInit();
  const t0 = performance.now();
  runner = await SdxWebRunner.from_sdz_range_reader(totalLen, readRange, planEntry, (pct, detail) => {
    setStatus(`${detail} (${pct}%)`);
  });
  const t1 = performance.now();
  summary = JSON.parse(runner.plan_summary_json());
  log(`Initialized WebGPU session in ${(t1 - t0).toFixed(1)} ms`);
  log(JSON.stringify(summary, null, 2));
  runBtn.disabled = false;
  return summary;
}

async function loadFromUrl(url, planEntry = 'plan.bin') {
  setStatus(`Probing ${url}...`);
  if (typeof SdxWebRunner.from_sdz_range_reader === 'function') {
    const head = await fetch(url, { method: 'HEAD' });
    if (head.ok) {
      const totalLen = Number(head.headers.get('content-length') || '0');
      const acceptRanges = (head.headers.get('accept-ranges') || '').toLowerCase();
      if (totalLen > 0 && (!acceptRanges || acceptRanges.includes('bytes'))) {
        const readRange = async (offset, length) => {
          const end = offset + length - 1;
          const resp = await fetch(url, { headers: { Range: `bytes=${offset}-${end}` } });
          if (resp.status !== 206 && !(resp.status === 200 && offset === 0 && length === totalLen)) {
            throw new Error(`HTTP ${resp.status} fetching range ${offset}-${end} from ${url}`);
          }
          return new Uint8Array(await resp.arrayBuffer());
        };
        return loadFromRangeReader(totalLen, readRange, url, planEntry);
      }
    }
  }
  setStatus(`Fetching ${url}...`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  return loadFromBytes(bytes, url, planEntry);
}

async function runWithSampleInputs() {
  if (!runner || !summary) {
    throw new Error('No model loaded');
  }
  for (let idx = 0; idx < summary.inputs.length; idx++) {
    const inp = summary.inputs[idx];
    const count = Math.max(1, Math.floor(inp.byteSize / 4));
    const data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = ((i % 7) - 3) * 0.5;
    if (inp.name) {
      runner.write_input_f32(inp.name, data);
    } else {
      runner.write_input_by_index_f32(idx, data);
    }
  }
  const t0 = performance.now();
  const reportJson = await runner.run();
  const t1 = performance.now();
  const report = JSON.parse(reportJson);
  log(`\nExecuted in ${(t1 - t0).toFixed(2)} ms: ${reportJson}`);
  const outputs = [];
  for (let idx = 0; idx < summary.outputs.length; idx++) {
    const out = summary.outputs[idx];
    const vals = out.name
      ? await runner.read_output_f32(out.name)
      : await runner.read_output_by_index_f32(idx);
    const arr = Array.from(vals);
    outputs.push({ index: idx, name: out.name, values: arr });
    const preview = arr.slice(0, 16).map((v) => v.toFixed(4)).join(', ');
    log(`Output[${idx}] '${out.name || ''}' (${arr.length} f32): [${preview}${arr.length > 16 ? ', ...' : ''}]`);
  }
  const result = { elapsedMs: t1 - t0, report, outputs };
  api.lastResult = result;
  return result;
}

const api = {
  ready: false,
  lastResult: null,
  lastError: null,
  readyPromise: null,
  getSummary: () => summary,
  loadFromUrl,
  loadFromBytes,
  writeInputF32: (name, values) => runner.write_input_f32(name, values instanceof Float32Array ? values : new Float32Array(values)),
  writeInputByIndexF32: (index, values) => runner.write_input_by_index_f32(index, values instanceof Float32Array ? values : new Float32Array(values)),
  writeInputBytes: (name, bytes) => runner.write_input_bytes(name, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)),
  writeInputByIndexBytes: (index, bytes) => runner.write_input_by_index_bytes(index, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)),
  run: async () => JSON.parse(await runner.run()),
  readOutputF32: async (name) => Array.from(await runner.read_output_f32(name)),
  readOutputByIndexF32: async (index) => Array.from(await runner.read_output_by_index_f32(index)),
  readOutputBytes: async (name) => Array.from(await runner.read_output_bytes(name)),
  readOutputByIndexBytes: async (index) => Array.from(await runner.read_output_by_index_bytes(index)),
  runWithSampleInputs,
};
window.__sdxWebRunner = api;

loadUrlBtn.addEventListener('click', async () => {
  const url = (modelUrlInput.value || '').trim();
  if (!url) return;
  try {
    await loadFromUrl(url);
  } catch (err) {
    api.lastError = String(err);
    log(`ERROR: ${err}`);
  }
});

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  try {
    if (typeof SdxWebRunner.from_sdz_range_reader === 'function' && file.size > 0) {
      await loadFromRangeReader(
        file.size,
        async (offset, length) => new Uint8Array(await file.slice(offset, offset + length).arrayBuffer()),
        file.name
      );
    } else {
      const bytes = new Uint8Array(await file.arrayBuffer());
      await loadFromBytes(bytes, file.name);
    }
  } catch (err) {
    api.lastError = String(err);
    log(`ERROR: ${err}`);
  }
});

runBtn.addEventListener('click', async () => {
  try {
    await runWithSampleInputs();
  } catch (err) {
    api.lastError = String(err);
    log(`EXEC ERROR: ${err}`);
  }
});

async function bootstrap() {
  const params = new URLSearchParams(window.location.search);
  const explicitModel = params.get('model');
  const planEntry = params.get('plan') || 'plan.bin';
  const autorun = params.get('autorun') === '1' || params.get('autorun') === 'true';

  try {
    await ensureInit();
  } catch (err) {
    api.lastError = String(err);
    setStatus(`ERROR: ${err}`);
    return;
  }

  const candidateUrl = explicitModel || '/model.sdz';
  modelUrlInput.value = candidateUrl;
  try {
    const probe = await fetch(candidateUrl, { method: 'HEAD' });
    if (probe.ok) {
      await loadFromUrl(candidateUrl, planEntry);
      if (autorun) {
        await runWithSampleInputs();
      }
      api.ready = true;
      return;
    }
    if (explicitModel) {
      throw new Error(`HTTP ${probe.status} probing ${explicitModel}`);
    }
    setStatus('WebGPU ready. Select a .sdz model file or enter a model URL above.');
    api.ready = true;
  } catch (err) {
    if (explicitModel) {
      api.lastError = String(err);
      setStatus(`ERROR: ${err}`);
    } else {
      setStatus('WebGPU ready. Select a .sdz model file or enter a model URL above.');
      api.ready = true;
    }
  }
}

api.readyPromise = bootstrap();
