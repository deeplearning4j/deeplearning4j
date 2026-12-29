/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let assets = [
        ("/", "text/html; charset=utf-8", "www/index.html"),
        ("/index.html", "text/html; charset=utf-8", "www/index.html"),
        ("/sdx-web-host.js", "application/javascript; charset=utf-8", "www/sdx-web-host.js"),
        (
            "/pkg/sdx_web_runtime.js",
            "application/javascript; charset=utf-8",
            "www/pkg/sdx_web_runtime.js",
        ),
        (
            "/pkg/sdx_web_runtime_bg.wasm",
            "application/wasm",
            "www/pkg/sdx_web_runtime_bg.wasm",
        ),
    ];

    println!("cargo:rerun-if-changed=www");
    println!("cargo:rerun-if-changed=www/pkg");
    let mut code = String::from("pub const EMBEDDED_WEB_ASSETS: &[(&str, &str, &[u8])] = &[\n");
    for (route, mime, rel_path) in assets {
        let abs = manifest_dir.join(rel_path);
        println!("cargo:rerun-if-changed={}", abs.display());
        if abs.is_file() {
            let escaped = abs.display().to_string().replace('\\', "\\\\");
            code.push_str(&format!(
                "    ({route:?}, {mime:?}, include_bytes!(\"{escaped}\")),\n"
            ));
        }
    }
    code.push_str("];\n");

    fs::write(out_dir.join("embedded_web_assets.rs"), code).unwrap();
}
