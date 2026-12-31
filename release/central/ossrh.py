#!/usr/bin/env python3
"""Explicit OSSRH compatibility staging and Central Publisher Portal status/transfer.

See OPEN-STAGING.md for API sources and the bootstrap/upload operator contract.
"""
import argparse
import base64
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

try:
    from .helper_split import split_repository_by_helpers
    from .repository import sign_repository, resolve_maven_command
    from .verify_java_snapshots import inventory
except ImportError:  # direct Actions invocation
    from helper_split import split_repository_by_helpers
    from repository import sign_repository, resolve_maven_command
    from verify_java_snapshots import inventory

ENDPOINT = "https://ossrh-staging-api.central.sonatype.com"
PORTAL_ENDPOINT = "https://central.sonatype.com/api/v1/publisher"
PORTAL_DEPLOYMENTS_URL = "https://central.sonatype.com/publishing/deployments"
MAVEN_CENTRAL_REPO_URL = "https://repo1.maven.org/maven2"
PLUGIN = "org.sonatype.plugins:nexus-staging-maven-plugin:1.7.0"
NATIVE_OWNED_ARTIFACTS = frozenset({
    "libtokenizers",
    "tokenizers-native-preset",
    "tokenizers-native",
    "nd4j-native",
    "nd4j-native-preset",
    "nd4j-sdx",
    "nd4j-vulkan",
    "nd4j-tpu",
    "nd4j-hexagon",
    "nd4j-cuda-12.6",
    "nd4j-cuda-12.6-preset",
    "nd4j-cuda-12.9",
    "nd4j-cuda-12.9-preset",
    "nd4j-cuda-13.1",
    "nd4j-cuda-13.1-preset",
    "nd4j-cuda-13.5",
    "nd4j-cuda-13.5-preset",
    "nd4j-zluda-12.9",
    "sdx-aot",
})


def identifier(value):
    # Treat service-issued IDs as opaque, not legacy hex profile IDs. Disallow
    # URL/control characters and Maven's comma-separated multi-repository form.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value or ""):
        raise ValueError("An explicit single staging profile/repository ID is required")
    return value


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Staging API redirect refused")


def _credentials_b64():
    username = os.environ.get("CENTRAL_SONATYPE_TOKEN_USERNAME", "")
    password = os.environ.get("CENTRAL_SONATYPE_TOKEN_PASSWORD", "")
    if not username or not password:
        raise ValueError("Both Central Portal token secrets are required")
    return base64.b64encode(f"{username}:{password}".encode()).decode()


def _redact_secrets(obj):
    secrets = [
        value for value in (
            os.environ.get("CENTRAL_SONATYPE_TOKEN_USERNAME", ""),
            os.environ.get("CENTRAL_SONATYPE_TOKEN_PASSWORD", ""),
        )
        if value
    ]
    if not secrets:
        return obj
    if isinstance(obj, str):
        for secret in secrets:
            obj = obj.replace(secret, "<redacted>")
        return obj
    if isinstance(obj, list):
        return [_redact_secrets(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_secrets(v) for k, v in obj.items()}
    return obj


def request(path, payload=None, timeout=60):
    auth = _credentials_b64()
    req = Request(ENDPOINT + "/service/local/staging/" + path,
                  data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Authorization": "Basic " + auth, "Accept": "application/json",
                           "Content-Type": "application/json"})
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace").strip()
        if not body:
            return {"status": getattr(response, "status", 200)}
        return json.loads(body)


def manual_request(path, method="GET", query=None, timeout=60):
    auth = _credentials_b64()
    url = ENDPOINT + "/manual/" + path
    if query:
        url = url + "?" + urlencode(query)
    req = Request(url, data=b"" if method == "POST" else None, method=method,
                  headers={"Authorization": "Bearer " + auth, "Accept": "application/json"})
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace").strip()
        if not body:
            return {"status": getattr(response, "status", 200)}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"status": getattr(response, "status", 200), "body": body}


def search_repositories(profile, state=None):
    query = {"ip": "any", "profile_id": identifier(profile)}
    if state:
        query["state"] = state
    data = manual_request("search/repositories", method="GET", query=query)
    if not isinstance(data, dict) or not isinstance(data.get("repositories"), list):
        raise ValueError("Invalid manual search response")
    return data


def resolve_manual_key(profile, repository_id, explicit_key=""):
    identifier(profile)
    identifier(repository_id)
    rows = search_repositories(profile, state="open")["repositories"]
    if explicit_key:
        matches = [row for row in rows if row.get("key") == explicit_key]
    else:
        suffix = repository_id.split("--", 1)[1] if "--" in repository_id else ""
        matches = [
            row for row in rows
            if row.get("key") == repository_id
            or str(row.get("key", "")).endswith("/" + repository_id)
            or (len(suffix) >= 16 and suffix in str(row.get("key", "")))
        ]
    if len(matches) != 1:
        keys = [row.get("key") for row in rows]
        raise ValueError(
            f"Expected exactly 1 open manual repository key for {repository_id}; "
            f"matched {len(matches)} out of open keys={keys}"
        )
    key = matches[0].get("key", "")
    if not key:
        raise ValueError("Matched manual repository entry has an empty key")
    return key


def _progress(stage, message):
    print(f"[ossrh:{stage}] {message}", flush=True)


def _write_summary(summary_path, markdown):
    if not summary_path:
        return
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(markdown.rstrip() + "\n\n")


def portal_request(path, method="POST", query=None, timeout=60):
    auth = _credentials_b64()
    url = PORTAL_ENDPOINT + "/" + path
    if query:
        url = url + "?" + urlencode(query)
    req = Request(url, data=b"" if method == "POST" else None, method=method,
                  headers={"Authorization": "Bearer " + auth, "Accept": "application/json"})
    with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace").strip()
        if not body:
            return {"status": getattr(response, "status", 200)}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"status": getattr(response, "status", 200), "body": body}


def portal_deployment_status(deployment_id, timeout=60):
    if not deployment_id:
        raise ValueError("A non-empty Central Portal deployment ID is required")
    return portal_request("status", method="POST", query={"id": deployment_id}, timeout=timeout)


def portal_publish_deployment(deployment_id, timeout=60):
    """Trigger publishing of an already-VALIDATED Central Portal deployment."""
    if not deployment_id:
        raise ValueError("A non-empty Central Portal deployment ID is required")
    return portal_request(f"deployment/{quote(deployment_id, safe='')}", method="POST", timeout=timeout)


def publish_validated_deployments(deployment_ids, output, *, wait_seconds=0, poll_interval=10, summary_path=None):
    """Publish one or more explicitly named VALIDATED Central Portal deployments.

    Never auto-publishes unvalidated or failed deployments: each ID is checked via
    POST /api/v1/publisher/status first. Already-PUBLISHING/PUBLISHED IDs are skipped
    idempotently; VALIDATED IDs are published via POST /api/v1/publisher/deployment/{id}.
    """
    if isinstance(deployment_ids, str):
        ids = [item.strip() for item in deployment_ids.split(",") if item.strip()]
    else:
        ids = [str(item).strip() for item in (deployment_ids or []) if str(item).strip()]
    if not ids:
        raise ValueError("publish-validated requires at least one explicit Central Portal deployment ID")

    started = time.monotonic()
    results = []
    triggered = []
    refused = []
    errors = []

    for index, dep_id in enumerate(ids, 1):
        _progress("publish-validated", f"[{index}/{len(ids)}] Checking status of deployment {dep_id}...")
        try:
            pre = portal_deployment_status(dep_id)
        except HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            entry = {"deploymentId": dep_id, "action": "error", "httpError": exc.code, "body": err_body}
            results.append(entry)
            errors.append(entry)
            continue

        pre_state = pre.get("deploymentState")
        if pre_state in ("PUBLISHED", "PUBLISHING"):
            _progress("publish-validated", f"  -> Skipping {dep_id}: already {pre_state}")
            results.append({
                "deploymentId": dep_id,
                "action": "skipped",
                "preState": pre_state,
                "postState": pre_state,
            })
            continue
        if pre_state != "VALIDATED":
            _progress("publish-validated", f"  -> Refusing {dep_id}: state is {pre_state} (expected VALIDATED)")
            entry = {
                "deploymentId": dep_id,
                "action": "refused",
                "preState": pre_state,
                "postState": pre_state,
            }
            results.append(entry)
            refused.append(entry)
            continue

        _progress("publish-validated", f"  -> Publishing VALIDATED deployment {dep_id}...")
        try:
            resp = portal_publish_deployment(dep_id)
            post_state = "PUBLISHING"
            try:
                post = portal_deployment_status(dep_id)
                post_state = post.get("deploymentState") or post_state
            except HTTPError:
                pass
            entry = {
                "deploymentId": dep_id,
                "action": "published",
                "preState": pre_state,
                "postState": post_state,
                "publishResponse": resp,
            }
            results.append(entry)
            triggered.append(entry)
            _progress("publish-validated", f"  -> Triggered publish for {dep_id} (state={post_state})")
        except HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            entry = {
                "deploymentId": dep_id,
                "action": "error",
                "preState": pre_state,
                "httpError": exc.code,
                "body": err_body,
            }
            results.append(entry)
            errors.append(entry)
            _progress("publish-validated", f"  -> HTTP {exc.code} publishing {dep_id}: {err_body}")

    if wait_seconds > 0 and triggered:
        deadline = time.monotonic() + wait_seconds
        pending = [entry for entry in triggered if entry.get("postState") not in ("PUBLISHED", "FAILED")]
        while pending and time.monotonic() < deadline:
            time.sleep(min(poll_interval, max(1, int(deadline - time.monotonic()))))
            still_pending = []
            for entry in pending:
                dep_id = entry["deploymentId"]
                try:
                    post = portal_deployment_status(dep_id)
                    state = post.get("deploymentState") or entry.get("postState")
                    if state != entry.get("postState"):
                        _progress("publish-validated", f"  +{int(time.monotonic() - started)}s {dep_id} -> {state}")
                    entry["postState"] = state
                except HTTPError:
                    pass
                if entry.get("postState") not in ("PUBLISHED", "FAILED"):
                    still_pending.append(entry)
            pending = still_pending

    data = _redact_secrets({
        "portalEndpoint": PORTAL_ENDPOINT,
        "action": "publish-validated",
        "elapsedSeconds": int(time.monotonic() - started),
        "requestedCount": len(ids),
        "publishedCount": len(triggered),
        "skippedCount": sum(1 for item in results if item.get("action") == "skipped"),
        "refusedCount": len(refused),
        "errorCount": len(errors),
        "deployments": results,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)

    summary_lines = [
        "## Central Portal Publish Validated Deployments",
        f"- **Requested:** {len(ids)} | **Triggered:** {len(triggered)} | **Skipped (already publishing/published):** {data['skippedCount']} | **Refused:** {len(refused)} | **Errors:** {len(errors)}",
        "",
        "| Deployment ID | Action | Pre-State | Post-State |",
        "|---|---|---|---|",
    ]
    for item in results:
        summary_lines.append(
            f"| `{item['deploymentId']}` | `{item.get('action', '-')}` | `{item.get('preState', '-')}` | `{item.get('postState', '-')}` |"
        )
    _write_summary(summary_path, "\n".join(summary_lines) + "\n")

    if refused or errors:
        raise RuntimeError(
            f"publish-validated finished with {len(refused)} refused and {len(errors)} error(s)"
        )
    return data


def _parse_maven_purl(purl):
    # pkg:maven/org.eclipse.deeplearning4j/nd4j-api@1.0.0-rewrite-alpha
    match = re.fullmatch(r"pkg:maven/([^/]+)/([^@]+)@(.+)", purl or "")
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3)


def check_maven_central_purls(purls, sample_limit=12, timeout=15):
    """Probe repo1.maven.org for POMs of key published coordinates (read-only HEAD)."""
    parsed = []
    for purl in purls or []:
        coord = _parse_maven_purl(purl)
        if coord:
            parsed.append(coord)
    if not parsed:
        return {"checked": 0, "live": 0, "pending": 0, "samples": []}
    priority = [
        "deeplearning4j", "nd4j-api", "nd4j-native", "nd4j-vulkan",
        "nd4j-cuda-12.6", "nd4j-cuda-12.9", "nd4j-cuda-13.1", "nd4j-cuda-13.5",
        "nd4j-zluda-12.9", "tokenizers-native", "nd4j-sdx", "sdx-aot",
    ]
    by_artifact = {coord[1]: coord for coord in parsed}
    chosen = [by_artifact[name] for name in priority if name in by_artifact]
    seen = {coord[1] for coord in chosen}
    for coord in parsed:
        if len(chosen) >= sample_limit:
            break
        if coord[1] not in seen:
            chosen.append(coord)
            seen.add(coord[1])
    samples = []
    live = 0
    opener = build_opener()
    for group_id, artifact_id, version in chosen[:sample_limit]:
        group_path = group_id.replace(".", "/")
        pom_url = f"{MAVEN_CENTRAL_REPO_URL}/{group_path}/{artifact_id}/{version}/{artifact_id}-{version}.pom"
        code = 0
        try:
            with opener.open(Request(pom_url, method="HEAD"), timeout=timeout) as resp:
                code = getattr(resp, "status", 200)
        except HTTPError as exc:
            code = exc.code
        except (URLError, TimeoutError, OSError):
            code = 0
        if code == 200:
            live += 1
        samples.append({"coordinate": f"{group_id}:{artifact_id}:{version}", "httpStatus": code, "live": code == 200})
    return {"checked": len(samples), "live": live, "pending": len(samples) - live, "samples": samples}


def _classify_purls(purls):
    java_mods = []
    native_mods = []
    other = []
    for purl in purls or []:
        coord = _parse_maven_purl(purl)
        if not coord:
            other.append(purl)
            continue
        artifact_id = coord[1]
        if artifact_id in NATIVE_OWNED_ARTIFACTS or artifact_id.startswith(("nd4j-cuda-", "nd4j-zluda-")):
            native_mods.append(f"{artifact_id}@{coord[2]}")
        else:
            java_mods.append(f"{artifact_id}@{coord[2]}")
    return {"javaModules": sorted(java_mods), "nativeModules": sorted(native_mods), "other": sorted(other)}


def _is_post_publish_archived_info(portal):
    if not isinstance(portal, dict):
        return False
    if portal.get("deploymentState") != "PUBLISHED":
        return False
    errors = portal.get("errors")
    return errors == {"common": ["Deployment components info not found"]}


def _head_url(url, timeout=15):
    opener = build_opener()
    try:
        with opener.open(Request(url, method="HEAD"), timeout=timeout) as resp:
            length_hdr = resp.headers.get("Content-Length") if resp.headers else None
            return getattr(resp, "status", 200), (int(length_hdr) if length_hdr and length_hdr.isdigit() else None)
    except HTTPError as exc:
        return exc.code, None
    except (URLError, TimeoutError, OSError):
        return 0, None


RELEASE_PROGRESS_PROBES = (
    ("Core Java & Parents", "deeplearning4j", "pom", None),
    ("Core Java & Parents", "nd4j-api", "jar", None),
    ("Core Java & Parents", "deeplearning4j-core", "jar", None),
    ("Core Java & Parents", "samediff-llm", "jar", None),
    ("Core Java & Parents", "samediff-vlm", "jar", None),
    ("Tokenizers (native)", "libtokenizers", "jar", "linux-x86_64"),
    ("Tokenizers (native)", "tokenizers-native", "jar", "linux-x86_64"),
    ("CPU Native", "nd4j-native", "jar", "linux-x86_64"),
    ("CPU Native", "nd4j-native", "jar", "windows-x86_64"),
    ("CPU Native", "nd4j-native", "jar", "macosx-arm64"),
    ("Vulkan", "nd4j-vulkan", "jar", "linux-x86_64"),
    ("TPU", "nd4j-tpu", "jar", "linux-x86_64"),
    ("Hexagon", "nd4j-hexagon", "jar", "linux-x86_64"),
    ("Mobile SDX", "nd4j-sdx", "aar", "android-arm64-vulkan"),
    ("Mobile SDX", "sdx-aot", "pom", None),
    ("CUDA 12.6", "nd4j-cuda-12.6", "jar", "linux-x86_64"),
    ("CUDA 12.6", "nd4j-cuda-12.6", "jar", "windows-x86_64"),
    ("CUDA 12.9", "nd4j-cuda-12.9", "jar", "linux-x86_64"),
    ("CUDA 12.9", "nd4j-cuda-12.9", "jar", "windows-x86_64"),
    ("CUDA 13.1", "nd4j-cuda-13.1", "jar", "linux-x86_64"),
    ("CUDA 13.1", "nd4j-cuda-13.1", "jar", "windows-x86_64"),
    ("CUDA 13.5", "nd4j-cuda-13.5", "jar", "windows-arm64"),
    ("ZLUDA ROCm", "nd4j-zluda-12.9", "jar", "linux-x86_64-rocm-7.2.4"),
)


def check_release_version_on_central(version, group_id="org.eclipse.deeplearning4j", timeout=15):
    """Probe repo1.maven.org for live availability & native payload sizes for a release version."""
    group_path = group_id.replace(".", "/")
    rows = []
    live_count = 0
    stub_count = 0
    for lane, artifact_id, ext, classifier in RELEASE_PROGRESS_PROBES:
        suffix = f"-{classifier}.{ext}" if classifier else f".{ext}"
        filename = f"{artifact_id}-{version}{suffix}"
        url = f"{MAVEN_CENTRAL_REPO_URL}/{group_path}/{artifact_id}/{version}/{filename}"
        code, content_length = _head_url(url, timeout=timeout)
        is_live = code == 200
        # Classified native JARs smaller than 64 KB indicate a stub built with native compile skipped.
        is_stub = bool(is_live and classifier and content_length is not None and content_length < 65536)
        if is_live and not is_stub:
            live_count += 1
        elif is_stub:
            stub_count += 1
        rows.append({
            "lane": lane,
            "artifactId": artifact_id,
            "classifier": classifier or "(main)",
            "httpStatus": code,
            "bytes": content_length,
            "live": is_live,
            "stubWarning": is_stub,
        })
    return {
        "version": version,
        "total": len(rows),
        "live": live_count,
        "stub": stub_count,
        "missing": len(rows) - live_count - stub_count,
        "rows": rows,
    }


def _progress_bar(done, total, width=20):
    if total <= 0:
        return "[" + "-" * width + "] 0%"
    filled = int(round((done / total) * width))
    pct = int(round((done / total) * 100))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {pct}% ({done}/{total})"


def render_status_markdown(report):
    lines = [
        f"## Sonatype Central Release Status (`{report['stagingProfileId']}`)",
        "",
        f"Portal UI: {PORTAL_DEPLOYMENTS_URL}",
        "",
        "| Staging Repo ID | OSSRH State | Transitioning | Portal Deployment ID | Portal State | Components | Central (`repo1`) | Warnings / Errors |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in report.get("repositories", []):
        portal = entry.get("portal") or {}
        purls = portal.get("purls") or []
        central = entry.get("mavenCentral") or {}
        archived = _is_post_publish_archived_info(portal)
        central_text = (
            f"{central.get('live', 0)}/{central.get('checked', 0)} live"
            if central.get("checked")
            else ("published (see matrix below)" if archived else "-")
        )
        errors = {} if archived else (portal.get("errors") or {})
        warnings = entry.get("warnings") or []
        issues = []
        if warnings:
            issues.append(f"{len(warnings)} warning(s)")
        if errors:
            issues.append(f"{len(errors)} validation error(s)")
        if entry.get("portalError"):
            issues.append(str(entry["portalError"]))
        comp_text = str(len(purls)) if purls else ("archived (published)" if archived else "-")
        lines.append(
            f"| `{entry.get('repositoryId', '-')}` | `{entry.get('state', '-')}` | "
            f"`{entry.get('transitioning', '-')}` | `{entry.get('portalDeploymentId') or '-'}` | "
            f"`{portal.get('deploymentState') or '-'}` | {comp_text} | "
            f"{central_text} | {', '.join(issues) if issues else 'none'} |"
        )
    for entry in report.get("repositories", []):
        portal = entry.get("portal") or {}
        dep_id = entry.get("portalDeploymentId")
        if not dep_id or not portal:
            continue
        archived = _is_post_publish_archived_info(portal)
        breakdown = entry.get("componentBreakdown") or {}
        java_mods = breakdown.get("javaModules") or []
        native_mods = breakdown.get("nativeModules") or []
        lines.extend([
            "",
            f"### Portal Deployment `{dep_id}` (`{portal.get('deploymentState', 'UNKNOWN')}`)",
            f"- **Deployment name:** `{portal.get('deploymentName', '-')}`",
        ])
        if archived:
            lines.append("- **Status note:** Published to Maven Central (Sonatype archives per-deployment `purls` after publish; see live `repo1.maven.org` matrix below).")
        else:
            lines.append(f"- **Components:** {len(java_mods)} pure-Java/parent modules, {len(native_mods)} native-owned modules")
            if native_mods:
                lines.append(f"- **Native-owned modules present:** {', '.join(f'`{m}`' for m in native_mods)}")
            if portal.get("errors"):
                lines.append(f"- **Validation errors:** `{json.dumps(portal['errors'])[:1000]}`")
    release_matrix = report.get("releaseCentralMatrix")
    if release_matrix:
        bar = _progress_bar(release_matrix["live"], release_matrix["total"])
        lines.extend([
            "",
            f"### Live Maven Central (`repo1.maven.org`) Progress — `{release_matrix['version']}`",
            f"**Progress:** `{bar}` — {release_matrix['live']} live, {release_matrix['stub']} stub warning(s), {release_matrix['missing']} missing",
            "",
            "| Lane | ArtifactId | Classifier | Status | Size |",
            "|---|---|---|---|---|",
        ])
        for row in release_matrix.get("rows", []):
            if row["stubWarning"]:
                state_str = "STUB (<64KB!)"
            elif row["live"]:
                state_str = "LIVE"
            else:
                state_str = f"MISSING ({row['httpStatus']})"
            size_str = f"{row['bytes'] / (1024 * 1024):.2f} MB" if row["bytes"] is not None else "-"
            lines.append(f"| {row['lane']} | `{row['artifactId']}` | `{row['classifier']}` | {state_str} | {size_str} |")
    return "\n".join(lines) + "\n"


def status_report(profile, output, *, deployment_id="", release_version="", check_central=True, summary_path=None):
    identifier(profile)
    _progress("status", f"[1/3] Querying OSSRH staging repositories for profile '{profile}'...")
    manual_rows = search_repositories(profile).get("repositories", [])
    profile_by_id = {}
    try:
        for row in request("profile_repositories/" + profile).get("data", []):
            if row.get("repositoryId"):
                profile_by_id[row["repositoryId"]] = row
    except HTTPError as exc:
        _progress("status", f"Warning: profile_repositories lookup returned HTTP {exc.code}; continuing with manual search")

    entries = []
    seen_deployments = set()
    for row in manual_rows:
        key = str(row.get("key", ""))
        repo_id = key.rsplit("/", 1)[-1] if "/" in key else key
        prof = profile_by_id.get(repo_id, {})
        dep_id = row.get("portal_deployment_id")
        entry = {
            "repositoryId": repo_id,
            "repositoryKey": key,
            "state": row.get("state"),
            "transitioning": prof.get("transitioning"),
            "description": row.get("description"),
            "portalDeploymentId": dep_id,
            "warnings": row.get("warnings") or [],
        }
        if dep_id:
            seen_deployments.add(dep_id)
            _progress("status", f"[2/3] Querying Central Portal status for deployment '{dep_id}' ({repo_id})...")
            try:
                portal = portal_deployment_status(dep_id)
                entry["portal"] = portal
                purls = portal.get("purls") or []
                entry["componentCount"] = len(purls)
                entry["componentBreakdown"] = _classify_purls(purls)
                if check_central and portal.get("deploymentState") in ("PUBLISHING", "PUBLISHED") and purls:
                    _progress("status", f"[3/3] Probing repo1.maven.org live sync for {dep_id}...")
                    entry["mavenCentral"] = check_maven_central_purls(purls)
            except HTTPError as exc:
                entry["portalError"] = f"HTTP {exc.code}"
        entries.append(entry)

    if deployment_id and deployment_id not in seen_deployments:
        _progress("status", f"[2/3] Querying Central Portal status for explicit deployment '{deployment_id}'...")
        entry = {"repositoryId": "(explicit)", "state": "-", "portalDeploymentId": deployment_id, "warnings": []}
        try:
            portal = portal_deployment_status(deployment_id)
            entry["portal"] = portal
            purls = portal.get("purls") or []
            entry["componentCount"] = len(purls)
            entry["componentBreakdown"] = _classify_purls(purls)
            if check_central and portal.get("deploymentState") in ("PUBLISHING", "PUBLISHED") and purls:
                _progress("status", f"[3/3] Probing repo1.maven.org live sync for {deployment_id}...")
                entry["mavenCentral"] = check_maven_central_purls(purls)
        except HTTPError as exc:
            entry["portalError"] = f"HTTP {exc.code}"
        entries.append(entry)

    release_matrix = None
    if check_central and release_version:
        _progress("status", f"[3/3] Probing repo1.maven.org live release matrix for '{release_version}'...")
        release_matrix = check_release_version_on_central(release_version)

    report = _redact_secrets({
        "endpoint": ENDPOINT,
        "portalEndpoint": PORTAL_ENDPOINT,
        "stagingProfileId": profile,
        "repositories": entries,
        **({"releaseCentralMatrix": release_matrix} if release_matrix else {}),
    })
    markdown = render_status_markdown(report)
    print(markdown, flush=True)
    _write_summary(summary_path, markdown)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def summarize_repository(repository):
    root = Path(repository)
    files = [path for path in root.rglob("*") if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in files)
    artifacts = {}
    for path in files:
        if path.suffix in (".asc", ".md5", ".sha1", ".sha256", ".sha512"):
            continue
        rel = path.relative_to(root).parts
        if len(rel) < 3:
            continue
        artifact_id = rel[-3]
        version = rel[-2]
        prefix = f"{artifact_id}-{version}"
        entry = artifacts.setdefault(artifact_id, {"version": version, "classifiers": set(), "files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += path.stat().st_size
        name = path.name
        if name.startswith(prefix + "-") and not name.endswith(("-sources.jar", "-javadoc.jar")):
            classifier = name[len(prefix) + 1:].rsplit(".", 1)[0]
            entry["classifiers"].add(classifier)
    return {
        "fileCount": len(files),
        "totalBytes": total_bytes,
        "totalMB": round(total_bytes / (1024 * 1024), 2),
        "artifactCount": len(artifacts),
        "artifacts": {
            aid: {
                "version": info["version"],
                "files": info["files"],
                "mb": round(info["bytes"] / (1024 * 1024), 2),
                "classifiers": sorted(info["classifiers"]),
            }
            for aid, info in sorted(artifacts.items())
        },
    }


def _poll_portal_validation(deployment_id, wait_seconds):
    started = time.monotonic()
    deadline = started + max(0, wait_seconds)
    last_state = None
    status = None
    while True:
        status = portal_deployment_status(deployment_id)
        state = status.get("deploymentState")
        elapsed = int(time.monotonic() - started)
        if state != last_state:
            count = len(status.get("purls") or [])
            _progress("stage-portal", f"[4/4] +{elapsed}s deployment={deployment_id} state={state} components={count}")
            last_state = state
        if state in ("VALIDATED", "PUBLISHING", "PUBLISHED", "FAILED"):
            return status
        if time.monotonic() >= deadline:
            _progress("stage-portal", f"[4/4] +{elapsed}s validation still '{state}'; check {PORTAL_DEPLOYMENTS_URL}")
            return status
        time.sleep(10)


def stage_to_portal(profile, repository_id, output, *, repository_key="", publishing_type="user_managed",
                    wait_seconds=300, summary_path=None):
    if publishing_type not in ("user_managed", "portal_api"):
        raise ValueError("Only user_managed or portal_api manual staging is allowed; automatic release is forbidden")
    started = time.monotonic()
    _progress("stage-portal", f"[1/4] Verifying staging repository '{repository_id}' is OPEN in '{profile}'...")
    check_open(profile, repository_id)
    _progress("stage-portal", f"[2/4] Resolving manual repository key for '{repository_id}'...")
    key = resolve_manual_key(profile, repository_id, repository_key)
    encoded_key = quote(key, safe="/")
    upload_result = None
    upload_timeout = False
    _progress("stage-portal", f"[3/4] Transferring '{repository_id}' to Sonatype Central Portal (publishing_type={publishing_type})...")
    try:
        upload_result = manual_request(
            "upload/repository/" + encoded_key,
            method="POST",
            query={"publishing_type": publishing_type},
            timeout=600,
        )
    except HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if exc.code in (502, 503, 504):
            upload_timeout = True
            upload_result = {
                "httpError": exc.code,
                "body": err_body,
                "note": "Gateway/origin error while Portal processed upload; inspecting post-transfer repository state",
            }
        else:
            print(json.dumps(_redact_secrets({"httpError": exc.code, "body": err_body})), flush=True)
            raise
    except TimeoutError:
        upload_timeout = True
        upload_result = {"timeout": True, "note": "Client timeout while Portal processed upload; inspecting post-transfer repository state"}
    elapsed_upload = int(time.monotonic() - started)
    _progress("stage-portal", f"[3/4] Transfer response after {elapsed_upload}s: {json.dumps(_redact_secrets(upload_result))}")
    print("upload_response=" + json.dumps(_redact_secrets(upload_result)), flush=True)
    try:
        post_search = search_repositories(profile)
    except HTTPError as exc:
        post_search = {"repositories": [], "postSearchHttpError": exc.code}
    post_rows = post_search.get("repositories", [])
    matched_post = [
        row for row in post_rows
        if row.get("key") == key or str(row.get("key", "")).endswith("/" + repository_id)
    ]
    post_state = matched_post[0].get("state") if len(matched_post) == 1 else None
    portal_deployment_id = matched_post[0].get("portal_deployment_id") if len(matched_post) == 1 else None
    portal_status = None
    if portal_deployment_id and wait_seconds > 0:
        try:
            portal_status = _poll_portal_validation(portal_deployment_id, wait_seconds)
        except HTTPError as exc:
            portal_status = {"portalStatusHttpError": exc.code}
    data = _redact_secrets({
        "endpoint": ENDPOINT,
        "portalEndpoint": PORTAL_ENDPOINT,
        "stagingProfileId": profile,
        "stagingRepositoryId": repository_id,
        "repositoryKey": key,
        "publishingType": publishing_type,
        "elapsedSeconds": int(time.monotonic() - started),
        "uploadTimedOutWaitingForValidation": upload_timeout,
        "uploadResponse": upload_result,
        "postState": post_state,
        "portalDeploymentId": portal_deployment_id,
        "portalStatus": portal_status,
        "repositories": post_rows,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
    _write_summary(
        summary_path,
        "\n".join([
            f"## Central Portal Transfer (`{repository_id}`)",
            f"- **Publishing type:** `{publishing_type}` (manual review/publish; never auto-released)",
            f"- **OSSRH post-state:** `{post_state or 'unknown'}`",
            f"- **Portal deployment ID:** `{portal_deployment_id or 'NONE (transfer failed)'}`",
            f"- **Portal state:** `{(portal_status or {}).get('deploymentState', '-')}`",
            f"- **Portal UI:** {PORTAL_DEPLOYMENTS_URL}",
        ]),
    )
    if upload_timeout and not portal_deployment_id:
        raise RuntimeError(
            f"Central Portal transfer failed for {repository_id} (uploadResponse={_redact_secrets(upload_result)}, "
            f"postState={post_state}, portalDeploymentId=None). Sonatype's ossrh-staging-api origin likely "
            f"hit a per-deployment size or timeout ceiling — split large artifactId families into separate staging repos."
        )
    if portal_status and portal_status.get("deploymentState") == "FAILED":
        raise RuntimeError(
            f"Central Portal validation FAILED for deployment {portal_deployment_id}: "
            f"{json.dumps(portal_status.get('errors') or portal_status)}"
        )
    return data


def close_repository(profile, repository_id, output, *, description="DL4J staging close for Central Portal review",
                     summary_path=None):
    started = time.monotonic()
    _progress("close", f"[1/3] Verifying staging repository '{repository_id}' is OPEN in '{profile}'...")
    check_open(profile, repository_id)
    close_result = None
    close_timeout = False
    _progress("close", f"[2/3] Sending Nexus bulk/close for '{repository_id}' (autoDropAfterRelease=false; never promotes)...")
    try:
        close_result = request(
            "bulk/close",
            {"data": {"stagedRepositoryIds": [repository_id], "description": description, "autoDropAfterRelease": False}},
            timeout=600,
        )
    except HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if exc.code in (502, 503, 504):
            close_timeout = True
            close_result = {"httpError": exc.code, "body": err_body}
        else:
            print(json.dumps(_redact_secrets({"httpError": exc.code, "body": err_body})), flush=True)
            raise
    except TimeoutError:
        close_timeout = True
        close_result = {"timeout": True}
    _progress("close", f"[3/3] Close response after {int(time.monotonic() - started)}s: {json.dumps(_redact_secrets(close_result))}")
    print("close_response=" + json.dumps(_redact_secrets(close_result)), flush=True)
    try:
        profile_rows = request("profile_repositories/" + profile).get("data", [])
    except HTTPError as exc:
        profile_rows = [{"profileCheckHttpError": exc.code}]
    try:
        post_search = search_repositories(profile)
    except HTTPError as exc:
        post_search = {"repositories": [], "postSearchHttpError": exc.code}
    post_rows = post_search.get("repositories", [])
    matched_post = [row for row in post_rows if str(row.get("key", "")).endswith("/" + repository_id)]
    post_state = matched_post[0].get("state") if len(matched_post) == 1 else None
    portal_deployment_id = matched_post[0].get("portal_deployment_id") if len(matched_post) == 1 else None
    data = _redact_secrets({
        "endpoint": ENDPOINT,
        "stagingProfileId": profile,
        "stagingRepositoryId": repository_id,
        "action": "close",
        "elapsedSeconds": int(time.monotonic() - started),
        "closeTimedOut": close_timeout,
        "closeResponse": close_result,
        "postState": post_state,
        "portalDeploymentId": portal_deployment_id,
        "profileRepositories": profile_rows,
        "repositories": post_rows,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
    _write_summary(
        summary_path,
        f"## Nexus Close (`{repository_id}`)\n- **Post-state:** `{post_state or 'unknown'}`\n- **Portal deployment ID:** `{portal_deployment_id or 'NONE'}`\n",
    )
    if close_timeout and not portal_deployment_id and post_state in (None, "open"):
        raise RuntimeError(
            f"Nexus bulk/close failed for {repository_id} (closeResponse={_redact_secrets(close_result)}, "
            f"postState={post_state}, portalDeploymentId=None)."
        )
    return data


def profiles():
    rows = request("profiles")["data"]
    if not isinstance(rows, list):
        raise ValueError("Invalid staging profile response")
    return rows


def check_open(profile, repository):
    identifier(profile)
    identifier(repository)
    # A profile-scoped query proves membership without assuming a manual API
    # repository key equals a Nexus stagingRepositoryId. Never select by IP.
    rows = request("profile_repositories/" + profile)["data"]
    matches = [row for row in rows if row.get("repositoryId") == repository]
    if len(matches) != 1:
        raise ValueError("Repository ID not uniquely present in the requested staging profile")
    row = matches[0]
    if row.get("type") != "open" or row.get("transitioning") is not False:
        raise ValueError("Staging repository must be OPEN and not transitioning")
    return row


def receipt(path, profile, repository):
    data = {"endpoint": ENDPOINT, "stagingProfileId": profile,
            "stagingRepositoryId": repository, "state": "open"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data), flush=True)
    return data


def open_repository(profile, output):
    identifier(profile)
    if not any(row.get("id") == profile for row in profiles()):
        raise ValueError("Profile ID not returned by the authenticated service")
    # Same Nexus start operation used by rc-open. Never retry POST: if the
    # response is lost, inspect the service rather than create another repo.
    data = request("profiles/" + profile + "/start",
                   {"data": {"description": "DL4J shared open staging"}})
    repository = identifier(data["data"]["stagedRepositoryId"])
    # Persist immediately, even if subsequent verification fails.
    receipt(output, profile, repository)
    check_open(profile, repository)
    return repository


def upload_command(repository, profile, repository_id, settings, maven="mvn"):
    identifier(profile)
    identifier(repository_id)
    return [*resolve_maven_command(maven), "--batch-mode", "--no-transfer-progress",
            "--settings", str(settings), PLUGIN + ":deploy-staged-repository",
            "-DnexusUrl=" + ENDPOINT + "/", "-DserverId=central",
            "-DstagingProfileId=" + profile, "-DstagingRepositoryId=" + repository_id,
            "-DrepositoryDirectory=" + str(repository.resolve()),
            "-DskipStagingRepositoryClose=true", "-DautoReleaseAfterClose=false",
            "-DkeepStagingRepositoryOnFailure=true"]


def upload(
    repository,
    profile,
    repository_id,
    output,
    maven="mvn",
    *,
    allow_classifier_only=False,
    allow_empty=False,
    exclude_artifacts=None,
    only_artifacts=None,
    skip_published=False,
    split_helpers=False,
):
    started = time.monotonic()
    _progress("upload", f"[1/3] Checking OPEN staging repository '{repository_id}' in '{profile}'...")
    check_open(profile, repository_id)
    if exclude_artifacts:
        prune_excluded_artifacts(repository, exclude_artifacts)
    filtered = bool(allow_empty or exclude_artifacts or only_artifacts or skip_published or split_helpers)
    if filtered and summarize_repository(repository)["fileCount"] == 0:
        _progress("upload", f"[3/3] No artifacts remain after filtering; skipping Maven upload into '{repository_id}'.")
        summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "")
        if summary_env:
            _write_summary(
                summary_env,
                f"### Staged Upload → `{repository_id}` (`open`, 0 files — skipped after artifact filtering)",
            )
        receipt(output, profile, repository_id)
        return
    if split_helpers:
        split_map = split_repository_by_helpers(repository)
        if split_map:
            details = ", ".join(f"{aid}({len(files)})" for aid, files in split_map.items())
            _progress("upload", f"Split helper/variant artifact(s): {details}")
    # Validate and sign BEFORE pruning parent POMs (only_artifacts / skip_published) so
    # offline Central POM ancestry checks can resolve inherited scm/licenses/developers/url
    # from already-published parent POMs such as deeplearning4j / nd4j / nd4j-backends.
    if allow_classifier_only:
        sign_repository(repository, allow_classifier_only=True)
    else:
        sign_repository(repository)
    if only_artifacts:
        keep_only_artifacts(repository, only_artifacts)
    if skip_published:
        prune_published_artifacts(repository)
    if filtered and summarize_repository(repository)["fileCount"] == 0:
        _progress("upload", f"[3/3] No artifacts remain after filtering; skipping Maven upload into '{repository_id}'.")
        summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "")
        if summary_env:
            _write_summary(
                summary_env,
                f"### Staged Upload → `{repository_id}` (`open`, 0 files — skipped after artifact filtering)",
            )
        receipt(output, profile, repository_id)
        return
    inventory_summary = summarize_repository(repository)
    _progress(
        "upload",
        f"[2/3] Uploading {inventory_summary['fileCount']} files ({inventory_summary['totalMB']} MB, "
        f"{inventory_summary['artifactCount']} artifactId(s)) into '{repository_id}'...",
    )
    # Run outside the source reactor: no inherited extensions, lifecycle goals,
    # profiles or project .mvn configuration can turn this into a Portal upload.
    with tempfile.TemporaryDirectory(prefix="dl4j-open-staging-") as directory:
        settings = Path(directory) / "settings.xml"
        settings.write_text('''<settings><servers><server><id>central</id>
<username>${env.CENTRAL_SONATYPE_TOKEN_USERNAME}</username>
<password>${env.CENTRAL_SONATYPE_TOKEN_PASSWORD}</password>
</server></servers></settings>''', encoding="utf-8")
        check_open(profile, repository_id)
        subprocess.run(upload_command(repository, profile, repository_id, settings, maven),
                       cwd=directory, check=True)
    check_open(profile, repository_id)
    elapsed = int(time.monotonic() - started)
    _progress(
        "upload",
        f"[3/3] Completed upload into '{repository_id}' in {elapsed}s "
        f"({inventory_summary['fileCount']} files, {inventory_summary['totalMB']} MB; state=open).",
    )
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_env:
        artifact_lines = [
            f"| `{aid}` | `{info['version']}` | {info['files']} | {info['mb']} MB | "
            f"{', '.join(f'`{c}`' for c in info['classifiers']) or '(main/pom)'} |"
            for aid, info in inventory_summary["artifacts"].items()
        ]
        _write_summary(
            summary_env,
            "\n".join([
                f"### Staged Upload → `{repository_id}` (`open`, {elapsed}s, {inventory_summary['totalMB']} MB)",
                "",
                "| ArtifactId | Version | Files | Size | Classifiers |",
                "|---|---|---|---|---|",
                *artifact_lines[:40],
                *(
                    [f"| … | ({len(artifact_lines) - 40} more) | | | |"]
                    if len(artifact_lines) > 40
                    else []
                ),
            ]),
        )
    receipt(output, profile, repository_id)


def _matches_any_pattern(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def prune_excluded_artifacts(repository, excluded_artifacts, group_id="org.eclipse.deeplearning4j"):
    """Remove excluded artifactId directories (exact or glob) from a staged Maven image."""
    patterns = sorted(set(excluded_artifacts or ()))
    removed = []
    group_dir = Path(repository) / Path(*group_id.split("."))
    if group_dir.is_dir() and patterns:
        for child in sorted(group_dir.iterdir()):
            if child.is_dir() and _matches_any_pattern(child.name, patterns):
                shutil.rmtree(child)
                removed.append(child.name)
    if removed:
        _progress("upload", f"Pruned excluded artifact(s): {', '.join(removed)}")
    return removed


def keep_only_artifacts(repository, allowed_artifacts, group_id="org.eclipse.deeplearning4j"):
    """Keep only artifactId directories matching exact names or globs, removing all others."""
    allowed = sorted(set(allowed_artifacts or ()))
    removed = []
    group_dir = Path(repository) / Path(*group_id.split("."))
    if group_dir.is_dir():
        for child in sorted(group_dir.iterdir()):
            if child.is_dir() and not _matches_any_pattern(child.name, allowed):
                shutil.rmtree(child)
                removed.append(child.name)
    if removed:
        _progress("upload", f"Pruned non-selected artifact(s) (keeping {', '.join(allowed)}): {', '.join(removed)}")
    return removed


def prune_published_artifacts(repository, group_id="org.eclipse.deeplearning4j", timeout=15):
    """Prune any (artifactId, version) whose POM is already live (HTTP 200) on repo1.maven.org."""
    removed = []
    group_path = "/".join(group_id.split("."))
    group_dir = Path(repository) / Path(*group_id.split("."))
    if not group_dir.is_dir():
        return removed
    for artifact_dir in sorted(group_dir.iterdir()):
        if not artifact_dir.is_dir():
            continue
        artifact_id = artifact_dir.name
        for version_dir in sorted(artifact_dir.iterdir()):
            if not version_dir.is_dir():
                continue
            version = version_dir.name
            pom_url = f"{MAVEN_CENTRAL_REPO_URL}/{group_path}/{artifact_id}/{version}/{artifact_id}-{version}.pom"
            code, _ = _head_url(pom_url, timeout=timeout)
            if code == 200:
                shutil.rmtree(version_dir)
                removed.append(f"{artifact_id}:{version}")
            elif code != 404:
                raise RuntimeError(
                    f"Failed to verify Maven Central publication status for {artifact_id}:{version} "
                    f"(HTTP {code} from {pom_url})"
                )
        if artifact_dir.is_dir() and not any(artifact_dir.iterdir()):
            shutil.rmtree(artifact_dir)
    if removed:
        _progress("upload", f"Pruned already-published artifact(s) live on repo1.maven.org: {', '.join(removed)}")
    return removed


def verify_java_parents(repository, log, version):
    """Compare ALL installed reactor POMs, including parents, before upload."""
    for relative, installed in inventory(log.read_text(), version).items():
        staged = repository / relative
        if not staged.is_file() or staged.read_bytes() != installed.read_bytes():
            raise ValueError(f"Missing or different Java reactor POM: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profiles", "open", "check", "upload", "search", "status", "stage-portal", "close", "publish-validated"))
    parser.add_argument("--profile", default=os.environ.get("STAGING_PROFILE_ID", ""))
    parser.add_argument("--repository-id", default=os.environ.get("STAGING_REPOSITORY_ID", ""))
    parser.add_argument("--repository-key", default=os.environ.get("STAGING_REPOSITORY_KEY", ""))
    parser.add_argument("--deployment-id", default=os.environ.get("STAGING_DEPLOYMENT_ID", ""))
    parser.add_argument("--publishing-type", default=os.environ.get("STAGING_PUBLISHING_TYPE", "") or "user_managed",
                        choices=("user_managed", "portal_api"))
    parser.add_argument("--wait-seconds", type=int, default=int(os.environ.get("STAGING_WAIT_SECONDS", "") or 300))
    parser.add_argument("--summary-markdown", default=os.environ.get("GITHUB_STEP_SUMMARY", ""))
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--receipt", type=Path, default=Path("open-staging.json"))
    parser.add_argument("--java-log", type=Path)
    parser.add_argument("--version", default=os.environ.get("RELEASE_VERSION", ""))
    parser.add_argument("--exclude-artifacts", default=os.environ.get("STAGING_EXCLUDE_ARTIFACTS", ""))
    parser.add_argument("--only-artifacts", default=os.environ.get("STAGING_ONLY_ARTIFACTS", ""))
    parser.add_argument("--skip-published", action="store_true",
                        default=os.environ.get("STAGING_SKIP_PUBLISHED", "").strip().lower() in ("1", "true", "yes"))
    parser.add_argument("--split-helpers", action="store_true",
                        default=os.environ.get("STAGING_SPLIT_HELPERS", "").strip().lower() in ("1", "true", "yes"))
    parser.add_argument("--allow-classifier-only", action="store_true")
    args = parser.parse_args()
    if args.action == "profiles":
        print(json.dumps(profiles(), indent=2))
    elif args.action == "open":
        if args.repository_id:
            parser.error("open refuses an existing repository ID; use check or upload")
        open_repository(args.profile, args.receipt)
    elif args.action == "check":
        check_open(args.profile, args.repository_id)
    elif args.action == "search":
        data = _redact_secrets(search_repositories(args.profile))
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(data, indent=2), flush=True)
    elif args.action == "status":
        status_report(
            args.profile,
            args.receipt,
            deployment_id=args.deployment_id,
            release_version=args.version,
            summary_path=args.summary_markdown or None,
        )
    elif args.action == "stage-portal":
        stage_to_portal(
            args.profile,
            args.repository_id,
            args.receipt,
            repository_key=args.repository_key,
            publishing_type=args.publishing_type,
            wait_seconds=args.wait_seconds,
            summary_path=args.summary_markdown or None,
        )
    elif args.action == "close":
        close_repository(
            args.profile,
            args.repository_id,
            args.receipt,
            summary_path=args.summary_markdown or None,
        )
    elif args.action == "publish-validated":
        if not args.deployment_id:
            parser.error("publish-validated requires --deployment-id (single ID or comma-separated list)")
        wait_override = int(os.environ.get("STAGING_WAIT_SECONDS", "") or 0)
        publish_validated_deployments(
            args.deployment_id,
            args.receipt,
            wait_seconds=args.wait_seconds if "--wait-seconds" in sys.argv else wait_override,
            summary_path=args.summary_markdown or None,
        )
    else:
        if args.repository is None:
            parser.error("upload requires --repository")
        if args.java_log:
            if not args.version:
                parser.error("--java-log requires --version")
            verify_java_parents(args.repository, args.java_log, args.version)
        excluded = [item.strip() for item in args.exclude_artifacts.split(",") if item.strip()]
        only = [item.strip() for item in args.only_artifacts.split(",") if item.strip()]
        upload(
            args.repository,
            args.profile,
            args.repository_id,
            args.receipt,
            allow_classifier_only=args.allow_classifier_only,
            exclude_artifacts=excluded,
            only_artifacts=only,
            skip_published=args.skip_published,
            split_helpers=args.split_helpers,
        )


if __name__ == "__main__":
    main()
