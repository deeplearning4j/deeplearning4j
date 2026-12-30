#!/usr/bin/env python3
"""Explicit OPEN OSSRH compatibility staging. No close, release, or Portal upload API.

See OPEN-STAGING.md for API sources and the bootstrap/upload operator contract.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

try:
    from .repository import sign_repository, resolve_maven_command
    from .verify_java_snapshots import inventory
except ImportError:  # direct Actions invocation
    from repository import sign_repository, resolve_maven_command
    from verify_java_snapshots import inventory

ENDPOINT = "https://ossrh-staging-api.central.sonatype.com"
PLUGIN = "org.sonatype.plugins:nexus-staging-maven-plugin:1.7.0"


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


def stage_to_portal(profile, repository_id, output, *, repository_key="", publishing_type="user_managed"):
    if publishing_type not in ("user_managed", "portal_api"):
        raise ValueError("Only user_managed or portal_api manual staging is allowed; automatic release is forbidden")
    check_open(profile, repository_id)
    key = resolve_manual_key(profile, repository_id, repository_key)
    encoded_key = quote(key, safe="/")
    upload_result = None
    upload_timeout = False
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
                "note": "Gateway timeout while Portal processes upload; inspect post-search state below",
            }
        else:
            print(json.dumps(_redact_secrets({"httpError": exc.code, "body": err_body})), flush=True)
            raise
    except TimeoutError:
        upload_timeout = True
        upload_result = {"timeout": True, "note": "Client timeout while Portal processes upload; inspect post-search state below"}
    print("upload_response=" + json.dumps(_redact_secrets(upload_result)), flush=True)
    try:
        post_search = search_repositories(profile)
    except HTTPError as exc:
        post_search = {"repositories": [], "postSearchHttpError": exc.code}
    data = _redact_secrets({
        "endpoint": ENDPOINT,
        "stagingProfileId": profile,
        "stagingRepositoryId": repository_id,
        "repositoryKey": key,
        "publishingType": publishing_type,
        "uploadTimedOutWaitingForValidation": upload_timeout,
        "uploadResponse": upload_result,
        "repositories": post_search.get("repositories", []),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
    return data


def close_repository(profile, repository_id, output, *, description="DL4J staging close for Central Portal review"):
    check_open(profile, repository_id)
    close_result = None
    close_timeout = False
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
    print("close_response=" + json.dumps(_redact_secrets(close_result)), flush=True)
    try:
        profile_rows = request("profile_repositories/" + profile).get("data", [])
    except HTTPError as exc:
        profile_rows = [{"profileCheckHttpError": exc.code}]
    try:
        post_search = search_repositories(profile)
    except HTTPError as exc:
        post_search = {"repositories": [], "postSearchHttpError": exc.code}
    data = _redact_secrets({
        "endpoint": ENDPOINT,
        "stagingProfileId": profile,
        "stagingRepositoryId": repository_id,
        "action": "close",
        "closeTimedOut": close_timeout,
        "closeResponse": close_result,
        "profileRepositories": profile_rows,
        "repositories": post_search.get("repositories", []),
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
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


def upload(repository, profile, repository_id, output, maven="mvn", *, allow_classifier_only=False):
    check_open(profile, repository_id)
    if allow_classifier_only:
        sign_repository(repository, allow_classifier_only=True)
    else:
        sign_repository(repository)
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
    receipt(output, profile, repository_id)


def verify_java_parents(repository, log, version):
    """Compare ALL installed reactor POMs, including parents, before upload."""
    for relative, installed in inventory(log.read_text(), version).items():
        staged = repository / relative
        if not staged.is_file() or staged.read_bytes() != installed.read_bytes():
            raise ValueError(f"Missing or different Java reactor POM: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profiles", "open", "check", "upload", "search", "stage-portal", "close"))
    parser.add_argument("--profile", default=os.environ.get("STAGING_PROFILE_ID", ""))
    parser.add_argument("--repository-id", default=os.environ.get("STAGING_REPOSITORY_ID", ""))
    parser.add_argument("--repository-key", default=os.environ.get("STAGING_REPOSITORY_KEY", ""))
    parser.add_argument("--publishing-type", default=os.environ.get("STAGING_PUBLISHING_TYPE", "") or "user_managed",
                        choices=("user_managed", "portal_api"))
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--receipt", type=Path, default=Path("open-staging.json"))
    parser.add_argument("--java-log", type=Path)
    parser.add_argument("--version")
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
    elif args.action == "stage-portal":
        stage_to_portal(
            args.profile,
            args.repository_id,
            args.receipt,
            repository_key=args.repository_key,
            publishing_type=args.publishing_type,
        )
    elif args.action == "close":
        close_repository(args.profile, args.repository_id, args.receipt)
    else:
        if args.repository is None:
            parser.error("upload requires --repository")
        if args.java_log:
            if not args.version:
                parser.error("--java-log requires --version")
            verify_java_parents(args.repository, args.java_log, args.version)
        if args.allow_classifier_only:
            upload(args.repository, args.profile, args.repository_id, args.receipt,
                   allow_classifier_only=True)
        else:
            upload(args.repository, args.profile, args.repository_id, args.receipt)


if __name__ == "__main__":
    main()
