"""Verify every Java reactor POM, including parents, against public snapshots.

The Maven install log is the inventory, not central-deferred: skipped publishing
modules are absent from central-deferred but still required by consumers. The
only modules this build may leave out are the components the platform lanes
publish, and it must leave those out.
"""
import argparse
from pathlib import Path
import re
import time
from urllib.request import urlopen
import xml.etree.ElementTree as ET


SNAPSHOTS = "https://central.sonatype.com/repository/maven-snapshots"
REQUIRED_PARENTS = {"nd4j-backends", "nd4j-api-parent", "nd4j-backend-impls"}
INSTALL = re.compile(
    r"Installing .+ to (.+/repository/(org/eclipse/deeplearning4j/[^/]+/[^/]+/[^/]+\.pom))$")
STAGED = re.compile(
    r"Installing .+ to .+/central-deferred/(org/eclipse/deeplearning4j/[^/]+/[^/]+/[^/]+\.pom)$")
# Each platform lane publishes these components with the classifier that holds its native library.
# The Java-only build compiles them for the reactor without native code, so the classifier JAR it
# produces is empty, and Central lists only the newest build of a component: uploading them here
# would replace every platform's listing with that JAR.
PLATFORM_PUBLISHED = {"libtokenizers", "tokenizers-native-preset", "tokenizers-native"}


def inventory(log, version):
    """Every reactor POM the build installed, keyed by its repository path."""
    poms = {}
    for line in log.splitlines():
        match = INSTALL.search(line)
        if match:
            local, relative = match.groups()
            if relative.split("/")[-2] == version:
                poms[relative] = Path(local)
    artifacts = {path.split("/")[-3] for path in poms}
    missing = REQUIRED_PARENTS - artifacts
    if missing:
        raise ValueError(f"Missing required reactor parent POMs: {sorted(missing)}")
    return poms


def published(log, version):
    """The installed POMs this snapshot build staged for upload.

    A module is staged when Maven copied its POM into central-deferred. Every installed module
    must be staged except the platform-published components, which must not be.
    """
    poms = inventory(log, version)
    staged = {match.group(1) for match in map(STAGED.search, log.splitlines()) if match}
    skipped = {path.split("/")[-3] for path in poms if path not in staged}
    unexpected = skipped - PLATFORM_PUBLISHED
    if unexpected:
        raise ValueError(f"Maven skipped snapshot publication for reactor modules: {sorted(unexpected)}")
    uploaded = {path.split("/")[-3] for path in poms if path in staged} & PLATFORM_PUBLISHED
    if uploaded:
        raise ValueError(
            f"The Java-only build staged components the platform lanes publish: {sorted(uploaded)}")
    return {path: local for path, local in poms.items() if path in staged}


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def verify(poms, attempts=5, delay=15):
    for relative, local in sorted(poms.items()):
        directory = relative.rsplit("/", 1)[0]
        artifact, version = directory.split("/")[-2:]
        expected = local.read_bytes()
        for attempt in range(attempts):
            try:
                metadata = ET.fromstring(fetch(f"{SNAPSHOTS}/{directory}/maven-metadata.xml"))
                values = [entry.findtext("value") for entry in metadata.findall(
                    "./versioning/snapshotVersions/snapshotVersion")
                    if entry.findtext("extension") == "pom" and not entry.findtext("classifier")]
                if len(values) != 1 or not values[0] or "/" in values[0]:
                    raise ValueError(f"Missing or ambiguous POM snapshot metadata: {relative}")
                remote = fetch(f"{SNAPSHOTS}/{directory}/{artifact}-{values[0]}.pom")
                if remote != expected:
                    raise ValueError(f"Published POM differs from this build: {relative}")
                break
            except (OSError, ValueError, ET.ParseError):
                if attempt + 1 == attempts:
                    raise
                time.sleep(delay)
        print(f"VERIFIED {artifact}:{version} -> {values[0]} (POM bytes match)", flush=True)
    print(f"Verified {len(poms)} published reactor POMs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not args.version.endswith("-SNAPSHOT"):
        parser.error("--version must end with -SNAPSHOT")
    verify(published(args.log.read_text(), args.version))


if __name__ == "__main__":
    main()
