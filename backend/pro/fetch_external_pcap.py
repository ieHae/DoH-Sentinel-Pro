"""Acquire allowlisted public DoH-tunnel PCAP archives without extracting them."""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import pathlib
import re
import tempfile
import tarfile
import time
import urllib.request
from urllib.parse import urlparse

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external_pcap" / "archives"
MANIFEST = ROOT / "research" / "pro" / "EXTERNAL_PCAP_ACQUISITION.json"
REGISTRY = ROOT / "research" / "pro" / "DATASET_REGISTRY.json"
SOURCES = {
    "korving-iodine-file-transfer": {
        "url": "https://github.com/Korving-F/doh-tunnel-dataset/raw/refs/heads/master/doh_tunnel_file_transfer/fcfefbf7ed7d6070a9607a06d0588d1a/fcfefbf7ed7d6070a9607a06d0588d1a_full_dataset.tar.gz",
        "filename": "korving/iodine-file-transfer.tar.gz",
        "max_bytes": 40_000_000,
        "max_expanded_bytes": 2_000_000_000,
        "max_members": 50000,
        "dataset_id": "Korving-F-DoH-Tunnel-Dataset-PCAP",
        "citation": "Frank Korving, DoH Tunneling Dataset (TalTech master's thesis dataset), https://github.com/Korving-F/doh-tunnel-dataset",
        "allowed_hosts": ["github.com", "raw.githubusercontent.com", "release-assets.githubusercontent.com"],
    },
    "korving-dns2tcp-file-transfer": {
        "url": "https://github.com/Korving-F/doh-tunnel-dataset/raw/refs/heads/master/doh_tunnel_file_transfer/601736c56a18195d7536f92f603f6e11/601736c56a18195d7536f92f603f6e11_full_dataset.tar.gz",
        "filename": "korving/dns2tcp-file-transfer.tar.gz",
        "max_bytes": 25_000_000,
        "max_expanded_bytes": 2_000_000_000,
        "max_members": 50000,
        "dataset_id": "Korving-F-DoH-Tunnel-Dataset-PCAP",
        "citation": "Frank Korving, DoH Tunneling Dataset (TalTech master's thesis dataset), https://github.com/Korving-F/doh-tunnel-dataset",
        "allowed_hosts": ["github.com", "raw.githubusercontent.com", "release-assets.githubusercontent.com"],
    },
}


class AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, hosts):
        urllib.request.HTTPRedirectHandler.__init__(self)
        self.hosts = set(host.lower() for host in hosts)

    def redirect_request(self, request, fp, code, message, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme.lower() != "https" or (parsed.hostname or "").lower() not in self.hosts:
            raise ValueError("Refusing redirect outside the HTTPS source allowlist")
        return urllib.request.HTTPRedirectHandler.redirect_request(
            self, request, fp, code, message, headers, newurl
        )


def open_source(request, spec):
    opener = urllib.request.build_opener(AllowlistedRedirectHandler(spec["allowed_hosts"]))
    return opener.open(request, timeout=45)


def inspect_tar_gz(path, max_expanded_bytes, max_members):
    pcap_members = []
    total_uncompressed = 0
    member_count = 0
    try:
        with tarfile.open(str(path), mode="r|gz") as archive:
            for member in archive:
                member_count += 1
                if member_count > max_members:
                    raise ValueError("TAR exceeds the configured member-count limit")
                name = member.name
                normalized = pathlib.PurePosixPath(name)
                if (not name or "\\" in name or normalized.is_absolute()
                        or ".." in normalized.parts or re.match(r"^[A-Za-z]:", name)):
                    raise ValueError("TAR contains an unsafe path: " + repr(name))
                if not (member.isdir() or member.isfile()):
                    raise ValueError("TAR contains a link or special file: " + repr(name))
                if member.size < 0:
                    raise ValueError("TAR contains a negative member size")
                total_uncompressed += member.size
                if total_uncompressed > max_expanded_bytes:
                    raise ValueError("TAR exceeds the configured expanded-size limit")
                if member.isfile() and name.lower().endswith((".pcap", ".pcapng")):
                    pcap_members.append({"name": name, "bytes": int(member.size)})
                if len(pcap_members) > 10000:
                    raise ValueError("TAR contains too many PCAP members")
    except (tarfile.TarError, OSError, EOFError) as error:
        raise ValueError("TAR.GZ integrity/read check failed: " + str(error))
    if member_count == 0 or not pcap_members:
        raise ValueError("TAR contains no PCAP/PCAPNG members")
    return {"member_count": member_count, "declared_uncompressed_bytes": total_uncompressed,
            "pcap_member_count": len(pcap_members), "pcap_members_preview": pcap_members[:50]}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(key, spec, out_dir=None, replace_existing=False):
    root = pathlib.Path(out_dir or OUT).resolve()
    try:
        root.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError("Archive output root must be inside the project workspace")
    target = (root / spec["filename"]).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError("Configured dataset path escapes the acquisition directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not replace_existing:
        raise FileExistsError("Target exists; refusing to overwrite it. Review it or pass --replace explicitly.")
    request_url = urlparse(spec["url"])
    if request_url.scheme.lower() != "https" or (request_url.hostname or "").lower() not in spec["allowed_hosts"]:
        raise ValueError("Configured source URL is outside the HTTPS allowlist")
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "DoHSentinelPro-research/1.0"})
    digest = hashlib.sha256()
    total = 0
    fd, temporary = tempfile.mkstemp(prefix=".pcap-download-", suffix=".part", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as output, open_source(request, spec) as response:
            final_url = urlparse(response.geturl())
            if final_url.scheme.lower() != "https" or (final_url.hostname or "").lower() not in spec["allowed_hosts"]:
                raise ValueError("Final URL is outside the HTTPS source allowlist")
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > spec["max_bytes"]:
                    raise ValueError("Download exceeded the configured compressed-size limit")
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if total < 128:
            raise ValueError("Downloaded archive is unexpectedly small")
        with open(temporary, "rb") as source:
            if source.read(2) != b"\x1f\x8b":
                raise ValueError("Downloaded object is not a gzip archive")
        archive_audit = inspect_tar_gz(temporary, spec["max_expanded_bytes"], spec["max_members"])
        os.replace(temporary, str(target))
        return {
            "dataset_id": key, "parent_dataset_id": spec["dataset_id"], "status": "downloaded_unreviewed",
            "url": spec["url"], "citation": spec["citation"], "path": str(target.relative_to(ROOT)).replace("\\", "/"),
            "bytes": total, "sha256": digest.hexdigest(),
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "archive_extracted": False, "schema_and_capture_labels_reviewed": False,
            "license_note": "Dataset description permits research/educational use but does not state a separate dataset redistribution license; retain locally and do not redistribute without checking the source terms.",
            "archive_audit": archive_audit,
        }
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List allowlisted source artifacts")
    parser.add_argument("--dataset", choices=sorted(SOURCES), action="append", help="Dataset archive to download; repeat to select multiple")
    parser.add_argument("--replace", action="store_true", help="Explicitly replace an existing verified destination")
    parser.add_argument("--output-root", help="Override the local archive destination root")
    args = parser.parse_args()
    if args.list or not args.dataset:
        print(json.dumps({key: {k: v for k, v in spec.items() if k != "allowed_hosts"} for key, spec in SOURCES.items()}, indent=2))
        if not args.dataset:
            return
    manifest = {"version": 1, "sources": [], "note": "Archives are downloaded only after explicit dataset selection, SHA-256 hashed, structurally inspected and never auto-extracted."}
    if MANIFEST.is_file():
        try:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            raise SystemExit("Existing PCAP acquisition manifest is unreadable; preserve and review it before continuing.")
    failures = []
    for key in args.dataset or []:
        previous = [record for record in manifest.get("sources", []) if record.get("dataset_id") != key]
        same = [record for record in manifest.get("sources", []) if record.get("dataset_id") == key]
        target = pathlib.Path(args.output_root or OUT) / SOURCES[key]["filename"]
        try:
            record = download(key, SOURCES[key], args.output_root, args.replace)
        except Exception as error:
            record = {"dataset_id": key, "parent_dataset_id": SOURCES[key]["dataset_id"],
                      "status": "download_blocked", "url": SOURCES[key]["url"],
                      "attempted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "error_class": type(error).__name__, "error": str(error),
                      "bytes_saved": 0, "target_existed_and_preserved": target.is_file(),
                      "temporary_file_cleaned": True}
            failures.append(record)
        manifest["sources"] = previous + same + [record]
        print(json.dumps(record, indent=2, ensure_ascii=False))

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if REGISTRY.is_file():
        registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        for dataset in registry.get("additional_sources", []):
            successful = [record for record in manifest["sources"]
                          if record.get("parent_dataset_id") == dataset.get("dataset_id")
                          and record.get("status") == "downloaded_unreviewed"]
            failed = [record for record in failures if record.get("parent_dataset_id") == dataset.get("dataset_id")]
            if successful:
                dataset["status"] = "downloaded_unreviewed"
                dataset["available_local"] = True
                dataset["local_artifacts"] = [{"path": x["path"], "bytes": x["bytes"], "sha256": x["sha256"],
                                               "archive_extracted": False, "capture_inventory_reviewed": False}
                                              for x in successful]
                dataset["reason"] = "Selected source archive is downloaded and hashed; internal capture inventory, labels and schema remain unreviewed."
            elif failed:
                dataset["download_attempt"] = failed[-1]
                dataset["status"] = "candidate_downloadable_environment_blocked"
                dataset["reason"] = "The allowlisted source was selected, but the current environment could not download it; no partial archive was retained."
        REGISTRY.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("One or more PCAP archive downloads were blocked. See EXTERNAL_PCAP_ACQUISITION.json.")


if __name__ == "__main__":
    main()
