"""Safely stage and extract only PCAP/PCAPNG members from an audited tar.gz."""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile
import tempfile
import time

_script_dir = str(pathlib.Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

try:
    from .fetch_external_pcap import inspect_tar_gz, sha256_file
except (ImportError, ValueError):
    from fetch_external_pcap import inspect_tar_gz, sha256_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX_ARCHIVE_BYTES = 40_000_000
MAX_EXPANDED_BYTES = 2_000_000_000
MAX_TAR_MEMBERS = 50000
MAX_PCAP_BYTES = 1_500_000_000


def safe_name(name):
    if not name or "\\" in name:
        raise ValueError("TAR member has an empty or Windows-ambiguous path")
    normalized = pathlib.PurePosixPath(name)
    if normalized.is_absolute() or ".." in normalized.parts or re.match(r"^[A-Za-z]:", name):
        raise ValueError("TAR member path escapes the extraction root: " + repr(name))
    parts = normalized.parts
    if any(part in ("", ".") for part in parts):
        raise ValueError("TAR member has a non-canonical path: " + repr(name))
    for part in parts:
        stem = part.rstrip(" .").split(".", 1)[0].upper()
        if stem in {"CON", "PRN", "AUX", "NUL"} or re.match(r"^(COM|LPT)[1-9]$", stem):
            raise ValueError("TAR member uses a reserved Windows name: " + repr(name))
    return parts


def extract_archive(archive_path, output_root, source_id, max_pcap_bytes=MAX_PCAP_BYTES):
    original_archive = pathlib.Path(archive_path)
    if original_archive.is_symlink():
        raise ValueError("Archive path may not be a symbolic link")
    archive_path = original_archive.resolve(strict=True)
    if not archive_path.is_file():
        raise ValueError("Archive must be a regular local file")
    if archive_path.stat().st_size <= 0 or archive_path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Archive is empty or exceeds the 40 MB compressed limit")
    audit = inspect_tar_gz(archive_path, MAX_EXPANDED_BYTES, MAX_TAR_MEMBERS)

    workspace = ROOT.resolve()
    requested = pathlib.Path(output_root)
    if requested.is_symlink():
        raise ValueError("Extraction destination may not be a symbolic link")
    output_root = requested.resolve()
    try:
        output_root.relative_to(workspace)
        archive_path.relative_to(workspace)
    except ValueError:
        raise ValueError("Archive and extraction output must be inside the project workspace")
    if output_root == workspace or output_root.exists():
        raise FileExistsError("Choose a new extraction directory that does not already exist")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    if output_root.parent.is_symlink():
        raise ValueError("Extraction parent may not be a symbolic link")

    staging = pathlib.Path(tempfile.mkdtemp(prefix=".pcap-stage-", dir=str(output_root.parent)))
    try:
        seen_paths = set()
        pcap_records = []
        total_written = 0
        with tarfile.open(str(archive_path), mode="r|gz") as archive:
            for member in archive:
                parts = safe_name(member.name)
                key = "/".join(parts).casefold()
                if key in seen_paths:
                    raise ValueError("TAR has duplicate/case-colliding member paths: " + repr(member.name))
                seen_paths.add(key)
                if not (member.isdir() or member.isfile()):
                    raise ValueError("TAR link or special file is not extractable: " + repr(member.name))
                if member.isdir() or not member.name.lower().endswith((".pcap", ".pcapng")):
                    continue
                total_written += member.size
                if member.size < 1 or total_written > max_pcap_bytes:
                    raise ValueError("Selected PCAP files exceed the configured extraction limit")
                target = staging.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix=".pcap-extract-", suffix=".part", dir=str(target.parent))
                digest = hashlib.sha256()
                bytes_written = 0
                try:
                    stream = archive.extractfile(member)
                    if stream is None:
                        os.close(fd)
                        raise ValueError("Could not read PCAP member: " + member.name)
                    with os.fdopen(fd, "wb") as output, stream:
                        while True:
                            block = stream.read(1024 * 1024)
                            if not block:
                                break
                            bytes_written += len(block)
                            if bytes_written > member.size:
                                raise ValueError("TAR member exceeded its declared size")
                            digest.update(block)
                            output.write(block)
                        output.flush()
                        os.fsync(output.fileno())
                    if bytes_written != member.size:
                        raise ValueError("TAR member size did not match the extracted byte count")
                    os.replace(temporary, str(target))
                finally:
                    if os.path.exists(temporary):
                        os.remove(temporary)
                pcap_records.append({
                    "archive_member": member.name,
                    "relative_path": str(target.relative_to(staging)).replace("\\", "/"),
                    "bytes": bytes_written,
                    "sha256": digest.hexdigest(),
                })

        if not pcap_records:
            raise ValueError("No PCAP/PCAPNG members were extracted")
        result = {
            "status": "extracted_unreviewed_pcap_members",
            "source_dataset_id": source_id,
            "archive_path": str(archive_path.relative_to(workspace)).replace("\\", "/"),
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": sha256_file(archive_path),
            "archive_structure_audit": audit,
            "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_root": str(output_root.relative_to(workspace)).replace("\\", "/"),
            "pcap_files": pcap_records,
            "capture_labels_reviewed": False,
            "note": "Only PCAP/PCAPNG members were extracted. Capture semantics and label purity are not reviewed; do not evaluate until a provenance and flow-filter manifest has been authored.",
        }
        manifest_path = staging / "EXTRACTION_MANIFEST.json"
        manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(str(staging), str(output_root))
        result["manifest_path"] = str((output_root / manifest_path.name).relative_to(workspace)).replace("\\", "/")
        return result
    except Exception:
        if staging.exists():
            shutil.rmtree(str(staging), ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="Locally acquired tar.gz file")
    parser.add_argument("--source-id", required=True, help="Dataset source ID for provenance")
    parser.add_argument("--output", required=True, help="New extraction directory inside the project")
    parser.add_argument("--max-pcap-mb", type=int, default=1500, help="Total extracted PCAP byte cap (default 1500 MB)")
    args = parser.parse_args()
    try:
        result = extract_archive(args.archive, args.output, args.source_id,
                                 max_pcap_bytes=args.max_pcap_mb * 1024 * 1024)
    except (ValueError, OSError, tarfile.TarError) as error:
        raise SystemExit("PCAP extraction stopped without publishing partial output: " + str(error))
    print(json.dumps({"status": result["status"], "pcap_files": len(result["pcap_files"]),
                      "output_root": result["output_root"], "manifest_path": result["manifest_path"]}, indent=2))


if __name__ == "__main__":
    main()
