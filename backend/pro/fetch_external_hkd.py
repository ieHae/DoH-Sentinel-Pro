"""Download cited, open-access HKD artifacts with bounded streaming and hashes.

No data are fetched at import time. Large archives require an explicit flag;
archives are kept intact and are never auto-extracted.
"""
from __future__ import print_function
import argparse
import hashlib
import json
import os
import pathlib
import tempfile
import time
import urllib.request
import zipfile
from urllib.parse import urlparse

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external_hkd"
MANIFEST = ROOT / "research" / "pro" / "EXTERNAL_ACQUISITION.json"
REGISTRY = ROOT / "research" / "pro" / "DATASET_REGISTRY.json"
SOURCES = {
    "hkd-dga-l3-csv": {
        "url": "https://eprints.lib.hokudai.ac.jp/repo/huscap/all/86574/l3-malware.csv",
        "filename": "dga_malware/l3-malware.csv", "max_bytes": 5_000_000,
        "format": "csv", "citation": "Mitsuhashi et al., CCNC 2023, DOI 10.1109/CCNC51644.2023.10059835",
        "handle": "https://hdl.handle.net/2115/86574"
    },
    "hkd-tunnel-combined": {
        "url": "https://eprints.lib.hokudai.ac.jp/repo/huscap/all/88092/CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD.zip",
        "filename": "tunnel/combined-cira-hkd.zip", "max_bytes": 300_000_000,
        "format": "zip", "large": True,
        "citation": "Mitsuhashi et al., IEEE TNSM 2022, DOI 10.1109/TNSM.2022.3215681",
        "handle": "https://hdl.handle.net/2115/88092"
    },
    "hkd-tunnel-pcap-and-csv": {
        "url": "https://eprints.lib.hokudai.ac.jp/repo/huscap/all/88092/DoH-Tunnel-Traffic-HKD.zip",
        "filename": "tunnel/DoH-Tunnel-Traffic-HKD.zip", "max_bytes": 600_000_000,
        "format": "zip", "large": True,
        "citation": "Mitsuhashi et al., IEEE TNSM 2022, DOI 10.1109/TNSM.2022.3215681",
        "handle": "https://hdl.handle.net/2115/88092"
    }
}


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(key, spec, replace_existing=False):
    target = OUT / spec["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not replace_existing:
        raise FileExistsError("Target already exists; refusing to overwrite it. Review it or pass --replace explicitly.")
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "DoHSentinelPro-research/1.0"})
    digest = hashlib.sha256(); total = 0
    fd, temporary = tempfile.mkstemp(prefix=".hkd-download-", suffix=".part", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=45) as response:
            final_url = urlparse(response.geturl())
            if final_url.scheme.lower() != "https" or final_url.hostname != "eprints.lib.hokudai.ac.jp":
                raise ValueError("Refusing redirect outside the HTTPS HUSCAP host")
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > spec["max_bytes"]:
                    raise ValueError("Download exceeded the configured size limit")
                digest.update(block); out.write(block)
            out.flush(); os.fsync(out.fileno())
        if total < 128:
            raise ValueError("Downloaded artifact is unexpectedly small")
        with open(temporary, "rb") as f:
            prefix = f.read(512).lstrip().lower()
        if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html"):
            raise ValueError("The server returned an HTML page, not the dataset artifact")
        if spec["format"] == "zip":
            with zipfile.ZipFile(temporary, "r") as archive:
                entries = archive.infolist()
                if len(entries) > 50000 or sum(x.file_size for x in entries) > 3_000_000_000:
                    raise ValueError("ZIP exceeds the configured file-count or expanded-size limit")
                bad = archive.testzip()
                if bad:
                    raise ValueError("ZIP CRC validation failed at %s" % bad)
        os.replace(temporary, str(target))
        return {"dataset_id": key, "status": "downloaded_unreviewed", "url": spec["url"],
                "handle": spec["handle"], "citation": spec["citation"], "format": spec["format"],
                "path": str(target.relative_to(ROOT)).replace("\\", "/"), "bytes": total,
                "sha256": digest.hexdigest(), "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "archive_extracted": False, "label_schema_reviewed": False}
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List documented sources without downloading")
    parser.add_argument("--dataset", choices=sorted(SOURCES), action="append", help="Source to acquire; repeat for multiple")
    parser.add_argument("--allow-large", action="store_true", help="Allow the documented 200-600 MB archives")
    parser.add_argument("--replace", action="store_true", help="Explicitly replace an existing target file after a successful verified download")
    args = parser.parse_args()
    if args.list or not args.dataset:
        listed = {}
        for key, spec in SOURCES.items():
            listed[key] = dict(spec)
        print(json.dumps(listed, indent=2))
        if not args.dataset:
            return
    chosen = args.dataset or []
    large = [key for key in chosen if SOURCES[key].get("large")]
    if large and not args.allow_large:
        raise SystemExit("Large archive(s) require --allow-large: " + ", ".join(large))
    manifest = {"version": 1, "access_note": "HUSCAP records list these artifacts as open access; no permissive software/data license is asserted by this tool. Cite the associated papers.",
                "records": []}
    if MANIFEST.exists():
        try:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            pass
    failures = []
    for key in chosen:
        prior_other = [x for x in manifest.get("records", []) if x.get("dataset_id") != key]
        prior_same = [x for x in manifest.get("records", []) if x.get("dataset_id") == key]
        target = OUT / SOURCES[key]["filename"]
        try:
            record = download(key, SOURCES[key], replace_existing=args.replace)
            for previous in prior_same:
                if previous.get("status") == "downloaded_unreviewed":
                    previous["status"] = "superseded_download"
        except Exception as exc:
            record = {"dataset_id": key, "status": "download_blocked", "url": SOURCES[key]["url"],
                      "handle": SOURCES[key]["handle"], "attempted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "error_class": type(exc).__name__, "error": str(exc),
                      "bytes_saved": 0, "target_existed_and_preserved": target.is_file(), "temporary_file_cleaned": True}
            failures.append(record)
        manifest["records"] = prior_other + prior_same + [record]
        # Keep the acquisition history bounded while preserving every successful
        # artifact and the most recent attempts for a source.
        same = [x for x in manifest["records"] if x.get("dataset_id") == key]
        if len(same) > 20:
            keep = [x for x in same if x.get("status") in ("downloaded_unreviewed", "superseded_download")][-10:]
            recent = [x for x in same if x.get("status") == "download_blocked"][-10:]
            manifest["records"] = [x for x in manifest["records"] if x.get("dataset_id") != key] + keep + recent
        print(json.dumps(record, indent=2))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if REGISTRY.exists():
        registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        dataset_map = {"hkd-dga-l3-csv": "DoH-DGA-Malware-Traffic-HKD",
                       "hkd-tunnel-combined": "DoH-Tunnel-Traffic-HKD",
                       "hkd-tunnel-pcap-and-csv": "DoH-Tunnel-Traffic-HKD"}
        for item in registry.get("additional_sources", []):
            artifact_records = [r for r in manifest["records"] if dataset_map.get(r.get("dataset_id")) == item.get("dataset_id") and r.get("status") == "downloaded_unreviewed"]
            if artifact_records:
                item["status"] = "downloaded_unreviewed"
                item["available_local"] = True
                item["local_artifacts"] = [{"path": r["path"], "bytes": r["bytes"], "sha256": r["sha256"],
                                            "format": r["format"], "schema_reviewed": False}
                                           for r in artifact_records]
                item["reason"] = "Artifact bytes downloaded and hashed; schema/label/overlap review remains pending."
            failed_attempts = [r for r in failures if dataset_map.get(r.get("dataset_id")) == item.get("dataset_id")]
            if failed_attempts and not any(r.get("status") == "downloaded_unreviewed" for r in artifact_records):
                item["status"] = "not_downloaded_environment_blocked"
                item["available_local"] = bool(failed_attempts[-1].get("target_existed_and_preserved"))
                item["download_attempt"] = failed_attempts[-1]
                item["reason"] = ("A pre-existing local file was preserved after the download attempt failed; it is not verified as this dataset."
                                   if item["available_local"] else "Official source identified; download failed in this environment. No dataset bytes were saved.")
        REGISTRY.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("One or more downloads were blocked. See research/pro/EXTERNAL_ACQUISITION.json; no partial dataset file was retained.")


if __name__ == "__main__":
    main()
