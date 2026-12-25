"""Inventory author-supplied artifacts for safe, provenance-first resume.

This does not execute notebooks, load untrusted model code, or accept a file as
author-original without a recorded source/provenance statement.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output"/"exact_reproduction"
INBOX=OUT/"author_artifacts"
ALLOWED={".py",".ipynb",".csv",".json",".keras",".h5",".hdf5",".pdf",".npz",".npy",".pkl",".pickle",".joblib",".gz",".zip",".txt",".md"}


def sha256(path: Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def main():
    INBOX.mkdir(parents=True,exist_ok=True)
    items=[]
    for p in sorted(INBOX.rglob("*")):
        if not p.is_file() or p.name.lower() in {"readme.md","provenance.json"}: continue
        items.append({"path":str(p.relative_to(ROOT)),"suffix":p.suffix.lower(),"bytes":p.stat().st_size,
                      "sha256":sha256(p),"supported_extension":p.suffix.lower() in ALLOWED,
                      "source_url_or_message":None,"provenance_verified":False,
                      "validation_status":"awaiting_source_and_content_review"})
    provenance_path=INBOX/"provenance.json"
    provenance=json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    for item in items:
        record=provenance.get(item["path"],{})
        item["source_url_or_message"]=record.get("source_url_or_message")
        item["claimed_provider"]=record.get("claimed_provider")
        item["provenance_verified"]=bool(record.get("provenance_verified",False))
    result={"updated_utc":datetime.now(timezone.utc).isoformat(),"files":items,
            "status":"files_present_require_provenance_review" if items else "awaiting_author_artifact",
            "policy":"Inventory only: do not execute notebook/code or load pickle/joblib until provenance and content are reviewed."}
    (OUT/"AUTHOR_ARTIFACT_INTAKE.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    state_path=OUT/"EXECUTION_STATE.json"
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding="utf-8"))
        state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        state["author_artifact_intake_status"]=result["status"]
        state["author_artifact_file_count"]=len(items)
        state["artifacts"]=list(dict.fromkeys(state.get("artifacts",[])+["AUTHOR_ARTIFACT_INTAKE.json"]))
        state_path.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"status":result["status"],"files":len(items)},indent=2))


if __name__=="__main__": main()
