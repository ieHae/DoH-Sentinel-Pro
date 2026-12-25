import hashlib, json, pathlib, time

ROOT=pathlib.Path(__file__).resolve().parents[2]
PROJECT=ROOT.parent
BASELINE=PROJECT/"DT027_FINAL_PRODUCT"
ALLOWED_BRANCH_CHANGES={"backend/server.py","frontend/index.html","frontend/app.js"}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    if not BASELINE.is_dir(): raise SystemExit("Stable DT027_FINAL_PRODUCT directory not found")
    files=sorted(p for p in BASELINE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in {".pyc",".pyo"})
    records=[]; missing=[]; changed=[]; aggregate=hashlib.sha256()
    for path in files:
        rel=path.relative_to(BASELINE).as_posix(); source_hash=digest(path)
        candidate=ROOT/pathlib.Path(rel)
        if not candidate.is_file(): missing.append(rel); status="missing_from_branch"
        else:
            branch_hash=digest(candidate); status="same" if source_hash==branch_hash else "branch_modified"
            if status!="same": changed.append({"path":rel,"status":status,"baseline_sha256":source_hash,"branch_sha256":branch_hash,"allowed":"yes" if rel in ALLOWED_BRANCH_CHANGES else "not_in_declared_allowlist"})
        aggregate.update(rel.encode("utf-8")); aggregate.update(bytes.fromhex(source_hash))
        records.append({"path":rel,"sha256":source_hash,"branch_status":status})
    out={"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"baseline_path":str(BASELINE),"branch_path":str(ROOT),"baseline_file_count":len(files),"baseline_tree_fingerprint":aggregate.hexdigest(),"missing_from_branch":missing,"modified_counterparts":changed,"new_branch_file_count":sum(1 for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in {".pyc",".pyo"} and not (BASELINE/pathlib.Path(p.relative_to(ROOT))).exists()),"scope_note":"This records the current baseline and branch differences at handoff. The baseline is a sibling outside the Pro branch; all intentional source edits are in the Pro copy. It is not a cryptographic snapshot from before the copy was made."}
    path=ROOT/"research/pro/BASELINE_ISOLATION_MANIFEST.json"; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Baseline files",len(files),"missing",len(missing),"branch-modified",len(changed),"unapproved",sum(x["allowed"]!="yes" for x in changed)); print("Wrote",path)
    if missing or any(x["allowed"]!="yes" for x in changed): raise SystemExit(2)

if __name__=="__main__":main()
