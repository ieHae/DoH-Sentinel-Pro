from pathlib import Path
import hashlib, json, time
BASE=Path(__file__).resolve().parents[3]
BRANCH=BASE/"DOH_SENTINEL_PRO"
FINAL=BASE/"DOH_SENTINEL_PRO_FINAL"
REPORT_REL="research/pro/FINAL_PACKAGE_VERIFICATION.json"
EXCLUDE={REPORT_REL,"backend/pro_server.pid","backend/pro_shutdown.token","data/history.sqlite3",
         "data/external_pcap/archives/korving/dns2tcp-file-transfer.tar.gz",
         "data/external_pcap/extracted/korving-dns2tcp-v1/601736c56a18195d7536f92f603f6e11/dnsoverhttps/dns.pcap"}
def tree(root):
 return {p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".headless-profile" not in p.parts and p.suffix.lower() not in {".pyc",".pyo"} and p.relative_to(root).as_posix() not in EXCLUDE}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()
a,z=tree(BRANCH),tree(FINAL)
missing=sorted(set(a)-set(z));extra=sorted(set(z)-set(a));changed=[r for r in sorted(set(a)&set(z)) if sha(a[r])!=sha(z[r])]
withheld=[{"path":path,"sha256":sha(BRANCH/path),"reason":"Raw third-party PCAP/archive is retained in the isolated working branch and omitted from FINAL pending confirmation of dataset-specific redistribution terms."} for path in sorted(EXCLUDE) if path.startswith("data/external_pcap/") and (BRANCH/path).is_file()]
report={"status":"pass" if not missing and not extra and not changed else "fail","verified_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"branch_file_count":len(a),"final_file_count":len(z),"missing_from_final":missing,"extra_in_final":extra,"different_sha256":changed,"withheld_source_artifacts":withheld,"excluded_runtime_files":["__pycache__","*.pyc","backend/pro_server.pid","backend/pro_shutdown.token","data/history.sqlite3 (mutable local application state)","DEMO_READY/PRO_SCREENSHOTS/.headless-profile/** (temporary browser profile)"],"note":"Compares the distributable Pro branch/handoff files while explicitly listing source archive/capture bytes withheld from FINAL pending dataset-specific redistribution-term confirmation. This is not a claim that source research data were previously unknown or blind."}
for root in (BRANCH,FINAL):
 p=root/REPORT_REL;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
if report["status"]!="pass":raise SystemExit(2)

