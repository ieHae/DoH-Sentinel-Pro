import pathlib, re, shutil, subprocess, sys

ROOT=pathlib.Path(__file__).resolve().parents[2]

def main():
    html=(ROOT/"frontend/index.html").read_text(encoding="utf-8")
    js=(ROOT/"frontend/app.js").read_text(encoding="utf-8")
    pages=set(re.findall(r'data-page="([a-z0-9_-]+)"',html))
    names_match=re.search(r'const names=\{(.*?)\};',js,re.S)
    if not names_match: raise AssertionError("Page title map missing")
    mapped=set(re.findall(r"([a-z0-9_-]+):'",names_match.group(1)))
    if "monitor" not in pages: raise AssertionError("Live monitor must have a sidebar entry")
    missing=pages-mapped
    if missing: raise AssertionError("Navigation pages lack titles: "+str(sorted(missing)))
    missing_render=[p for p in pages if ("page==='"+p+"'") not in js]
    if missing_render: raise AssertionError("Navigation pages lack render handlers: "+str(sorted(missing_render)))
    for endpoint in ("/api/pcap/analyze","/api/pro/direct3","/api/pro/datasets","/api/pro/registry","/api/pro/selection","/api/pro/drift","/api/live/interfaces","/api/live/start","/api/live/session","/api/live/stop","/api/investigations"):
        if endpoint not in js: raise AssertionError("Frontend endpoint missing: "+endpoint)
    if "s.prediction_order.map" not in js or "s.metrics.metric_policy" not in js or "run?.operational_metrics" not in js:
        raise AssertionError("Pro AI views must show verified Unknown-as-error metrics and the Unknown prediction column")
    for artifact in ("/api/research/pro/cira_grouped_cohort_v1/RESULT.json",
                     "/api/research/pro/cira_grouped_cohort_v1/REPORT.md",
                     "/api/research/pro/cira_grouped_cohort_v1/VERIFICATION.json"):
        if artifact not in js: raise AssertionError("Grouped-cohort research artifact missing from Experiments UI: "+artifact)
    run_dir=ROOT/"research/pro/cira_grouped_cohort_v1"
    for artifact in ("RESULT.json","REPORT.md","VERIFICATION.json","model.joblib","test_predictions.npz",
                     "fit_identities.txt","validation_identities.txt","test_identities.txt"):
        if not (run_dir/artifact).is_file(): raise AssertionError("Grouped-cohort run artifact missing: "+artifact)
    for marker in ("function monitorPage()", "liveCaptureForm", "liveConsent", "Bắt đầu giám sát", "Dừng giám sát", "60 giây gần nhất", "Cổng 443 chỉ là một ứng viên", "bộ đệm hữu hạn", "/api/live/active", "/api/session/", "liveFlowPager", "sort=newest", "Không được lưu".lower()):
        if marker.lower() not in js.lower(): raise AssertionError("Vietnamese live-monitor control or limitation is missing: "+marker)
    if "not_run_no_compatible_pcap_model" not in (ROOT/"backend/pro/pcap.py").read_text(encoding="utf-8"): raise AssertionError("PCAP compatibility guard missing")
    if "DoHMeter-compatible 28-feature output" not in (ROOT/"PRO_DEMO_SCRIPT.md").read_text(encoding="utf-8"): raise AssertionError("PCAP model validation boundary missing from demo guide")
    if "PCAP-labeled validation is still required" not in js or "no labeled-PCAP quality validation" not in (ROOT/"PRO_API.md").read_text(encoding="utf-8"): raise AssertionError("PCAP model validation boundary missing from UI/API guide")
    node=shutil.which("node")
    if not node: raise AssertionError("Node.js is required to syntax-check frontend and screenshot driver scripts")
    subprocess.check_call([node,"--check",str(ROOT/"frontend/app.js")])
    subprocess.check_call([node,"--check",str(ROOT/"backend/capture_ui_screenshots.mjs")])
    print("Frontend route check passed:",len(pages),"navigation pages; handlers, endpoints and JavaScript syntax checked.")

if __name__=="__main__": main()
