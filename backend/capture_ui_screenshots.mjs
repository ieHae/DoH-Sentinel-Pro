import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';

const APP = path.resolve(import.meta.dirname, '..');
const OUT = process.env.DOH_SENTINEL_SCREENSHOT_DIR || path.join(APP, 'runs', 'screenshots');
const BROWSER = process.argv[2] || process.env.DOH_SENTINEL_BROWSER || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const BASE = process.env.DOH_SENTINEL_URL || 'http://127.0.0.1:8766';
const TEMP_ROOT = process.env.DOH_SENTINEL_BROWSER_TMP || os.tmpdir();
const PORT = Number(process.env.DOH_SENTINEL_CDP_PORT || 9238);
const USE_EXTERNAL_BROWSER = process.env.DOH_SENTINEL_CDP_EXTERNAL === '1';
const WIDTH = 1720, HEIGHT = 1080;
await fs.mkdir(OUT, { recursive: true });

if (!globalThis.WebSocket) throw new Error('This Node runtime has no built-in WebSocket support.');
await fs.mkdir(TEMP_ROOT, { recursive: true });
const profile = await fs.mkdtemp(path.join(TEMP_ROOT, 'doh-sentinel-headless-'));
const browser = USE_EXTERNAL_BROWSER ? null : spawn(BROWSER, ['--headless=new','--disable-gpu','--disable-extensions','--disable-background-networking','--no-first-run','--no-default-browser-check',`--remote-debugging-port=${PORT}`,`--user-data-dir=${profile}`,`--window-size=${WIDTH},${HEIGHT}`,BASE], { stdio:'ignore', windowsHide:true });

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function cleanupBrowser() {
  if (browser && browser.exitCode === null && browser.signalCode === null) {
    const exited = new Promise(resolve => browser.once('exit', resolve));
    browser.kill();
    await Promise.race([exited, sleep(3000)]);
  }
  await fs.rm(profile, { recursive:true, force:true }).catch(() => {});
}
async function getTarget() {
  for (let i=0;i<100;i++) {
    try {
      const r=await fetch(`http://127.0.0.1:${PORT}/json/list`);
      if (r.ok) {
        const tabs=await r.json(); const page=tabs.find(x=>x.type==='page' && x.webSocketDebuggerUrl);
        if(page)return page;
      }
    } catch {}
    if(browser && browser.exitCode!==null)throw new Error(`Headless browser exited (${browser.exitCode}).`);
    await sleep(150);
  }
  throw new Error('Headless Edge did not expose a DevTools page.');
}
let target;
try { target=await getTarget(); }
catch (error) { await cleanupBrowser(); throw error; }
const ws=new WebSocket(target.webSocketDebuggerUrl);
try { await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true})}); }
catch (error) { await cleanupBrowser(); throw error; }
let nextId=0;const pending=new Map();
ws.addEventListener('message',event=>{const msg=JSON.parse(event.data);if(msg.id&&pending.has(msg.id)){const p=pending.get(msg.id);pending.delete(msg.id);msg.error?p.reject(new Error(msg.error.message)):p.resolve(msg.result||{})}});
function cdp(method,params={}){const id=++nextId;return new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))})}
async function evaluate(expression){const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.text||'Browser evaluation failed');return r.result?.value}
async function waitFor(expression,timeout=30000){const until=Date.now()+timeout;while(Date.now()<until){try{const v=await evaluate(expression);if(v)return v}catch{}await sleep(200)}throw new Error(`Timed out waiting for browser condition: ${expression}`)}
async function click(selector){const result=await evaluate(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)return false;e.click();return true})()`);if(!result)throw new Error(`Browser element not found: ${selector}`)}
async function setFile(selector,file){const doc=await cdp('DOM.getDocument'),node=await cdp('DOM.querySelector',{nodeId:doc.root.nodeId,selector});if(!node.nodeId)throw new Error(`File input not found: ${selector}`);await cdp('DOM.setFileInputFiles',{nodeId:node.nodeId,files:[file]});await sleep(200)}
const captures=[];
async function capture(name,route,state,scrollSelector=null){
  if(scrollSelector)await evaluate(`(()=>{const e=document.querySelector(${JSON.stringify(scrollSelector)});if(e)e.scrollIntoView({block:'start'});return true})()`);
  else await evaluate('window.scrollTo(0,0)');
  await sleep(350);
  const png=await cdp('Page.captureScreenshot',{format:'png',fromSurface:true,captureBeyondViewport:false});
  const file=path.join(OUT,`${name}.png`),bytes=Buffer.from(png.data,'base64');await fs.writeFile(file,bytes);
  const sum=crypto.createHash('sha256').update(bytes).digest('hex');
  captures.push({file:path.relative(APP,file).replaceAll('\\','/'),route,state,viewport:{width:WIDTH,height:HEIGHT},capture:'real headless Chromium viewport screenshot',bytes:bytes.length,sha256:sum});
}
async function navigate(page){await evaluate(`activate(${JSON.stringify(page)})`);await waitFor(`document.querySelector('.nav[data-page="${page}"]')?.classList.contains('active')&& !document.querySelector('.loading-page')`);await sleep(500)}
try {
  await cdp('Page.enable');await cdp('Runtime.enable');
  await cdp('Emulation.setDeviceMetricsOverride',{width:WIDTH,height:HEIGHT,deviceScaleFactor:1,mobile:false});
  await cdp('Page.navigate',{url:BASE});await waitFor(`document.querySelector('.nav[data-page="overview"]')`);await waitFor(`document.querySelector('#tfVersion')?.textContent`);
  await capture('01_overview','overview','Loaded overview with live API totals');

  await navigate('analyze');
  await click('.demo-item');await waitFor(`document.querySelector('#resultPanel:not(.hidden)')`,120000);
  await capture('02_analyze_bilstm_improved','analyze','Demo CSV analyzed with the default BiLSTM Improved profile','#resultPanel');

  const userCsv=path.join(APP,'data','demo','DoH_Sentinel_test_CSV.csv');
  await setFile('#csvFile',userCsv);await click('#runBtn');await waitFor(`document.querySelector('#resultPanel:not(.hidden)')`,120000);
  const unlabeled=await evaluate(`({hasMetrics:!!document.querySelector('#resultPanel .eval-box')})`);
  if(unlabeled.hasMetrics)throw new Error('Unlabeled CSV should show predictions without fabricated metrics.');
  await capture('03_analyze_unlabeled','analyze','Uploaded unlabeled CSV shows predictions only','#resultPanel');

  const oneClass=path.join(APP,'data','demo','doh_malicious.csv');
  await setFile('#csvFile',oneClass);await click('#runBtn');await waitFor(`document.querySelector('#resultPanel:not(.hidden) .eval-box')`,120000);
  const oneClassMetrics=await evaluate(`document.querySelector('#resultPanel')?.textContent.includes('từ đầu đến cuối')`);
  if(!oneClassMetrics)throw new Error('Single-class labeled CSV did not show end-to-end detection metrics.');
  await capture('04_analyze_single_class','analyze','Single-class malicious DoH metrics include Layer 1 gate misses','#resultPanel');

  const invalid=path.join(APP,'data','demo','demo_invalid_missing_feature.csv');
  await setFile('#csvFile',invalid);await click('#runBtn');await waitFor(`document.querySelector('#resultPanel')?.classList.contains('hidden')&&document.querySelector('#runState')?.textContent.includes('Missing required')`,30000);
  await capture('05_analyze_invalid_schema','analyze','Invalid schema reports an error and clears previous results');

  await navigate('pcap');await click('#tryPcapDemo');await waitFor(`document.querySelector('#pcapResult table tbody tr')`,120000);
  await capture('06_pcap_sample_inference','pcap','Sample PCAP parsed, inferred and displayed with flow detail','#pcapResult');

  await navigate('alerts');await waitFor(`document.querySelector('#alertBody')`);await capture('07_alerts','alerts','Recent Malicious DoH alerts and review controls');
  await navigate('history');await waitFor(`document.querySelector('.session-row')`);await capture('08_history','history','Saved analysis and comparison history');

  await navigate('models');await waitFor(`document.querySelector('.shared-model-catalog .shared-result-card')`);await capture('09_models_product_catalog','models','Five operational model families');
  await capture('10_models_bilstm_variants','models','Artifact-backed BiLSTM Baseline and Improved checkpoints','.shared-model-catalog');

  await navigate('compare');await waitFor(`document.querySelector('#lockedSharedResult .shared-result-card')`);await capture('11_compare_locked_research_test','compare','Artifact-loaded common-test metrics and 3x3 matrices');
  await click('#loadCompareDemo');await waitFor(`document.querySelector('#compareBtn')&&!document.querySelector('#compareBtn').disabled`);await click('#compareBtn');
  await waitFor(`document.querySelector('#compareState')?.textContent.includes('Completed')`,180000);
  await capture('12_compare_five_models','compare','Five product models evaluated on the same labeled CSV','#compareResults');
  await capture('13_compare_baseline_improved_upload','compare','Same-upload BiLSTM Baseline versus Improved result','#compareResults .upload-shared-result');

  await navigate('research');await waitFor(`document.querySelector('.research-tabs')`);await capture('14_research_groups','research','Separated reference, baseline, improved, alternative and shared-test groups');
  await click('.research-tabs [data-tab="artifacts"]');await waitFor(`document.querySelector('.artifact-grid .artifact')`);await capture('15_research_artifacts','research','Tables, figures, provenance and shared-test artifacts');
  await click('.research-tabs [data-tab="methods"]');await waitFor(`document.querySelector('.prose h2')`);await capture('16_research_methods','research','Protocol and claim boundaries');

  await navigate('monitor');await waitFor(`document.querySelector('#liveCaptureForm')`);
  await capture('17_network_monitor','monitor','Vietnamese live-monitor page loaded; capture was not started');

  const manifest={captured_at:new Date().toISOString(),browser_executable:path.basename(BROWSER),browser_version:await fetch(`http://127.0.0.1:${PORT}/json/version`).then(r=>r.json()).then(x=>x.Browser),application:BASE,synthetic_screenshot:false,captures};
  await fs.writeFile(path.join(OUT,'CAPTURE_MANIFEST.json'),JSON.stringify(manifest,null,2)+'\n','utf8');
  console.log(JSON.stringify({pass:true,captures:captures.length,folder:OUT,bytes:captures.reduce((n,x)=>n+x.bytes,0)}));
} finally {
  try{await cdp('Browser.close')}catch{}
  try{ws.close()}catch{}
  await cleanupBrowser();
}
