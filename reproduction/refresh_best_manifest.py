"""Finalize file hashes and structural acceptance for BEST_RECONSTRUCTION."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'output'/'BEST_RECONSTRUCTION'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    tables=[DEST/'tables'/f'table_{i:02d}_reproduced.csv' for i in range(1,16)]
    figures=[DEST/'figures'/f for f in []]
    figure_pngs=[p for p in (DEST/'figures').glob('figure_*.png')]
    active_pngs=list((DEST/'active_figures'/'figures').glob('figure_*.png'))
    active_svgs=list((DEST/'active_figures').glob('figure_*_active.svg'))
    acceptance=json.loads((DEST/'experiment'/'ACCEPTANCE.json').read_text(encoding='utf-8'))
    missing=[str(p.relative_to(DEST)) for p in tables if not p.exists()]
    if len(figure_pngs)<10: missing.append(f'paper-layout figures: expected 10 PNG, got {len(figure_pngs)}')
    if len(active_pngs)!=5: missing.append(f'active Layer-2 figures: expected 5 PNG, got {len(active_pngs)}')
    if len(active_svgs)!=5: missing.append(f'active Layer-2 SVGs: expected 5, got {len(active_svgs)}')
    if acceptance.get('status')!='passed' or len(acceptance.get('models',{}))!=5:
        missing.append('five-model active acceptance record is not passed')
    if missing: raise RuntimeError('BEST_RECONSTRUCTION acceptance failed: '+ '; '.join(missing))
    files=[p for p in DEST.rglob('*') if p.is_file() and p.name!='BEST_RECONSTRUCTION_MANIFEST.json']
    manifest={
      'built_utc':datetime.now(timezone.utc).isoformat(),
      'status':'technical_reconstruction_verified_exact_author_reproduction_not_verified',
      'tables_1_to_15_present':len(tables), 'paper_layout_figures_png':len(figure_pngs),
      'active_layer2_figures_png':len(active_pngs), 'active_layer2_figures_svg':len(active_svgs),
      'active_model_count':len(acceptance['models']), 'acceptance_path':'experiment/ACCEPTANCE.json',
      'test_selection_policy':'locked manifests; validation-only selection; test is descriptive',
      'file_count':len(files), 'files_sha256':{str(p.relative_to(DEST)):sha(p) for p in files}}
    (DEST/'BEST_RECONSTRUCTION_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='files_sha256'},indent=2))

if __name__=='__main__': main()
