"""Create a clean product architecture diagram for the final handover."""
from pathlib import Path

APP=Path(__file__).resolve().parents[1]
OUT=APP/"research"/"active_figures"/"doh_sentinel_product_architecture.svg"
OUT.parent.mkdir(parents=True,exist_ok=True)
svg='''<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="800" viewBox="0 0 1500 800" role="img" aria-labelledby="title desc">
<title id="title">DoH Sentinel product and research architecture</title><desc id="desc">A validated CSV is evaluated by selected operational or shared-test BiLSTM model profiles, then by a DoH gate and conditional Benign versus Malicious classifier. Predictions feed labels-aware metrics, alerts, history and reports.</desc>
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#61748a"/></marker></defs>
<rect width="1500" height="800" fill="#f4f6f8"/>
<text x="56" y="56" font-family="Segoe UI,Arial,sans-serif" font-size="26" font-weight="700" fill="#1a2533">DoH Sentinel · product architecture</text>
<text x="56" y="84" font-family="Segoe UI,Arial,sans-serif" font-size="14" fill="#718092">Operational checkpoints and the locked shared-test BiLSTM variants are separate model groups.</text>
<g font-family="Segoe UI,Arial,sans-serif">
 <rect x="56" y="150" width="206" height="132" rx="12" fill="#fff" stroke="#d9e0e8" stroke-width="2"/>
 <text x="78" y="184" font-size="12" letter-spacing="1.4" font-weight="700" fill="#718095">INPUT</text><text x="78" y="218" font-size="20" font-weight="700" fill="#26374b">CSV upload</text><text x="78" y="246" font-size="13" fill="#718092">Schema · labels · metadata</text><text x="78" y="266" font-size="12" fill="#718092">Ground truth never enters features</text>
 <rect x="302" y="150" width="248" height="132" rx="12" fill="#fff" stroke="#d9e0e8" stroke-width="2"/>
 <text x="324" y="184" font-size="12" letter-spacing="1.4" font-weight="700" fill="#718095">PREPROCESSING</text><text x="324" y="218" font-size="20" font-weight="700" fill="#26374b">Saved transforms</text><text x="324" y="246" font-size="13" fill="#718092">Impute · clip · scale</text><text x="324" y="266" font-size="12" fill="#718092">No fit on uploaded rows</text>
 <rect x="590" y="128" width="335" height="102" rx="12" fill="#eaf2ff" stroke="#b7d0f4" stroke-width="2"/>
 <text x="614" y="160" font-size="12" letter-spacing="1.4" font-weight="700" fill="#426da7">OPERATIONAL PROFILES</text><text x="614" y="190" font-size="17" font-weight="700" fill="#26374b">FCN · LSTM · BiLSTM · GRU · deepRNN</text><text x="614" y="213" font-size="12" fill="#66798e">Existing product family checkpoints</text>
 <rect x="590" y="252" width="335" height="102" rx="12" fill="#e8f5ef" stroke="#b5ddc9" stroke-width="2"/>
 <text x="614" y="284" font-size="12" letter-spacing="1.4" font-weight="700" fill="#33785e">SHARED-TEST BiLSTM</text><text x="614" y="314" font-size="17" font-weight="700" fill="#26374b">Baseline · Full-fit Improved</text><text x="614" y="337" font-size="12" fill="#66798e">Fresh checkpoint pair · same locked test</text>
 <rect x="1010" y="183" width="192" height="144" rx="12" fill="#fff" stroke="#99b3d0" stroke-width="2"/>
 <text x="1032" y="216" font-size="12" letter-spacing="1.4" font-weight="700" fill="#57718b">LAYER 1</text><text x="1032" y="253" font-size="20" font-weight="700" fill="#26374b">DoH gate</text><text x="1032" y="281" font-size="14" fill="#718092">DoH / Non-DoH</text><text x="1032" y="306" font-size="12" fill="#718092">All flow rows</text>
 <rect x="1270" y="88" width="178" height="112" rx="12" fill="#f1f4f7" stroke="#d9e0e8" stroke-width="2"/>
 <text x="1292" y="121" font-size="12" letter-spacing="1.2" font-weight="700" fill="#718095">FINAL CLASS</text><text x="1292" y="155" font-size="18" font-weight="700" fill="#26374b">Non-DoH</text><text x="1292" y="179" font-size="12" fill="#718092">Gate output</text>
 <rect x="1270" y="250" width="178" height="132" rx="12" fill="#fff0f1" stroke="#ecc3c6" stroke-width="2"/>
 <text x="1292" y="283" font-size="12" letter-spacing="1.2" font-weight="700" fill="#a94f56">LAYER 2</text><text x="1292" y="318" font-size="18" font-weight="700" fill="#26374b">Benign /</text><text x="1292" y="341" font-size="18" font-weight="700" fill="#26374b">Malicious DoH</text><text x="1292" y="365" font-size="12" fill="#718092">Predicted DoH only</text>
 <rect x="990" y="486" width="458" height="206" rx="12" fill="#fff" stroke="#d9e0e8" stroke-width="2"/>
 <text x="1018" y="522" font-size="12" letter-spacing="1.4" font-weight="700" fill="#718095">OUTPUTS &amp; REVIEW</text>
 <text x="1018" y="557" font-size="17" font-weight="700" fill="#26374b">Predictions · alerts · local history</text><text x="1018" y="587" font-size="14" fill="#718092">CSV and HTML exports</text><text x="1018" y="615" font-size="14" fill="#718092">Counts · inference time · model agreement</text><text x="1018" y="643" font-size="14" fill="#718092">Scores only with supported complete labels</text><text x="1018" y="670" font-size="12" fill="#718092">Research metrics remain separate from upload metrics</text>
 <rect x="56" y="486" width="850" height="206" rx="12" fill="#fff" stroke="#d9e0e8" stroke-width="2"/>
 <text x="84" y="522" font-size="12" letter-spacing="1.4" font-weight="700" fill="#718095">DIRECT MODEL COMPARISON</text><text x="84" y="559" font-size="18" font-weight="700" fill="#26374b">Same uploaded CSV · five operational models</text><text x="84" y="590" font-size="14" fill="#718092">Optional shared-test BiLSTM Baseline vs Improved comparison</text><text x="84" y="620" font-size="14" fill="#718092">Three-class confusion matrix · Accuracy · Macro-F1 · Malicious recall/misses · time</text><text x="84" y="650" font-size="12" fill="#718092">Unlabeled input reports predictions and agreement without Accuracy/F1 ranking</text>
</g>
<g fill="none" stroke="#61748a" stroke-width="2.5" marker-end="url(#arrow)">
 <path d="M262 216 H302"/><path d="M550 196 H590"/><path d="M550 234 C570 234 570 303 590 303"/>
 <path d="M925 179 C970 179 972 221 1010 221"/><path d="M925 301 C972 301 972 288 1010 288"/>
 <path d="M1202 221 C1234 221 1233 143 1270 143"/><path d="M1202 285 H1270"/>
 <path d="M1359 200 V250"/><path d="M1359 382 V440 H1220 V486"/>
 <path d="M742 354 V430 H735 V486"/><path d="M453 282 V430 H735 V486"/>
</g>
<text x="1218" y="215" font-family="Segoe UI,Arial,sans-serif" font-size="11" fill="#718092">DoH</text>
<text x="1230" y="127" font-family="Segoe UI,Arial,sans-serif" font-size="11" fill="#718092">Non-DoH</text>
<text x="58" y="750" font-family="Segoe UI,Arial,sans-serif" font-size="12" fill="#8995a3">System diagram · no experiment values are embedded in this architecture figure.</text>
</svg>'''
OUT.write_text(svg,encoding="utf-8")
print(OUT)
