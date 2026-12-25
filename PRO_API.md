# DoH Sentinel Pro API

All endpoints bind to `127.0.0.1:8766`; the service is not exposed on LAN. No client authentication is provided because this is a local demo tool.

| Method | Endpoint | Purpose | Limits/notes |
|---|---|---|---|
| GET | `/api/status` | Capability and model status | States live/PCAP model limitations explicitly |
| GET | `/api/pro/datasets` | Dataset provenance registry | Includes local hashes and not-downloaded sources |
| GET | `/api/pro/registry` | Versioned candidate/active model registry | Candidate does not auto-activate |
| GET | `/api/pro/model` | Direct 3-class run manifest and metrics | In-dataset; raw-CSV split, same source family previously studied |
| POST | `/api/pro/direct3` | Multipart CSV inference, optional metrics, drift, explanations | 100 MB, 250k rows, exact CIRA 28-feature schema |
| GET | `/api/pro/export/{token}` | One-time computed prediction CSV | In-memory, at most 3 exports; download consumes token |
| POST | `/api/pcap/analyze` | PCAP/PCAPNG parsing plus DoHMeter 28-feature experimental inference | 100 MB, 2m packets, 100k flows; no labeled-PCAP evaluation |
| GET | `/api/pcap/export/{token}` | One-time transport or DoHMeter feature/prediction CSV | In-memory, at most 3 exports |
| GET | `/api/live/interfaces` | Available interfaces and continuous capture limits | Npcap on Windows |
| POST | `/api/live/start`, `/api/live/stop?id=...` | Start or stop continuous capture | The selected interface requires per-session consent |
| GET | `/api/live/active`, `/api/live/session?id=...` | Read capture state and counters | Completed flows are stored with the session |
| GET | `/api/pro/drift` | Persistent aggregate drift summaries | Latest 100 in local SQLite; survives restart; no filename, IP, row values or raw captures |
| GET | `/api/investigations?session_id=...` | Build host/time correlation clusters for one saved session | Page size 1-100; prediction-derived triage only; not a confirmed incident |
| POST | `/api/investigations/{case_key}/review` | Save review state and analyst notes | Opaque session-bound case key; open/investigating/closed; 2,000-character note limit; loopback/same-origin |
| POST | `/api/shutdown` | Graceful local shutdown | Requires `X-Pro-Shutdown` from local token file |

Malformed uploads return 4xx JSON. Filenames are reduced to their basename. Raw PCAP is never saved. HTTPS payloads are not decrypted. Port 443 is a candidate indicator only. There is no labeled-PCAP quality validation for broad operational use.
