# Deployment

| Part | Where | What |
|---|---|---|
| Demo and Model health pages | `https://fraud.dckennedy.co.za` (Elitehost, static files) | `index.html` and `monitoring.html` from `src/fraud_detection/static/`, pointed at the API's public URL |
| Scoring API | A home PC, in Docker, published with Tailscale Funnel on port 8443 | FastAPI + XGBoost model + recipient store (`compose.yaml`, service `api`) |
| Daily scoring job | Same PC, second container | Simulated traffic for monitoring (`compose.yaml`, service `monitor`) |

The same PC also runs the credit-risk API (127.0.0.1:8000, Funnel port 443), so this
one uses 127.0.0.1:8001 and Funnel port 8443. Elitehost's shared CPUs can't run current
NumPy wheels, so only static files live there.

When the PC is offline, the demo page plays a recording of the replay saved by
`make site`, and the Model health page shows its saved snapshot. Both say so.

## 1. API on the PC (Docker)

```bash
make up        # build the image, start the API on 127.0.0.1:8001 and the daily job
curl localhost:8001/health
```

The image includes the live model from `models/` (model, thresholds, report, monitoring
reference, test-day holdout for the replay, and `recipients.db`), so train and promote
before `make up`. Both containers share the `monitoring-data` volume (the score log).
On first start the job back-fills 90 days, then scores each new day once.
`docker logs fraud-detection-monitor` shows it. `docker compose down -v` deletes the log.

CORS allows only `https://fraud.dckennedy.co.za`. `/score` is limited to 60 requests a
minute per visitor and `/replay` to 120.

## 2. Publish it with Tailscale Funnel

Funnel allows ports 443, 8443 and 10000. On the PC, once:

```bash
sudo tailscale funnel --bg --https=8443 http://127.0.0.1:8001   # persists across reboots
tailscale funnel status
curl https://srv-diag.tailfab441.ts.net:8443/health
```

(From the PC itself, add `--resolve srv-diag.tailfab441.ts.net:8443:<public ip>` or test
from another device: Funnel traffic from the same machine can hang.)

## 3. Pages on Elitehost

```bash
make site      # dist/fraud-detection-website-YYYY-MM-DD.tar.gz, API URL baked in
```

`make site` needs the API running locally: it saves `model-info.json`, the monitoring
snapshot and a recording of all 72 replay hours next to the pages.

In cPanel:
1. **Domains**: create `fraud.dckennedy.co.za` and note its document root.
2. **File Manager** → that folder → **Upload** the `.tar.gz` → **Extract** → delete the
   archive. Turn on **Settings → Show Hidden Files** to see `.htaccess`.
3. Make sure SSL is issued for the subdomain.

## Updating

- New model: `make challenger`, `make review`, and if every check passes `make promote`;
  then `make up` and `make site`. The previous model is archived in
  `models/archive/<version>/`: copy it back to roll back.
- API change: `make up`.
- Page change: `make site`, then upload and extract over the old files.
