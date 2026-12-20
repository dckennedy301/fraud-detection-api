"""Save the running API's data next to the static site, so its pages still work
when the server is offline: model info, the Model health data and a recording of
every replay hour.

Usage: python deploy/save_snapshots.py http://127.0.0.1:8001 dist/site
"""

import json
import sys
import urllib.request
from pathlib import Path


def get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + "/" + path, timeout=30) as res:
        return json.load(res)


def main() -> None:
    base, out = sys.argv[1], Path(sys.argv[2])
    (out / "model-info.json").write_text(json.dumps(get(base, "model-info")))
    try:
        (out / "monitoring-snapshot.json").write_text(json.dumps(get(base, "monitoring.json")))
    except Exception as exc:  # monitoring is optional (MONITORING_DB unset)
        print(f"warning: no monitoring snapshot ({exc})")
    first = get(base, "replay?hour=0")
    hours = [first] + [get(base, f"replay?hour={h}") for h in range(1, first["hours"])]
    (out / "replay-snapshot.json").write_text(json.dumps({"hours": hours}, separators=(",", ":")))
    print(f"Saved model info, monitoring and {len(hours)} replay hours to {out}")


if __name__ == "__main__":
    main()
