"""watch_shuf.py — poll phlongquan v16 (shuffled control, B seed 1234) until it ends; then fetch its checkpoint + history."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_sessions as w
import fetch_outputs as f

OWNER, SLUG, V = "phlongquan", "ann-backend-triplet-fingerprints", 16
api = w.api_for(OWNER)
while True:
    try:
        s, fail = w.status(api, OWNER, SLUG, V)
    except Exception as e:  # noqa: BLE001
        s, fail = f"poll error {e}", ""
    print(time.strftime("%H:%M:%S"), f"{OWNER} v{V}", s, fail or "", flush=True)
    if any(k in str(s) for k in ("COMPLETE", "ERROR", "CANCEL", "FAIL")):
        break
    time.sleep(300)
if "COMPLETE" in str(s):
    f.NOTEBOOK[OWNER] = (SLUG,)
    for x in f.list_files(OWNER, V):
        if x.file_name.endswith(".pt") or x.file_name.startswith("history"):
            f.download(x.url, f"leak_data/backend/v{V}_{x.file_name}")
            print("fetched", x.file_name, flush=True)
