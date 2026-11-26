"""watch_step7.py — poll lab_09 step 7 sessions (per version) until all end; never cancels."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_sessions as w

SLUG = "ann-backend-triplet-fingerprints"
RUNS = [("seed1234", "qphulong", 113), ("seed1235", "phlongquan", 14), ("seed1236", "phlongquan", 15)]
done = {}
apis = {}
while len(done) < len(RUNS):
    for name, owner, v in RUNS:
        if name in done:
            continue
        try:
            api = apis.get(owner) or apis.setdefault(owner, w.api_for(owner))
            s, fail = w.status(api, owner, SLUG, v)
        except Exception as e:  # noqa: BLE001
            s, fail = f"poll error {e}", ""
        print(time.strftime("%H:%M:%S"), name, f"{owner} v{v}", s, fail or "", flush=True)
        if any(k in str(s) for k in ("COMPLETE", "ERROR", "CANCEL", "FAIL")):
            done[name] = s
    if len(done) < len(RUNS):
        time.sleep(300)
print("ALL ENDED", done, flush=True)
