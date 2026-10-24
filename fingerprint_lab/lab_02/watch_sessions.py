"""watch_sessions.py — is each launched Kaggle session alive? Read-only: status + log silence.

  python watch_sessions.py qphulong/fp-rate-screen phlongquan/fp-rate-screen
  python watch_sessions.py qphulong/fp-rate-screen --quiet-min 15 --stall-min 45 --tail 3

Per notebook (its latest version): the Kaggle status, how long the session has printed nothing at
all, and how long since its last progress line (heartbeats excluded). Every notebook built here
prints "session started <UTC>" first and a heartbeat every 5 min (build_kaggle_notebook.HEARTBEAT),
so on a RUNNING session:
  silent  > --quiet-min : not even a heartbeat -> the kernel is probably dead or frozen
  no progress > --stall-min : heartbeats only  -> the work may be hung (lab_01's fp-rate-screen v2)
The live log stream replays the session's log from the start; it is read for at most --read-s
seconds per notebook. Tokens: ~/.kaggle/accounts/<owner>.token (never printed).
"""
import argparse
import datetime as dt
import os
import re
import threading

START_RE = re.compile(r"session started (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")


def api_for(owner):
    from kaggle.api.kaggle_api_extended import KaggleApi
    os.environ["KAGGLE_API_TOKEN"] = os.path.expanduser(f"~/.kaggle/accounts/{owner}.token")
    api = KaggleApi()
    api.authenticate()
    return api


def status(api, owner, slug):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    with api.build_kaggle_client() as k:
        r = ApiGetKernelSessionStatusRequest()
        r.user_name, r.kernel_slug = owner, slug
        s = k.kernels.kernels_api_client.get_kernel_session_status(r)
    return str(s.status).split(".")[-1], (s.failure_message or "").strip()


def read_log(api, ref, read_s):
    """Events {stream_name, time (s since start), data} seen within read_s seconds."""
    events, err = [], []

    def pull():
        try:
            for e in api.kernels_logs_stream(ref):
                events.append(e)
        except Exception as ex:                       # noqa: BLE001
            err.append(f"{type(ex).__name__}: {ex}")

    th = threading.Thread(target=pull, daemon=True)
    th.start()
    th.join(read_s)
    return list(events), (err[0] if err else None)


def summarize(events, now):
    lines = [(float(e.get("time") or 0.0), str(e.get("data") or "")) for e in events]
    lines = [(t, d) for t, d in lines if d.strip()]
    start = next((dt.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
                  for _, d in lines for m in [START_RE.search(d)] if m), None)
    t_last = max((t for t, _ in lines), default=None)
    t_prog = max((t for t, d in lines if "[heartbeat]" not in d), default=None)
    up = (now - start).total_seconds() if start else None
    return dict(start=start, up_min=up / 60 if up is not None else None,
                quiet_min=(up - t_last) / 60 if up is not None and t_last is not None else None,
                stall_min=(up - t_prog) / 60 if up is not None and t_prog is not None else None,
                n=len(lines), last=[d.strip() for _, d in lines if "[heartbeat]" not in d])


def verdict(st, fail, s, a):
    if st == "ERROR":
        return "FAILED: " + (fail[:200] or "no message")
    if st in ("COMPLETE", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
        return st.lower()
    if st == "QUEUED":
        return "queued"
    if not s["n"]:
        return "running, nothing logged yet"
    if s["start"] is None:
        return "running (no start stamp: notebook built before the heartbeat was added)"
    if s["quiet_min"] > a.quiet_min:
        return f"SUSPICIOUS: silent for {s['quiet_min']:.0f} min, not even a heartbeat (kernel dead?)"
    if s["stall_min"] > a.stall_min:
        return f"SUSPICIOUS: no progress for {s['stall_min']:.0f} min, heartbeats only (hung?)"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="+", help="owner/slug")
    ap.add_argument("--quiet-min", type=float, default=15.0)
    ap.add_argument("--stall-min", type=float, default=45.0)
    ap.add_argument("--read-s", type=float, default=20.0)
    ap.add_argument("--tail", type=int, default=2, help="last progress lines to show")
    a = ap.parse_args()
    for ref in a.notebooks:
        owner, slug = ref.split("/", 1)
        try:
            api = api_for(owner)
            st, fail = status(api, owner, slug)
            events, err = read_log(api, ref, a.read_s) if st not in ("QUEUED",) else ([], None)
        except Exception as ex:                       # noqa: BLE001
            print(f"{ref}: could not query ({type(ex).__name__}: {ex})")
            continue
        s = summarize(events, dt.datetime.now(dt.timezone.utc))
        f = lambda v: "-" if v is None else f"{v:.0f}"   # noqa: E731
        print(f"{ref}: {st} | up {f(s['up_min'])} min | silent {f(s['quiet_min'])} min | "
              f"no progress {f(s['stall_min'])} min | {s['n']} lines | {verdict(st, fail, s, a)}"
              + (f" | log read error: {err}" if err else ""))
        for line in s["last"][-a.tail:]:
            print("    " + line[:160])


if __name__ == "__main__":
    main()
