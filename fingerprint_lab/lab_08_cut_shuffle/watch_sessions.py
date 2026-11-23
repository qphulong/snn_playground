"""watch_sessions.py — is each launched Kaggle session alive? Read-only: status + log silence.

  python watch_sessions.py qphulong/fp-rate-screen phlongquan/fp-rate-screen
  python watch_sessions.py qphulong/fp-rate-screen --quiet-min 15 --stall-min 45 --tail 3
  python watch_sessions.py qphulong/prepare-fingerprint-triplet-stdp@72-76   # several versions
  python watch_sessions.py --log kernels/launch_B2.log                       # every push in a launch log

Per notebook (its latest version, or each @version): the Kaggle status, how long the session has printed nothing at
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
import json
import os
import re
import threading

START_RE = re.compile(r"session started (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
ROW_RE, VER_RE = re.compile(r"-> (\S+/\S+) \["), re.compile(r"logged version (\d+)")


def pushes(path):
    """(notebook, version) for every row of a launch.py log that was pushed."""
    out, nb = [], None
    for line in open(path):
        m = ROW_RE.search(line)
        if m:
            nb = m.group(1)
        m = VER_RE.search(line)
        if m and nb:
            out.append((nb, int(m.group(1))))
            nb = None
    return out


def api_for(owner):
    from kaggle.api.kaggle_api_extended import KaggleApi
    os.environ["KAGGLE_API_TOKEN"] = os.path.expanduser(f"~/.kaggle/accounts/{owner}.token")
    api = KaggleApi()
    api.authenticate()
    return api


def status(api, owner, slug, version=None):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    with api.build_kaggle_client() as k:
        r = ApiGetKernelSessionStatusRequest()
        r.user_name, r.kernel_slug = owner, slug
        if version:
            r.version_label = f"v{version}"
        s = k.kernels.kernels_api_client.get_kernel_session_status(r)
    return str(s.status).split(".")[-1], (s.failure_message or "").strip()


def _events(api, owner, slug, version):
    """The session's log as {stream_name, time, data} events: live SSE while it runs (replayed
    from the start), the stored JSON log once it has ended (as kaggle's kernels_logs_stream)."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
    with api.build_kaggle_client() as k:
        r = ApiGetKernelSessionLogsStreamRequest()
        r.user_name, r.kernel_slug = owner, slug
        if version:
            r.version_label = f"v{version}"
        resp = k.kernels.kernels_api_client.get_kernel_session_logs_stream(r)
        try:
            if (resp.headers.get("Content-Type") or "").lower().startswith("text/event-stream"):
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].lstrip()
                    if payload == "END_OF_LOG":
                        return
                    try:
                        yield json.loads(payload)
                    except json.JSONDecodeError:
                        yield {"data": payload}
            else:
                body = resp.json()
                yield from (e for e in (body if isinstance(body, list) else [body]) if isinstance(e, dict))
        finally:
            resp.close()


def read_log(api, owner, slug, version, read_s):
    """Events {stream_name, time (s since start), data} seen within read_s seconds."""
    events, err = [], []

    def pull():
        try:
            for e in _events(api, owner, slug, version):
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
    ap.add_argument("notebooks", nargs="*", help="owner/slug[@N or @A-B]")
    ap.add_argument("--log", help="launch.py log: watch every version it pushed")
    ap.add_argument("--quiet-min", type=float, default=15.0)
    ap.add_argument("--stall-min", type=float, default=45.0)
    ap.add_argument("--read-s", type=float, default=20.0)
    ap.add_argument("--tail", type=int, default=2, help="last progress lines to show")
    a = ap.parse_args()
    targets = []
    for ref in a.notebooks:
        nb, _, vs = ref.partition("@")
        if not vs:
            targets.append((nb, None))
            continue
        lo, hi = (int(x) for x in vs.split("-")) if "-" in vs else (int(vs), int(vs))
        targets += [(nb, v) for v in range(lo, hi + 1)]
    if a.log:
        targets += pushes(a.log)
    apis = {}
    counts = {}
    for nb, version in targets:
        owner, slug = nb.split("/", 1)
        ref = nb + (f"@v{version}" if version else "")
        try:
            api = apis.get(owner) or apis.setdefault(owner, api_for(owner))
            st, fail = status(api, owner, slug, version)
            events, err = read_log(api, owner, slug, version, a.read_s) if st != "QUEUED" else ([], None)
        except Exception as ex:                       # noqa: BLE001
            print(f"{ref}: could not query ({type(ex).__name__}: {ex})")
            counts["query failed"] = counts.get("query failed", 0) + 1
            continue
        s = summarize(events, dt.datetime.now(dt.timezone.utc))
        f = lambda v: "-" if v is None else f"{v:.0f}"   # noqa: E731
        print(f"{ref}: {st} | up {f(s['up_min'])} min | silent {f(s['quiet_min'])} min | "
              f"no progress {f(s['stall_min'])} min | {s['n']} lines | {verdict(st, fail, s, a)}"
              + (f" | log read error: {err}" if err else ""))
        for line in s["last"][-a.tail:]:
            print("    " + line[:160])
        v = verdict(st, fail, s, a).split(":")[0]
        counts[v] = counts.get(v, 0) + 1
    if len(targets) > 1:
        print("summary:", ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
