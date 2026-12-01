"""Part 3 (protocol v0.4, section 6.8.1). Download the Pan-monogenic condition-level SomaScan table.

The Pan-monogenic dashboard (https://panmonogenic.yale.edu/, Sparks et al. 2024) is a Shiny app; its
"Download table" buttons are Shiny download handlers, reachable only inside a live session. This script opens
a session over the SockJS xhr transport used by Shiny Server (multiplexed channel), reads the session id from
the server's config message and fetches session/<id>/download/<handler>.

Handlers: download_somalogic (condition-level mean serum protein levels).
Output  external/panmonogenic/<handler>.csv and MANIFEST.md entries (written by hand afterwards).
Run from the project root:  python code/aim3/00b_fetch_panmonogenic.py
"""
import json, os, random, string, sys, time, urllib.request

BASE = "https://panmonogenic.yale.edu"
OUT = "external/panmonogenic"
HANDLERS = sys.argv[1:] or ["download_somalogic"]


def rid(k, chars=string.ascii_lowercase + string.digits):
    return "".join(random.choice(chars) for _ in range(k))


def post(url, body=b""):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "text/plain"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def main():
    os.makedirs(OUT, exist_ok=True)
    root = f"{BASE}/__sockjs__/n={rid(18, string.ascii_letters + string.digits)}/{random.randint(0, 999):03d}/{rid(8)}"
    first = post(root + "/xhr")
    assert first.startswith("o"), first[:200]

    counter = [0]

    def send(msg):                                   # robust-connection messages carry a hex id: "<id>#<msg>"
        post(root + "/xhr_send", json.dumps([f"{counter[0]:X}#{msg}"]).encode()); counter[0] += 1

    send("0|o|")                                     # open multiplexed channel 0 on the app root
    init = {"method": "init", "data": {".clientdata_url_protocol": "https:", ".clientdata_url_hostname": "panmonogenic.yale.edu",
                                       ".clientdata_url_port": "", ".clientdata_url_pathname": "/", ".clientdata_url_search": "",
                                       ".clientdata_url_hash_initial": "", ".clientdata_url_hash": "", ".clientdata_pixelratio": 1,
                                       ".clientdata_singletons": "", ".clientdata_allowDataUriScheme": True,
                                       **{f".clientdata_output_{h}_hidden": False for h in HANDLERS}}}
    send("0|m|" + json.dumps(init))
    sid, t0 = None, time.time()
    while sid is None and time.time() - t0 < 90:
        r = post(root + "/xhr")
        if r.startswith("a"):
            for m in json.loads(r[1:]):
                if "sessionId" in m:
                    j = json.loads(m.split("|", 2)[2])
                    sid = (j.get("config") or {}).get("sessionId")
                    worker = (j.get("config") or {}).get("workerId", "")
                    if sid: break
    assert sid, "no session id"
    print("session", sid)
    hrefs, t0 = {}, time.time()                      # the server sends each visible download output's URL
    while len(hrefs) < len(HANDLERS) and time.time() - t0 < 180:
        r = post(root + "/xhr")
        if r.startswith("a"):
            for m in json.loads(r[1:]):
                body = m.split("|", 2)[2] if "|" in m else ""
                try:
                    j = json.loads(body)
                except ValueError:
                    continue
                for k, v in (j.get("values") or {}).items():
                    if k in HANDLERS: hrefs[k] = v
    print("download URLs:", hrefs)
    for h in HANDLERS:
        url = f"{BASE}/{hrefs[h]}" if h in hrefs else f"{BASE}/session/{sid}/download/{h}?w={worker}"
        with urllib.request.urlopen(url, timeout=300) as r:
            data = r.read()
            cd = r.headers.get("Content-Disposition", "")
        fn = cd.split("filename=")[-1].strip('"; ') if "filename=" in cd else f"{h}.csv"
        open(os.path.join(OUT, fn), "wb").write(data)
        print(h, "->", fn, len(data), "bytes")


if __name__ == "__main__":
    main()
