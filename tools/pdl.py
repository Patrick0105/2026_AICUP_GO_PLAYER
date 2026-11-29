"""Parallel ranged HTTP download with per-chunk retries (archive.org throttles single connections).
python tools/pdl.py <url> <out_file> [--conns 12] [--chunk_mb 64]"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--conns", type=int, default=12); ap.add_argument("--chunk_mb", type=int, default=64)
a = ap.parse_args()
size = int(subprocess.run(["curl", "-sSLI", a.url], capture_output=True, text=True).stdout.lower().split("content-length:")[-1].split()[0])
parts = os.path.join(os.path.dirname(os.path.abspath(a.out)), "parts")
os.makedirs(parts, exist_ok=True)
C = a.chunk_mb << 20
chunks = [(i, s, min(s + C, size) - 1) for i, s in enumerate(range(0, size, C))]
print(f"size {size/1e9:.2f} GB, {len(chunks)} chunks", flush=True)

def get(i, s, e):
    fn = os.path.join(parts, f"{i:05d}")
    need = e - s + 1
    for attempt in range(30):
        if os.path.exists(fn) and os.path.getsize(fn) == need:
            return i
        r = subprocess.run(["curl", "-sSL", "-r", f"{s}-{e}", "-o", fn, "--speed-limit", "200000", "--speed-time", "15",
                            "-m", "900", a.url], capture_output=True)
        time.sleep(1)
    raise RuntimeError(f"chunk {i} failed")

t0 = time.time(); done = 0
with ThreadPoolExecutor(a.conns) as ex:
    for f in as_completed([ex.submit(get, *c) for c in chunks]):
        f.result(); done += 1
        if done % 10 == 0 or done == len(chunks):
            print(f"{done}/{len(chunks)} {done*C/1e6/(time.time()-t0):.1f} MB/s", flush=True)
with open(a.out, "wb") as out:
    for i, _, _ in chunks:
        with open(os.path.join(parts, f"{i:05d}"), "rb") as f:
            out.write(f.read())
assert os.path.getsize(a.out) == size
for i, _, _ in chunks:
    os.remove(os.path.join(parts, f"{i:05d}"))
print("ok", a.out, flush=True)
