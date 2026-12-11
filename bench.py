"""
Headless benchmark: streams synthetic speech + camera frames over the real WebSocket and measures
  * TTFAB  - last speech frame sent  -> first audio byte received
  * barge-in - first interrupting speech frame sent -> 'interrupt' message received
  * stale audio - audio bytes of the cancelled turn arriving AFTER the interrupt (must be 0)
Usage:  python bench.py [--trials 5] [--url ws://localhost:8000/ws]   (spawns its own mock server if no --url)
"""
import argparse, asyncio, io, json, os, socket, statistics as st, struct, subprocess, sys, time
import numpy as np, websockets
from PIL import Image

FR = 320          # samples per 20 ms @16k
rng = np.random.default_rng(0)


def speech_frame():
    return b"\x01" + (rng.normal(0, 4500, FR)).astype("<i2").tobytes()


def silence_frame():
    return b"\x01" + (rng.normal(0, 40, FR)).astype("<i2").tobytes()


def jpeg(i):
    arr = np.zeros((240, 320, 3), np.uint8); arr[:, :, i % 3] = 60 + (i * 37) % 180
    arr[(i * 17) % 200:(i * 17) % 200 + 40, 50:150] = 255
    b = io.BytesIO(); Image.fromarray(arr).save(b, "JPEG", quality=60); return b"\x02" + b.getvalue()


class Client:
    def __init__(self, ws): self.ws, self.q = ws, asyncio.Queue()

    async def reader(self):
        async for m in self.ws:
            t = time.monotonic()
            if isinstance(m, bytes): self.q.put_nowait((t, "audio", struct.unpack(">I", m[1:5])[0]))
            else:
                j = json.loads(m); self.q.put_nowait((t, j["type"], j))

    async def feed(self, gen, secs, stop=None):
        t = time.monotonic(); n = int(secs / 0.02)
        for _ in range(n):
            await self.ws.send(gen())
            t += 0.02; await asyncio.sleep(max(0, t - time.monotonic()))
            if stop and stop.is_set(): break

    async def wait(self, kind, timeout=10):
        end = time.monotonic() + timeout
        while True:
            t, k, p = await asyncio.wait_for(self.q.get(), max(0.01, end - time.monotonic()))
            if k == kind: return t, p


async def main(url, trials):
    async with websockets.connect(url, max_size=None) as ws:
        c = Client(ws); rd = asyncio.create_task(c.reader())
        _, hello = await c.wait("hello"); print("backends:", hello["backends"])
        for i in range(8): await ws.send(jpeg(i)); await asyncio.sleep(0.05)
        await c.feed(silence_frame, 0.6)
        ttfab, barge, stale, ttfab_srv, cancel_srv = [], [], [], [], []
        for k in range(trials):
            while not c.q.empty(): c.q.get_nowait()
            await ws.send(jpeg(k + 10))
            await c.feed(speech_frame, 1.0); t_last = time.monotonic()
            stop = asyncio.Event()
            sil = asyncio.create_task(c.feed(silence_frame, 3.0, stop))
            t_a, _ = await c.wait("audio"); ttfab.append((t_a - t_last) * 1000)
            _, met = await c.wait("metrics"); ttfab_srv.append(met["ttfab_from_last_speech_ms"])
            stop.set(); await sil
            await asyncio.sleep(0.4)                                   # let it speak for a bit
            while not c.q.empty(): c.q.get_nowait()
            t_b = time.monotonic(); stop2 = asyncio.Event()
            talk = asyncio.create_task(c.feed(speech_frame, 1.0, stop2))
            t_i, intr = await c.wait("interrupt"); barge.append((t_i - t_b) * 1000)
            _, bi = await c.wait("barge_in"); cancel_srv.append(bi["detect_to_cancelled_ms"])
            await asyncio.sleep(0.3)
            n_stale = 0
            while not c.q.empty():
                t, kk, p = c.q.get_nowait()
                if kk == "audio" and t > t_i and p <= intr["turn"]: n_stale += 1
            stale.append(n_stale)
            await talk
            await c.feed(silence_frame, 0.7)
            try: await c.wait("turn_done", 12)                         # new turn spawned by the interrupting speech
            except Exception: pass
            await c.feed(silence_frame, 0.5)
            print(f"trial {k+1}: TTFAB {ttfab[-1]:.0f} ms (server {ttfab_srv[-1]:.0f}) | barge-in {barge[-1]:.0f} ms "
                  f"(server detect->cancelled {cancel_srv[-1]:.1f}) | stale chunks {n_stale}")
        rd.cancel()
    f = lambda a: f"mean {st.mean(a):.0f} / max {max(a):.0f} ms"
    print("\n== summary ==")
    print("TTFAB from last speech frame :", f(ttfab))
    print("Barge-in -> flush received   :", f(barge), "(includes the VAD confirm window)")
    print("Stale audio after interrupt  :", sum(stale), "chunks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--trials", type=int, default=5)
    a = ap.parse_args(); srv = None
    if not a.url:
        s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
        env = dict(os.environ, VAD_BACKEND="energy", METRICS_FILE="bench_metrics.jsonl")
        srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(port), "--log-level", "warning"], env=env)
        a.url = f"ws://127.0.0.1:{port}/ws"; time.sleep(2.0)
    try: asyncio.run(main(a.url, a.trials))
    finally:
        if srv: srv.terminate()
