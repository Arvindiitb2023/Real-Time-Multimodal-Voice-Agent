"""One WebSocket = one Session: VAD -> (speculative) turn -> ASR -> VLM stream -> TTS stream, with barge-in."""
import asyncio
import json
import struct
import time
from collections import deque
from dataclasses import dataclass, field

from models import ClauseChunker
from vad import Endpointer, FrameVAD
from vision import VisualBuffer

MSG_MIC, MSG_FRAME, MSG_AUDIO = 1, 2, 3     # binary type prefixes (client->server: 1,2; server->client: 3)


@dataclass
class Turn:
    id: int
    t_last_speech: float
    t_start: float
    user_text: str = ""
    full_text: str = ""
    chunks: list = field(default_factory=list)      # (audio_offset_s, text)
    audio_sent_s: float = 0.0
    play_t0: float = None
    first_audio: bool = False
    m: dict = field(default_factory=dict)


class Session:
    def __init__(self, ws, cfg, models):
        self.ws, self.cfg, self.models = ws, cfg, models
        self.vad = FrameVAD(cfg)
        self.ep = Endpointer(cfg, self.vad)
        self.vbuf = VisualBuffer(cfg)
        self.history = []                                   # [(user, assistant)]
        self.turn_id = 0
        self.turn: Turn = None
        self.task: asyncio.Task = None
        self.rx = bytearray()
        self.preroll = deque(maxlen=cfg.preroll_ms // cfg.frame_ms)
        self.utt = []
        self.lock = asyncio.Lock()

    # ------------------------------------------------------------- I/O
    async def send_json(self, **kw):
        async with self.lock:
            await self.ws.send_text(json.dumps(kw))

    async def send_bytes(self, b):
        async with self.lock:
            await self.ws.send_bytes(b)

    @property
    def turn_active(self):
        return self.task is not None and not self.task.done()

    async def run(self):
        await self.send_json(type="hello", tts_rate=self.models.tts.rate, in_rate=self.cfg.in_rate,
                             frame_ms=self.cfg.frame_ms,
                             backends=dict(vad=self.vad.name, asr=self.models.asr.name,
                                           vlm=self.models.vlm.name, tts=self.models.tts.name))
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                t = time.monotonic()
                if msg.get("bytes"):
                    b = msg["bytes"]
                    if b[0] == MSG_MIC:
                        await self.on_audio(b[1:], t)
                    elif b[0] == MSG_FRAME:
                        try:
                            self.vbuf.push(b[1:], t)
                        except Exception:
                            pass
                elif msg.get("text"):
                    await self.on_control(json.loads(msg["text"]), t)
        finally:
            if self.turn_active:
                self.task.cancel()

    async def on_control(self, m, t):
        k = m.get("type")
        if k == "text" and m.get("text", "").strip():              # typed input (no mic needed)
            if self.turn_active:
                await self.interrupt(t, "barge_in")
            self.start_turn(t, t, text=m["text"].strip())
        elif k == "cancel":
            if self.turn_active:
                await self.interrupt(t, "client_cancel")

    # ------------------------------------------------------------- audio / VAD
    async def on_audio(self, data, t):
        self.rx += data
        fb = self.cfg.frame_bytes
        while len(self.rx) >= fb:
            frame = bytes(self.rx[:fb])
            del self.rx[:fb]
            (self.utt if self.ep.in_speech else self.preroll).append(frame)
            for ev in self.ep.process(frame):
                await self.on_event(ev, t)

    async def on_event(self, ev, t):
        if ev in ("start", "resume"):
            if ev == "start":
                self.utt = list(self.preroll)
                self.preroll.clear()
                await self.send_json(type="state", state="listening")
            if self.turn_active:                                   # barge-in / speculation cancelled
                await self.interrupt(t, "barge_in" if ev == "start" else "resume")
            self.vad.boost = 1.0
        elif ev == "spec_end":
            self.start_turn(t - self.cfg.spec_ms / 1000, t, pcm=b"".join(self.utt))
        elif ev == "end":
            self.utt = []
            if self.turn_active:
                self.vad.boost = self.cfg.barge_boost

    # ------------------------------------------------------------- turn lifecycle
    def start_turn(self, t_last_speech, t_now, pcm=None, text=None):
        self.turn_id += 1
        turn = Turn(self.turn_id, t_last_speech, t_now)
        self.turn = turn
        self.task = asyncio.create_task(self.run_turn(turn, pcm, text))

    def spoken_text(self, turn):
        if turn.play_t0 is None:
            return "", True
        el = time.monotonic() - turn.play_t0
        done = [txt for off, txt in turn.chunks if off <= el]
        return " ".join(done), el < turn.audio_sent_s - 1e-3 or len(done) < len(turn.chunks)

    async def interrupt(self, t_det, reason):
        turn, task = self.turn, self.task
        spoken, cut = self.spoken_text(turn)
        # 1) tell the client to flush FIRST (it also drops any in-flight audio for this turn id)
        await self.send_json(type="interrupt", turn=turn.id, reason=reason)
        t_flush = time.monotonic()
        # 2) cancel generation (ASR wait / VLM stream / TTS subprocess)
        task.cancel()
        await asyncio.wait({task})
        t_done = time.monotonic()
        if reason == "barge_in" and turn.user_text and spoken:
            self.history.append((turn.user_text, spoken + (" [interrupted by user]" if cut else "")))
            self.history = self.history[-self.cfg.history_turns:]
        m = dict(type="barge_in", turn=turn.id, reason=reason, had_audio=turn.first_audio,
                 detect_to_flush_ms=round((t_flush - t_det) * 1000, 2),
                 detect_to_cancelled_ms=round((t_done - t_det) * 1000, 2),
                 vad_confirm_ms=self.cfg.start_ms)
        await self.send_json(**m)
        self.log(m)

    async def send_audio(self, turn, pcm):
        now = time.monotonic()
        rate = self.models.tts.rate
        if turn.play_t0 is None:
            turn.play_t0 = now
        ahead = turn.audio_sent_s - (now - turn.play_t0)
        if ahead < 0:                                   # underrun: playback clock restarts now
            turn.play_t0, ahead = now - turn.audio_sent_s, 0
        if ahead > self.cfg.max_lead_s:                 # pace to real-time so cancel stays cheap
            await asyncio.sleep(ahead - self.cfg.max_lead_s)
        await self.send_bytes(bytes([MSG_AUDIO]) + struct.pack(">I", turn.id) + pcm)
        turn.audio_sent_s += len(pcm) / 2 / rate
        if not turn.first_audio:
            turn.first_audio = True
            t = time.monotonic()
            turn.m["ttfab_from_last_speech_ms"] = round((t - turn.t_last_speech) * 1000, 1)
            turn.m["ttfab_from_endpoint_ms"] = round((t - turn.t_start) * 1000, 1)
            self.vad.boost = self.cfg.barge_boost
            await self.send_json(type="metrics", turn=turn.id, **turn.m)
            await self.send_json(type="state", state="speaking")

    async def run_turn(self, turn, pcm, text):
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        if text is None:
            text = await loop.run_in_executor(None, self.models.asr.transcribe, pcm)
            turn.m["asr_ms"] = round((time.monotonic() - t0) * 1000, 1)
        text = text.strip()
        if not text:
            self.vad.boost = 1.0
            await self.send_json(type="state", state="idle")
            return
        turn.user_text = text
        await self.send_json(type="transcript", turn=turn.id, text=text)

        images = self.vbuf.select()
        await self.send_json(type="frames_used", turn=turn.id, n=len(images),
                             tokens=sum(f.tokens for f in images),
                             stats=self.vbuf.stats, ages=[round(time.monotonic() - f.ts, 1) for f in images])
        q = asyncio.Queue()
        prod = asyncio.create_task(self.produce(turn, text, images, q))
        cons = asyncio.create_task(self.consume(turn, q))
        try:
            await asyncio.gather(prod, cons)
        finally:
            for t in (prod, cons):
                t.cancel()
            await asyncio.gather(prod, cons, return_exceptions=True)

        # keep the turn "active" until playback should have finished, so late barge-ins are still handled
        if turn.play_t0 is not None:
            await asyncio.sleep(max(0.0, turn.audio_sent_s - (time.monotonic() - turn.play_t0)))
        self.history.append((turn.user_text, turn.full_text.strip()))
        self.history = self.history[-self.cfg.history_turns:]
        self.vad.boost = 1.0
        self.log(dict(type="turn", turn=turn.id, **turn.m))
        await self.send_json(type="turn_done", turn=turn.id)
        await self.send_json(type="state", state="idle")

    async def produce(self, turn, text, images, q):
        chunker = ClauseChunker(self.cfg.first_chunk_words, self.cfg.max_chunk_words)
        t = time.monotonic()
        first = True
        async for delta in self.models.vlm.stream(self.history, text, images):
            if first:
                turn.m["vlm_first_token_ms"] = round((time.monotonic() - t) * 1000, 1)
                first = False
            turn.full_text += delta
            await self.send_json(type="assistant_delta", turn=turn.id, text=delta)
            for c in chunker.feed(delta):
                await q.put(c)
        for c in chunker.flush():
            await q.put(c)
        await q.put(None)

    async def consume(self, turn, q):
        t = time.monotonic()
        while (chunk := await q.get()) is not None:
            turn.chunks.append((turn.audio_sent_s, chunk))
            first_byte = True
            async for pcm in self.models.tts.stream(chunk):
                if first_byte and "tts_first_byte_ms" not in turn.m:
                    turn.m["tts_first_byte_ms"] = round((time.monotonic() - t) * 1000, 1)
                first_byte = False
                await self.send_audio(turn, pcm)

    def log(self, d):
        try:
            with open(self.cfg.metrics_file, "a") as f:
                f.write(json.dumps(d) + "\n")
        except Exception:
            pass
