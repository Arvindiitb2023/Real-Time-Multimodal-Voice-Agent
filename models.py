"""Pluggable ASR / VLM / TTS backends. Mock backends make the whole pipeline run with zero downloads."""
import asyncio
import io
import os
import re
import shutil
import struct
import time
import wave

import numpy as np


# ============================== ASR ======================================
class MockASR:
    name = "mock"

    def transcribe(self, pcm: bytes) -> str:
        return "what do you see right now"


class WhisperASR:
    name = "faster-whisper"

    def __init__(self, cfg):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")
        self.transcribe(b"\x00\x00" * 16000)            # warm-up

    def transcribe(self, pcm: bytes) -> str:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segs, _ = self.m.transcribe(x, language="en", beam_size=1, without_timestamps=True,
                                    condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


class OpenAIASR:
    """Speech-to-text via OpenAI Audio Transcriptions API."""
    name = "openai-asr"

    def __init__(self, cfg):
        from openai import OpenAI
        api_key = cfg.openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.c = OpenAI(api_key=api_key, base_url=cfg.openai_base_url or None)
        self.cfg = cfg

    def transcribe(self, pcm: bytes) -> str:
        if len(pcm) < int(self.cfg.in_rate * 2 * 0.25):    # ignore <250 ms blips
            return ""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        if float(np.sqrt(np.mean(x * x))) < self.cfg.energy_min * 0.6:
            return ""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.cfg.in_rate)
            wf.writeframes(pcm)
        res = self.c.audio.transcriptions.create(
            model=self.cfg.openai_asr_model,
            file=("speech.wav", buf.getvalue(), "audio/wav"),
            language="en",
        )
        return (getattr(res, "text", "") or "").strip()


# ============================== VLM ======================================
SYSTEM = ("You are a real-time voice assistant that can see through the user's live camera. "
          "Images are chronological snapshots; the LAST one is the current view. "
          "Answer in one or two short, natural spoken sentences. Plain text only: no markdown, lists or emoji.")


def _color_name(rgb):
    r, g, b = rgb
    return ["red", "green", "blue"][int(np.argmax(rgb))] if max(rgb) - min(rgb) > 25 else "grey"


class MockVLM:
    name = "mock"

    async def stream(self, history, text, images):
        if images:
            cur = images[-1]
            bright = "bright" if sum(cur.mean_rgb) / 3 > 110 else "dark"
            reply = (f"I can see {len(images)} recent camera frame{'s' if len(images) != 1 else ''}. "
                     f"The current view looks {bright} and mostly {_color_name(cur.mean_rgb)}. You said: {text}.")
        else:
            reply = f"I don't have any camera frames yet. You said: {text}."
        for w in reply.split():
            await asyncio.sleep(0.008)
            yield w + " "


def _hist_msgs(history):
    out = []
    for u, a in history:
        out += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return out


class ClaudeVLM:
    name = "claude"

    def __init__(self, cfg):
        import anthropic
        self.c = anthropic.AsyncAnthropic()
        self.cfg = cfg

    async def stream(self, history, text, images):
        now = time.monotonic()
        content = []
        for f in images:
            content.append({"type": "text", "text": f"[camera frame, {now - f.ts:.1f}s ago]"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f.b64()}})
        content.append({"type": "text", "text": text})
        msgs = _hist_msgs(history) + [{"role": "user", "content": content}]   # images only on the current turn
        async with self.c.messages.stream(model=self.cfg.vlm_model, max_tokens=self.cfg.max_tokens,
                                          system=SYSTEM, messages=msgs) as s:
            async for t in s.text_stream:
                yield t


class OpenAICompatVLM:
    """OpenAI API or any OpenAI-compatible server (vLLM / Ollama / llama.cpp)."""
    name = "openai-compat"

    def __init__(self, cfg):
        from openai import AsyncOpenAI
        api_key = cfg.openai_api_key or os.environ.get("OPENAI_API_KEY") or "local"
        base_url = cfg.openai_base_url or None
        self.c = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.name = "openai" if (base_url is None or "api.openai.com" in base_url) else "openai-compat"
        self.cfg = cfg

    async def stream(self, history, text, images):
        now = time.monotonic()
        content = []
        for f in images:
            content.append({"type": "text", "text": f"[camera frame, {now - f.ts:.1f}s ago]"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + f.b64()}})
        content.append({"type": "text", "text": text})
        msgs = [{"role": "system", "content": SYSTEM}] + _hist_msgs(history) + [{"role": "user", "content": content}]
        token_arg = (
            {"max_completion_tokens": self.cfg.max_tokens}
            if self.name == "openai" and self.cfg.vlm_model.startswith(("o1", "o3", "o4", "gpt-5"))
            else {"max_tokens": self.cfg.max_tokens}
        )
        s = await self.c.chat.completions.create(model=self.cfg.vlm_model, messages=msgs,
                                                 stream=True, **token_arg)
        async for ch in s:
            if ch.choices and ch.choices[0].delta.content:
                yield ch.choices[0].delta.content


# ============================== TTS ======================================
class ToneTTS:
    """Offline fallback: each word becomes a short pitched blip (babble). Lets the pipeline run anywhere."""
    name = "tone"
    rate = 22050

    async def stream(self, text):
        r = self.rate
        step = r * 20 // 1000
        for w in text.split():
            dur = 0.06 + 0.03 * min(len(w), 8)
            f0 = 160 + (sum(map(ord, w)) % 7) * 28
            t = np.arange(int(r * dur)) / r
            env = np.clip(np.minimum(t / 0.01, (dur - t) / 0.02), 0, 1)
            sig = 0.25 * env * (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(4 * np.pi * f0 * t))
            gap = 0.15 if w[-1] in ".,!?;:" else 0.04
            pcm = np.concatenate([sig, np.zeros(int(r * gap))])
            pcm = (pcm * 32767).astype("<i2").tobytes()
            for i in range(0, len(pcm), step * 2):
                yield pcm[i:i + step * 2]
                await asyncio.sleep(0)


class EspeakTTS:
    """Real (robotic) speech via espeak-ng, streamed from the subprocess' stdout as it is produced."""
    name = "espeak-ng"
    rate = 22050

    def __init__(self, wpm=175):
        self.wpm = wpm

    async def stream(self, text):
        p = await asyncio.create_subprocess_exec(
            "espeak-ng", "--stdout", "-v", "en-us", "-s", str(self.wpm),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            p.stdin.write(text.encode())
            await p.stdin.drain()
            p.stdin.close()
            await p.stdout.readexactly(44)                  # skip WAV header
            carry = b""
            while True:
                b = await p.stdout.read(1764)               # ~40 ms
                if not b:
                    break
                b = carry + b
                n = len(b) // 2 * 2
                carry = b[n:]
                if n:
                    yield b[:n]
        except asyncio.IncompleteReadError:
            return
        finally:
            if p.returncode is None:
                p.kill()
            await p.wait()


class OpenAITTS:
    """OpenAI streaming TTS (24 kHz 16-bit mono PCM)."""
    name = "openai-tts"
    rate = 24000

    def __init__(self, cfg):
        from openai import AsyncOpenAI
        api_key = cfg.openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.c = AsyncOpenAI(api_key=api_key, base_url=cfg.openai_base_url or None)
        self.model = cfg.openai_tts_model
        self.voice = cfg.openai_tts_voice

    async def stream(self, text):
        if not any(ch.isalnum() for ch in text):
            return
        carry = b""
        async with self.c.audio.speech.with_streaming_response.create(
            model=self.model, voice=self.voice, response_format="pcm", input=text
        ) as resp:
            async for chunk in resp.iter_bytes(1920):
                b = carry + chunk
                n = len(b) // 2 * 2
                carry = b[n:]
                if n:
                    yield b[:n]


# ============================== helpers ==================================
class ClauseChunker:
    """Turns a token stream into speakable chunks. First chunk is short (low TTFAB), later ones follow clauses."""

    def __init__(self, first_words=4, max_words=14):
        self.buf, self.n_sent = "", 0
        self.first_words, self.max_words = first_words, max_words

    def feed(self, delta):
        self.buf += delta
        out = []
        while (c := self._cut()):
            out.append(c)
        return out

    def _cut(self):
        limit = self.first_words if self.n_sent == 0 else self.max_words
        for i, m in enumerate(re.finditer(r"\S+\s", self.buf)):
            w, n = m.group().strip(), i + 1
            if (w[-1] in ".!?" and n >= 2) or (w[-1] in ",;:" and n >= (3 if self.n_sent == 0 else 6)) or n >= limit:
                return self._take(m.end())
        return None

    def _take(self, end):
        c, self.buf = self.buf[:end].strip(), self.buf[end:]
        self.n_sent += 1
        return c

    def flush(self):
        c, self.buf = self.buf.strip(), ""
        return [c] if c else []


class Models:
    def __init__(self, cfg):
        self.asr = {"whisper": lambda: WhisperASR(cfg), "openai": lambda: OpenAIASR(cfg)}.get(
            cfg.asr_backend, MockASR)()
        self.vlm = {"claude": lambda: ClaudeVLM(cfg), "openai": lambda: OpenAICompatVLM(cfg)}.get(
            cfg.vlm_backend, MockVLM)()
        if cfg.tts_backend == "openai":
            self.tts = OpenAITTS(cfg)
        elif cfg.tts_backend == "espeak" or (cfg.tts_backend == "auto" and shutil.which("espeak-ng")):
            self.tts = EspeakTTS()
        else:
            self.tts = ToneTTS()
