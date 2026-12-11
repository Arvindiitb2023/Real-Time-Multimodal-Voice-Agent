"""Frame VAD + endpointing state machine with speculative end-of-turn."""
import numpy as np

try:
    import webrtcvad
except Exception:  # optional dependency
    webrtcvad = None


class FrameVAD:
    def __init__(self, cfg):
        self.cfg = cfg
        use = webrtcvad is not None and cfg.vad_backend in ("auto", "webrtc")
        self.w = webrtcvad.Vad(2) if use else None
        self.floor = 200.0          # adaptive noise floor (RMS)
        self.boost = 1.0            # >1 while the assistant is speaking (echo / false-barge protection)

    @property
    def name(self):
        return "webrtcvad" if self.w else "energy"

    def is_voiced(self, frame: bytes, adapt: bool) -> bool:
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        if self.w:
            voiced = rms > self.cfg.energy_min * 0.5 * self.boost and self.w.is_speech(frame, self.cfg.in_rate)
        else:
            voiced = rms > max(self.cfg.energy_min, self.floor * 3.0) * self.boost
        if adapt and not voiced:
            self.floor = min(3000.0, 0.97 * self.floor + 0.03 * rms)
        return voiced


class Endpointer:
    """
    Events emitted per frame:
      start     - speech confirmed (after start_ms of voiced audio)
      spec_end  - silence >= spec_ms: SPECULATIVE end of turn (pipeline starts now)
      resume    - speech came back after a spec_end (speculative turn should be cancelled)
      end       - silence >= hang_ms: utterance closed
    """
    IDLE, SPEECH = 0, 1

    def __init__(self, cfg, vad: FrameVAD):
        f = cfg.frame_ms
        self.vad = vad
        self.start_n = max(1, cfg.start_ms // f)
        self.resume_n = max(1, cfg.resume_ms // f)
        self.hang_n = max(1, cfg.hang_ms // f)
        self.spec_n = min(max(1, cfg.spec_ms // f), self.hang_n)
        self.frame_s = f / 1000.0
        self.state = self.IDLE
        self.vrun = self.sil = 0
        self.spec_fired = False

    @property
    def in_speech(self):
        return self.state == self.SPEECH

    def process(self, frame: bytes):
        ev = []
        voiced = self.vad.is_voiced(frame, adapt=self.state == self.IDLE)
        if self.state == self.IDLE:
            self.vrun = self.vrun + 1 if voiced else 0
            if self.vrun >= self.start_n:
                self.state, self.sil, self.spec_fired, self.vrun = self.SPEECH, 0, False, 0
                ev.append("start")
        else:
            if voiced:
                self.sil = 0
                self.vrun += 1
                if self.spec_fired and self.vrun >= self.resume_n:
                    self.spec_fired = False
                    ev.append("resume")
            else:
                self.vrun = 0
                self.sil += 1
                if not self.spec_fired and self.sil >= self.spec_n:
                    self.spec_fired = True
                    ev.append("spec_end")
                if self.sil >= self.hang_n:
                    self.state = self.IDLE
                    ev.append("end")
        return ev
