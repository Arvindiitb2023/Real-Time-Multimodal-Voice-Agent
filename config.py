"""Central configuration. Every knob can be overridden with an environment variable."""
import os
from dataclasses import dataclass


def _e(key, default):
    return type(default)(os.environ.get(key, default))


def _default_asr_backend():
    return os.environ.get("ASR_BACKEND", "openai" if os.environ.get("OPENAI_API_KEY") else "mock")


def _default_vlm_backend():
    return os.environ.get("VLM_BACKEND", "openai" if os.environ.get("OPENAI_API_KEY") else "mock")


def _default_vlm_model():
    backend = _default_vlm_backend()
    default = "claude-haiku-5-5" if backend == "claude" else "gpt-4o-mini"
    return os.environ.get("VLM_MODEL", default)


def _default_tts_backend():
    return os.environ.get("TTS_BACKEND", "openai" if os.environ.get("OPENAI_API_KEY") else "auto")


def _default_openai_base_url():
    default = "https://api.openai.com/v1" if os.environ.get("OPENAI_API_KEY") else "http://localhost:11434/v1"
    return os.environ.get("OPENAI_BASE_URL", default)


@dataclass
class Config:
    # ---- audio in -------------------------------------------------------
    in_rate: int = 16000
    frame_ms: int = 20                       # VAD frame size

    # ---- VAD / endpointing ----------------------------------------------
    vad_backend: str = _e("VAD_BACKEND", "auto")   # auto | webrtc | energy
    start_ms: int = _e("VAD_START_MS", 100)        # voiced run needed to declare speech start
    resume_ms: int = 80                            # voiced run needed to declare "user resumed"
    spec_ms: int = _e("VAD_SPEC_MS", 200)          # silence after which we SPECULATIVELY start a turn
    hang_ms: int = _e("VAD_HANG_MS", 550)          # silence after which utterance is closed for good
    preroll_ms: int = 300
    energy_min: float = _e("VAD_ENERGY_MIN", 750.0)  # absolute RMS floor (int16 units)
    barge_boost: float = _e("VAD_BARGE_BOOST", 2.5)  # VAD threshold multiplier while assistant talks

    # ---- vision ----------------------------------------------------------
    vis_max_side: int = 384          # frames larger than this are downscaled
    vis_keep: int = 24               # keyframes kept in ring buffer
    vis_change_thresh: int = 8       # dHash hamming distance (of 64) that makes a new keyframe
    vis_heartbeat_s: float = 4.0     # force a keyframe if nothing changed for this long
    vis_max_age_s: float = 30.0      # ignore keyframes older than this
    vis_max_images: int = 3          # max images sent to the VLM per turn
    vis_min_dist: int = 6            # extra images must differ at least this much
    vis_token_budget: int = 1200     # approx. image-token budget per turn

    # ---- models ----------------------------------------------------------
    asr_backend: str = _default_asr_backend()        # mock | whisper | openai
    whisper_model: str = _e("WHISPER_MODEL", "tiny.en")
    openai_asr_model: str = _e("OPENAI_ASR_MODEL", "whisper-1")
    vlm_backend: str = _default_vlm_backend()        # mock | claude | openai
    vlm_model: str = _default_vlm_model()
    openai_api_key: str = _e("OPENAI_API_KEY", "")
    openai_base_url: str = _default_openai_base_url()
    tts_backend: str = _default_tts_backend()        # auto | espeak | tone | openai
    openai_tts_model: str = _e("OPENAI_TTS_MODEL", "tts-1")
    openai_tts_voice: str = _e("OPENAI_TTS_VOICE", "nova")
    max_tokens: int = 160

    # ---- TTS streaming ---------------------------------------------------
    first_chunk_words: int = 4       # flush the first TTS chunk after this many words
    max_chunk_words: int = 14
    max_lead_s: float = 0.25         # how far ahead of real-time playback we let audio run

    # ---- misc ------------------------------------------------------------
    metrics_file: str = _e("METRICS_FILE", "metrics.jsonl")
    history_turns: int = 8

    @property
    def frame_samples(self):
        return self.in_rate * self.frame_ms // 1000

    @property
    def frame_bytes(self):
        return self.frame_samples * 2


CFG = Config()
