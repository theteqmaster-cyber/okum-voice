"""
Okum Hybrid Accent-Proof Speech-to-Text Engine & Microphone Calibration
- Tier 1 (Online): Groq Whisper Large v3 Turbo via persistent HTTP keep-alive
- Tier 2 (Offline): Local faster-whisper (CTranslate2 INT8 on CPU)
- Tier 3 (Emergency Offline Fallback): Constrained-grammar Vosk
Includes 80 Hz high-pass filtering, RMS/peak AGC normalization, hallucination filtering,
and PipeWire/ALSA microphone mute & gain diagnostics.
"""

import io
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import re
import json
import time
import wave
import threading
import subprocess
import numpy as np
import requests

try:
    from scipy.signal import butter, sosfilt
except ImportError:
    butter = None
    sosfilt = None

from services.ai_service import get_groq_api_key

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
LOCAL_WHISPER_MODEL = os.environ.get("OKUM_WHISPER_MODEL", "base")

# Bias Whisper's decoder toward Okum's natural command & system vocabulary
WHISPER_INITIAL_PROMPT = (
    "Okum, Hey Okum. "
    "Minimise windows, minimize all windows, restore windows, show desktop. "
    "Play music, pause music, stop music, next track, previous track, shuffle on, shuffle off, "
    "mini player, hide mini player, what song is this, mute music, unmute music. "
    "Volume up, volume down, set volume to fifty percent, volume half, maximum volume, "
    "mute system, unmute sound, what is the volume, mute microphone. "
    "Battery level, is laptop charging, system performance, CPU usage, memory usage, "
    "disk space, storage left, Wi-Fi status, network status, check temperature, "
    "IP address, system uptime, what time is it, today's date, screen time today, "
    "open analytics, iLearn, are you listening Okum."
)

# Common Whisper hallucinations produced on brief noise/breathing/silence
WHISPER_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks.", "thanks", "thanks for watching",
    "thanks for watching.", "thank you for watching", "thank you for watching.",
    "you", "you.", "bye", "bye.", "goodbye", "goodbye.",
    "subtitles by", "amara.org", "subscribe", "like and subscribe",
    "hmm", "hm", "uh", "um", "ah", "oh", "okay.", "ok.",
    "the end", "the end.", "silence", "music", "[music]", "(music)",
    "applause", "[applause]", "laughter", "[laughter]",
}

# Constrained grammar vocabulary for emergency Vosk fallback
VOSK_COMMAND_VOCABULARY = [
    "okum", "hey", "hello", "hi",
    "play", "pause", "stop", "resume", "next", "previous", "prev", "skip", "back",
    "music", "song", "track", "shuffle", "on", "off", "mini", "player", "floating",
    "hide", "close", "show", "what", "what's", "is", "this", "playing",
    "volume", "up", "down", "louder", "quieter", "lower", "set", "to", "percent",
    "half", "fifty", "max", "maximum", "hundred", "mute", "unmute", "system",
    "sound", "audio", "speakers", "microphone", "mic", "check", "level",
    "minimize", "minimise", "restore", "windows", "all", "tabs", "desktop",
    "battery", "charging", "plugged", "in", "power", "status", "cpu", "memory",
    "ram", "performance", "disk", "storage", "space", "left", "wifi", "network",
    "internet", "connected", "temperature", "temp", "overheating", "ip", "address",
    "uptime", "time", "date", "day", "today", "today's", "screen", "ilearn",
    "analytics", "dashboard", "listening", "diagnostic", "test",
    "zero", "ten", "twenty", "thirty", "forty", "sixty", "seventy", "eighty", "ninety",
    "[unk]"
]


def inspect_mic_state():
    """Returns dict with PipeWire default source name, mute state, volume %, and ALSA capture switch."""
    info = {
        "source": None,
        "muted": False,
        "volume_pct": None,
        "alsa_capture_on": None,
        "error": None,
    }
    try:
        src = subprocess.run(
            ["pactl", "get-default-source"],
            capture_output=True, text=True, timeout=2
        )
        if src.returncode == 0:
            info["source"] = src.stdout.strip()

        mute_res = subprocess.run(
            ["pactl", "get-source-mute", "@DEFAULT_SOURCE@"],
            capture_output=True, text=True, timeout=2
        )
        if mute_res.returncode == 0:
            info["muted"] = ("yes" in mute_res.stdout.lower())

        vol_res = subprocess.run(
            ["pactl", "get-source-volume", "@DEFAULT_SOURCE@"],
            capture_output=True, text=True, timeout=2
        )
        if vol_res.returncode == 0:
            m = re.search(r"(\d+)%", vol_res.stdout)
            if m:
                info["volume_pct"] = int(m.group(1))
    except Exception as e:
        info["error"] = str(e)

    try:
        alsa_res = subprocess.run(
            ["amixer", "-c", "0", "sget", "Capture"],
            capture_output=True, text=True, timeout=2
        )
        if alsa_res.returncode == 0:
            if "[on]" in alsa_res.stdout:
                info["alsa_capture_on"] = True
            elif "[off]" in alsa_res.stdout:
                info["alsa_capture_on"] = False
    except Exception:
        pass

    return info


def ensure_mic_ready(unmute=True, min_volume_pct=35, max_volume_pct=55, target_volume_pct=42):
    """
    Ensures the system microphone is unmuted and in the clean non-clipping hardware gain range
    for Realtek ALC236 / internal laptop mics (avoids +50 dB ADC saturation above ~60%
    while preventing inaudible capture below 35%).
    Returns (changed_actions: list[str], final_state: dict).
    """
    actions = []
    state = inspect_mic_state()

    if unmute:
        if state.get("alsa_capture_on") is False:
            try:
                subprocess.run(
                    ["amixer", "-c", "0", "sset", "Capture", "cap"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2
                )
                actions.append("Enabled ALSA hardware Capture switch")
            except Exception:
                pass

        if state.get("muted"):
            try:
                subprocess.run(
                    ["pactl", "set-source-mute", "@DEFAULT_SOURCE@", "0"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2
                )
                actions.append("Unmuted PipeWire default microphone")
            except Exception:
                pass

    vol = state.get("volume_pct")
    if vol is not None and (vol < min_volume_pct or vol > max_volume_pct):
        try:
            subprocess.run(
                ["pactl", "set-source-volume", "@DEFAULT_SOURCE@", f"{target_volume_pct}%"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2
            )
            actions.append(f"Calibrated microphone gain from {vol}% to {target_volume_pct}% (clean headroom)")
        except Exception:
            pass

    return actions, inspect_mic_state()


def preprocess_audio_pcm16(pcm_int16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Studio-clean preprocessing for speech clips before STT:
    1. Convert to float32 [-1.0, 1.0] and remove DC offset.
    2. 130 Hz high-pass Butterworth filter to strip laptop fan rumble & chassis hum.
    3. Gentle Automatic Gain Control (AGC) + soft peak limiting to -3 dBFS (~0.707)
       so quiet or distant voices transcribe as cleanly as close-mic speech.
    Returns float32 numpy array in [-1.0, 1.0].
    """
    if pcm_int16 is None or len(pcm_int16) == 0:
        return np.zeros(0, dtype=np.float32)

    audio = pcm_int16.astype(np.float32) / 32768.0
    audio = audio - np.mean(audio)

    # 130 Hz high-pass filter (removes strong sub-150 Hz laptop fan rumble)
    if butter is not None and sosfilt is not None and len(audio) > 64:
        try:
            sos = butter(4, 130.0, btype="highpass", fs=sample_rate, output="sos")
            audio = sosfilt(sos, audio).astype(np.float32)
        except Exception:
            pass

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio * audio)))

    if peak > 1e-5 and rms > 1e-5:
        # Target RMS ~0.12 (-18 dBFS), capped so peak never exceeds 0.88 and max gain <= 14x
        desired_gain = min(0.12 / rms, 0.88 / peak, 14.0)
        if desired_gain > 1.05 or peak > 0.95:
            audio = audio * desired_gain
            audio = np.clip(audio, -0.98, 0.98)

    return audio.astype(np.float32)


def float32_to_wav_bytes(audio_f32: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encodes float32 [-1, 1] mono audio into in-memory 16-bit PCM WAV bytes."""
    pcm16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _is_whisper_hallucination(text: str, no_speech_prob: float = 0.0, avg_logprob: float = 0.0) -> bool:
    """Rejects known Whisper silence/noise hallucinations."""
    clean = re.sub(r"[^\w\s'\[\]\(\)]", "", text.strip().lower()).strip()
    if not clean:
        return True
    if no_speech_prob >= 0.72 and avg_logprob < -0.5:
        return True
    if avg_logprob < -1.25:
        return True
    if clean in WHISPER_HALLUCINATIONS or text.strip().lower() in WHISPER_HALLUCINATIONS:
        return True
    # Reject single repeated filler characters or ultra-short non-words
    if len(clean) <= 1:
        return True
    return False


class HybridSTTEngine:
    """
    Accent-proof Hybrid Speech-to-Text Engine:
      1. Groq Whisper Large v3 Turbo (online, ~200-500ms warm, best-in-class global accent accuracy)
      2. Local faster-whisper INT8 CPU (offline fallback, accent-robust Whisper)
      3. Local Constrained-Grammar Vosk (zero-download emergency fallback)
    """

    def __init__(self, log_fn=None, local_model_name=LOCAL_WHISPER_MODEL):
        self._log = log_fn or (lambda msg: print(f"[STTEngine] {msg}", flush=True))
        self.local_model_name = local_model_name
        self._http = requests.Session()
        self._groq_cooldown_until = 0.0
        self._last_backend = "initializing"

        self._local_whisper = None
        self._local_whisper_failed = False
        self._local_lock = threading.Lock()

        self._vosk_model = None
        self._vosk_grammar = json.dumps(list(set(VOSK_COMMAND_VOCABULARY)))
        self._vosk_failed = False

    @property
    def last_backend(self) -> str:
        return self._last_backend

    def is_groq_configured(self) -> bool:
        return bool(get_groq_api_key())

    def preload_local_fallback_async(self):
        """Optionally warms local faster-whisper model in background if already cached."""
        t = threading.Thread(target=self._try_load_local_whisper, args=(True,), daemon=True)
        t.start()

    def warmup_groq_async(self):
        """Pre-establishes TLS keep-alive connection to Groq so the very first command is fast."""
        def _ping():
            api_key = get_groq_api_key()
            if not api_key:
                return
            try:
                self._http.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=(3.0, 5.0),
                )
            except Exception:
                pass
        threading.Thread(target=_ping, daemon=True).start()

    def _try_load_local_whisper(self, only_if_cached: bool = False):
        if self._local_whisper is not None or self._local_whisper_failed:
            return self._local_whisper
        with self._local_lock:
            if self._local_whisper is not None or self._local_whisper_failed:
                return self._local_whisper
            try:
                from faster_whisper import WhisperModel
                kwargs = {
                    "device": "cpu",
                    "compute_type": "int8",
                    "cpu_threads": 4,
                    "local_files_only": only_if_cached,
                }
                self._log(f"Loading local faster-whisper ({self.local_model_name}, int8)...")
                self._local_whisper = WhisperModel(self.local_model_name, **kwargs)
                self._log(f"Local faster-whisper ({self.local_model_name}) ready.")
                return self._local_whisper
            except Exception as e:
                if not only_if_cached:
                    self._log(f"Local faster-whisper unavailable ({e}); will use Vosk grammar fallback if offline.")
                    self._local_whisper_failed = True
                return None

    def _try_load_vosk(self):
        if self._vosk_model is not None or self._vosk_failed:
            return self._vosk_model
        try:
            import vosk
            vosk.SetLogLevel(-1)
            cache_dir = os.path.expanduser("~/.cache/vosk")
            for candidate in ("vosk-model-small-en-gb-0.15", "vosk-model-small-en-us-0.15"):
                p = os.path.join(cache_dir, candidate)
                if os.path.isdir(p):
                    self._vosk_model = vosk.Model(p)
                    self._log(f"Loaded emergency Vosk fallback ({candidate}).")
                    return self._vosk_model
            self._vosk_model = vosk.Model(lang="en-gb")
            return self._vosk_model
        except Exception as e:
            self._log(f"Vosk fallback unavailable: {e}")
            self._vosk_failed = True
            return None

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16000, prefer_local: bool = False):
        """
        Transcribes a single spoken utterance (int16 mono 16kHz numpy array).
        Returns dict: {'text': str, 'backend': str, 'latency_ms': int, 'rejected': bool}
        """
        t0 = time.time()
        audio_f32 = preprocess_audio_pcm16(pcm_int16, sample_rate=sample_rate)
        if len(audio_f32) < int(sample_rate * 0.2):
            return {"text": "", "backend": "none", "latency_ms": 0, "rejected": True}

        # Tier 1: Groq Whisper Large v3 Turbo (online, best accent robustness)
        if not prefer_local and time.time() >= self._groq_cooldown_until:
            api_key = get_groq_api_key()
            if api_key:
                groq_res = self._transcribe_groq(audio_f32, sample_rate, api_key)
                if groq_res is not None:
                    groq_res["latency_ms"] = int((time.time() - t0) * 1000)
                    self._last_backend = "groq-whisper-v3-turbo"
                    return groq_res

        # Tier 2: Local faster-whisper (offline Whisper)
        local_res = self._transcribe_local_whisper(audio_f32)
        if local_res is not None:
            local_res["latency_ms"] = int((time.time() - t0) * 1000)
            self._last_backend = f"local-whisper-{self.local_model_name}"
            return local_res

        # Tier 3: Constrained-grammar Vosk emergency fallback
        vosk_res = self._transcribe_vosk(audio_f32, sample_rate)
        vosk_res["latency_ms"] = int((time.time() - t0) * 1000)
        self._last_backend = "vosk-grammar-fallback"
        return vosk_res

    def _transcribe_groq(self, audio_f32: np.ndarray, sample_rate: int, api_key: str):
        wav_bytes = float32_to_wav_bytes(audio_f32, sample_rate=sample_rate)
        try:
            resp = self._http.post(
                GROQ_TRANSCRIPTION_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
                data={
                    "model": GROQ_WHISPER_MODEL,
                    "language": "en",
                    "prompt": WHISPER_INITIAL_PROMPT,
                    "temperature": "0.0",
                    "response_format": "verbose_json",
                },
                timeout=(2.5, 5.5),
            )
            if resp.status_code == 200:
                payload = resp.json()
                text = (payload.get("text") or "").strip()
                segments = payload.get("segments") or []
                no_speech = 0.0
                avg_logprob = 0.0
                if segments:
                    no_speech = max(float(s.get("no_speech_prob", 0.0)) for s in segments)
                    avg_logprob = min(float(s.get("avg_logprob", 0.0)) for s in segments)
                if _is_whisper_hallucination(text, no_speech_prob=no_speech, avg_logprob=avg_logprob):
                    return {"text": "", "backend": "groq-whisper-v3-turbo", "rejected": True}
                return {"text": text, "backend": "groq-whisper-v3-turbo", "rejected": False}

            if resp.status_code in (401, 403):
                self._log(f"Groq Whisper auth error HTTP {resp.status_code}; switching to offline fallback for 120s.")
                self._groq_cooldown_until = time.time() + 120.0
            elif resp.status_code == 429:
                self._log("Groq Whisper rate limit; switching to offline fallback for 20s.")
                self._groq_cooldown_until = time.time() + 20.0
            else:
                self._log(f"Groq Whisper HTTP {resp.status_code}; using offline fallback.")
                self._groq_cooldown_until = time.time() + 15.0
            return None
        except requests.RequestException as e:
            self._log(f"Groq Whisper offline/unreachable ({type(e).__name__}); using local offline STT for 25s.")
            self._groq_cooldown_until = time.time() + 25.0
            return None
        except Exception as e:
            self._log(f"Groq Whisper unexpected error: {e}")
            return None

    def _transcribe_local_whisper(self, audio_f32: np.ndarray):
        model = self._try_load_local_whisper(only_if_cached=False)
        if model is None:
            return None
        try:
            segments, _info = model.transcribe(
                audio_f32,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                initial_prompt=WHISPER_INITIAL_PROMPT,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            seg_list = list(segments)
            text = " ".join(s.text.strip() for s in seg_list).strip()
            no_speech = max((float(getattr(s, "no_speech_prob", 0.0)) for s in seg_list), default=0.0)
            avg_logprob = min((float(getattr(s, "avg_logprob", 0.0)) for s in seg_list), default=0.0)
            if _is_whisper_hallucination(text, no_speech_prob=no_speech, avg_logprob=avg_logprob):
                return {"text": "", "backend": f"local-whisper-{self.local_model_name}", "rejected": True}
            return {"text": text, "backend": f"local-whisper-{self.local_model_name}", "rejected": False}
        except Exception as e:
            self._log(f"Local faster-whisper transcribe error: {e}")
            return None

    def _transcribe_vosk(self, audio_f32: np.ndarray, sample_rate: int):
        model = self._try_load_vosk()
        if model is None:
            return {"text": "", "backend": "none", "rejected": True}
        try:
            import vosk
            rec = vosk.KaldiRecognizer(model, sample_rate, self._vosk_grammar)
            rec.SetWords(False)
            pcm_bytes = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            for i in range(0, len(pcm_bytes), 4000):
                rec.AcceptWaveform(pcm_bytes[i:i + 4000])
            text = json.loads(rec.FinalResult()).get("text", "").strip()
            text = text.replace("[unk]", "").strip()
            return {"text": text, "backend": "vosk-grammar-fallback", "rejected": not bool(text)}
        except Exception as e:
            self._log(f"Vosk fallback error: {e}")
            return {"text": "", "backend": "vosk-grammar-fallback", "rejected": True}
