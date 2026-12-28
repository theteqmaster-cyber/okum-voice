"""
Okum Voice Service — Hybrid Accent-Proof Speech Assistant
- Real-time Adaptive Speech-Band VAD (~0.2% idle CPU, zero CPU waste on silence/mute)
- 420ms Pre-Roll Buffer so opening syllables are never clipped
- Hybrid STT: Groq Whisper Large v3 Turbo (online) + Local faster-whisper (offline) + Vosk grammar fallback
- Automatic PipeWire/ALSA mic unmute & healthy gain check (removes legacy 40% clamp)
- Global Hotkey (Ctrl+Alt+Space) for instant manual listening even in noisy rooms
- Direct hands-free commands + "Hey Okum" conversational queries
"""

import os
import time
import queue
import collections
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, QThread

try:
    import sounddevice as sd
except ImportError:
    sd = None

from services.stt_engine import (
    HybridSTTEngine,
    ensure_mic_ready,
    inspect_mic_state,
)
from services.voice_commands import (
    parse_voice_intent,
    strip_wake_word,
    is_wake_word_only,
)

VOICE_LOG_PATH = os.path.expanduser("~/.local/share/okum/voice.log")
os.makedirs(os.path.dirname(VOICE_LOG_PATH), exist_ok=True)


def log_voice(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    print(f"[VoiceService] {msg}", flush=True)
    try:
        with open(VOICE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


class AdaptiveSpeechVAD:
    """
    Lightweight, accent-agnostic 30ms-frame Voice Activity Detector.
    Uses adaptive RMS noise-floor tracking + human speech-band spectral ratio (200-3600 Hz)
    with a 420ms pre-roll buffer so opening syllables are never clipped.
    """

    def __init__(self, sample_rate=16000, frame_ms=30):
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)  # 480 samples
        self.frame_ms = frame_ms

        # Precompute FFT masks: vocal band (200-3600 Hz) & high-freq band (200-7500 Hz, ignoring sub-200Hz fan rumble)
        freqs = np.fft.rfftfreq(self.frame_samples, d=1.0 / sample_rate)
        self._speech_mask = (freqs >= 200.0) & (freqs <= 3600.0)
        self._above_rumble_mask = (freqs >= 200.0)
        self._window = np.hanning(self.frame_samples).astype(np.float32)

        self.noise_floor = 0.010
        self.pre_roll = collections.deque(maxlen=14)  # 420 ms pre-roll
        self.reset()

    def reset(self):
        self.recording = False
        self.speech_frames = 0
        self.total_speech_frames = 0
        self.silence_frames = 0
        self.utterance_chunks = []
        self.pre_roll.clear()

    def analyze_frame(self, pcm_int16: np.ndarray):
        """
        Computes fan-immune vocal-band RMS (200-3600 Hz) via Parseval's theorem on FFT.
        Completely ignores sub-200 Hz laptop fan/chassis rumble so soft natural speech triggers cleanly.
        Returns (speech_rms: float, is_speech: bool, speech_band_ratio: float).
        """
        f32 = pcm_int16.astype(np.float32) / 32768.0
        f32 = f32 - np.mean(f32)
        if float(np.max(np.abs(f32))) < 1e-5:
            return 0.0, False, 0.0

        # Windowed FFT power spectrum (sub-200 Hz fan rumble excluded from speech_rms)
        fft_mag2 = np.abs(np.fft.rfft(f32 * self._window)) ** 2
        # Normalize Parseval power back to equivalent time-domain RMS in 200-3600 Hz
        n = float(self.frame_samples)
        speech_power = float(np.sum(fft_mag2[self._speech_mask])) * (2.0 / (n * n)) * 2.67
        speech_rms = float(np.sqrt(max(0.0, speech_power)))

        above_rumble_energy = float(np.sum(fft_mag2[self._above_rumble_mask])) + 1e-12
        speech_energy = float(np.sum(fft_mag2[self._speech_mask]))
        ratio = speech_energy / above_rumble_energy

        # Adaptive threshold on fan-free vocal-band RMS
        threshold = max(0.022, self.noise_floor * 2.4)
        is_speech = (speech_rms >= threshold) and (ratio >= 0.45)

        # Slowly track ambient vocal-band noise floor during quiet frames
        if not self.recording and not is_speech:
            self.noise_floor = 0.96 * self.noise_floor + 0.04 * speech_rms
            self.noise_floor = max(0.004, min(0.040, self.noise_floor))

        return speech_rms, is_speech, ratio

    def process_frame(self, pcm_int16: np.ndarray, extended_mode: bool = False):
        """
        Feeds one 30ms int16 frame into the VAD state machine.
        Returns (utterance_pcm16_or_None, rms, is_recording_now).
        """
        rms, is_speech, _ratio = self.analyze_frame(pcm_int16)

        # Shorter silence endpoint for direct commands, longer for "Hey Okum" queries
        silence_limit = 26 if extended_mode else 16   # 780ms vs 480ms
        max_frames = 280 if extended_mode else 167    # 8.4s vs 5.0s
        min_speech_frames = 7                         # >= 210ms vocal energy (rejects key clicks)

        if not self.recording:
            self.pre_roll.append(pcm_int16)
            if is_speech:
                self.speech_frames += 1
                if self.speech_frames >= 4:  # 120ms continuous vocal energy triggers capture
                    self.recording = True
                    self.utterance_chunks = list(self.pre_roll)
                    self.total_speech_frames = self.speech_frames
                    self.silence_frames = 0
            else:
                self.speech_frames = 0
            return None, rms, self.recording

        # Currently recording an utterance
        self.utterance_chunks.append(pcm_int16)
        if is_speech:
            self.total_speech_frames += 1
            self.silence_frames = 0
        else:
            self.silence_frames += 1

        reached_end = (
            self.silence_frames >= silence_limit
            or len(self.utterance_chunks) >= max_frames
        )

        if reached_end:
            utterance = None
            if self.total_speech_frames >= min_speech_frames:
                utterance = np.concatenate(self.utterance_chunks)
            self.reset()
            return utterance, rms, False

        return None, rms, True


class GlobalHotkeyThread(QThread):
    """
    Lightweight X11 global hotkey listener (Ctrl+Alt+Space) using python-xlib.
    Lets the user instantly wake Okum to listen even over loud music or ambient noise.
    """
    sig_hotkey_triggered = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._running = True
        self._dpy = None

    def stop(self):
        self._running = False
        try:
            if self._dpy:
                self._dpy.close()
        except Exception:
            pass
        self.wait(500)

    def run(self):
        try:
            from Xlib import X, XK, display
            dpy = display.Display()
            self._dpy = dpy
            root = dpy.screen().root
            keycode = dpy.keysym_to_keycode(XK.XK_space)
            if not keycode:
                return

            base_mod = X.ControlMask | X.Mod1Mask  # Ctrl + Alt
            # Grab across all NumLock (Mod2Mask) / CapsLock (LockMask) states
            for extra in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):
                root.grab_key(keycode, base_mod | extra, True, X.GrabModeAsync, X.GrabModeAsync)
            dpy.sync()
            log_voice("Global voice hotkey registered: Ctrl+Alt+Space")

            last_trigger = 0.0
            while self._running:
                # Non-blocking poll so stop() exits promptly
                if dpy.pending_events():
                    ev = dpy.next_event()
                    if ev.type == X.KeyPress and ev.detail == keycode:
                        now = time.time()
                        if now - last_trigger > 0.6:
                            last_trigger = now
                            self.sig_hotkey_triggered.emit()
                else:
                    self.msleep(40)

            for extra in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):
                try:
                    root.ungrab_key(keycode, base_mod | extra)
                except Exception:
                    pass
            dpy.sync()
        except Exception as e:
            log_voice(f"Global hotkey unavailable (non-fatal): {e}")


class VoiceListenerThread(QThread):
    """
    Dedicated background thread capturing microphone audio via Adaptive Speech-Band VAD
    and transcribing utterances via HybridSTTEngine (Groq Whisper Turbo + Local faster-whisper).
    """
    # Legacy command signals (preserved for full backward compatibility)
    sig_command_minimize = pyqtSignal()
    sig_command_mini_player = pyqtSignal()
    sig_command_play_music = pyqtSignal()
    sig_command_pause_music = pyqtSignal()
    sig_command_prev_track = pyqtSignal()
    sig_command_next_track = pyqtSignal()
    sig_command_time = pyqtSignal()
    sig_command_date = pyqtSignal()
    sig_command_shuffle_on = pyqtSignal()
    sig_command_shuffle_off = pyqtSignal()
    sig_wake_word = pyqtSignal()
    sig_chat_query = pyqtSignal(str)
    sig_status_changed = pyqtSignal(str)  # "idle", "listening", "capturing", "muted", "mic_silent"

    # Unified modern signals
    sig_intent = pyqtSignal(str, dict, str)  # (action_name, params_dict, raw_transcript)
    sig_transcript = pyqtSignal(str, str, int)  # (text, backend, latency_ms)
    sig_engine_status = pyqtSignal(str)      # Human-readable engine status for UI/tray

    def __init__(self, tts_service=None, music_service=None):
        super().__init__()
        self.tts_service = tts_service
        self.music_service = music_service
        self._is_running = True
        self._is_muted = False
        self._music_playing = False
        self._audio_queue = queue.Queue(maxsize=200)

        self._mode = "idle"  # "idle", "capturing_query", "manual_listen"
        self._capture_deadline = 0.0
        self._echo_ignore_until = 0.0
        self._was_tts_speaking = False
        self._last_action = None
        self._last_action_time = 0.0

        self.stt = HybridSTTEngine(log_fn=log_voice)
        self.vad = AdaptiveSpeechVAD(sample_rate=16000, frame_ms=30)

    def set_music_playing(self, playing: bool):
        """Thread-safe music state setter updated from main thread signals."""
        self._music_playing = bool(playing)

    def mute(self, muted=True):
        self._is_muted = bool(muted)
        self._drain_queue()
        self.vad.reset()
        self._mode = "idle"
        status = "muted" if self._is_muted else "idle"
        log_voice(f"Voice state set to: {status}")
        self.sig_status_changed.emit(status)

    def is_muted(self) -> bool:
        return self._is_muted

    def trigger_manual_listen(self):
        """Activates immediate listening (e.g., from Ctrl+Alt+Space hotkey or tray click)."""
        if self._is_muted:
            self._is_muted = False
        self._drain_queue()
        self.vad.reset()
        self._mode = "manual_listen"
        self._capture_deadline = time.time() + 7.5
        log_voice("Manual listen activated (hotkey/trigger).")
        self.sig_status_changed.emit("capturing")

    def stop(self):
        self._is_running = False
        self.wait(1500)

    def _drain_queue(self):
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _audio_callback(self, indata, frames, time_info, status):
        if self._is_running and not self._is_muted:
            try:
                self._audio_queue.put_nowait(bytes(indata))
            except queue.Full:
                try:
                    self._audio_queue.get_nowait()
                    self._audio_queue.put_nowait(bytes(indata))
                except queue.Empty:
                    pass

    def run(self):
        if sd is None:
            log_voice("Error: sounddevice not installed in this Python environment.")
            self.sig_engine_status.emit("Audio capture unavailable")
            return

        # 1. Auto-heal muted or out-of-range microphone (42% clean headroom on ALC236)
        actions, mic_state = ensure_mic_ready(unmute=True)
        for act in actions:
            log_voice(f"Mic calibration: {act}")
        log_voice(
            f"Mic ready: source={mic_state.get('source')} "
            f"muted={mic_state.get('muted')} vol={mic_state.get('volume_pct')}% "
            f"alsa_capture={mic_state.get('alsa_capture_on')}"
        )

        # Warm TLS keep-alive to Groq + load local faster-whisper silently if cached on disk
        self.stt.warmup_groq_async()
        self.stt.preload_local_fallback_async()

        engine_label = (
            "Hybrid (Groq Whisper Turbo + Local Offline)"
            if self.stt.is_groq_configured()
            else "Local Offline Whisper"
        )
        self.sig_engine_status.emit(engine_label)

        samplerate = 16000
        blocksize = self.vad.frame_samples  # 480 samples = 30 ms
        zero_frame_streak = 0
        warned_zero_mic = False

        try:
            with sd.RawInputStream(
                samplerate=samplerate,
                blocksize=blocksize,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            ):
                self.sig_status_changed.emit("idle")
                log_voice(f"Voice assistant active ({engine_label}). Listening with Adaptive VAD.")

                while self._is_running:
                    now = time.time()

                    # Expire manual / wake-word capture if user stayed silent
                    if self._mode in ("capturing_query", "manual_listen") and now > self._capture_deadline and not self.vad.recording:
                        self._mode = "idle"
                        self.sig_status_changed.emit("idle")
                        log_voice("Capture window timed out with no speech.")

                    try:
                        raw_bytes = self._audio_queue.get(timeout=0.15)
                    except queue.Empty:
                        continue

                    # Track TTS speaking state + 450ms echo cooldown tail
                    tts_speaking = bool(self.tts_service and self.tts_service.is_speaking())
                    if tts_speaking:
                        self._was_tts_speaking = True
                        self._echo_ignore_until = time.time() + 0.45
                        self.vad.reset()
                        continue
                    elif self._was_tts_speaking:
                        self._was_tts_speaking = False
                        self._echo_ignore_until = time.time() + 0.45
                        self.vad.reset()
                        continue

                    if time.time() < self._echo_ignore_until:
                        self.vad.reset()
                        continue

                    frame = np.frombuffer(raw_bytes, dtype=np.int16)
                    if len(frame) != blocksize:
                        continue

                    # Detect dead/muted microphone quickly without burning CPU
                    if not np.any(frame):
                        zero_frame_streak += 1
                        if zero_frame_streak == 250 and not warned_zero_mic:  # ~7.5s of pure zeros
                            warned_zero_mic = True
                            log_voice("Warning: Receiving 100% zero silence — mic may be muted in OS settings.")
                            self.sig_status_changed.emit("mic_silent")
                        continue
                    else:
                        if warned_zero_mic:
                            warned_zero_mic = False
                            log_voice("Microphone signal restored.")
                            self.sig_status_changed.emit("idle")
                        zero_frame_streak = 0

                    extended = self._mode in ("capturing_query", "manual_listen")
                    utterance, _rms, is_rec = self.vad.process_frame(frame, extended_mode=extended)

                    if utterance is not None:
                        self._handle_utterance(utterance)

        except Exception as e:
            log_voice(f"Audio listener exception: {e}")
            self.sig_engine_status.emit(f"Audio error: {e}")

    def _handle_utterance(self, utterance_pcm: np.ndarray):
        """Transcribes captured speech clip and routes intent or query."""
        res = self.stt.transcribe(utterance_pcm, sample_rate=16000)
        text = (res.get("text") or "").strip()
        backend = res.get("backend", "unknown")
        latency_ms = res.get("latency_ms", 0)

        if res.get("rejected") or not text:
            return

        log_voice(f"Heard [{backend}, {latency_ms}ms]: '{text}'")
        self.sig_transcript.emit(text, backend, latency_ms)

        # Mode 1: Active Query Capture ("Hey Okum" follow-up or Ctrl+Alt+Space hotkey)
        if self._mode in ("capturing_query", "manual_listen"):
            was_manual = (self._mode == "manual_listen")
            self._mode = "idle"
            self.sig_status_changed.emit("idle")

            intent = parse_voice_intent(text, music_playing=False, manual_trigger=True)
            if intent:
                self._dispatch_intent(intent)
                return

            core, _ = strip_wake_word(text)
            query = core or text
            if query:
                log_voice(f"Routing {'hotkey' if was_manual else 'wake'} query: '{query}'")
                self.sig_chat_query.emit(query)
            return

        # Mode 2: Hands-Free Idle Mode
        # 2a. Exact Wake Word Only ("Hey Okum" / "Okum") -> chime & wait for next utterance
        if is_wake_word_only(text):
            self._mode = "capturing_query"
            self._capture_deadline = time.time() + 8.0
            log_voice("Wake word heard. Entering query capture mode.")
            self.sig_wake_word.emit()
            self.sig_status_changed.emit("capturing")
            return

        # 2b. Direct Command (or Wake-Word + Command like "Okum minimise windows")
        intent = parse_voice_intent(text, music_playing=self._music_playing, manual_trigger=False)
        if intent:
            self._dispatch_intent(intent)
            return

        # 2c. Inline Wake Word + Question ("Hey Okum what is my screen time" / "Hey Okum explain ...")
        core, had_wake = strip_wake_word(text)
        if had_wake and core and len(core) >= 2:
            log_voice(f"Wake word with inline query: '{core}'")
            self.sig_chat_query.emit(core)

    def _dispatch_intent(self, intent):
        now = time.time()
        # Smart per-action debounce (1.2s) — never swallows different commands or wake words
        if intent.action == self._last_action and (now - self._last_action_time) < 1.2:
            log_voice(f"Debounced duplicate intent: {intent.action}")
            return

        self._last_action = intent.action
        self._last_action_time = now
        log_voice(f"Intent matched: {intent.action} params={intent.params} conf={intent.confidence}")

        # Emit unified intent signal
        self.sig_intent.emit(intent.action, intent.params, intent.raw_text)

        # Also emit legacy signals for any existing listeners/tests
        legacy_map = {
            "MINIMIZE_ALL": self.sig_command_minimize,
            "MINI_PLAYER": self.sig_command_mini_player,
            "PLAY_MUSIC": self.sig_command_play_music,
            "PAUSE_MUSIC": self.sig_command_pause_music,
            "PREV_TRACK": self.sig_command_prev_track,
            "NEXT_TRACK": self.sig_command_next_track,
            "SHUFFLE_ON": self.sig_command_shuffle_on,
            "SHUFFLE_OFF": self.sig_command_shuffle_off,
            "GET_TIME": self.sig_command_time,
            "GET_DATE": self.sig_command_date,
        }
        sig = legacy_map.get(intent.action)
        if sig is not None:
            sig.emit()


class VoiceService(QObject):
    """
    High-level Voice Service manager for Okum.
    Coordinates VoiceListenerThread, GlobalHotkeyThread, TTSService, and MusicService.
    """
    _instance = None

    @classmethod
    def get_instance(cls, tts_service=None, music_service=None):
        if cls._instance is None:
            cls._instance = VoiceService(tts_service=tts_service, music_service=music_service)
        return cls._instance

    def __init__(self, tts_service=None, music_service=None):
        super().__init__()
        from services.tts_service import TTSService
        self.tts = tts_service or TTSService.get_instance()
        self.music_service = music_service
        self.listener_thread = VoiceListenerThread(tts_service=self.tts, music_service=self.music_service)
        self.hotkey_thread = GlobalHotkeyThread()
        self.hotkey_thread.sig_hotkey_triggered.connect(self.trigger_manual_listen)
        self._is_active = False

    def start(self):
        if not self._is_active:
            self.listener_thread.start()
            self.hotkey_thread.start()
            self._is_active = True
            log_voice("VoiceService started.")

    def stop(self):
        if self._is_active:
            self.hotkey_thread.stop()
            self.listener_thread.stop()
            self._is_active = False
            log_voice("VoiceService stopped.")

    def set_music_playing(self, playing: bool):
        self.listener_thread.set_music_playing(playing)

    def trigger_manual_listen(self):
        self.listener_thread.trigger_manual_listen()

    def toggle_mute(self) -> bool:
        muted = not self.listener_thread.is_muted()
        self.listener_thread.mute(muted)
        return muted

    def is_muted(self) -> bool:
        return self.listener_thread.is_muted()

    def get_diagnostic_summary(self) -> str:
        mic = inspect_mic_state()
        backend = self.listener_thread.stt.last_backend
        if backend == "initializing":
            backend = "Groq Whisper Turbo" if self.listener_thread.stt.is_groq_configured() else "Local Offline Whisper"
        vol = mic.get("volume_pct")
        vol_str = f"at {vol} percent gain" if vol is not None else "ready"
        return f"Online and listening clearly {vol_str}, using {backend.replace('-', ' ')}."
