#!/usr/bin/env python3
"""
Automated verification suite for Okum's upgraded Hybrid Voice Assistant.
Tests:
1. Intent parser (55+ positive phrases, accent-drift fuzzy matches, negative false-positive guards, music gating)
2. Live hardware & volume read-only telemetry on this Linux laptop
3. Audio preprocessing + VAD speech detection on real speech audio
4. Live Groq Whisper Large v3 Turbo end-to-end transcription & warm keep-alive latency
5. Local faster-whisper offline fallback (when model is downloaded)
"""

import os
import sys
import glob
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.voice_commands import (
    parse_voice_intent,
    is_wake_word_only,
    strip_wake_word,
    SystemVoiceActions,
)
from services.stt_engine import (
    HybridSTTEngine,
    inspect_mic_state,
)
from services.voice_service import AdaptiveSpeechVAD


def test_intent_parser():
    cases = [
        # Core existing commands
        ("minimise windows", "MINIMIZE_ALL", {}),
        ("minimize all windows", "MINIMIZE_ALL", {}),
        ("minimize all tabs", "MINIMIZE_ALL", {}),
        ("show desktop", "MINIMIZE_ALL", {}),
        ("Okum, minimise windows.", "MINIMIZE_ALL", {}),
        ("restore windows", "RESTORE_WINDOWS", {}),
        ("play music", "PLAY_MUSIC", {}),
        ("resume playback", "PLAY_MUSIC", {}),
        ("pause music", "PAUSE_MUSIC", {}),
        ("stop", "PAUSE_MUSIC", {}),
        ("shut up", "PAUSE_MUSIC", {}),
        ("next track", "NEXT_TRACK", {}),
        ("skip", "NEXT_TRACK", {}),
        ("previous track", "PREV_TRACK", {}),
        ("go back", "PREV_TRACK", {}),
        ("shuffle on", "SHUFFLE_ON", {}),
        ("shuffle", "SHUFFLE_ON", {}),
        ("shuffle off", "SHUFFLE_OFF", {}),
        ("stop shuffle", "SHUFFLE_OFF", {}),
        ("mini player", "MINI_PLAYER", {}),
        ("hide mini player", "HIDE_MINI_PLAYER", {}),
        ("what song is this", "WHATS_PLAYING", {}),
        ("what's playing right now", "WHATS_PLAYING", {}),
        ("mute music", "MUTE_MUSIC", {}),
        ("unmute music", "UNMUTE_MUSIC", {}),
        # System Volume & Audio
        ("volume up", "VOLUME_UP", {"delta": 10}),
        ("make it louder", "VOLUME_UP", {"delta": 10}),
        ("turn the volume up 20", "VOLUME_UP", {"delta": 20}),
        ("volume down", "VOLUME_DOWN", {"delta": 10}),
        ("lower the volume", "VOLUME_DOWN", {"delta": 10}),
        ("volume fifty percent", "VOLUME_SET", {"level": 50}),
        ("set volume to 35 percent", "VOLUME_SET", {"level": 35}),
        ("volume half", "VOLUME_SET", {"level": 50}),
        ("maximum volume", "VOLUME_SET", {"level": 100}),
        ("set volume to twenty five", "VOLUME_SET", {"level": 25}),
        ("mute system", "MUTE_SYSTEM", {}),
        ("silence speakers", "MUTE_SYSTEM", {}),
        ("unmute sound", "UNMUTE_SYSTEM", {}),
        ("what is the volume", "GET_VOLUME", {}),
        ("check volume level", "GET_VOLUME", {}),
        ("mute microphone", "MUTE_MIC", {}),
        ("stop listening to me", "MUTE_MIC", {}),
        # Hardware & System Telemetry
        ("battery level", "BATTERY_LEVEL", {}),
        ("how much battery do i have", "BATTERY_LEVEL", {}),
        ("is laptop charging", "CHARGING_STATUS", {}),
        ("am i plugged in", "CHARGING_STATUS", {}),
        ("system performance", "SYSTEM_PERFORMANCE", {}),
        ("check cpu usage", "SYSTEM_PERFORMANCE", {}),
        ("how much memory is free", "SYSTEM_PERFORMANCE", {}),
        ("how much storage left", "DISK_SPACE", {}),
        ("check disk space", "DISK_SPACE", {}),
        ("wifi status", "NETWORK_STATUS", {}),
        ("am i connected to the internet", "NETWORK_STATUS", {}),
        ("check temperature", "TEMPERATURE", {}),
        ("is my laptop overheating", "TEMPERATURE", {}),
        ("what is my ip address", "IP_ADDRESS", {}),
        ("system uptime", "UPTIME", {}),
        ("how long has laptop been on", "UPTIME", {}),
        # Time / Date / iLearn / Diagnostics
        ("what time is it", "GET_TIME", {}),
        ("what's today's date", "GET_DATE", {}),
        ("what day is it", "GET_DAY", {}),
        ("screen time today", "SCREEN_TIME", {}),
        ("open analytics", "OPEN_ANALYTICS", {}),
        ("are you listening okum", "DIAGNOSTIC", {}),
        # Accent-drift fuzzy matching
        ("mini mice windows", "MINIMIZE_ALL", {}),
        ("batry level", "BATTERY_LEVEL", {}),
        ("volum up", "VOLUME_UP", {"delta": 10}),
    ]

    for phrase, expected_action, expected_params in cases:
        intent = parse_voice_intent(phrase)
        assert intent is not None, f"Missed '{phrase}': expected {expected_action}"
        assert intent.action == expected_action, (
            f"Wrong action for '{phrase}': expected {expected_action}, got {intent.action}"
        )
        for k, v in expected_params.items():
            assert intent.params.get(k) == v, (
                f"Wrong param {k} for '{phrase}': expected {v}, got {intent.params}"
            )

    # False positive guards
    negatives = [
        "display", "laptop", "stopwatch", "sometimes", "update",
        "next thing I want to do", "I started working on the code",
        "continue reading the document", "hide and seek", "play a chess game later",
    ]
    for phrase in negatives:
        intent = parse_voice_intent(phrase)
        assert intent is None, f"False positive on '{phrase}': got {intent}"

    # Music-playing bleed gating
    assert parse_voice_intent("stop talking about my battery", music_playing=True) is None
    assert parse_voice_intent("pause music", music_playing=True).action == "PAUSE_MUSIC"
    assert parse_voice_intent("volume down", music_playing=True).action == "VOLUME_DOWN"
    assert parse_voice_intent("Hey Okum, battery level", music_playing=True).action == "BATTERY_LEVEL"

    # Wake word checks
    assert is_wake_word_only("Hey Okum.")
    assert is_wake_word_only("Okum")
    assert not is_wake_word_only("Hey Okum what is my battery")
    core, had = strip_wake_word("Hey Okum, explain quantum physics")
    assert had and core == "explain quantum physics"

    print(f"[PASS] Intent parser: {len(cases)} positive + {len(negatives)} negative + gating + wake tests")


def test_hardware_telemetry():
    checks = [
        ("Volume", SystemVoiceActions.get_volume),
        ("Battery", SystemVoiceActions.battery_level),
        ("Charging", SystemVoiceActions.charging_status),
        ("Perf", SystemVoiceActions.system_performance),
        ("Disk", SystemVoiceActions.disk_space),
        ("Network", SystemVoiceActions.network_status),
        ("Temp", SystemVoiceActions.temperature),
        ("IP", SystemVoiceActions.ip_address),
        ("Uptime", SystemVoiceActions.uptime),
        ("Time", SystemVoiceActions.current_time_speech),
        ("Date", SystemVoiceActions.current_date_speech),
    ]
    print("\n--- Live Hardware & System Speech Responses ---")
    for label, fn in checks:
        out = fn()
        assert isinstance(out, str) and len(out) > 5, f"{label} returned invalid output: {out}"
        print(f"  {label:10s}: {out}")
    print("[PASS] All hardware & system voice telemetry actions verified")


def _mp3_to_pcm16(path: str) -> np.ndarray:
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=5
    )
    return np.frombuffer(res.stdout, dtype=np.int16)


def test_vad_and_stt():
    cache_mp3s = sorted(glob.glob(os.path.expanduser("~/.local/share/okum/voice_cache/*.mp3")))
    if not cache_mp3s:
        print("[SKIP] No cached TTS mp3 files for synthetic STT test")
        return

    sample_pcm = _mp3_to_pcm16(cache_mp3s[0])
    # Pad with 0.6s silence before & after so VAD sees speech onset + endpoint cleanly
    silence = np.zeros(int(16000 * 0.6), dtype=np.int16)
    stream = np.concatenate([silence, sample_pcm, silence])

    vad = AdaptiveSpeechVAD(sample_rate=16000, frame_ms=30)
    captured = []
    for i in range(0, len(stream) - vad.frame_samples, vad.frame_samples):
        frame = stream[i:i + vad.frame_samples]
        utt, _rms, _rec = vad.process_frame(frame)
        if utt is not None:
            captured.append(utt)

    assert len(captured) >= 1, "VAD failed to capture spoken audio clip!"
    print(f"\n[PASS] AdaptiveSpeechVAD cleanly segmented {len(captured)} utterance(s) from speech clip")

    stt = HybridSTTEngine()
    # Warm call 1 + warm call 2 to measure keep-alive latency
    r1 = stt.transcribe(captured[0], sample_rate=16000)
    r2 = stt.transcribe(captured[0], sample_rate=16000)
    print(f"  Groq Call 1: backend={r1['backend']} latency={r1['latency_ms']}ms text='{r1['text']}'")
    print(f"  Groq Call 2 (keep-alive): backend={r2['backend']} latency={r2['latency_ms']}ms text='{r2['text']}'")
    assert r2["text"], "Groq Whisper returned empty text on real speech!"

    # Test hallucination rejection on pure silence
    sil_res = stt.transcribe(np.zeros(16000, dtype=np.int16), sample_rate=16000)
    print(f"  Silence hallucination guard: rejected={sil_res['rejected']} text='{sil_res['text']}'")
    assert sil_res["rejected"] or sil_res["text"] == "", f"Hallucination leaked through: {sil_res}"
    print("[PASS] Groq Whisper Turbo + Hallucination filter verified")

    # Test local faster-whisper ONLY if model already downloaded locally
    local_only = stt._try_load_local_whisper(only_if_cached=True)
    if local_only is not None:
        r_loc = stt.transcribe(captured[0], sample_rate=16000, prefer_local=True)
        print(f"  Local faster-whisper: backend={r_loc['backend']} latency={r_loc['latency_ms']}ms text='{r_loc['text']}'")
        assert r_loc["text"], "Local faster-whisper returned empty text!"
        print("[PASS] Local offline faster-whisper verified")
    else:
        print("  [INFO] Local faster-whisper model weights not yet downloaded (will download next).")


if __name__ == "__main__":
    test_intent_parser()
    test_hardware_telemetry()
    test_vad_and_stt()
    print("\nMic state snapshot:", inspect_mic_state())
    print("\nALL VOICE AUTOMATED CHECKS PASSED!")
