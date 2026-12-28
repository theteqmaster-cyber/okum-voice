#!/usr/bin/env python3
"""
Interactive Live Microphone Calibration & Accent Test Tool for Okum.
Run this in a terminal to speak naturally (e.g. 'minimise windows', 'battery level',
'volume fifty percent') and inspect:
  - Live microphone RMS bar & clipping/mute alerts
  - Exact Groq Whisper Turbo & Local faster-whisper transcription + latency
  - Matched voice intent & response
Press Ctrl+C to exit.
"""

import os
import sys
import time
import queue
import numpy as np
import sounddevice as sd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.stt_engine import HybridSTTEngine, ensure_mic_ready
from services.voice_service import AdaptiveSpeechVAD
from services.voice_commands import parse_voice_intent, is_wake_word_only


def main():
    print("=" * 64)
    print("  OKUM LIVE VOICE CALIBRATION & ACCENT TESTER")
    print("=" * 64)

    actions, state = ensure_mic_ready(unmute=True)
    for act in actions:
        print(f"  [Calibrated] {act}")
    print(f"  Mic Source : {state.get('source')}")
    print(f"  Muted      : {state.get('muted')} | ALSA Capture: {state.get('alsa_capture_on')}")
    print(f"  Gain       : {state.get('volume_pct')}%")
    print("-" * 64)
    print("Speak naturally in your normal voice! Try:")
    print("  - 'minimise windows'   - 'battery level'      - 'volume fifty percent'")
    print("  - 'cpu usage'          - 'wifi status'        - 'what time is it'")
    print("Press Ctrl+C to stop.\n")

    stt = HybridSTTEngine()
    vad = AdaptiveSpeechVAD(sample_rate=16000, frame_ms=30)
    q = queue.Queue(maxsize=200)

    def cb(indata, frames, time_info, status):
        try:
            q.put_nowait(bytes(indata))
        except queue.Full:
            pass

    compare_local = ("--compare-local" in sys.argv)

    with sd.RawInputStream(samplerate=16000, blocksize=vad.frame_samples, dtype="int16", channels=1, callback=cb):
        last_meter = 0.0
        try:
            while True:
                raw = q.get()
                frame = np.frombuffer(raw, dtype=np.int16)
                utt, rms, is_rec = vad.process_frame(frame)

                now = time.time()
                if now - last_meter >= 0.08:
                    last_meter = now
                    bars = int(min(30, rms * 180))
                    tag = "REC " if is_rec else "IDLE"
                    sys.stdout.write(f"\r  [{tag}] Mic [{'#' * bars}{'.' * (30 - bars)}] rms={rms:.4f} floor={vad.noise_floor:.4f}  ")
                    sys.stdout.flush()

                if utt is not None:
                    sys.stdout.write("\r" + " " * 78 + "\r")
                    res = stt.transcribe(utt, sample_rate=16000)
                    text = res.get("text", "")
                    print(f"  [{res['backend']} | {res['latency_ms']}ms] Heard: \"{text}\"")
                    if compare_local:
                        res_loc = stt.transcribe(utt, sample_rate=16000, prefer_local=True)
                        print(f"  [{res_loc['backend']} | {res_loc['latency_ms']}ms] Local: \"{res_loc.get('text', '')}\"")

                    if is_wake_word_only(text):
                        print("  -> WAKE WORD DETECTED ('Cool')")
                    else:
                        intent = parse_voice_intent(text)
                        if intent:
                            print(f"  -> INTENT: {intent.action} params={intent.params} (conf={intent.confidence})")
                        else:
                            print("  -> No direct command matched (would route to AI if prefixed with 'Hey Okum')")
                    print()
        except KeyboardInterrupt:
            print("\nDone.")


if __name__ == "__main__":
    main()
