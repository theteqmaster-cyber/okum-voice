#!/usr/bin/env python3
"""
Okum Voice Assistant - Calibration & Acoustic Benchmark Server
Enables real-time recording, Vosk transcription (Open vs Constrained Grammar),
audio storage, and 5-star user rating persistence.
"""

import os
import sys
import json
import time
import wave
import shutil
import tempfile
import subprocess
from http.server import HTTPServer, SimpleHTTPRequestHandler
import urllib.parse

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.join(BASE_DIR, "voice_benchmarks")
RECORDINGS_DIR = os.path.join(BENCHMARK_DIR, "recordings")
RESULTS_FILE = os.path.join(BENCHMARK_DIR, "results.json")
VOSK_MODEL_DIR = os.path.expanduser("~/.cache/vosk/vosk-model-small-en-gb-0.15")

os.makedirs(RECORDINGS_DIR, exist_ok=True)
if not os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"tests": {}, "created_at": time.time(), "updated_at": time.time()}, f, indent=2)

# Load Vosk
vosk_model = None
rec_open = None
rec_grammar = None

# Comprehensive Vocabulary extracted from 60 Commands + Alternatives
COMMAND_VOCABULARY = [
    "play", "pause", "resume", "stop", "hold", "music", "song", "track", "tracks",
    "next", "previous", "last", "skip", "back", "one", "shuffle", "mix", "order",
    "on", "off", "mini", "player", "floating", "show", "hide", "small", "close", "dismiss",
    "what", "what's", "is", "this", "playing", "now", "current", "name", "mute", "silence",
    "kill", "volume", "sound", "louder", "quieter", "lower", "up", "down", "fifty", "percent",
    "half", "halfway", "maximum", "max", "hundred", "all", "the", "way", "system", "speakers",
    "unmute", "restore", "microphone", "listening", "to", "me", "deafen", "assistant",
    "how", "loud", "minimize", "windows", "desktop", "tabs", "current", "active", "app",
    "maximize", "fullscreen", "expand", "quit", "shut", "switch", "cycle", "application",
    "lock", "computer", "my", "screen", "secure", "laptop", "brightness", "brighter", "increase",
    "dim", "display", "take", "screenshot", "capture", "snap", "open", "running", "overview",
    "browser", "launch", "internet", "web", "terminal", "command", "line", "bash", "start",
    "files", "file", "manager", "browse", "folders", "text", "editor", "notepad", "code",
    "settings", "preferences", "control", "center", "calculator", "calc", "analytics",
    "productivity", "stats", "ilearn", "dashboard", "library", "songs", "list", "battery",
    "level", "percentage", "have", "i", "charging", "plugged", "in", "power", "status",
    "performance", "memory", "free", "cpu", "usage", "storage", "left", "disk", "space",
    "hard", "drive", "network", "connected", "wifi", "temperature", "overheating", "thermal",
    "ip", "address", "local", "uptime", "been", "time", "tell", "today's", "date", "today",
    "day", "week", "weekday", "weekend", "are", "we", "set", "five", "minute", "timer",
    "countdown", "remind", "fifteen", "quarter", "hour", "remaining", "cancel", "clear",
    "worked", "screen", "summary", "note", "jot", "thought", "save", "scratchpad", "read",
    "erase", "delete", "quick", "notes", "clipboard", "copied", "empty", "wipe", "buffer",
    "are", "you", "diagnostic", "check", "nominal", "sleep", "standby", "mode", "be", "quiet",
    "wake", "back", "cool", "okum", "hey", "[unk]"
]

def init_vosk():
    global vosk_model, rec_open, rec_grammar
    try:
        import vosk
        vosk.SetLogLevel(-1)
        if os.path.exists(VOSK_MODEL_DIR):
            vosk_model = vosk.Model(VOSK_MODEL_DIR)
        else:
            vosk_model = vosk.Model(lang="en-gb")
        
        # 1. Open Unconstrained Recognizer (Standard baseline)
        rec_open = vosk.KaldiRecognizer(vosk_model, 16000)
        rec_open.SetWords(False)

        # 2. Targeted Command Grammar Recognizer (Fast, high acoustic precision)
        vocab_json = json.dumps(list(set(COMMAND_VOCABULARY)))
        rec_grammar = vosk.KaldiRecognizer(vosk_model, 16000, vocab_json)
        rec_grammar.SetWords(False)
        print("[Vosk] Models successfully initialized with 16kHz sample rate.")
    except Exception as e:
        print(f"[Vosk] Warning: Could not initialize Vosk: {e}")

def convert_to_wav(input_bytes, ext=".webm"):
    """Converts uploaded audio bytes to 16kHz mono WAV using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as in_f:
        in_f.write(input_bytes)
        in_path = in_f.name

    out_path = in_path + ".wav"
    try:
        cmd = [
            "ffmpeg", "-y", "-i", in_path,
            "-ar", "16000", "-ac", "1", "-f", "wav", out_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=5)
        with open(out_path, "rb") as f:
            wav_bytes = f.read()
        return wav_bytes
    except Exception as e:
        print(f"[FFmpeg] Audio conversion error: {e}")
        return None
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)
        if os.path.exists(out_path):
            os.remove(out_path)

def transcribe_wav(wav_bytes):
    """Runs audio through both Open and Grammar Vosk recognizers."""
    if not vosk_model:
        return {"open": "(Vosk model not loaded)", "grammar": "(Vosk model not loaded)", "duration": 0}

    # Reset recognizers for a fresh run
    rec_open.Reset()
    rec_grammar.Reset()

    # Process in 4000 byte chunks
    chunk_size = 4000
    for i in range(0, len(wav_bytes), chunk_size):
        chunk = wav_bytes[i:i + chunk_size]
        rec_open.AcceptWaveform(chunk)
        rec_grammar.AcceptWaveform(chunk)

    res_open = json.loads(rec_open.FinalResult()).get("text", "").strip()
    res_grammar = json.loads(rec_grammar.FinalResult()).get("text", "").strip()

    duration = round(len(wav_bytes) / (16000 * 2), 2)
    return {
        "open": res_open,
        "grammar": res_grammar,
        "duration": duration
    }

class BenchmarkHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler for serving web test interface and processing API calls."""

    def end_headers(self):
        # Enable CORS for local cross-origin/file testing
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ["/", "/index.html"]:
            self.path = "/voice_commands.html"
            return super().do_GET()

        elif path.startswith("/recordings/"):
            # Serve saved test recordings
            filename = os.path.basename(path)
            file_path = os.path.join(RECORDINGS_DIR, filename)
            if os.path.exists(file_path):
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(os.path.getsize(file_path)))
                self.end_headers()
                with open(file_path, "rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return
            else:
                self.send_error(404, "Recording not found")
                return

        elif path == "/api/stats":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                with open(RESULTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                tests = data.get("tests", {})
                total_tests = len(tests)
                ratings = [v["rating"] for v in tests.values() if v.get("rating")]
                avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else 0.0

                weak_commands = [
                    {"id": k, "title": v.get("title"), "rating": v.get("rating"), "recognized": v.get("grammar_text")}
                    for k, v in tests.items() if v.get("rating", 5) <= 2
                ]

                resp = {
                    "total_tested": total_tests,
                    "target_total": 60,
                    "average_rating": avg_rating,
                    "completion_pct": round((total_tests / 60) * 100, 1),
                    "weak_commands": weak_commands,
                    "tests": tests
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))
            except Exception as e:
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
            return

        # Fallback to static file serving
        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        if path == "/api/transcribe":
            # Expects audio bytes with query params or headers
            query_params = urllib.parse.parse_qs(parsed.query)
            cmd_id = query_params.get("cmd_id", [self.headers.get("X-Command-Id", "0")])[0]
            phrase_param = query_params.get("phrase", [""])[0]
            phrase = urllib.parse.unquote(phrase_param or self.headers.get("X-Expected-Phrase", ""))
            content_type = self.headers.get("Content-Type", "audio/webm")

            ext = ".wav" if "wav" in content_type else ".webm"
            t0 = time.time()
            wav_bytes = convert_to_wav(body, ext=ext)

            if not wav_bytes:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Failed to decode audio"}).encode("utf-8"))
                return

            results = transcribe_wav(wav_bytes)
            latency_ms = int((time.time() - t0) * 1000)

            # Save recording file for persistent playback and review
            ts_str = time.strftime("%Y%m%d_%H%M%S")
            rec_filename = f"cmd_{cmd_id}_{ts_str}.wav"
            rec_path = os.path.join(RECORDINGS_DIR, rec_filename)
            with open(rec_path, "wb") as f:
                f.write(wav_bytes)

            resp = {
                "status": "ok",
                "open_text": results["open"],
                "grammar_text": results["grammar"],
                "duration_seconds": results["duration"],
                "latency_ms": latency_ms,
                "audio_url": f"/recordings/{rec_filename}",
                "rec_filename": rec_filename
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        elif path == "/api/save_rating":
            try:
                payload = json.loads(body.decode("utf-8"))
                cmd_id = str(payload.get("cmd_id"))

                with open(RESULTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)

                data["tests"][cmd_id] = {
                    "cmd_id": cmd_id,
                    "title": payload.get("title"),
                    "category": payload.get("category"),
                    "phrase_spoken": payload.get("phrase_spoken"),
                    "open_text": payload.get("open_text"),
                    "grammar_text": payload.get("grammar_text"),
                    "rating": int(payload.get("rating", 0)),
                    "notes": payload.get("notes", ""),
                    "audio_url": payload.get("audio_url"),
                    "tested_at": time.time(),
                    "tested_date": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                data["updated_at"] = time.time()

                with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "saved", "saved_id": cmd_id}).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))

        elif path == "/api/clear_data":
            try:
                with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                    json.dump({"tests": {}, "created_at": time.time(), "updated_at": time.time()}, f, indent=2)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "cleared"}).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_error(404, "Unknown API route")

def run_server(port=8765):
    print("=" * 60)
    print("  OKUM VOICE ASSISTANT - ACOUSTIC BENCHMARK & CALIBRATION")
    print("=" * 60)
    init_vosk()
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, BenchmarkHandler)
    print(f"\n[Ready] Calibration Suite running at: http://127.0.0.1:{port}")
    print(f"[Ready] Recordings stored at: {RECORDINGS_DIR}")
    print(f"[Ready] Benchmark results saved to: {RESULTS_FILE}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Stopped] Server shut down cleanly.")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    run_server(port)
