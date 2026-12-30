# Okum Voice

Local-first Speech-to-Text (STT), Text-to-Speech (TTS), and voice-command orchestration engine built for low-latency hands-free desktop and study workflows.

## Architecture
- **Speech & Audio Pipeline (`services/stt_engine.py`, `services/tts_service.py`, `services/voice_service.py`)** — Modular offline/hybrid speech recognition and synthesis services.
- **Voice Command Router (`services/voice_commands.py`, `voice_commands.html`)** — Maps spoken intents to local actions and displays an interactive command reference UI.
- **Benchmarking & Verification (`voice_benchmark_server.py`, `tests/`)** — Latency/accuracy benchmark harness plus automated test suites (`test_voice_suite.py`, `test_voice_system.py`, `test_voice_live.py`, `test_voice_upgrade.py`).

## Run Benchmarks & Tests
```bash
python3 voice_benchmark_server.py
pytest tests/
```

---

*Built by **Mphathisi Ndlovu** (`Teqmaster` / `Mphatic`) under **M.P.A.S** · [mphathisi.com](https://mphathisi.com) · [iDevMight29K](https://idevmight29k.vercel.app) · [@theteqmaster-cyber](https://github.com/theteqmaster-cyber)*
