"""
Okum Voice Intent Parser & System/Hardware Command Executor.
Accent-forgiving normalization, spoken-number parsing, regex + fuzzy matching,
and native Linux execution for System Volume, Hardware Telemetry, Windows, and Diagnostics.
"""

import re
import os
import time
import shutil
import socket
import difflib
import subprocess
from dataclasses import dataclass, field
from datetime import datetime

try:
    import psutil
except ImportError:
    psutil = None


@dataclass
class VoiceIntent:
    action: str
    params: dict = field(default_factory=dict)
    confidence: float = 1.0
    raw_text: str = ""
    had_wake_word: bool = False


# Wake word variations (including phonetic spellings Whisper/Vosk produce for "Okum")
WAKE_WORDS = (
    "okum", "oakum", "okam", "ocom", "okem", "ocum", "o come", "oh come", "o calm", "okhum"
)

WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hay|hi|hello|yo|ok|okay|welcome)\s+)?(?:"
    + "|".join(re.escape(w) for w in WAKE_WORDS)
    + r")[\s,.:!?-]+",
    re.IGNORECASE,
)

WAKE_EXACT_RE = re.compile(
    r"^(?:(?:hey|hay|hi|hello|yo|ok|okay)\s+)?(?:"
    + "|".join(re.escape(w) for w in WAKE_WORDS)
    + r")[\s,.:!?]*$",
    re.IGNORECASE,
)

WAKE_ANYWHERE_RE = re.compile(
    r"\b(?:(?:hey|hay|hi|hello)\s+)?(?:"
    + "|".join(re.escape(w) for w in WAKE_WORDS)
    + r")\b",
    re.IGNORECASE,
)

# Spoken number words -> int (0..100)
_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def normalize_transcript(text: str) -> str:
    """Normalizes Whisper/Vosk text for accent-tolerant matching."""
    t = (text or "").strip().lower()
    # Expand common contractions
    replacements = [
        ("what's", "what is"),
        ("whats", "what is"),
        ("today's", "todays"),
        ("don't", "dont"),
        ("i'm", "i am"),
        ("it's", "it is"),
        ("can't", "cannot"),
        ("wi-fi", "wifi"),
        ("wi fi", "wifi"),
        ("minimise", "minimize"),
        ("minimised", "minimize"),
        ("minimized", "minimize"),
        ("minimising", "minimize"),
        ("minimizing", "minimize"),
        ("maximise", "maximize"),
        ("per cent", "percent"),
        ("%", " percent "),
    ]
    for old, new in replacements:
        t = t.replace(old, new)
    # Strip punctuation except spaces & alphanumerics
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_number_0_to_100(text: str):
    """Extracts an integer 0..100 from digits or spoken English words in text."""
    t = normalize_transcript(text)
    if re.search(r"\b(?:max|maximum|full|all the way up|one hundred|a hundred|hundred)\b", t):
        return 100
    if re.search(r"\b(?:half|halfway)\b", t):
        return 50
    if re.search(r"\b(?:quarter)\b", t):
        return 25

    digit_match = re.search(r"\b(\d{1,3})\b", t)
    if digit_match:
        val = int(digit_match.group(1))
        return max(0, min(100, val))

    words = t.split()
    for i, w in enumerate(words):
        if w in _TENS:
            val = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _UNITS and _UNITS[words[i + 1]] < 10:
                val += _UNITS[words[i + 1]]
            return max(0, min(100, val))
        if w in _UNITS:
            return _UNITS[w]
    return None


def strip_wake_word(raw_text: str):
    """Returns (core_text, had_wake_word)."""
    raw = (raw_text or "").strip()
    if WAKE_PREFIX_RE.match(raw):
        return WAKE_PREFIX_RE.sub("", raw, count=1).strip(), True
    norm = normalize_transcript(raw)
    if WAKE_PREFIX_RE.match(norm + " "):
        stripped = WAKE_PREFIX_RE.sub("", norm + " ", count=1).strip()
        return stripped, True
    # Also support trailing wake word like "are you listening okum"
    if WAKE_ANYWHERE_RE.search(norm):
        return norm, True
    return raw, False


def is_wake_word_only(raw_text: str) -> bool:
    raw = (raw_text or "").strip()
    if WAKE_EXACT_RE.match(raw):
        return True
    norm = normalize_transcript(raw)
    return bool(WAKE_EXACT_RE.match(norm))


# ==============================================================================
# Precompiled Intent Rules (Ordered by Specificity)
# ==============================================================================
INTENT_RULES = [
    # --- Microphone / Assistant Diagnostics ---
    ("MUTE_MIC", re.compile(
        r"\b(?:mute\s+(?:the\s+)?(?:mic|microphone)|stop\s+listening(?:\s+to\s+me)?|deafen\s+(?:assistant|okum)|turn\s+off\s+(?:the\s+)?(?:mic|microphone))\b"
    )),
    ("DIAGNOSTIC", re.compile(
        r"\b(?:are\s+you\s+listening|can\s+you\s+hear\s+me|do\s+you\s+hear\s+me|voice\s+(?:check|diagnostic|status|test)|test\s+(?:the\s+)?mic|mic\s+(?:check|test|status)|assistant\s+status)\b"
    )),

    # --- Shuffle (before Pause / Play) ---
    ("SHUFFLE_OFF", re.compile(
        r"\b(?:shuffle\s+off|stop\s+shuffle|turn\s+off\s+shuffle|disable\s+shuffle|cancel\s+shuffle|no\s+shuffle|dont\s+shuffle|off\s+shuffle|play\s+in\s+order)\b"
    )),
    ("SHUFFLE_ON", re.compile(
        r"\b(?:shuffle\s+on|turn\s+on\s+shuffle|start\s+shuffle|enable\s+shuffle|shuffle\s+mode|shuffle\s+(?:my\s+)?(?:music|songs|tracks)|play\s+shuffle|mix\s+up\s+(?:the\s+)?songs)\b|^(?:please\s+)?shuffle(?:\s+please)?$"
    )),

    # --- Music Mute / Unmute / What's Playing (before System Mute) ---
    ("UNMUTE_MUSIC", re.compile(
        r"\b(?:unmute\s+(?:the\s+)?music|restore\s+(?:the\s+)?music\s+sound)\b"
    )),
    ("MUTE_MUSIC", re.compile(
        r"\b(?:mute\s+(?:the\s+)?music|silence\s+(?:the\s+)?music|kill\s+(?:the\s+)?music)\b"
    )),
    ("WHATS_PLAYING", re.compile(
        r"\b(?:what\s+song\s+is\s+this|what\s+track\s+is\s+this|what\s+is\s+playing(?:\s+right\s+now|\s+now)?|current\s+(?:track|song)(?:\s+name)?|which\s+song\s+is\s+this|name\s+of\s+this\s+song)\b"
    )),

    # --- System Volume & Audio (A3 Priority) ---
    ("UNMUTE_SYSTEM", re.compile(
        r"\b(?:unmute(?:\s+(?:the\s+)?(?:sound|audio|speakers|system|volume))?|restore\s+(?:the\s+)?(?:audio|sound))\b"
    )),
    ("MUTE_SYSTEM", re.compile(
        r"\b(?:mute\s+(?:the\s+)?(?:system|all\s+audio|audio|sound|speakers|volume|pc|laptop)|silence\s+(?:the\s+)?speakers)\b"
    )),
    ("GET_VOLUME", re.compile(
        r"\b(?:what\s+is\s+(?:the\s+)?volume|check\s+(?:the\s+)?volume(?:\s+level)?|how\s+loud\s+is\s+(?:the\s+)?(?:sound|volume)|current\s+volume|volume\s+level)\b"
    )),
    ("VOLUME_SET", re.compile(
        r"\b(?:(?:set\s+)?(?:the\s+)?(?:system\s+)?volume\s+(?:to\s+)?(?:max|maximum|full|half|halfway|quarter|\d{1,3}|zero|ten|twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety|one\s+hundred|hundred)(?:\s+percent)?|maximum\s+volume|max\s+volume|full\s+volume|turn\s+(?:the\s+)?volume\s+all\s+the\s+way\s+up)\b"
    )),
    ("VOLUME_UP", re.compile(
        r"\b(?:volume\s+up(?:\s+by)?(?:\s+\d+)?|turn\s+(?:the\s+)?(?:volume|sound|it)\s+up|increase\s+(?:the\s+)?(?:volume|sound)|raise\s+(?:the\s+)?volume|make\s+it\s+louder|louder\s+please)\b|^louder$"
    )),
    ("VOLUME_DOWN", re.compile(
        r"\b(?:volume\s+down(?:\s+by)?(?:\s+\d+)?|turn\s+(?:the\s+)?(?:volume|sound|it)\s+down|decrease\s+(?:the\s+)?(?:volume|sound)|lower\s+(?:the\s+)?(?:volume|sound)|make\s+it\s+quieter|quieter\s+please)\b|^quieter$"
    )),

    # --- Hardware & System Telemetry (A3 Priority) ---
    ("CHARGING_STATUS", re.compile(
        r"\b(?:is\s+(?:the\s+|my\s+)?(?:laptop|computer|pc|battery|it)\s+charging|am\s+i\s+plugged\s+in|charging\s+status|power\s+status|check\s+(?:charging|power)(?:\s+status)?|is\s+power\s+plugged\s+in)\b"
    )),
    ("BATTERY_LEVEL", re.compile(
        r"\b(?:battery\s+(?:level|percentage|percent|status|life|left|remaining)?|how\s+much\s+battery(?:\s+do\s+i\s+have|\s+is\s+left|\s+left)?|check\s+(?:the\s+|my\s+)?battery)\b"
    )),
    ("SYSTEM_PERFORMANCE", re.compile(
        r"\b(?:system\s+performance|check\s+(?:cpu|memory|ram)(?:\s+usage)?|(?:cpu|memory|ram)\s+(?:usage|load|status)|how\s+much\s+(?:memory|ram)(?:\s+is\s+free|\s+left|\s+used)?|system\s+load|check\s+performance)\b"
    )),
    ("DISK_SPACE", re.compile(
        r"\b(?:how\s+much\s+(?:storage|disk\s+space|space)\s+(?:is\s+)?left|check\s+(?:disk|storage)(?:\s+space)?|(?:free\s+)?(?:disk|storage|hard\s+drive)\s+space|storage\s+(?:left|status|remaining))\b"
    )),
    ("NETWORK_STATUS", re.compile(
        r"\b(?:(?:check\s+)?(?:wifi|network|internet)\s+status|am\s+i\s+connected(?:\s+to\s+(?:the\s+)?(?:internet|wifi))?|am\s+i\s+online|what\s+is\s+my\s+wifi(?:\s+status)?|check\s+(?:wifi|internet|network))\b"
    )),
    ("TEMPERATURE", re.compile(
        r"\b(?:(?:check\s+)?(?:laptop\s+|cpu\s+|system\s+)?(?:temperature|temp|thermal\s+status)|how\s+hot\s+is\s+(?:my\s+|the\s+)?(?:laptop|cpu|pc)|is\s+(?:my\s+|the\s+)?(?:laptop|pc|it)\s+overheating)\b"
    )),
    ("IP_ADDRESS", re.compile(
        r"\b(?:what\s+is\s+my\s+ip(?:\s+address)?|local\s+(?:ip|network)\s+address|check\s+(?:my\s+)?ip(?:\s+address)?|my\s+ip\s+address|ip\s+address)\b"
    )),
    ("UPTIME", re.compile(
        r"\b(?:(?:check\s+)?(?:system|computer|laptop)\s+uptime|how\s+long\s+has\s+(?:my\s+|the\s+)?(?:laptop|computer|pc|system)\s+been\s+on)\b|^uptime$"
    )),

    # --- Mini Player (Hide before Show) ---
    ("HIDE_MINI_PLAYER", re.compile(
        r"\b(?:hide|close|dismiss)\s+(?:the\s+)?(?:mini|floating|small)\s*(?:player|music)\b"
    )),
    ("MINI_PLAYER", re.compile(
        r"\b(?:(?:open|show)\s+(?:the\s+)?(?:mini|floating|small)\s*(?:player|music)|mini\s+player|floating\s+(?:player|music))\b"
    )),

    # --- Window Minimize / Restore ---
    ("RESTORE_WINDOWS", re.compile(
        r"\b(?:restore\s+(?:all\s+)?(?:windows|tabs)|unminimize\s+(?:all\s+)?(?:windows|tabs)|bring\s+back\s+(?:my\s+|all\s+)?(?:windows|tabs)|show\s+(?:my\s+)?windows)\b"
    )),
    ("MINIMIZE_ALL", re.compile(
        r"\b(?:minimize\s+(?:all\s+)?(?:the\s+)?(?:windows|window|tabs|tab|everything)?|hide\s+(?:all\s+)?(?:the\s+)?(?:windows|tabs)|show\s+(?:the\s+)?desktop|clear\s+(?:the\s+)?desktop)\b"
    )),

    # --- Music Playback Controls ---
    ("PAUSE_MUSIC", re.compile(
        r"\b(?:(?:stop|pause|hold)\s+(?:the\s+)?(?:music|song|track|playback|playing)|shut\s+up|be\s+quiet)\b|^(?:stop|pause|halt|quiet|silence|mute)(?:\s+please)?$"
    )),
    ("NEXT_TRACK", re.compile(
        r"\b(?:next\s+(?:track|song|music|one)|skip\s+(?:this\s+|the\s+)?(?:track|song|music|this|it)?|play\s+next(?:\s+(?:song|track))?)\b|^(?:next|skip)(?:\s+please)?$"
    )),
    ("PREV_TRACK", re.compile(
        r"\b(?:previous\s+(?:track|song|music|one)|prev\s+(?:track|song|music|one)|go\s+back(?:\s+one\s+(?:track|song))?|play\s+(?:the\s+)?(?:previous|last)(?:\s+(?:song|track))?|last\s+(?:song|track))\b|^(?:previous|prev|back)(?:\s+please)?$"
    )),
    ("PLAY_MUSIC", re.compile(
        r"\b(?:(?:play|resume|start|unpause|continue)\s+(?:the\s+)?(?:music|song|songs|track|playback|playing)|resume\s+playback)\b|^(?:play|resume|unpause)(?:\s+please)?$"
    )),

    # --- iLearn & Analytics ---
    ("OPEN_ANALYTICS", re.compile(
        r"\b(?:open\s+(?:my\s+)?(?:ilearn|analytics|dashboard|productivity\s+stats)|show\s+(?:my\s+)?(?:productivity\s+stats|analytics|ilearn))\b"
    )),
    ("SCREEN_TIME", re.compile(
        r"\b(?:screen\s+time(?:\s+today)?|how\s+long\s+have\s+i\s+(?:worked|been\s+active|been\s+on)(?:\s+today)?|check\s+(?:my\s+)?(?:active\s+time|screen\s+time|wellbeing))\b"
    )),

    # --- Time & Date ---
    ("GET_TIME", re.compile(
        r"\b(?:what\s+(?:is\s+)?(?:the\s+)?time(?:\s+now|\s+is\s+it)?|current\s+time|check\s+(?:the\s+)?time|tell\s+me\s+(?:the\s+)?time)\b|^time$"
    )),
    ("GET_DATE", re.compile(
        r"\b(?:what\s+(?:is\s+)?(?:the\s+|todays\s+)?date|current\s+date|check\s+(?:the\s+)?date|tell\s+me\s+(?:the\s+)?date|todays\s+date)\b|^date$"
    )),
    ("GET_DAY", re.compile(
        r"\b(?:what\s+day\s+is\s+it(?:\s+today)?|what\s+day\s+of\s+the\s+week|is\s+it\s+(?:a\s+)?weekday\s+or\s+weekend)\b"
    )),
]

# Fuzzy fallback phrase bank (catches strong accent / offline-STT phonetic drift)
FUZZY_COMMAND_PHRASES = {
    "minimize windows": "MINIMIZE_ALL",
    "minimize all windows": "MINIMIZE_ALL",
    "minimize all tabs": "MINIMIZE_ALL",
    "minimize tabs": "MINIMIZE_ALL",
    "show desktop": "MINIMIZE_ALL",
    "restore windows": "RESTORE_WINDOWS",
    "play music": "PLAY_MUSIC",
    "resume music": "PLAY_MUSIC",
    "pause music": "PAUSE_MUSIC",
    "stop music": "PAUSE_MUSIC",
    "next track": "NEXT_TRACK",
    "next song": "NEXT_TRACK",
    "skip track": "NEXT_TRACK",
    "previous track": "PREV_TRACK",
    "previous song": "PREV_TRACK",
    "shuffle on": "SHUFFLE_ON",
    "shuffle off": "SHUFFLE_OFF",
    "mini player": "MINI_PLAYER",
    "hide mini player": "HIDE_MINI_PLAYER",
    "what song is this": "WHATS_PLAYING",
    "volume up": "VOLUME_UP",
    "volume down": "VOLUME_DOWN",
    "maximum volume": "VOLUME_SET",
    "volume half": "VOLUME_SET",
    "mute system": "MUTE_SYSTEM",
    "unmute sound": "UNMUTE_SYSTEM",
    "what is the volume": "GET_VOLUME",
    "mute microphone": "MUTE_MIC",
    "battery level": "BATTERY_LEVEL",
    "how much battery": "BATTERY_LEVEL",
    "is laptop charging": "CHARGING_STATUS",
    "system performance": "SYSTEM_PERFORMANCE",
    "cpu usage": "SYSTEM_PERFORMANCE",
    "disk space": "DISK_SPACE",
    "storage left": "DISK_SPACE",
    "wifi status": "NETWORK_STATUS",
    "network status": "NETWORK_STATUS",
    "check temperature": "TEMPERATURE",
    "ip address": "IP_ADDRESS",
    "system uptime": "UPTIME",
    "what time is it": "GET_TIME",
    "what is the date": "GET_DATE",
    "screen time today": "SCREEN_TIME",
    "open analytics": "OPEN_ANALYTICS",
    "are you listening": "DIAGNOSTIC",
}

# Commands safe to trigger directly while music is playing (even without wake word)
MUSIC_SAFE_DIRECT_ACTIONS = {
    "PAUSE_MUSIC", "MUTE_MUSIC", "UNMUTE_MUSIC", "NEXT_TRACK", "PREV_TRACK",
    "SHUFFLE_ON", "SHUFFLE_OFF", "VOLUME_UP", "VOLUME_DOWN", "VOLUME_SET",
    "MUTE_SYSTEM", "UNMUTE_SYSTEM", "MINIMIZE_ALL", "RESTORE_WINDOWS",
    "MINI_PLAYER", "HIDE_MINI_PLAYER", "WHATS_PLAYING", "MUTE_MIC",
}


def parse_voice_intent(raw_text: str, music_playing: bool = False, manual_trigger: bool = False):
    """
    Parses a transcript into a VoiceIntent or None.
    Respects direct hands-free commands + wake-word prefixing + music-playing bleed protection.
    """
    if not raw_text or not raw_text.strip():
        return None

    core_raw, had_wake = strip_wake_word(raw_text)
    core = normalize_transcript(core_raw)
    full_norm = normalize_transcript(raw_text)

    if not core and not full_norm:
        return None

    matched_action = None
    confidence = 1.0

    # 1. Exact/Regex Match
    for action, pattern in INTENT_RULES:
        if pattern.search(core) or pattern.search(full_norm):
            matched_action = action
            confidence = 1.0
            break

    # 2. Accent-forgiving Fuzzy Fallback (only for concise command-like utterances <= 6 words)
    if matched_action is None:
        candidate = core or full_norm
        word_count = len(candidate.split())
        if 1 <= word_count <= 6 and len(candidate) >= 4:
            best_score = 0.0
            best_action = None
            for phrase, action in FUZZY_COMMAND_PHRASES.items():
                # Only compare phrases with similar word length to avoid false positives
                if abs(len(phrase.split()) - word_count) > 2:
                    continue
                score = difflib.SequenceMatcher(None, candidate, phrase).ratio()
                if score > best_score:
                    best_score = score
                    best_action = action
            if best_score >= 0.80:
                matched_action = best_action
                confidence = round(best_score, 2)

    if matched_action is None:
        return None

    # Music speaker-bleed protection: require wake word, manual hotkey, or a music-safe direct command
    if music_playing and not had_wake and not manual_trigger:
        if matched_action not in MUSIC_SAFE_DIRECT_ACTIONS:
            return None
        # Also block single-word lyric false positives like "stop" inside a 5-word lyric line
        if matched_action == "PAUSE_MUSIC" and len(full_norm.split()) > 4:
            return None

    # Extract parameters (e.g., volume numbers)
    params = {}
    if matched_action == "VOLUME_SET":
        level = extract_number_0_to_100(core or full_norm)
        if level is None:
            level = 50
        params["level"] = level
    elif matched_action in ("VOLUME_UP", "VOLUME_DOWN"):
        delta = extract_number_0_to_100(core or full_norm)
        params["delta"] = delta if (delta is not None and 1 <= delta <= 50) else 10

    return VoiceIntent(
        action=matched_action,
        params=params,
        confidence=confidence,
        raw_text=raw_text.strip(),
        had_wake_word=had_wake,
    )


# ==============================================================================
# System Volume & Hardware Telemetry Actions
# ==============================================================================
class SystemVoiceActions:
    """Executes Linux system volume, window, and hardware telemetry voice commands."""

    @staticmethod
    def _get_sink_volume_info():
        vol = None
        muted = False
        try:
            r = subprocess.run(
                ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                capture_output=True, text=True, timeout=2
            )
            if r.returncode == 0:
                m = re.search(r"(\d+)%", r.stdout)
                if m:
                    vol = int(m.group(1))
            m_res = subprocess.run(
                ["pactl", "get-sink-mute", "@DEFAULT_SINK@"],
                capture_output=True, text=True, timeout=2
            )
            if m_res.returncode == 0:
                muted = ("yes" in m_res.stdout.lower())
        except Exception:
            pass
        return vol, muted

    @classmethod
    def volume_up(cls, delta=10) -> str:
        cur, _ = cls._get_sink_volume_info()
        target = min(100, (cur if cur is not None else 50) + int(delta))
        subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], check=False, timeout=2)
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{target}%"], check=False, timeout=2)
        return f"Volume at {target} percent."

    @classmethod
    def volume_down(cls, delta=10) -> str:
        cur, _ = cls._get_sink_volume_info()
        target = max(0, (cur if cur is not None else 50) - int(delta))
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{target}%"], check=False, timeout=2)
        return f"Volume at {target} percent."

    @classmethod
    def volume_set(cls, level=50) -> str:
        level = max(0, min(100, int(level)))
        if level > 0:
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], check=False, timeout=2)
        subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"], check=False, timeout=2)
        return f"Volume set to {level} percent."

    @classmethod
    def mute_system(cls) -> str:
        subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1"], check=False, timeout=2)
        return ""  # System audio is muted, no TTS needed

    @classmethod
    def unmute_system(cls) -> str:
        subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], check=False, timeout=2)
        vol, _ = cls._get_sink_volume_info()
        return f"Audio unmuted, volume at {vol} percent." if vol is not None else "Audio unmuted."

    @classmethod
    def get_volume(cls) -> str:
        vol, muted = cls._get_sink_volume_info()
        if vol is None:
            return "I couldn't read the system volume."
        if muted:
            return f"System audio is muted, set at {vol} percent."
        return f"System volume is at {vol} percent."

    @staticmethod
    def battery_level() -> str:
        if psutil and hasattr(psutil, "sensors_battery"):
            bat = psutil.sensors_battery()
            if bat:
                pct = int(round(bat.percent))
                if bat.power_plugged:
                    if pct >= 99:
                        return f"Battery is fully charged at {pct} percent and plugged in."
                    return f"Battery is at {pct} percent and charging."
                rem = ""
                if bat.secsleft and 0 < bat.secsleft < 86400:
                    h = bat.secsleft // 3600
                    m = (bat.secsleft % 3600) // 60
                    rem = f", about {h} hours and {m} minutes remaining" if h > 0 else f", about {m} minutes remaining"
                return f"Battery is at {pct} percent{rem}."
        return "No battery detected on this system."

    @staticmethod
    def charging_status() -> str:
        if psutil and hasattr(psutil, "sensors_battery"):
            bat = psutil.sensors_battery()
            if bat:
                pct = int(round(bat.percent))
                if bat.power_plugged:
                    return f"Yes, your laptop is plugged in and charging at {pct} percent."
                return f"No, you are running on battery at {pct} percent."
        return "I couldn't detect power adapter status."

    @staticmethod
    def system_performance() -> str:
        if not psutil:
            return "System performance monitoring is unavailable."
        cpu = int(round(psutil.cpu_percent(interval=0.2)))
        vm = psutil.virtual_memory()
        used_gb = round((vm.total - vm.available) / (1024 ** 3), 1)
        total_gb = round(vm.total / (1024 ** 3), 1)
        avail_gb = round(vm.available / (1024 ** 3), 1)
        return (
            f"CPU usage is {cpu} percent. "
            f"Memory is at {int(round(vm.percent))} percent, with {used_gb} gigabytes used and {avail_gb} of {total_gb} gigabytes available."
        )

    @staticmethod
    def disk_space() -> str:
        usage = shutil.disk_usage("/")
        free_gb = round(usage.free / (1024 ** 3), 1)
        total_gb = round(usage.total / (1024 ** 3), 1)
        used_pct = int(round((usage.used / usage.total) * 100))
        msg = f"You have {free_gb} gigabytes free on your main drive out of {total_gb}, at {used_pct} percent used."
        if os.path.ismount("/mnt/ssd_e"):
            try:
                ssd = shutil.disk_usage("/mnt/ssd_e")
                ssd_free = round(ssd.free / (1024 ** 3), 1)
                msg += f" Your second SSD has {ssd_free} gigabytes free."
            except Exception:
                pass
        return msg

    @staticmethod
    def network_status() -> str:
        try:
            r = subprocess.run(
                ["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL", "dev", "wifi", "list", "--rescan", "no"],
                capture_output=True, text=True, timeout=2
            )
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if line.startswith("yes:"):
                        parts = line.split(":")
                        ssid = parts[1] if len(parts) > 1 and parts[1] else "Wi-Fi"
                        sig = parts[2] if len(parts) > 2 else ""
                        sig_str = f" with {sig} percent signal" if sig else ""
                        return f"You are connected to {ssid}{sig_str}."
            # Check ethernet or general connectivity
            c = subprocess.run(
                ["nmcli", "-t", "-f", "STATE", "general"],
                capture_output=True, text=True, timeout=2
            )
            if c.returncode == 0 and "connected" in c.stdout.lower():
                return "Your network is connected."
            return "You appear to be offline with no active Wi-Fi connection."
        except Exception:
            return "I couldn't check network status."

    @staticmethod
    def temperature() -> str:
        temps = []
        if psutil and hasattr(psutil, "sensors_temperatures"):
            try:
                all_t = psutil.sensors_temperatures() or {}
                for key in ("coretemp", "k10temp", "zenpower", "acpitz"):
                    if key in all_t and all_t[key]:
                        for entry in all_t[key]:
                            if entry.current and 15 < entry.current < 120:
                                temps.append(entry.current)
                        if temps:
                            break
            except Exception:
                pass
        if not temps:
            # Fallback to /sys/class/thermal
            try:
                for z in range(15):
                    p = f"/sys/class/thermal/thermal_zone{z}/temp"
                    if os.path.exists(p):
                        val = int(open(p).read().strip()) / 1000.0
                        if 20 < val < 115:
                            temps.append(val)
            except Exception:
                pass
        if not temps:
            return "I couldn't read laptop temperature sensors."
        peak = int(round(max(temps)))
        status = "running hot" if peak >= 80 else ("warm" if peak >= 68 else "cool and normal")
        return f"CPU temperature is {peak} degrees Celsius, {status}."

    @staticmethod
    def ip_address() -> str:
        ip = None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(1.0)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
        except Exception:
            try:
                r = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2)
                if r.returncode == 0 and r.stdout.strip():
                    ip = r.stdout.strip().split()[0]
            except Exception:
                pass
        if not ip:
            return "No local IP address found. You may be offline."
        spoken_ip = ip.replace(".", " dot ")
        return f"Your local IP address is {spoken_ip}."

    @staticmethod
    def uptime() -> str:
        if not psutil:
            return "Uptime information is unavailable."
        secs = int(max(0, time.time() - psutil.boot_time()))
        days = secs // 86400
        hours = (secs % 86400) // 3600
        mins = (secs % 3600) // 60
        parts = []
        if days:
            parts.append(f"{days} {'day' if days == 1 else 'days'}")
        if hours:
            parts.append(f"{hours} {'hour' if hours == 1 else 'hours'}")
        parts.append(f"{mins} {'minute' if mins == 1 else 'minutes'}")
        return "Your laptop has been on for " + ", ".join(parts) + "."

    @staticmethod
    def minimize_all_windows() -> str:
        subprocess.run(["wmctrl", "-k", "on"], check=False, timeout=2)
        return "Minimising windows."

    @staticmethod
    def restore_windows() -> str:
        subprocess.run(["wmctrl", "-k", "off"], check=False, timeout=2)
        return "Restoring windows."

    @staticmethod
    def current_time_speech() -> str:
        now = datetime.now()
        return f"The time is {now.strftime('%I:%M %p').lstrip('0')}."

    @staticmethod
    def current_date_speech() -> str:
        now = datetime.now()
        day = now.day
        suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        return f"Today is {now.strftime(f'%A, %B {day}{suffix}, %Y')}."

    @staticmethod
    def current_day_speech() -> str:
        now = datetime.now()
        day_name = now.strftime("%A")
        is_wknd = now.weekday() >= 5
        return f"Today is {day_name}, enjoy the weekend." if is_wknd else f"Today is {day_name}."
