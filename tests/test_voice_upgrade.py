import re
import numpy as np

# Robust Regex Command Patterns with Word Boundaries
RE_PAUSE = re.compile(
    r'\b(?:stop|pause|halt|quiet|be quiet|shut up|silence|mute)\b'
    r'|'
    r'\b(?:stop|pause)\s*(?:the\s*)?(?:music|song|track|playback|playing)?\b',
    re.IGNORECASE
)

RE_PLAY = re.compile(
    r'\b(?:play|resume|start|unpause|continue)\s*(?:the\s*)?(?:music|song|track|playback|playing)?\b'
    r'|'
    r'\b(?:play|resume|unpause)\b',
    re.IGNORECASE
)

RE_NEXT = re.compile(
    r'\b(?:next\s+(?:track|song|music|one)|skip\s+(?:the\s+)?(?:track|song|music|this|it)?|play\s+next)\b'
    r'|'
    r'^(?:okum\s+|hey\s+okum\s+)?(?:next|skip)(?:\s+please)?$',
    re.IGNORECASE
)

RE_PREV = re.compile(
    r'\b(?:previous\s+(?:track|song|music|one)|prev\s+(?:track|song|music|one)|go\s+back|play\s+previous|last\s+(?:song|track))\b'
    r'|'
    r'^(?:okum\s+|hey\s+okum\s+)?(?:previous|prev|back)(?:\s+please)?$',
    re.IGNORECASE
)

RE_MINIMIZE = re.compile(
    r'\b(?:minimi[sz]e\s*(?:all\s*)?(?:tabs|windows)?|hide\s*(?:all\s*)?(?:tabs|windows)?|show\s*desktop)\b',
    re.IGNORECASE
)

RE_TIME = re.compile(
    r'\b(?:what(?:\s*is|\s*\'?s)?\s*(?:the\s*)?time(?:\s*now|\s*is\s*it)?|current\s*time|check\s*time|tell\s*me\s*the\s*time)\b'
    r'|'
    r'^(?:okum\s+|hey\s+okum\s+)?time$',
    re.IGNORECASE
)

RE_DATE = re.compile(
    r'\b(?:what(?:\s*is|\s*\'?s)?\s*(?:the\s*|today\'?s\s*)?date|current\s*date|check\s*date|today\'?s\s*date)\b'
    r'|'
    r'^(?:okum\s+|hey\s+okum\s+)?date$',
    re.IGNORECASE
)

RE_SHUFFLE_OFF = re.compile(
    r'\b(?:shuffle\s+off|stop\s+shuffle|turn\s+off\s+shuffle|disable\s+shuffle|cancel\s+shuffle|no\s+shuffle|don\'?t\s+shuffle|off\s+shuffle)\b',
    re.IGNORECASE
)

RE_SHUFFLE_ON = re.compile(
    r'\b(?:shuffle\s+on|turn\s+on\s+shuffle|start\s+shuffle|enable\s+shuffle|shuffle\s+mode|shuffle\s+music|shuffle\s+songs|play\s+shuffle)\b'
    r'|'
    r'^(?:okum\s+|hey\s+okum\s+|please\s+)?shuffle(?:\s+please)?$',
    re.IGNORECASE
)

WAKE_PREFIX_PATTERN = re.compile(
    r'^(?:hey\s+|hay\s+|hello\s+)?(?:okum|oakum|welcome|open|album|autumn|a\s+cool|how\s+cool|cool|o\s+calm|oh\s+come|all\s+come)\s*',
    re.IGNORECASE
)

def strip_wake_prefix(t):
    return WAKE_PREFIX_PATTERN.sub('', t).strip()

def match_command(text):
    t = text.lower().strip()
    core = strip_wake_prefix(t)

    # 1. Shuffle Off (check before pause so 'stop shuffle' matches shuffle off)
    if RE_SHUFFLE_OFF.search(core) or RE_SHUFFLE_OFF.search(t):
        return "SHUFFLE OFF"
    # 2. Shuffle On (check before play so 'play shuffle' matches shuffle on)
    if RE_SHUFFLE_ON.search(core) or RE_SHUFFLE_ON.search(t):
        return "SHUFFLE ON"
    # 3. Stop / Pause
    if RE_PAUSE.search(core) or RE_PAUSE.search(t):
        return "PAUSE MUSIC"
    # 4. Next Track (check before Play so 'play next' routes to next track)
    if RE_NEXT.search(core) or RE_NEXT.search(t):
        return "NEXT TRACK"
    # 5. Previous Track (check before Play so 'play previous' routes to prev track)
    if RE_PREV.search(core) or RE_PREV.search(t):
        return "PREVIOUS TRACK"
    # 6. Play / Resume
    if RE_PLAY.search(core) or RE_PLAY.search(t):
        return "PLAY MUSIC"
    # 7. Minimize
    if RE_MINIMIZE.search(core) or RE_MINIMIZE.search(t):
        return "MINIMIZE TABS"
    # 8. Time
    if RE_TIME.search(core) or RE_TIME.search(t):
        return "TIME"
    # 9. Date
    if RE_DATE.search(core) or RE_DATE.search(t):
        return "DATE"

    return None

test_cases = [
    ("stop", "PAUSE MUSIC"),
    ("pause", "PAUSE MUSIC"),
    ("stop music", "PAUSE MUSIC"),
    ("stop the music", "PAUSE MUSIC"),
    ("pause music", "PAUSE MUSIC"),
    ("pause the music", "PAUSE MUSIC"),
    ("okum stop", "PAUSE MUSIC"),
    ("hey okum pause", "PAUSE MUSIC"),
    ("shut up", "PAUSE MUSIC"),
    ("be quiet", "PAUSE MUSIC"),
    ("quiet", "PAUSE MUSIC"),
    ("stop playing", "PAUSE MUSIC"),
    ("play", "PLAY MUSIC"),
    ("play music", "PLAY MUSIC"),
    ("play the music", "PLAY MUSIC"),
    ("resume", "PLAY MUSIC"),
    ("resume music", "PLAY MUSIC"),
    ("start music", "PLAY MUSIC"),
    ("unpause", "PLAY MUSIC"),
    ("okum play", "PLAY MUSIC"),
    ("next", "NEXT TRACK"),
    ("next track", "NEXT TRACK"),
    ("next song", "NEXT TRACK"),
    ("skip", "NEXT TRACK"),
    ("skip track", "NEXT TRACK"),
    ("okum next", "NEXT TRACK"),
    ("play next song", "NEXT TRACK"),
    ("previous", "PREVIOUS TRACK"),
    ("previous track", "PREVIOUS TRACK"),
    ("prev track", "PREVIOUS TRACK"),
    ("go back", "PREVIOUS TRACK"),
    ("okum previous", "PREVIOUS TRACK"),
    ("minimise", "MINIMIZE TABS"),
    ("minimize", "MINIMIZE TABS"),
    ("minimize all tabs", "MINIMIZE TABS"),
    ("minimise all tabs", "MINIMIZE TABS"),
    ("hide windows", "MINIMIZE TABS"),
    ("show desktop", "MINIMIZE TABS"),
    ("time", "TIME"),
    ("whats the time", "TIME"),
    ("what is the time", "TIME"),
    ("what time is it", "TIME"),
    ("okum time", "TIME"),
    ("date", "DATE"),
    ("whats the date", "DATE"),
    ("today's date", "DATE"),
    ("todays date", "DATE"),
    ("shuffle on", "SHUFFLE ON"),
    ("turn on shuffle", "SHUFFLE ON"),
    ("shuffle", "SHUFFLE ON"),
    ("shuffle off", "SHUFFLE OFF"),
    ("stop shuffle", "SHUFFLE OFF"),
    ("turn off shuffle", "SHUFFLE OFF"),
]

for phrase, expected in test_cases:
    actual = match_command(phrase)
    assert actual == expected, f"Failed '{phrase}': expected {expected}, got {actual}"

# Test False Positives
negatives = ["next thing", "display", "laptop", "stopwatch", "sometimes", "update"]
for phrase in negatives:
    actual = match_command(phrase)
    assert actual is None, f"False positive on '{phrase}': got {actual}"

print(f"All {len(test_cases)} positive tests and {len(negatives)} negative tests passed successfully!")
