import os
import sys
def get_rss_mb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        return 0.0

# Add workspace to path
sys.path.insert(0, '/home/mphatic/Desktop/okum')

from services.voice_service import VoiceListenerThread
from services.tts_service import TTSService, _get_cache_filepath, STANDARD_REACTIONS

def test_command_matcher():
    print("\n--- Testing Voice Command Parsing ---")
    listener = VoiceListenerThread()
    
    test_cases = [
        ("okum minimise all tabs", "sig_command_minimize"),
        ("okum play music", "sig_command_play_music"),
        ("okum pause music", "sig_command_pause_music"),
        ("okum previous", "sig_command_prev_track"),
        ("okum next", "sig_command_next_track"),
        ("okum whats the time", "sig_command_time"),
        ("okum whats the date", "sig_command_date"),
        ("shuffle on", "sig_command_shuffle_on"),
        ("shuffle", "sig_command_shuffle_on"),
        ("okum shuffle", "sig_command_shuffle_on"),
        ("okum shuffle on", "sig_command_shuffle_on"),
        ("turn on shuffle", "sig_command_shuffle_on"),
        ("stop shuffle", "sig_command_shuffle_off"),
        ("shuffle off", "sig_command_shuffle_off"),
        ("okum stop shuffle", "sig_command_shuffle_off"),
        ("okum shuffle off", "sig_command_shuffle_off"),
        ("turn off shuffle", "sig_command_shuffle_off"),
    ]

    detected = []

    listener.sig_command_minimize.connect(lambda: detected.append("sig_command_minimize"))
    listener.sig_command_play_music.connect(lambda: detected.append("sig_command_play_music"))
    listener.sig_command_pause_music.connect(lambda: detected.append("sig_command_pause_music"))
    listener.sig_command_prev_track.connect(lambda: detected.append("sig_command_prev_track"))
    listener.sig_command_next_track.connect(lambda: detected.append("sig_command_next_track"))
    listener.sig_command_shuffle_on.connect(lambda: detected.append("sig_command_shuffle_on"))
    listener.sig_command_shuffle_off.connect(lambda: detected.append("sig_command_shuffle_off"))
    listener.sig_command_time.connect(lambda: detected.append("sig_command_time"))
    listener.sig_command_date.connect(lambda: detected.append("sig_command_date"))

    for phrase, expected in test_cases:
        detected.clear()
        listener._last_command_time = 0
        matched = listener._match_command(phrase, emit=True)
        assert matched is True, f"Failed to match command: {phrase}"
        assert expected in detected, f"Expected {expected} in detected {detected}"
        print(f"  [PASS] '{phrase}' -> {detected[0]}")

    print("\n--- Testing Wake Word & Question Extraction ---")
    assert listener._is_wake_word("hey okum") is True
    print("  [PASS] Wake word detected: 'hey okum'")
    
    query = listener._extract_post_wake_query("hey okum which is the tallest building in zimbabwe")
    assert query == "which is the tallest building in zimbabwe", f"Extracted: {query}"
    print(f"  [PASS] Combined query extracted: '{query}'")

def test_tts_cache():
    print("\n--- Testing TTS Reaction Cache ---")
    print(f"Standard reaction phrases configured: {len(STANDARD_REACTIONS)}")
    for r in STANDARD_REACTIONS:
        fp = _get_cache_filepath(r)
        status = "cached" if os.path.exists(fp) else "pending pre-load"
        print(f"  - '{r}' -> {status}")

def test_memory_usage():
    print("\n--- Checking Memory Consumption ---")
    rss_mb = get_rss_mb()
    print(f"Current Resident Memory (RSS): {rss_mb:.2f} MB")
    assert rss_mb < 150, f"Memory unexpectedly high: {rss_mb:.2f} MB"
    print("  [PASS] Memory is well within safe bounds!")

if __name__ == '__main__':
    test_command_matcher()
    test_tts_cache()
    test_memory_usage()
    print("\nAll Voice Suite Tests Passed Successfully! [OK]")
