#!/usr/bin/env python3
"""
classify.py - Semantic classifier for Casco Bay Bridge opening events

Uses a local LLM (via OpenAI-compatible API) to classify marine radio
transcripts as bridge opening events or not.

Usage:
    # Classify a single transcript
    python3 classify.py "Security call, Casco Bay Bridge starting up"

    # Classify transcripts from file (one per line)
    python3 classify.py --file transcripts.txt

    # Test against known VAD output transcripts
    python3 classify.py --test

    # Custom endpoint
    python3 classify.py --endpoint http://host:port/v1/chat/completions "text"
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
import urllib.error

DEFAULT_ENDPOINT = "http://172.17.192.1:1234/v1/chat/completions"
MODEL = "qwen3.5-2b"

SYSTEM_PROMPT = """You are a marine radio transcript classifier for Portland, Maine marine VHF Channel 13. Your job is to detect Casco Bay Bridge opening events that block road traffic.

IMPORTANT: These transcripts come from automatic speech recognition (ASR) which often garbles names. The Casco Bay Bridge may appear as: "Cascade Bridge", "Cascobay Bridge", "Cascadi Bridge", "Cascabay Bridge", "Cash Bay Bridge", or similar variants. Treat any of these as the Casco Bay Bridge.

Classify each transcript with these independent boolean fields:
- bridge_event: Is this specifically about the Casco Bay Bridge opening? The bridge MUST be mentioned or clearly referenced.
- opening_requested: TRUE if the word "opening" appears in a bridge context, or a vessel is in any contact with the bridge about transiting. "Looking for an opening", "standing by", "need an opening", "requesting an opening" — all TRUE.
- opening_started: The bridge operator begins the opening ("starting up", "take the opening now"). Traffic is being blocked.
- opening_complete: The bridge reports it is fully open and secure. Traffic is blocked.
- vessel_cleared: A vessel announces it has cleared/passed through the bridge. Traffic will resume soon.

A transcript may match multiple phases simultaneously. bridge_event should be true if ANY phase matches.

NOT a bridge event:
- Vessel departures, arrivals, or position reports that don't mention the bridge
- Security calls that don't reference the bridge
- Casual conversation or vessel names without bridge context

You may receive a previous transmission for context. Only classify the CURRENT transmission, but use the previous one to understand the conversation flow.

Answer with ONLY a JSON object:
{"bridge_event": bool, "opening_requested": bool, "opening_started": bool, "opening_complete": bool, "vessel_cleared": bool, "reason": "brief explanation"}
No other text."""


def get_gpu_mem_mb():
    """Query nvidia-smi for current GPU memory usage in MB."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return None


def classify(text, prev_text=None, prev_timestamp=None, timestamp=None,
             endpoint=DEFAULT_ENDPOINT, model=MODEL):
    """Classify a transcript. Returns dict with bridge_event bool and reason.

    Args:
        text: Current transcript text.
        prev_text: Previous transcript text for context (optional).
        prev_timestamp: Timestamp of previous transcript (optional).
        timestamp: Timestamp of current transcript (optional).
    """
    if prev_text:
        user_content = f"[Previous transmission{f' at {prev_timestamp}' if prev_timestamp else ''}]: {prev_text}\n\n[Current transmission{f' at {timestamp}' if timestamp else ''}]: {text}"
    else:
        user_content = text

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": 200,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
    except urllib.error.URLError as e:
        return {"bridge_event": False, "reason": f"LLM endpoint error: {e}", "error": True}

    content = body["choices"][0]["message"]["content"].strip()

    # Parse JSON from response, handling potential markdown wrapping
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        # Try to extract JSON from mixed response
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                result = json.loads(content[start:end])
            except json.JSONDecodeError:
                result = {"bridge_event": False, "reason": f"Unparseable response: {content}", "error": True}
        else:
            result = {"bridge_event": False, "reason": f"Unparseable response: {content}", "error": True}

    # Enforce consistency: any phase true → bridge_event true
    phases = ["opening_requested", "opening_started", "opening_complete", "vessel_cleared"]
    if any(result.get(p, False) for p in phases):
        result["bridge_event"] = True

    return result


# Test cases from actual Parakeet transcripts of marine radio
# Format: (text, bridge_event, expected_phases_set)
TEST_CASES = [
    # NOT bridge events (no bridge mentioned)
    ("Good. Security call. Jordan Rose or let lines go at rolling mills be outbound for sea.",
     False, set()),
    ("Hey, you got me?", False, set()),
    ("Yeah, how can you go mashkong lippy?", False, set()),
    ("I'll go back.", False, set()),
    ("And the Great Eastern Buckeye Sitka.", False, set()),
    # Bridge events
    ("Cascobay Bridge, Jordan Road. Cascobay Bridge back. Hi to Ground. Hi, Mark. We're outbound. We'll be looking for an opening sh shortly. Thank you, Mark. Cascobay Bridge, standing by.",
     True, {"opening_requested"}),
    ("Okay, in the bridge, join Rose and take the opening now, please. Cascade Bridge starting up.",
     True, {"opening_started"}),
    ("Cascadi Bridge to the Jordan Roads were fully open and secure. Okay, thank you.",
     True, {"opening_complete"}),
    ("Security call, this is the Jordan Rose. We just cleared the Cascabay Bridge coming up on the state pier. We're offbound for C via Spring Point, Wild Rockway No. 7.",
     True, {"vessel_cleared"}),
]

PHASES = ["opening_requested", "opening_started", "opening_complete", "vessel_cleared"]


def run_tests(endpoint, model):
    """Run classifier against known test cases."""
    print(f"Running {len(TEST_CASES)} test cases...")
    vram_before = get_gpu_mem_mb()
    if vram_before is not None:
        print(f"GPU VRAM before: {vram_before} MB")
    print()

    correct = 0
    phase_hits = 0
    phase_total = 0
    total_time = 0
    peak_vram = vram_before or 0

    for text, expected_event, expected_phases in TEST_CASES:
        t0 = time.monotonic()
        result = classify(text, endpoint, model)
        elapsed = time.monotonic() - t0
        total_time += elapsed

        vram_now = get_gpu_mem_mb()
        if vram_now and vram_now > peak_vram:
            peak_vram = vram_now

        got_event = result.get("bridge_event", False)
        event_ok = got_event == expected_event

        # Check phases (multi-label)
        got_phases = {p for p in PHASES if result.get(p, False)}
        phase_str = ""
        if expected_phases:
            for p in expected_phases:
                phase_total += 1
                if p in got_phases:
                    phase_hits += 1
            if got_phases == expected_phases:
                phase_str = f" phases={got_phases}:PASS"
            else:
                phase_str = f" phases: expected={expected_phases} got={got_phases or 'none'}"
        elif got_phases:
            phase_str = f" phases: expected=none got={got_phases}"

        ok = "PASS" if event_ok else "FAIL"
        if event_ok:
            correct += 1

        print(f"  [{ok}] bridge_event: expected={expected_event} got={got_event}{phase_str}  ({elapsed:.2f}s)")
        print(f"    text: {text[:80]}{'...' if len(text) > 80 else ''}")
        print(f"    reason: {result.get('reason', 'N/A')}\n")

    print(f"Bridge detection: {correct}/{len(TEST_CASES)} correct")
    if phase_total:
        print(f"Phase accuracy:   {phase_hits}/{phase_total} phases hit")
    print(f"Total time:       {total_time:.2f}s ({total_time/len(TEST_CASES):.2f}s avg)")
    if vram_before is not None:
        vram_after = get_gpu_mem_mb()
        print(f"GPU VRAM:         {vram_before} MB before, {peak_vram} MB peak, {vram_after} MB after")
    return correct == len(TEST_CASES)


def main():
    parser = argparse.ArgumentParser(description="Classify marine radio transcripts for bridge events")
    parser.add_argument("text", nargs="?", help="Transcript text to classify")
    parser.add_argument("--file", help="File with one transcript per line")
    parser.add_argument("--test", action="store_true", help="Run against built-in test cases")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    if args.test:
        success = run_tests(args.endpoint, args.model)
        sys.exit(0 if success else 1)

    if args.text:
        result = classify(args.text, args.endpoint, args.model)
        print(json.dumps(result, indent=2))
    elif args.file:
        with open(args.file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                result = classify(line, args.endpoint, args.model)
                flag = "BRIDGE" if result.get("bridge_event") else "      "
                print(f"[{flag}] {line[:70]}")
                if result.get("bridge_event"):
                    print(f"         reason: {result.get('reason')}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
