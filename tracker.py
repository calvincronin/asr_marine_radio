#!/usr/bin/env python3
"""
tracker.py - Bridge opening event tracker with deduplication

Wraps the classifier to track bridge opening event cycles and suppress
duplicate notifications. A cycle starts with the first opening_imminent
and resets on vessel_cleared or timeout.

Usage:
    from tracker import BridgeTracker
    tracker = BridgeTracker(timeout=600)
    action = tracker.process(transcript_text)
    # action["notify"] is True only when a notification should fire
"""

import time
from classify import classify, PHASES

# Default timeout: 10 minutes. If no vessel_cleared arrives within this
# window after the first opening_imminent, reset the cycle so the next
# event isn't permanently suppressed due to a missed transmission.
DEFAULT_TIMEOUT = 600


class BridgeTracker:
    def __init__(self, timeout=DEFAULT_TIMEOUT, endpoint=None, model=None):
        self.timeout = timeout
        self.endpoint = endpoint
        self.model = model
        self.prev_text = None
        self.prev_timestamp = None
        self.prev_was_bridge = False
        self.reset()

    def reset(self):
        """Reset the event cycle."""
        self.cycle_start = None
        self.notified_phases = set()

    def _check_timeout(self):
        """Reset cycle if timeout exceeded."""
        if self.cycle_start and (time.monotonic() - self.cycle_start) > self.timeout:
            self.reset()

    def process(self, text, timestamp=None):
        """Classify a transcript and determine if a notification should fire.

        Args:
            text: Transcript text.
            timestamp: Optional timestamp string for context.

        Returns dict with:
            - All classifier fields (bridge_event, phases, reason)
            - notify: bool - should this trigger a notification?
            - notify_phase: str or None - which phase triggered it
            - suppressed: str or None - phase that was suppressed (already notified)
            - cycle_active: bool - whether we're in an active bridge event cycle
        """
        self._check_timeout()

        kwargs = {}
        if self.endpoint:
            kwargs["endpoint"] = self.endpoint
        if self.model:
            kwargs["model"] = self.model

        # Only pass previous context if we're in an active bridge cycle,
        # to avoid bleeding bridge context into unrelated transmissions
        in_cycle = self.cycle_start is not None
        prev = self.prev_text if (in_cycle and self.prev_was_bridge) else None
        prev_ts = self.prev_timestamp if (in_cycle and self.prev_was_bridge) else None

        result = classify(
            text,
            prev_text=prev,
            prev_timestamp=prev_ts,
            timestamp=timestamp,
            **kwargs,
        )

        # Update previous message context
        self.prev_text = text
        self.prev_timestamp = timestamp
        self.prev_was_bridge = result.get("bridge_event", False)

        active_phases = [p for p in PHASES if result.get(p, False)]

        notify = False
        notify_phase = None
        suppressed = None

        for phase in active_phases:
            if phase not in self.notified_phases:
                # First time seeing this phase in the current cycle
                if self.cycle_start is None:
                    self.cycle_start = time.monotonic()
                self.notified_phases.add(phase)
                notify = True
                notify_phase = phase
                break  # One notification per transcript
            else:
                suppressed = phase

        # vessel_cleared resets the cycle
        if "vessel_cleared" in active_phases:
            # Notify first, then reset for next cycle
            self.reset()

        result["notify"] = notify
        result["notify_phase"] = notify_phase
        result["suppressed"] = suppressed
        result["cycle_active"] = self.cycle_start is not None

        return result


def run_demo():
    """Demo the tracker against the actual transcript sequence."""
    # Simulated sequence from the 12-hour recording
    transcripts = [
        ("00:31:34", "Hey, you got me?"),
        ("03:01:32", "Good. Security call. Jordan Rose or let lines go at rolling mills be outbound for sea."),
        ("03:11:36", "Cascobay Bridge, Jordan Road. Cascobay Bridge back. Hi to Ground. Hi, Mark. We're outbound. We'll be looking for an opening sh shortly. Thank you, Mark. Cascobay Bridge, standing by."),
        ("03:25:55", "Okay, in the bridge, join Rose and take the opening now, please. Cascade Bridge starting up."),
        ("03:29:41", "Cascadi Bridge to the Jordan Roads were fully open and secure. Okay, thank you."),
        ("03:33:53", "Security call, this is the Jordan Rose. We just cleared the Cascabay Bridge coming up on the state pier. We're offbound for C via Spring Point, Wild Rockway No. 7."),
        ("06:37:34", "Yeah, how can you go mashkong lippy?"),
        ("06:38:05", "I'll go back."),
        ("10:12:06", "And the Great Eastern Buckeye Sitka."),
    ]

    tracker = BridgeTracker(timeout=600)

    print("Bridge Event Tracker Demo")
    print("=" * 80)
    print()

    for ts, text in transcripts:
        result = tracker.process(text, timestamp=ts)
        active = [p for p in PHASES if result.get(p, False)]

        status = ""
        if result["notify"]:
            status = f">>> NOTIFY: {result['notify_phase']}"
        elif result["suppressed"]:
            status = f"    (suppressed: {result['suppressed']})"
        elif result.get("bridge_event"):
            status = f"    bridge_event (no new phase)"
        else:
            status = "    --"

        print(f"  [{ts}] {status}")
        print(f"    text: {text[:75]}{'...' if len(text) > 75 else ''}")
        if active:
            print(f"    phases: {active}")
        print()


if __name__ == "__main__":
    run_demo()
