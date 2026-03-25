#!/usr/bin/env python3
"""
service.py - Marine radio ASR + classification service

Receives WAV audio from the Pi's VAD (vad.py), transcribes with Parakeet,
classifies for bridge events, and sends notifications.

Pipeline:
    Pi (vad.py) → POST /transcribe (WAV) → Parakeet ASR → Classifier → Tracker → Notify

Usage:
    python3 service.py                     # Start on default port 8080
    python3 service.py --port 9000         # Custom port
    python3 service.py --no-classify       # ASR only, skip classification
"""

import argparse
import io
import json
import logging
import os
import sys
import tempfile
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch

from tracker import BridgeTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("service")

# Globals set during init
asr_model = None
tracker = None
classify_enabled = True


def load_asr():
    """Load Parakeet ASR model."""
    import nemo.collections.asr as nemo_asr

    log.info("Loading Parakeet-TDT-0.6b-v2...")
    t0 = time.monotonic()
    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
    elapsed = time.monotonic() - t0

    if torch.cuda.is_available():
        vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        log.info(f"ASR loaded in {elapsed:.1f}s, peak VRAM: {vram:.0f} MB")
    else:
        log.info(f"ASR loaded in {elapsed:.1f}s (CPU mode)")

    return model


def transcribe(audio_bytes):
    """Transcribe WAV audio bytes with Parakeet. Returns transcript text."""
    # Write to temp file — NeMo needs a file path
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name

    try:
        t0 = time.monotonic()
        output = asr_model.transcribe([tmp_path])
        elapsed = time.monotonic() - t0
        text = output[0].text if hasattr(output[0], "text") else str(output[0])
        log.info(f"ASR: {elapsed:.2f}s — {text[:80]}")
        return text, elapsed
    finally:
        os.unlink(tmp_path)


def notify(phase, text, timestamp, result):
    """Send a notification for a bridge event.

    TODO: Replace with actual notification (push notification, webhook, SMS, etc.)
    """
    log.info(f"🔔 NOTIFY [{phase}] at {timestamp or '?'}: {text[:80]}")
    log.info(f"   reason: {result.get('reason', 'N/A')}")


class RequestHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/transcribe":
            self.send_error(404)
            return

        # Read WAV body
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "No audio data")
            return

        audio_bytes = self.rfile.read(content_length)

        # Extract metadata from headers (sent by vad.py)
        timestamp = self.headers.get("X-Timestamp", None)
        tx_number = self.headers.get("X-TX-Number", None)

        log.info(f"Received TX #{tx_number or '?'} at {timestamp or '?'} ({len(audio_bytes)} bytes)")

        # Transcribe
        try:
            text, asr_time = transcribe(audio_bytes)
        except Exception as e:
            log.error(f"ASR error: {e}")
            self.send_error(500, f"ASR error: {e}")
            return

        # Classify + track
        response = {
            "text": text,
            "asr_time": round(asr_time, 3),
            "timestamp": timestamp,
            "tx_number": tx_number,
        }

        if classify_enabled and tracker:
            try:
                result = tracker.process(text, timestamp=timestamp)
                response["bridge_event"] = result.get("bridge_event", False)
                response["phases"] = {p: result.get(p, False) for p in
                                      ["opening_requested", "opening_started",
                                       "opening_complete", "vessel_cleared"]}
                response["notify"] = result.get("notify", False)
                response["notify_phase"] = result.get("notify_phase")
                response["reason"] = result.get("reason")

                if result.get("notify"):
                    notify(result["notify_phase"], text, timestamp, result)

            except Exception as e:
                log.error(f"Classifier error: {e}")
                response["classify_error"] = str(e)

        # Respond
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({
                "status": "ok",
                "asr_loaded": asr_model is not None,
                "classify_enabled": classify_enabled,
                "gpu": torch.cuda.is_available(),
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        # Suppress default request logging, we do our own
        pass


def main():
    global asr_model, tracker, classify_enabled

    parser = argparse.ArgumentParser(description="Marine radio ASR + classification service")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--no-classify", action="store_true", help="Disable classification")
    parser.add_argument("--llm-endpoint", default="http://172.17.192.1:1234/v1/chat/completions")
    parser.add_argument("--llm-model", default="qwen3.5-2b")
    parser.add_argument("--timeout", type=int, default=600, help="Bridge event cycle timeout (seconds)")
    args = parser.parse_args()

    classify_enabled = not args.no_classify

    # Load ASR
    asr_model = load_asr()

    # Init tracker
    if classify_enabled:
        tracker = BridgeTracker(
            timeout=args.timeout,
            endpoint=args.llm_endpoint,
            model=args.llm_model,
        )
        log.info(f"Classifier: {args.llm_model} at {args.llm_endpoint}")
    else:
        log.info("Classification disabled")

    # Start server
    server = HTTPServer((args.host, args.port), RequestHandler)
    log.info(f"Listening on {args.host}:{args.port}")
    log.info("POST /transcribe — send WAV audio")
    log.info("GET  /health     — health check")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down")
        server.server_close()


if __name__ == "__main__":
    main()
