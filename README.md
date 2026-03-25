# radio_processing

ASR and classification service for marine VHF radio transmissions. Part of the Casco Bay Bridge opening notification system.

## Pipeline

```
Pi (vad.py) → POST /transcribe (WAV) → Parakeet ASR → Classifier (Qwen3.5-2B) → Tracker → Notify
```

- **Pi** runs VAD (zero-crossing rate) on raw RTL-SDR audio, detects voice transmissions, POSTs WAV segments
- **service.py** receives WAVs, transcribes with Parakeet-TDT-0.6b-v2, classifies with Qwen3.5-2B via LM Studio
- **classify.py** uses a local LLM to semantically classify transcripts for bridge opening events
- **tracker.py** deduplicates notifications across a bridge event cycle (requested → started → complete → cleared)

## Components

### service.py — HTTP service

Receives WAV audio via `POST /transcribe` with headers:
- `X-Timestamp` — transmission timestamp
- `X-TX-Number` — transmission sequence number

Returns JSON with transcript, classification, and notification status.

```bash
python3 service.py                # Default port 8080
python3 service.py --port 9000    # Custom port
python3 service.py --no-classify  # ASR only
```

Health check: `GET /health`

### classify.py — Semantic classifier

Classifies transcripts for Casco Bay Bridge events via OpenAI-compatible API (LM Studio).

Phases detected:
- **opening_requested** — vessel contacting bridge about an opening
- **opening_started** — bridge operator begins opening (traffic blocked)
- **opening_complete** — bridge fully open and secure
- **vessel_cleared** — vessel has cleared the bridge (traffic resuming)

```bash
python3 classify.py --test  # Run built-in test suite
python3 classify.py "Security call, Casco Bay Bridge starting up"
```

### tracker.py — Event cycle tracker

Deduplicates notifications within a bridge event cycle:
- First `opening_requested` fires a notification; subsequent ones in the same cycle are suppressed
- Each new phase (`opening_started`, `opening_complete`, `vessel_cleared`) notifies independently
- `vessel_cleared` resets the cycle
- Configurable timeout (default 10 min) resets if `vessel_cleared` is never received

Previous message context is passed to the classifier only during an active cycle to help with split conversations without causing false positives.

### test_asr.py — ASR model comparison

Compares multiple ASR models against the same audio files. Used to evaluate Parakeet, Whisper, Nemotron, and Granite.

## Dependencies

- **ASR**: NVIDIA NeMo (parakeet-tdt-0.6b-v2), PyTorch with CUDA
- **Classifier**: Qwen3.5-2B Q5_K_M via LM Studio (OpenAI-compatible API)
- No additional Python packages needed for classifier (uses urllib)

## Hardware considerations

Current dev setup: RTX 3090 (24GB VRAM)
- Parakeet ASR: ~4.7GB peak VRAM
- Qwen3.5-2B Q5_K_M: ~2.8GB (served by LM Studio on Windows)

Production options under evaluation:
- **RTX 3090 (24GB)**: plenty of headroom
- **RTX 4060 (8GB)**: tight — 4.7GB + 2.8GB + overhead likely won't fit simultaneously. Would need smaller quant (Q4_K_M ~1.5GB) or model swapping
- **Jetson Nano**: under consideration
- **Cloud**: avoids VRAM constraints entirely

## LM Studio setup

1. Load `Qwen3.5-2B` Q4_K_M or Q5_K_M
2. Set context length to 512 (each request is ~200 tokens)
3. Enable "Serve on Local Network" (bind to 0.0.0.0) for WSL access
4. Default endpoint: `http://<windows-host-ip>:1234/v1/chat/completions`
