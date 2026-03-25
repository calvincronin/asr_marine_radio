#!/usr/bin/env python3
"""
test_asr.py - Compare ASR models on marine radio audio

Runs multiple ASR models against the same audio file(s) and reports:
- Transcription output
- Inference time
- VRAM usage (peak allocated)

Usage:
    # Test all models against default test file
    python3 test_asr.py

    # Test specific model(s)
    python3 test_asr.py --models parakeet nemotron
    python3 test_asr.py --models whisper granite

    # Test against specific audio file(s)
    python3 test_asr.py --audio path/to/file.wav path/to/other.mp3

    # Test against VAD output from pi_marine_radio
    python3 test_asr.py --audio ../pi_marine_radio/data/test_output/tx_*.wav

Available models: parakeet, nemotron, whisper, granite
"""

import sys
import os
import time
import argparse
import glob
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AUDIO = os.path.join(SCRIPT_DIR, "Marine_Ch13_2025-12-25_14-05001.mp3")


def get_vram():
    """Return current VRAM allocated in MB, or None if no CUDA."""
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / (1024 ** 2)


def get_peak_vram():
    """Return peak VRAM allocated in MB."""
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def reset_vram_tracking():
    """Reset peak VRAM counter."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def run_parakeet(audio_files):
    """NVIDIA Parakeet-TDT-0.6B-v2 (Transducer, English-only)"""
    import nemo.collections.asr as nemo_asr

    reset_vram_tracking()
    vram_before = get_vram()

    t0 = time.monotonic()
    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
    load_time = time.monotonic() - t0
    vram_loaded = get_vram()

    results = []
    for audio_file in audio_files:
        t0 = time.monotonic()
        output = model.transcribe([audio_file])
        infer_time = time.monotonic() - t0
        text = output[0].text if hasattr(output[0], "text") else str(output[0])
        results.append({
            "file": os.path.basename(audio_file),
            "text": text,
            "infer_time": infer_time,
        })

    return {
        "model": "nvidia/parakeet-tdt-0.6b-v2",
        "arch": "Transducer (TDT)",
        "load_time": load_time,
        "vram_loaded": vram_loaded,
        "peak_vram": get_peak_vram(),
        "results": results,
    }


def run_nemotron(audio_files):
    """NVIDIA Nemotron-Speech-Streaming-EN-0.6B (Transducer, streaming)"""
    import nemo.collections.asr as nemo_asr

    reset_vram_tracking()
    vram_before = get_vram()

    t0 = time.monotonic()
    model = nemo_asr.models.ASRModel.from_pretrained("nvidia/nemotron-speech-streaming-en-0.6b")
    load_time = time.monotonic() - t0
    vram_loaded = get_vram()

    results = []
    for audio_file in audio_files:
        t0 = time.monotonic()
        output = model.transcribe([audio_file])
        infer_time = time.monotonic() - t0
        text = output[0].text if hasattr(output[0], "text") else str(output[0])
        results.append({
            "file": os.path.basename(audio_file),
            "text": text,
            "infer_time": infer_time,
        })

    return {
        "model": "nvidia/nemotron-speech-streaming-en-0.6b",
        "arch": "Transducer (RNNT, streaming)",
        "load_time": load_time,
        "vram_loaded": vram_loaded,
        "peak_vram": get_peak_vram(),
        "results": results,
    }


def run_whisper(audio_files):
    """OpenAI Whisper-Large-V3 (Encoder-Decoder)"""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    reset_vram_tracking()

    t0 = time.monotonic()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        "openai/whisper-large-v3",
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
        return_timestamps=True,
    )
    load_time = time.monotonic() - t0
    vram_loaded = get_vram()

    results = []
    for audio_file in audio_files:
        t0 = time.monotonic()
        output = pipe(audio_file)
        infer_time = time.monotonic() - t0
        results.append({
            "file": os.path.basename(audio_file),
            "text": output["text"],
            "infer_time": infer_time,
        })

    return {
        "model": "openai/whisper-large-v3",
        "arch": "Encoder-Decoder (seq2seq)",
        "load_time": load_time,
        "vram_loaded": vram_loaded,
        "peak_vram": get_peak_vram(),
        "results": results,
    }


def run_granite(audio_files):
    """IBM Granite-4.0-1B-Speech (CTC encoder + LLM decoder)"""
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    import librosa

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    reset_vram_tracking()

    model_id = "ibm-granite/granite-4.0-1b-speech"

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = processor.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
    )
    load_time = time.monotonic() - t0
    vram_loaded = get_vram()

    # Build transcription prompt
    user_prompt = "<|audio|>can you transcribe the speech into a written format?"
    chat = [{"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    results = []
    for audio_file in audio_files:
        t0 = time.monotonic()
        waveform, sample_rate = librosa.load(audio_file, sr=16000, mono=True)
        # Needs shape (1, samples) as a tensor
        waveform_tensor = torch.tensor(waveform).unsqueeze(0)

        inputs = processor(prompt, waveform_tensor, device=device, return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        # Strip input tokens
        num_input = inputs["input_ids"].shape[-1]
        new_tokens = generated_ids[0, num_input:].unsqueeze(0)
        text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
        infer_time = time.monotonic() - t0

        results.append({
            "file": os.path.basename(audio_file),
            "text": text,
            "infer_time": infer_time,
        })

    return {
        "model": "ibm-granite/granite-4.0-1b-speech",
        "arch": "CTC encoder + LLM decoder",
        "load_time": load_time,
        "vram_loaded": vram_loaded,
        "peak_vram": get_peak_vram(),
        "results": results,
    }


MODEL_RUNNERS = {
    "parakeet": run_parakeet,
    "nemotron": run_nemotron,
    "whisper": run_whisper,
    "granite": run_granite,
}


def print_report(all_results):
    """Print comparison report."""
    print("\n" + "=" * 80)
    print("ASR MODEL COMPARISON")
    print("=" * 80)

    for res in all_results:
        print(f"\n{'─' * 80}")
        print(f"Model: {res['model']}")
        print(f"Arch:  {res['arch']}")
        print(f"Load:  {res['load_time']:.1f}s")
        if res['vram_loaded'] is not None:
            print(f"VRAM:  {res['vram_loaded']:.0f} MB loaded, {res['peak_vram']:.0f} MB peak")

        for r in res["results"]:
            print(f"\n  File: {r['file']}")
            print(f"  Time: {r['infer_time']:.2f}s")
            print(f"  Text: {r['text']}")

    # Side-by-side summary
    if len(all_results) > 1 and all_results[0]["results"]:
        print(f"\n{'=' * 80}")
        print("SIDE-BY-SIDE TRANSCRIPTIONS")
        print("=" * 80)
        num_files = len(all_results[0]["results"])
        for fi in range(num_files):
            fname = all_results[0]["results"][fi]["file"]
            print(f"\n  File: {fname}")
            for res in all_results:
                model_short = res["model"].split("/")[-1]
                text = res["results"][fi]["text"] if fi < len(res["results"]) else "N/A"
                print(f"    [{model_short}]: {text}")

    # Resource summary
    print(f"\n{'=' * 80}")
    print("RESOURCE SUMMARY")
    print(f"{'=' * 80}")
    print(f"{'Model':<45} {'Load':>6} {'Peak VRAM':>10} {'Infer/file':>11}")
    print("-" * 80)
    for res in all_results:
        model_short = res["model"]
        peak = f"{res['peak_vram']:.0f} MB" if res["peak_vram"] else "N/A"
        avg_infer = sum(r["infer_time"] for r in res["results"]) / len(res["results"])
        print(f"{model_short:<45} {res['load_time']:>5.1f}s {peak:>10} {avg_infer:>10.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Compare ASR models on marine radio audio")
    parser.add_argument("--models", nargs="+", default=list(MODEL_RUNNERS.keys()),
                        choices=list(MODEL_RUNNERS.keys()),
                        help="Models to test (default: all)")
    parser.add_argument("--audio", nargs="+", default=None,
                        help="Audio file(s) to transcribe (supports glob). Default: Marine_Ch13 sample.")
    args = parser.parse_args()

    # Resolve audio files
    if args.audio:
        audio_files = []
        for pattern in args.audio:
            expanded = glob.glob(pattern)
            if expanded:
                audio_files.extend(sorted(expanded))
            else:
                audio_files.append(pattern)
    else:
        audio_files = [DEFAULT_AUDIO]

    # Verify files exist
    for f in audio_files:
        if not os.path.isfile(f):
            print(f"Error: {f} not found", file=sys.stderr)
            sys.exit(1)

    print(f"Audio files: {len(audio_files)}")
    for f in audio_files:
        print(f"  {f}")
    print(f"Models: {', '.join(args.models)}")

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name} ({gpu.total_memory / (1024**2):.0f} MB)")
    else:
        print("GPU: None (CPU mode)")

    all_results = []
    for model_name in args.models:
        print(f"\n>>> Loading {model_name}...")
        try:
            result = MODEL_RUNNERS[model_name](audio_files)
            all_results.append(result)
        except Exception as e:
            print(f"Error running {model_name}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()

        # Free GPU memory between models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()

    print_report(all_results)

    # Save transcripts to file
    output_path = os.path.join(SCRIPT_DIR, "transcripts.txt")
    with open(output_path, "w") as f:
        f.write("ASR Model Comparison - Transcripts\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        # Parse timestamp from filename like tx_003_03-11-36.6.wav -> 03:11:36.6
        def parse_timestamp(fname):
            base = fname.replace(".wav", "").replace(".mp3", "")
            parts = base.split("_", 2)
            if len(parts) >= 3:
                ts = parts[2].replace("-", ":", 2)  # 03-11-36.6 -> 03:11:36.6
                return ts
            return "?"

        for res in all_results:
            f.write(f"Model: {res['model']} ({res['arch']})\n")
            if res['peak_vram']:
                f.write(f"Load: {res['load_time']:.1f}s, Peak VRAM: {res['peak_vram']:.0f} MB\n")
            f.write("-" * 80 + "\n")
            for r in res["results"]:
                ts = parse_timestamp(r["file"])
                f.write(f"  [{ts}] ({r['infer_time']:.2f}s) {r['text']}\n")
            f.write("\n\n")

        if len(all_results) > 1:
            f.write("=" * 80 + "\n")
            f.write("SIDE-BY-SIDE\n")
            f.write("=" * 80 + "\n\n")
            num_files = len(all_results[0]["results"])
            for fi in range(num_files):
                fname = all_results[0]["results"][fi]["file"]
                ts = parse_timestamp(fname)
                f.write(f"[{ts}] {fname}\n")
                for res in all_results:
                    model_short = res["model"].split("/")[-1]
                    text = res["results"][fi]["text"] if fi < len(res["results"]) else "N/A"
                    f.write(f"  {model_short}: {text}\n")
                f.write("\n")

    print(f"\nTranscripts saved to: {output_path}")


if __name__ == "__main__":
    main()
