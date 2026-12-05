"""
verify_manifest.py: Validate split_audio/, split_transcripts/, and manifest.csv.

Checks:
  - 1-to-1 match across manifest.csv, split_audio/*.wav, and split_transcripts/*.txt
  - Every .wav is 16 kHz, 1-channel mono, PCM_16, and <= 28.0 s (Whisper-compatible)
  - Zero empty transcripts, leftover XML tags, or hesitation fillers (unless --allow-fillers)
  - Prints per-source stats and random spot-check pairs for ear verification

Usage:
    python verify_manifest.py
    python verify_manifest.py --allow-fillers
"""
import argparse
import os
import random
import re
import sys

import pandas as pd
import soundfile as sf

MANIFEST_CSV = "manifest.csv"
OUT_AUDIO_DIR = "split_audio"
OUT_TEXT_DIR = "split_transcripts"
EXPECTED_SR = 16000
MAX_DUR = 28.0
SAMPLE_COUNT = 5
FILLER_RE = re.compile(r"\b(?:um+|uh+|er+|eh+)\b", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description="Verify split audio, split transcripts, and manifest.csv.")
    parser.add_argument("--allow-fillers", action="store_true", help="Do not flag um/uh/er/eh fillers")
    args = parser.parse_args()

    errors = []

    def err(msg):
        errors.append(msg)
        print(f"[ERROR] {msg}")

    if not os.path.exists(MANIFEST_CSV):
        err(f"Missing {MANIFEST_CSV}")
        sys.exit(1)

    df = pd.read_csv(MANIFEST_CSV, encoding="utf-8", dtype=str, keep_default_na=False)
    req_cols = {"audio_file", "transcript_file", "transcription", "duration", "source_file"}
    if not req_cols <= set(df.columns):
        err(f"{MANIFEST_CSV} missing columns: {sorted(req_cols - set(df.columns))}")
        sys.exit(1)
    if df.empty:
        err(f"{MANIFEST_CSV} is empty")
        sys.exit(1)

    df["dur"] = pd.to_numeric(df["duration"], errors="coerce")
    if df["dur"].isna().any():
        err("Non-numeric duration values found in manifest.csv")

    on_disk_wavs = {f"{OUT_AUDIO_DIR}/{f}" for f in os.listdir(OUT_AUDIO_DIR) if f.lower().endswith(".wav")}
    on_disk_txts = {f"{OUT_TEXT_DIR}/{f}" for f in os.listdir(OUT_TEXT_DIR) if f.lower().endswith(".txt")}
    listed_wavs = set(df["audio_file"])
    listed_txts = set(df["transcript_file"])

    if listed_wavs != on_disk_wavs:
        err(f"Audio mismatch: {len(listed_wavs - on_disk_wavs)} missing on disk, {len(on_disk_wavs - listed_wavs)} unmapped")
    if listed_txts != on_disk_txts:
        err(f"Transcript mismatch: {len(listed_txts - on_disk_txts)} missing on disk, {len(on_disk_txts - listed_txts)} unmapped")

    bad_fmt, text_mismatches, leftover_tags, leftover_fillers = [], [], [], []
    for _, r in df.iterrows():
        wav_path = r["audio_file"]
        txt_path = r["transcript_file"]
        if not os.path.exists(wav_path) or not os.path.exists(txt_path):
            continue
        info = sf.info(wav_path)
        if info.samplerate != EXPECTED_SR or info.channels != 1 or info.subtype != "PCM_16" or info.duration > MAX_DUR:
            bad_fmt.append((wav_path, info.samplerate, info.channels, info.subtype, round(info.duration, 2)))

        with open(txt_path, "r", encoding="utf-8") as fh:
            txt_body = fh.read().strip()
        if not txt_body:
            text_mismatches.append((txt_path, "empty"))
        elif txt_body != r["transcription"].strip():
            text_mismatches.append((txt_path, "differs from manifest.csv"))
        if "<" in txt_body or ">" in txt_body:
            leftover_tags.append(txt_path)
        if not args.allow_fillers and FILLER_RE.search(txt_body):
            leftover_fillers.append((txt_path, FILLER_RE.findall(txt_body)))

    if bad_fmt:
        err(f"{len(bad_fmt)} clip(s) invalid format/duration, e.g. {bad_fmt[:3]}")
    if text_mismatches:
        err(f"{len(text_mismatches)} transcript mismatch(es), e.g. {text_mismatches[:3]}")
    if leftover_tags:
        err(f"{len(leftover_tags)} file(s) still contain <tags>, e.g. {leftover_tags[:3]}")
    if leftover_fillers:
        err(f"{len(leftover_fillers)} file(s) still contain filler words, e.g. {leftover_fillers[:3]}")

    total_min = df["dur"].sum() / 60.0
    print(f"Verified {len(df)} pairs | Total: {total_min:.2f} min ({total_min / 60:.2f} hrs) | "
          f"min={df['dur'].min():.2f}s avg={df['dur'].mean():.2f}s max={df['dur'].max():.2f}s")
    print("\nPer source recording:")
    for src, grp in df.groupby("source_file"):
        print(f"  {src}: {len(grp):2d} clips | {grp['dur'].sum()/60:5.2f} min")

    print("\nSpot-check pairs:")
    random.seed(42)
    for _, r in df.sample(min(SAMPLE_COUNT, len(df)), random_state=42).iterrows():
        print(f"  {r['audio_file']} ({r['duration']}s) <-> {r['transcript_file']}")
        print(f"    {r['transcription'][:120]}")

    print(f"\n{'FAILED: ' + str(len(errors)) + ' error(s)' if errors else 'OK: no errors'}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
