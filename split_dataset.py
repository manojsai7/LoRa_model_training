"""
split_dataset.py: Low-RAM audio + transcript splitter for Whisper-compatible datasets.

Reads raw audio files and raw transcripts (from raw_transcripts.csv or raw_audio/ + raw_transcripts/),
aligns long recordings using Silero VAD + windowed Wav2Vec2 CTC forced alignment (low RAM on CPU),
strips XML annotation tags and filler words, slices into <=28s Whisper-compatible 16 kHz mono WAVs
plus matching per-clip .txt transcripts, and outputs a single mapped manifest.csv.

Outputs (no train/val/test split folders):
    split_audio/<name>_seg_0000.wav
    split_transcripts/<name>_seg_0000.txt
    manifest.csv       (audio_file, transcript_file, transcription, duration, source_file)
    skipped.csv        (audit log of dropped clips/files with reasons)

Usage:
    python split_dataset.py
    python split_dataset.py --limit 1          # test on first file only
    python split_dataset.py --keep-fillers     # keep um/uh/er/eh if verbatim desired
    python split_dataset.py --drop-unin        # drop chunks adjacent to <UNIN/> / <INAUDIBLE_SPEECH/>
"""
import argparse
import ctypes
import difflib
import gc
import os
import re
import shutil
from collections import Counter
from ctypes import wintypes

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from silero_vad import get_speech_timestamps, load_silero_vad

# ----------------------------- config ---------------------------------------
RAW_AUDIO_DIR = "raw_audio"
RAW_TEXT_DIR = "raw_transcripts"
INPUT_CSV = "raw_transcripts.csv"

OUT_AUDIO_DIR = "split_audio"
OUT_TEXT_DIR = "split_transcripts"
MANIFEST_CSV = "manifest.csv"
SKIPPED_CSV = "skipped.csv"

TARGET_SR = 16000
FRAME_HOP = 320               # Wav2Vec2 base stride = 20 ms at 16 kHz
WIN_SEC = 15.0                # 15 s windows keep Wav2Vec2 CPU RAM tiny (<500 MB)
VAD_PAD_SEC = 0.25            # pad around VAD speech intervals before Wav2Vec2

MIN_DUR = 1.0
MAX_CHUNK_DUR = 25.0          # target max span of words in a chunk
MAX_DIRECT_DUR = 28.0         # hard max clip length (Whisper encoder window = 30 s)
MIN_TAIL_DUR = 1.5
PAD_SEC = 0.08
MIN_RMS = 1e-4
MIN_SPEECH_RATIO = 0.25
MIN_CPS, MAX_CPS = 2.0, 25.0

UNSURE_TAG_RE = re.compile(r"</?UNSURE>", re.IGNORECASE)
UNIN_TAG_RE = re.compile(r"<(?:UNIN|INAUDIBLE_SPEECH)\s*/?>", re.IGNORECASE)
FILLER_RE = re.compile(r"(?:^|\s)\b(?:um+|uh+|er+|eh+)\b[,.]?(?=\s|$)", re.IGNORECASE)
MULTI_PUNCT_RE = re.compile(r"\s+([,.?!])")
DUP_COMMA_RE = re.compile(r",\s*,+")
LEADING_PUNCT_RE = re.compile(r"^[\s,.;:]+")
TRAILING_COMMA_RE = re.compile(r",\s*$")
UNIN_SENTINEL = "__UNIN__"
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg")


def get_rss_mb():
    """Return current process RSS memory in MB on Windows (0 on other platforms)."""
    try:
        class MEM(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("pf", wintypes.DWORD),
                ("peak", ctypes.c_size_t), ("ws", ctypes.c_size_t),
                ("qpp", ctypes.c_size_t), ("pp", ctypes.c_size_t),
                ("qnp", ctypes.c_size_t), ("np", ctypes.c_size_t),
                ("pfu", ctypes.c_size_t), ("ppfu", ctypes.c_size_t),
            ]
        m = MEM()
        m.cb = ctypes.sizeof(m)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MEM), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(m), m.cb):
            return 0, 0
        return m.ws // 1048576, m.peak // 1048576
    except Exception:
        return 0, 0


# ----------------------------- text cleaning --------------------------------
def unwrap_tags(s):
    s = UNSURE_TAG_RE.sub("", str(s))
    return " ".join(s.split())


def clean_transcript(s, strip_fillers=True):
    """Remove XML tags and (optionally) hesitation fillers while fixing stray punctuation."""
    s = unwrap_tags(s)
    s = UNIN_TAG_RE.sub(" ", s)
    if strip_fillers:
        s = FILLER_RE.sub(" ", s)
        s = DUP_COMMA_RE.sub(",", s)
        s = MULTI_PUNCT_RE.sub(r"\1", s)
        s = LEADING_PUNCT_RE.sub("", s)
        s = TRAILING_COMMA_RE.sub("", s)
    return " ".join(s.split())


def parse_words_with_unin(raw_text):
    """Return clean word tokens (keeping fillers for accurate acoustic alignment) plus unin flags."""
    has_unin_marker = bool(UNIN_TAG_RE.search(raw_text))
    marked = UNIN_TAG_RE.sub(f" {UNIN_SENTINEL} ", unwrap_tags(raw_text))
    words, unin_flags = [], []
    pending_unin = False
    for tok in marked.split():
        if tok == UNIN_SENTINEL:
            pending_unin = True
            if unin_flags:
                unin_flags[-1] = True
            continue
        words.append(tok)
        unin_flags.append(pending_unin)
        pending_unin = False
    return words, unin_flags, has_unin_marker


# ----------------------------- audio loading --------------------------------
def load_audio_16k_mono(path):
    """Load any audio file as float32 16 kHz mono (fast path via soundfile, fallback torchaudio)."""
    try:
        info = sf.info(path)
        if info.samplerate == TARGET_SR and info.channels == 1:
            audio, _ = sf.read(path, dtype="float32", always_2d=False)
            return np.ascontiguousarray(audio, dtype=np.float32)
    except Exception:
        pass

    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    return np.ascontiguousarray(wav.squeeze(0).numpy(), dtype=np.float32)


# ----------------------------- low-RAM alignment ----------------------------
def merge_vad_windows(speech_ts, total_samples, sr=TARGET_SR):
    """Merge Silero VAD speech segments into windows of at most WIN_SEC for Wav2Vec2."""
    pad = int(VAD_PAD_SEC * sr)
    max_win = int(WIN_SEC * sr)
    raw = []
    for t in speech_ts:
        s = max(0, ((int(t["start"]) - pad) // FRAME_HOP) * FRAME_HOP)
        e = min(total_samples, int(t["end"]) + pad)
        if raw and s <= raw[-1][1]:
            raw[-1][1] = max(raw[-1][1], e)
        else:
            raw.append([s, e])

    windows = []
    for s, e in raw:
        while e - s > max_win:
            windows.append((s, s + max_win))
            s += max_win
        if e - s >= 400:  # Wav2Vec2 conv minimum receptive field
            windows.append((s, e))
    return windows


def compute_windowed_emissions(audio, vad_model, w2v_model, n_vocab):
    """Compute log-prob emissions (1, T, V) using Silero VAD + <=15s Wav2Vec2 windows.
    Silent gaps receive blank-dominated log-probs so timeline alignment stays exact at zero cost."""
    total_samples = len(audio)
    total_frames = max(1, total_samples // FRAME_HOP)
    emissions = torch.full((1, total_frames, n_vocab), -30.0, dtype=torch.float32)
    emissions[0, :, 0] = 0.0  # blank token index = 0

    speech_ts = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=TARGET_SR)
    windows = merge_vad_windows(speech_ts, total_samples, TARGET_SR)
    if not windows:
        return emissions, speech_ts

    with torch.inference_mode():
        for s_smp, e_smp in windows:
            seg = torch.from_numpy(audio[s_smp:e_smp]).unsqueeze(0)
            logits, _ = w2v_model(seg)
            log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)  # (t_win, V)
            f_start = s_smp // FRAME_HOP
            f_end = min(total_frames, f_start + log_probs.shape[0])
            take = f_end - f_start
            if take > 0:
                emissions[0, f_start:f_end, :] = log_probs[:take]
    return emissions, speech_ts


def force_align_words(emissions, words, unin_flags, labels):
    """Run CTC forced alignment on emissions (1, T, V) and return word dicts with start/end/has_unin."""
    char_to_id = {c: i for i, c in enumerate(labels)}
    sep_id = char_to_id["|"]

    target_ids = []
    word_char_spans = []  # (word_idx, n_chars) for alignable words
    word_entries = [{"text": w, "start": None, "end": None, "has_unin": bool(u)}
                    for w, u in zip(words, unin_flags)]

    for w_idx, w in enumerate(words):
        clean_chars = [c for c in w.upper() if c in char_to_id and c not in ("-", "|")]
        if not clean_chars:
            continue
        if target_ids:
            target_ids.append(sep_id)
        for c in clean_chars:
            target_ids.append(char_to_id[c])
        word_char_spans.append((w_idx, len(clean_chars)))

    if not target_ids:
        return []

    targets = torch.tensor([target_ids], dtype=torch.int32)
    with torch.inference_mode():
        aligned_tokens, scores = torchaudio.functional.forced_align(emissions, targets, blank=0)
    token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0])

    # Extract only non-separator character spans in sequence
    char_spans = [sp for sp in token_spans if sp.token != sep_id]
    pos = 0
    for w_idx, n_chars in word_char_spans:
        group = char_spans[pos:pos + n_chars]
        pos += n_chars
        if group:
            word_entries[w_idx]["start"] = round(group[0].start * FRAME_HOP / TARGET_SR, 3)
            word_entries[w_idx]["end"] = round(group[-1].end * FRAME_HOP / TARGET_SR, 3)

    # Forward-fill / backward-fill untimed tokens (e.g., pure digits like "2313")
    if not any(w["start"] is not None for w in word_entries):
        return []
    last = None
    for w in word_entries:
        if w["start"] is None or w["end"] is None:
            w["start"] = w["end"] = last
        else:
            last = w["end"]
    nxt = None
    for w in reversed(word_entries):
        if w["start"] is None or w["end"] is None:
            w["start"] = w["end"] = nxt
        else:
            nxt = w["start"]
    return word_entries


# ----------------------------- chunking & checks ----------------------------
def make_chunks(words):
    """Greedy chunking that cuts at the biggest pause / sentence end near MAX_CHUNK_DUR."""
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        while cur[-1]["end"] - cur[0]["start"] > MAX_CHUNK_DUR and len(cur) > 1:
            window = cur[:-1]
            lo = cur[0]["start"] + 0.6 * MAX_CHUNK_DUR
            best, best_score = len(window) - 1, -1.0
            for k in range(len(window)):
                if window[k]["end"] < lo:
                    continue
                gap = cur[k + 1]["start"] - window[k]["end"]
                score = gap + (1.0 if window[k]["text"][-1] in ".?!" else 0.0)
                if score > best_score:
                    best, best_score = k, score
            chunks.append(cur[:best + 1])
            cur = cur[best + 1:]
    if cur:
        chunks.append(cur)

    if len(chunks) >= 2:
        tail, prev = chunks[-1], chunks[-2]
        tail_dur = tail[-1]["end"] - tail[0]["start"]
        merged_dur = tail[-1]["end"] - prev[0]["start"]
        if tail_dur < MIN_TAIL_DUR and merged_dur <= MAX_DIRECT_DUR - 2 * PAD_SEC:
            chunks[-2] = prev + tail
            chunks.pop()
    return chunks


def clip_bounds(chunks, idx, total_dur):
    """Padded [start, end] for chunk idx without crossing adjacent chunk midpoints."""
    ch = chunks[idx]
    s, e = ch[0]["start"], ch[-1]["end"]
    lo = 0.0 if idx == 0 else (chunks[idx - 1][-1]["end"] + s) / 2
    hi = total_dur if idx == len(chunks) - 1 else (e + chunks[idx + 1][0]["start"]) / 2
    p_start = min(s, max(lo, s - PAD_SEC))
    p_end = max(e, min(hi, e + PAD_SEC))
    return max(0.0, p_start), min(total_dur, p_end)


def speech_ratio(clip, vad_model):
    x = torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32))
    ts = get_speech_timestamps(x, vad_model, sampling_rate=TARGET_SR)
    return sum(t["end"] - t["start"] for t in ts) / max(len(clip), 1)


def speech_ratio_from_ts(speech_ts, s_sample, e_sample):
    total = max(e_sample - s_sample, 1)
    overlap = 0
    for t in speech_ts:
        ov = min(e_sample, int(t["end"])) - max(s_sample, int(t["start"]))
        if ov > 0:
            overlap += ov
    return overlap / total


def check_clip(clip, text, dur, vad_model, speech_ts=None, s_sample=0, e_sample=0,
               has_unin=False, drop_unin=False):
    if not text:
        return "empty_after_cleaning"
    if drop_unin and has_unin:
        return "contains_unintelligible"
    if dur < MIN_DUR:
        return "too_short"
    if dur > MAX_DIRECT_DUR:
        return "too_long"
    if float(np.sqrt(np.mean(clip ** 2))) < MIN_RMS:
        return "digital_silence"
    cps = len(text) / dur
    if cps < MIN_CPS or cps > MAX_CPS:
        return "label_cps_out_of_range"
    sr_ratio = (speech_ratio_from_ts(speech_ts, s_sample, e_sample)
                if speech_ts is not None else speech_ratio(clip, vad_model))
    if sr_ratio < MIN_SPEECH_RATIO:
        return "mostly_silence_vad"
    return None


def load_input_rows():
    """Load recording pairs from raw_transcripts.csv, or directly pair raw_audio/ + raw_transcripts/."""
    if os.path.exists(INPUT_CSV):
        df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        missing = {"filename", "transcription"} - set(df.columns)
        if missing:
            raise RuntimeError(f"{INPUT_CSV} is missing columns: {missing}")
        return df.drop_duplicates(subset=["filename"], keep="first").reset_index(drop=True)

    if not os.path.isdir(RAW_AUDIO_DIR) or not os.path.isdir(RAW_TEXT_DIR):
        raise RuntimeError(f"Neither {INPUT_CSV} nor ({RAW_AUDIO_DIR}/ + {RAW_TEXT_DIR}/) found.")
    rows = []
    for audio_file in sorted(os.listdir(RAW_AUDIO_DIR)):
        if not audio_file.lower().endswith(AUDIO_EXTS):
            continue
        txt_path = os.path.join(RAW_TEXT_DIR, os.path.splitext(audio_file)[0] + ".txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8-sig") as fh:
                text = " ".join(line.strip() for line in fh if line.strip())
            rows.append({"filename": audio_file, "transcription": text})
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=0, help="Only process first N recordings")
    p.add_argument("--keep-fillers", action="store_true", help="Keep um/uh/er/eh instead of stripping")
    p.add_argument("--drop-unin", action="store_true", help="Drop clips/chunks near <UNIN/> or <INAUDIBLE_SPEECH/>")
    return p.parse_args()


def main():
    args = parse_args()
    strip_fillers = not args.keep_fillers
    df_raw = load_input_rows()
    if args.limit:
        df_raw = df_raw.head(args.limit)
    if df_raw.empty:
        raise RuntimeError("No input recordings found.")

    shutil.rmtree(OUT_AUDIO_DIR, ignore_errors=True)
    shutil.rmtree(OUT_TEXT_DIR, ignore_errors=True)
    for f in (MANIFEST_CSV, SKIPPED_CSV):
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(OUT_AUDIO_DIR, exist_ok=True)
    os.makedirs(OUT_TEXT_DIR, exist_ok=True)

    vad_model = load_silero_vad()
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    w2v_model = bundle.get_model().eval()
    labels = bundle.get_labels()
    n_vocab = len(labels)

    rows, skipped = [], []
    stats = Counter()
    used_stems = set()

    def skip(name, reason):
        skipped.append({"filename": name, "reason": reason})
        stats[reason] += 1

    def save_pair(out_stem, clip, text, dur, source_file):
        wav_name = f"{out_stem}.wav"
        txt_name = f"{out_stem}.txt"
        wav_rel = f"{OUT_AUDIO_DIR}/{wav_name}"
        txt_rel = f"{OUT_TEXT_DIR}/{txt_name}"
        sf.write(os.path.join(OUT_AUDIO_DIR, wav_name), clip, TARGET_SR, subtype="PCM_16")
        with open(os.path.join(OUT_TEXT_DIR, txt_name), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        rows.append({
            "audio_file": wav_rel,
            "transcript_file": txt_rel,
            "transcription": text,
            "duration": round(dur, 2),
            "source_file": source_file,
        })

    for _, row in df_raw.iterrows():
        filename = row["filename"].strip()
        audio_path = os.path.join(RAW_AUDIO_DIR, filename)
        if not os.path.exists(audio_path):
            skip(filename, "audio_not_found")
            continue

        words, unin_flags, has_unin_marker = parse_words_with_unin(row["transcription"])
        if not words:
            skip(filename, "empty_transcription")
            continue

        stem, ext = os.path.splitext(filename)
        stem = stem.replace("/", "_").replace("\\", "_").strip("_")
        if stem in used_stems:
            base_stem = f"{stem}_{ext.lstrip('.')}" if ext else stem
            cand, c = base_stem, 2
            while cand in used_stems:
                cand = f"{base_stem}_{c}"
                c += 1
            stem = cand
        used_stems.add(stem)

        try:
            audio = load_audio_16k_mono(audio_path)
        except Exception as exc:
            print(f"[warn] failed to load {filename}: {exc}")
            skip(filename, "load_failed")
            continue

        total_dur = len(audio) / TARGET_SR
        if total_dur < MIN_DUR:
            skip(filename, "too_short")
            del audio
            continue

        # Short clip: save directly without alignment
        if total_dur <= MAX_DIRECT_DUR:
            text = clean_transcript(row["transcription"], strip_fillers=strip_fillers)
            reason = check_clip(audio, text, total_dur, vad_model,
                                has_unin=has_unin_marker, drop_unin=args.drop_unin)
            if reason:
                skip(filename, reason)
            else:
                save_pair(stem, audio, text, total_dur, filename)
            del audio
            gc.collect()
            continue

        # Long recording: Silero VAD + windowed Wav2Vec2 + CTC forced alignment
        try:
            emissions, speech_ts = compute_windowed_emissions(audio, vad_model, w2v_model, n_vocab)
            aligned_words = force_align_words(emissions, words, unin_flags, labels)
            del emissions
        except Exception as exc:
            print(f"[warn] alignment failed for {filename}: {exc}")
            skip(filename, "alignment_failed")
            del audio
            gc.collect()
            continue

        if not aligned_words:
            skip(filename, "no_word_timestamps")
            del audio
            gc.collect()
            continue

        chunks = make_chunks(aligned_words)
        kept_here = 0
        for idx, ch in enumerate(chunks):
            p_start, p_end = clip_bounds(chunks, idx, total_dur)
            dur = p_end - p_start
            s_smp, e_smp = int(p_start * TARGET_SR), int(p_end * TARGET_SR)
            clip = audio[s_smp:e_smp]
            raw_chunk_text = " ".join(w["text"] for w in ch)
            text = clean_transcript(raw_chunk_text, strip_fillers=strip_fillers)
            chunk_unin = any(w.get("has_unin", False) for w in ch)
            reason = check_clip(clip, text, dur, vad_model, speech_ts=speech_ts,
                                s_sample=s_smp, e_sample=e_smp,
                                has_unin=chunk_unin, drop_unin=args.drop_unin)
            if reason:
                skip(f"{filename}#seg{idx}", reason)
                continue
            save_pair(f"{stem}_seg_{idx:04d}", clip, text, dur, filename)
            kept_here += 1

        cur_mb, peak_mb = get_rss_mb()
        print(f"Processed {filename} ({total_dur:.1f}s) -> {kept_here} clips | RAM: {cur_mb} MB (peak {peak_mb} MB)",
              flush=True)
        del audio, aligned_words, chunks
        gc.collect()

    pd.DataFrame(skipped, columns=["filename", "reason"]).to_csv(SKIPPED_CSV, index=False, encoding="utf-8")
    df_out = pd.DataFrame(rows)
    if df_out.empty:
        raise RuntimeError(f"No valid split clips produced. Check {SKIPPED_CSV}.")

    df_out.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    total_hrs = df_out["duration"].sum() / 3600.0
    print(f"\nDone! Clips: {len(df_out)} | Total audio: {total_hrs:.2f} hrs ({df_out['duration'].sum()/60:.1f} min)")
    print(f"Outputs: {OUT_AUDIO_DIR}/, {OUT_TEXT_DIR}/, {MANIFEST_CSV}")
    print("Skip summary:", dict(stats) if stats else "nothing skipped", f"({SKIPPED_CSV})")


if __name__ == "__main__":
    main()
