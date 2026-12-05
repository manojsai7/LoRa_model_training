"""
prepare_dataset.py: raw audio + transcripts -> Hugging Face AudioFolder splits.

Input : raw_audio/, raw_transcripts.csv (filename, transcription[, speaker_id])
Output: dataset/{train,validation,test}/ with *.wav (16 kHz mono PCM_16) + metadata.csv
        skipped.csv (every file/clip that was dropped, with the reason; always rewritten)

Usage:
    python prepare_dataset.py --smoke --limit 8     # tiny test run -> dataset_smoke/ (no split)
    python prepare_dataset.py                       # full run -> dataset/
    python prepare_dataset.py --allow-few-groups    # <10 recordings/speakers (leaky, be careful)
"""
import argparse
import difflib
import gc
import os
import re
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import whisperx

# ----------------------------- config ---------------------------------------
RAW_DIR = "raw_audio"
INPUT_CSV = "raw_transcripts.csv"
DATASET_DIR = "dataset"
SMOKE_DIR = "dataset_smoke"

LANGUAGE = "en"
TARGET_SR = 16000
MIN_DUR = 1.0
MAX_CHUNK_DUR = 25.0          # target max span of words in a chunk
MAX_DIRECT_DUR = 28.0         # hard max clip length (Whisper window is 30 s)
MIN_TAIL_DUR = 1.5
PAD_SEC = 0.08
MIN_RMS = 1e-4                # only catches digital silence; VAD does the real work
MIN_SPEECH_RATIO = 0.30       # Silero VAD: drop clips with less speech than this
MIN_CPS, MAX_CPS = 2.5, 25.0  # characters per second sanity range for labels
LONG_FILE_WARN_SEC = 15 * 60  # whole-file alignment gets slow / OOM-prone past this

VAL_FRAC, TEST_FRAC = 0.10, 0.10
SEED = 42
MIN_GROUPS = 10               # fewer recordings/speakers than this -> split by hand
ALLOW_FEW_GROUPS = False      # set True only for <10-group test runs; switch back to False for full dataset
BIG_GROUP_FRAC = 0.15         # a group above this share of total audio is forced into train...
FORCE_TEST_GROUPS = set()     # ...unless you pin it here, e.g. {"speaker_07"} (your deployment speaker)
FORCE_VAL_GROUPS = set()

DROP_UNINTELLIGIBLE = True    # drop clips/chunks adjacent to <UNIN/> or <INAUDIBLE_SPEECH/>
STRIP_FILLERS = False         # set True for clean clinical notes, False for verbatim transcripts

UNSURE_TAG_RE = re.compile(r"</?UNSURE>", re.IGNORECASE)
UNIN_TAG_RE = re.compile(r"<(?:UNIN|INAUDIBLE_SPEECH)\s*/?>", re.IGNORECASE)
FILLER_RE = re.compile(r"\b(um+|uh+|er+|eh+)\b[,.]?\s*", re.IGNORECASE)
UNIN_SENTINEL = "__UNIN__"

# ----------------------------- lazy models ----------------------------------
_VAD = None
_get_speech_timestamps = None
_ALIGN = None  # (model, metadata), loaded lazily, freed by release_align()


def load_vad():
    global _VAD, _get_speech_timestamps
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
        _VAD = load_silero_vad()
        _get_speech_timestamps = get_speech_timestamps
    except Exception as exc:  # pip install silero-vad
        print(f"[warn] Silero VAD unavailable ({exc}); using RMS-only silence filter.")


def speech_ratio(clip):
    if _VAD is None:
        return 1.0
    x = torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32))
    ts = _get_speech_timestamps(x, _VAD, sampling_rate=TARGET_SR)
    return sum(t["end"] - t["start"] for t in ts) / max(len(clip), 1)


def get_align(device):
    global _ALIGN
    if _ALIGN is None:
        _ALIGN = whisperx.load_align_model(language_code=LANGUAGE, device=device)
    return _ALIGN


def release_align():
    """Drop the aligner. Callers must not keep their own reference to the model."""
    global _ALIGN
    _ALIGN = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------- helpers --------------------------------------
def clean_text(s):
    s = UNSURE_TAG_RE.sub("", str(s))
    return " ".join(s.split())


def finalize_text(s):
    if STRIP_FILLERS:
        s = FILLER_RE.sub("", s)
    return " ".join(s.split())


def prepare_for_alignment(raw_text):
    """Strip <UNSURE> tags and extract clean words for WhisperX while tracking which
    words sit adjacent to <UNIN/> or <INAUDIBLE_SPEECH/> so those markers never distort alignment."""
    has_unin_marker = bool(UNIN_TAG_RE.search(raw_text))
    marked = UNIN_TAG_RE.sub(f" {UNIN_SENTINEL} ", clean_text(raw_text))
    tokens = marked.split()
    words = []
    unin_flags = []
    pending_unin = False
    for tok in tokens:
        if tok == UNIN_SENTINEL:
            pending_unin = True
            if unin_flags:
                unin_flags[-1] = True
            continue
        words.append(tok)
        unin_flags.append(pending_unin)
        pending_unin = False
    return " ".join(words), words, unin_flags, has_unin_marker


def attach_unin_flags(aligned_words, orig_words, orig_flags):
    """Map word-level unintelligible flags from orig_words onto WhisperX word_segments."""
    if not aligned_words or not orig_words or not any(orig_flags):
        return aligned_words
    norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())
    a_norm = [norm(w["text"]) for w in aligned_words]
    o_norm = [norm(w) for w in orig_words]
    matcher = difflib.SequenceMatcher(None, o_norm, a_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "replace") and any(orig_flags[i1:i2]):
            for j in range(j1, j2):
                aligned_words[j]["has_unin"] = True
    return aligned_words


def check_clip(clip, text, dur, has_unin=False):
    """Return a skip reason, or None if the clip is fine."""
    if not text:
        return "empty_after_cleaning"
    if DROP_UNINTELLIGIBLE and has_unin:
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
    if speech_ratio(clip) < MIN_SPEECH_RATIO:
        return "mostly_silence_vad"
    return None


def _t(x):
    """float or None (handles missing keys and NaN)."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def fill_untimed(word_segments):
    """
    WhisperX can't time tokens its aligner doesn't know (digits, $, %, ...).
    Give them the end of the previous timed word (or the start of the next one
    for leading words) so they stay attached to the right place.
    Returns [] if nothing could be timed.
    """
    out = []
    for w in word_segments:
        text = str(w.get("word", "")).strip()
        if text:
            out.append({"text": text, "start": _t(w.get("start")), "end": _t(w.get("end"))})
    if not any(w["start"] is not None and w["end"] is not None for w in out):
        return []
    last = None
    for w in out:                      # forward fill
        if w["start"] is None or w["end"] is None:
            w["start"] = w["end"] = last
        else:
            last = w["end"]
    nxt = None
    for w in reversed(out):            # fill leading untimed words
        if w["start"] is None or w["end"] is None:
            w["start"] = w["end"] = nxt
        else:
            nxt = w["start"]
    return out


def make_chunks(words):
    """Greedy chunking that cuts at the biggest pause / sentence end near the limit."""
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

    # merge a tiny tail into the previous chunk (leave room for padding)
    if len(chunks) >= 2:
        tail, prev = chunks[-1], chunks[-2]
        tail_dur = tail[-1]["end"] - tail[0]["start"]
        merged_dur = tail[-1]["end"] - prev[0]["start"]
        if tail_dur < MIN_TAIL_DUR and merged_dur <= MAX_DIRECT_DUR - 2 * PAD_SEC:
            chunks[-2] = prev + tail
            chunks.pop()
    return chunks


def clip_bounds(chunks, idx, total_dur):
    """Padded [start, end] for chunk idx. Pads only into the gap midpoint, and never
    cuts into the chunk's own words even if the aligner returned overlapping timestamps."""
    ch = chunks[idx]
    s, e = ch[0]["start"], ch[-1]["end"]
    lo = 0.0 if idx == 0 else (chunks[idx - 1][-1]["end"] + s) / 2
    hi = total_dur if idx == len(chunks) - 1 else (e + chunks[idx + 1][0]["start"]) / 2
    p_start = min(s, max(lo, s - PAD_SEC))
    p_end = max(e, min(hi, e + PAD_SEC))
    return max(0.0, p_start), min(total_dur, p_end)


def split_by_group(df, seed=SEED):
    """Group-disjoint split balanced by duration (not by group count)."""
    rng = np.random.default_rng(seed)
    gdur = df.groupby("group_id")["duration"].sum()
    total = gdur.sum()
    groups = list(gdur.index)
    rng.shuffle(groups)

    for g in (FORCE_TEST_GROUPS | FORCE_VAL_GROUPS) - set(groups):
        print(f"[warn] pinned group '{g}' not found in data (check speaker_id spelling).")

    assign = {}
    val_dur = test_dur = 0.0
    for g in groups:                                  # pinned groups first
        if g in FORCE_TEST_GROUPS:
            assign[g] = "test"
            test_dur += gdur[g]
        elif g in FORCE_VAL_GROUPS:
            assign[g] = "validation"
            val_dur += gdur[g]
        elif gdur[g] > BIG_GROUP_FRAC * total:        # too big for val/test without wrecking ratios
            assign[g] = "train"

    for g in groups:
        if g in assign:
            continue
        if val_dur < VAL_FRAC * total:
            assign[g] = "validation"
            val_dur += gdur[g]
        elif test_dur < TEST_FRAC * total:
            assign[g] = "test"
            test_dur += gdur[g]
        else:
            assign[g] = "train"

    out = {name: df[df["group_id"].map(assign) == name].reset_index(drop=True)
           for name in ("train", "validation", "test")}
    for name, d in out.items():
        if d.empty:
            raise RuntimeError(f"'{name}' split is empty. Too few / too lopsided recordings: split by hand.")
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true",
                   help=f"test run: write everything to {SMOKE_DIR}/train, no split, real dataset/ untouched")
    p.add_argument("--limit", type=int, default=0, help="only process the first N rows of the CSV")
    p.add_argument("--allow-few-groups", action="store_true",
                   help=f"allow {MIN_GROUPS} > groups >= 3 (leaky split)")
    return p.parse_args()


# ----------------------------- main -----------------------------------------
def main():
    args = parse_args()
    dataset_dir = SMOKE_DIR if args.smoke else DATASET_DIR
    staging_dir = os.path.join(dataset_dir, "_staging")
    skipped_csv = "skipped_smoke.csv" if args.smoke else "skipped.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- validate inputs BEFORE touching any existing output ----
    if not os.path.isdir(RAW_DIR):
        raise RuntimeError(f"'{RAW_DIR}/' not found (run from the asr-project folder).")
    if not os.path.exists(INPUT_CSV):
        raise RuntimeError(f"'{INPUT_CSV}' not found.")
    df_raw = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_cols = {"filename", "transcription"} - set(df_raw.columns)
    if missing_cols:
        raise RuntimeError(f"{INPUT_CSV} is missing columns: {missing_cols}")
    has_speaker = "speaker_id" in df_raw.columns
    if not has_speaker:
        print("[warn] no speaker_id column: grouping by filename only guarantees no *recording* leaks "
              "across splits, not no *speaker*. Add speaker_id if one person recorded several files.")
    dup_files = int(df_raw["filename"].str.strip().duplicated().sum())
    if dup_files:
        print(f"[warn] dropping {dup_files} duplicate filename row(s) from {INPUT_CSV}.")
        df_raw = df_raw.drop_duplicates(subset=["filename"], keep="first").reset_index(drop=True)
    if args.limit:
        df_raw = df_raw.head(args.limit)

    # ---- inputs are fine: now it's safe to reset outputs ----
    shutil.rmtree(dataset_dir, ignore_errors=True)    # no stale clips from earlier runs
    if os.path.exists(skipped_csv):
        os.remove(skipped_csv)                        # no stale skip report if this run crashes
    os.makedirs(staging_dir, exist_ok=True)
    load_vad()

    rows, skipped = [], []
    stats = Counter()
    used_stems = set()

    def skip(name, reason):
        skipped.append({"filename": name, "reason": reason})
        stats[reason] += 1

    for _, row in df_raw.iterrows():
        filename = row["filename"].strip()
        align_text, orig_words, orig_unin_flags, has_unin_marker = prepare_for_alignment(row["transcription"])
        group_id = (row["speaker_id"].strip() if has_speaker else "") or filename
        audio_path = os.path.join(RAW_DIR, filename)

        if not align_text:
            skip(filename, "empty_transcription")
            continue
        if not os.path.exists(audio_path):
            skip(filename, "audio_not_found")
            continue

        stem, ext = os.path.splitext(filename)
        stem = stem.replace("/", "_").replace("\\", "_").strip("_")
        if stem in used_stems:                        # a.mp3 vs a.wav or nested path collision
            base_stem = f"{stem}_{ext.lstrip('.')}" if ext else stem
            candidate = base_stem
            counter = 2
            while candidate in used_stems:
                candidate = f"{base_stem}_{counter}"
                counter += 1
            stem = candidate
        used_stems.add(stem)

        try:
            audio = whisperx.load_audio(audio_path)   # float32, 16 kHz mono (needs ffmpeg)
        except Exception as e:
            print(f"Skipped {filename}: {e}")
            skip(filename, "load_failed")
            continue

        total_dur = len(audio) / TARGET_SR
        if total_dur < MIN_DUR:
            skip(filename, "too_short")
            continue

        # ---- short file: use as-is, no alignment ----
        if total_dur <= MAX_DIRECT_DUR:
            final_text = finalize_text(align_text)
            reason = check_clip(audio, final_text, total_dur, has_unin=has_unin_marker)
            if reason:
                skip(filename, reason)
                continue
            out_name = f"{stem}.wav"
            sf.write(os.path.join(staging_dir, out_name), audio, TARGET_SR, subtype="PCM_16")
            rows.append({"file_name": out_name, "transcription": final_text,
                         "duration": round(total_dur, 2), "group_id": group_id})
            continue

        # ---- long file: force-align, then slice ----
        if total_dur > LONG_FILE_WARN_SEC:
            print(f"[warn] {filename} is {total_dur / 60:.0f} min; whole-file alignment may be slow/OOM. "
                  f"Consider ctc-forced-aligner or pre-splitting.")
        try:
            gt_segment = [{"text": align_text, "start": 0.0, "end": total_dur}]
            # no local reference to the model: release_align() can really free it
            aligned = whisperx.align(gt_segment, *get_align(device), audio, device)
            words = fill_untimed(aligned.get("word_segments", []))
            words = attach_unin_flags(words, orig_words, orig_unin_flags)
        except Exception as e:
            print(f"Alignment failed for {filename}: {e}")
            skip(filename, "alignment_failed")
            continue

        if not words:
            print(f"No timed words for {filename}")
            skip(filename, "no_word_timestamps")
            continue

        chunks = make_chunks(words)
        for idx, ch in enumerate(chunks):
            p_start, p_end = clip_bounds(chunks, idx, total_dur)
            dur = p_end - p_start
            clip = audio[int(p_start * TARGET_SR):int(p_end * TARGET_SR)]
            text = finalize_text(" ".join(w["text"] for w in ch))
            chunk_unin = any(w.get("has_unin", False) for w in ch)
            reason = check_clip(clip, text, dur, has_unin=chunk_unin)
            if reason:
                skip(f"{filename}#seg{idx}", reason)
                continue

            out_name = f"{stem}_seg_{idx:04d}.wav"
            sf.write(os.path.join(staging_dir, out_name), clip, TARGET_SR, subtype="PCM_16")
            rows.append({"file_name": out_name, "transcription": text,
                         "duration": round(dur, 2), "group_id": group_id})

    release_align()

    # skipped.csv is always (re)written, even when empty
    pd.DataFrame(skipped, columns=["filename", "reason"]).to_csv(skipped_csv, index=False, encoding="utf-8")
    print("\nSkip summary:", dict(stats) if stats else "nothing skipped", f"(details: {skipped_csv})")

    df = pd.DataFrame(rows)
    if df.empty:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError("No valid audio segments were generated. Check skipped CSV.")
    assert df["file_name"].is_unique, "duplicate output file names"

    # ---- smoke mode: dump everything into one folder for ear-checking, no split ----
    if args.smoke:
        out_dir = os.path.join(dataset_dir, "train")
        os.makedirs(out_dir, exist_ok=True)
        for fname in df["file_name"]:
            shutil.move(os.path.join(staging_dir, fname), os.path.join(out_dir, fname))
        df[["file_name", "transcription"]].to_csv(
            os.path.join(out_dir, "metadata.csv"), index=False, encoding="utf-8")
        shutil.rmtree(staging_dir, ignore_errors=True)
        print(f"Smoke run done: {len(df)} clips, {df.duration.sum() / 60:.1f} min in {out_dir}/. "
              f"Listen to ~30 and check metadata.csv before the full run.")
        return

    # ---- split by recording/speaker, balanced by duration ----
    n_groups = df["group_id"].nunique()
    allow_few = ALLOW_FEW_GROUPS or args.allow_few_groups
    if n_groups < MIN_GROUPS and not (allow_few and n_groups >= 3):
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError(
            f"Only {n_groups} distinct recordings/speakers (need >= {MIN_GROUPS}). "
            f"Add a speaker_id column, split by hand, or pass --allow-few-groups."
        )
    splits = split_by_group(df)

    tr, va, te = splits["train"], splits["validation"], splits["test"]
    assert set(tr.group_id).isdisjoint(va.group_id), "group leakage train/val"
    assert set(tr.group_id).isdisjoint(te.group_id), "group leakage train/test"
    assert set(va.group_id).isdisjoint(te.group_id), "group leakage val/test"

    # exact transcript overlap across splits (common with scripted/read speech)
    norm = lambda d: set(d["transcription"].str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip())
    for name, d in (("validation", va), ("test", te)):
        dup = len(norm(tr) & norm(d))
        if dup:
            print(f"[warn] {dup} transcripts in train also appear in {name} (optimistic WER).")

    for name, d in splits.items():
        print(f"{name:>10}: {len(d):5d} clips | {d.duration.sum() / 3600:6.2f} h | {d.group_id.nunique()} groups")

    # ---- write out ----
    for name, d in splits.items():
        split_dir = os.path.join(dataset_dir, name)
        os.makedirs(split_dir, exist_ok=True)
        for fname in d["file_name"]:
            shutil.move(os.path.join(staging_dir, fname), os.path.join(split_dir, fname))
        d[["file_name", "transcription"]].to_csv(
            os.path.join(split_dir, "metadata.csv"), index=False, encoding="utf-8")

    shutil.rmtree(staging_dir, ignore_errors=True)
    print(f"Done. Total: {len(df)} | Train: {len(tr)} | Validation: {len(va)} | Test: {len(te)}")


if __name__ == "__main__":
    main()
