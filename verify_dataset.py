"""
verify_dataset.py: sanity-check the AudioFolder produced by prepare_dataset.py.

Usage:
    python verify_dataset.py [dataset_dir]            # full run, default: dataset
    python verify_dataset.py dataset_smoke --smoke    # output of prepare_dataset.py --smoke (train/ only)
Exit code 1 if any [ERROR] was found, so you can gate training/upload on it.
"""
import argparse
import os
import random
import re
import sys

import pandas as pd
import soundfile as sf

_parser = argparse.ArgumentParser(description="Sanity-check an AudioFolder dataset.")
_parser.add_argument("dataset_dir", nargs="?", default="dataset")
_parser.add_argument("--smoke", action="store_true",
                     help="expect only train/ (prepare_dataset.py --smoke output); a full run still requires all three")
_args = _parser.parse_args()
DATASET_DIR = _args.dataset_dir
SPLITS = ["train"] if _args.smoke else ["train", "validation", "test"]
EXPECTED_SR = 16000
MIN_DUR, MAX_DUR = 1.0, 28.0
SAMPLE_COUNT = 5
SEED = 0
SEG_SUFFIX = re.compile(r"_seg_\d{4}$")

errors = []


def err(msg):
    errors.append(msg)
    print(f"[ERROR] {msg}")


def warn(msg):
    print(f"[warn]  {msg}")


def norm_text(s):
    return re.sub(r"[^\w\s]", "", s.lower()).strip()


def recording_of(file_name):
    """clip name -> source recording name (strips the _seg_NNNN suffix)."""
    return SEG_SUFFIX.sub("", os.path.splitext(file_name)[0])


def why(exc):
    """Innermost cause of an exception chain: `datasets` wraps the useful part (a missing
    torchcodec/librosa) two levels down behind a vague DatasetGenerationError."""
    chain = []
    while exc is not None and len(chain) < 8:
        msg = (str(exc).splitlines() or [""])[0][:200]
        chain.append(f"{type(exc).__name__}: {msg}")
        exc = exc.__cause__ or exc.__context__
    text = chain[-1] if len(chain) == 1 else f"{chain[-2]} (caused by {chain[-1]})"
    if any(k in " ".join(chain).lower() for k in ("torchcodec", "librosa", "decod")):
        text += ". Install the audio decoder: pip install 'datasets[audio]' (torchcodec needs torch + ffmpeg)"
    return text


def decoded_len_sr(audio):
    """(n_samples, sample_rate) of a decoded `datasets` Audio value: 4.x torchcodec decoder or 3.x dict."""
    if hasattr(audio, "get_all_samples"):
        smp = audio.get_all_samples()
        return smp.data.shape[-1], smp.sample_rate
    return len(audio["array"]), audio["sampling_rate"]


def load_split(split):
    split_dir = os.path.join(DATASET_DIR, split)
    meta = os.path.join(split_dir, "metadata.csv")
    if not os.path.exists(meta):
        err(f"[{split}] missing metadata.csv")
        return None
    df = pd.read_csv(meta, encoding="utf-8", dtype=str, keep_default_na=False)  # "NA"/"None" stay text
    if not {"file_name", "transcription"} <= set(df.columns):
        err(f"[{split}] metadata.csv needs columns file_name, transcription (has {list(df.columns)})")
        return None
    if df.empty:
        err(f"[{split}] metadata.csv has no rows")
        return None
    return df


def check_split(split, df):
    split_dir = os.path.join(DATASET_DIR, split)

    if df["file_name"].duplicated().any():
        err(f"[{split}] duplicate file_name rows")
    n_empty = int((df["transcription"].str.strip() == "").sum())
    if n_empty:
        err(f"[{split}] {n_empty} empty transcriptions")

    on_disk = {f for f in os.listdir(split_dir) if f.lower().endswith(".wav")}
    listed = set(df["file_name"])
    if listed - on_disk:
        err(f"[{split}] {len(listed - on_disk)} metadata rows have no wav, e.g. {sorted(listed - on_disk)[:3]}")
    if on_disk - listed:
        err(f"[{split}] {len(on_disk - listed)} wavs have no metadata row (AudioFolder will ignore them), "
            f"e.g. {sorted(on_disk - listed)[:3]}")

    durs, bad_fmt = [], []
    for f in df["file_name"]:
        try:
            info = sf.info(os.path.join(split_dir, f))
        except Exception as exc:
            err(f"[{split}] unreadable {f}: {exc}")
            durs.append(float("nan"))
            continue
        if info.samplerate != EXPECTED_SR or info.channels != 1:
            bad_fmt.append(f"{f} ({info.samplerate} Hz, {info.channels} ch)")
        durs.append(info.duration)
    if bad_fmt:
        err(f"[{split}] {len(bad_fmt)} files not {EXPECTED_SR} Hz mono, e.g. {bad_fmt[:3]}")

    df = df.assign(duration=pd.to_numeric(pd.Series(durs, index=df.index))).dropna(subset=["duration"])
    if df.empty:
        return df
    d = df["duration"]
    print(f"[{split.upper():>10}] clips {len(df):6d} | {d.sum() / 3600:6.2f} h | "
          f"min {d.min():5.2f}s | avg {d.mean():5.2f}s | max {d.max():5.2f}s")
    if (d > MAX_DUR).any():
        err(f"[{split}] {(d > MAX_DUR).sum()} clips longer than {MAX_DUR}s (Whisper window is 30 s)")
    if (d < MIN_DUR).any():
        warn(f"[{split}] {(d < MIN_DUR).sum()} clips shorter than {MIN_DUR}s")

    # label-quality signals on sliced clips (the ones that went through forced alignment)
    seg = df[df["file_name"].str.contains(r"_seg_\d{4}\.wav$")]
    if len(seg):
        lower = seg["transcription"].str.match(r"^[a-z]").mean() * 100
        no_end = (~seg["transcription"].str.contains(r"[.?!][\"')\]]*$")).mean() * 100
        print(f"             sliced clips: {len(seg)} | start lowercase {lower:4.0f}% | "
              f"no end punctuation {no_end:4.0f}%  (only meaningful if your labels have casing/punctuation)")

    # raw chars/sec extremes: eyeball these first for bad labels (compact text like '5 mg BID' reads low)
    cps = (df["transcription"].str.len() / df["duration"]).rename("cps")
    ext = pd.concat([df.assign(cps=cps).nsmallest(3, "cps"), df.assign(cps=cps).nlargest(3, "cps")])
    ext = ext.drop_duplicates(subset="file_name")        # tiny splits: lowest and highest lists overlap
    for _, r in ext.iterrows():
        print(f"             cps {r.cps:5.1f}  {r.file_name}  {r.transcription[:70]!r}")
    return df


def main():
    random.seed(SEED)
    if not os.path.isdir(DATASET_DIR):
        err(f"'{DATASET_DIR}' not found")
        sys.exit(1)

    frames, n_meta = {}, {}
    for split in SPLITS:
        df = load_split(split)
        if df is not None:
            n_meta[split] = len(df)            # before check_split drops unreadable rows
            frames[split] = check_split(split, df)

    # ---- cross-split leakage ----
    names = [s for s in SPLITS if s in frames and not frames[s].empty]
    recs = {s: {recording_of(f) for f in frames[s]["file_name"]} for s in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = recs[a] & recs[b]
            if shared:
                err(f"recording leakage {a} <-> {b}: {len(shared)} recordings in both, e.g. {sorted(shared)[:3]}")
    if "train" in frames:
        train_txt = {norm_text(t) for t in frames["train"]["transcription"]}
        for s in ("validation", "test"):
            if s in frames:
                dup = sum(norm_text(t) in train_txt for t in frames[s]["transcription"])
                if dup:
                    warn(f"{dup}/{len(frames[s])} {s} transcripts also appear in train (optimistic WER)")
    print("note: speaker-level leakage can't be verified here (metadata has no speaker_id).")

    # ---- does Hugging Face see the same thing? ----
    try:
        from datasets import Audio, load_dataset
        ds = load_dataset("audiofolder", data_dir=DATASET_DIR)
        print("\nAudioFolder loaded:", {k: len(v) for k, v in ds.items()})
        for s in names:
            if s not in ds or len(ds[s]) != n_meta[s]:
                err(f"[{s}] HF sees {len(ds[s]) if s in ds else 0} rows, metadata has {n_meta[s]}")
                continue
            # datasets decodes lazily: force one real decode, the way training will (resampled to 16 kHz),
            # so a missing torchcodec/ffmpeg fails here and not on the training box
            try:
                n, sr = decoded_len_sr(ds[s].cast_column("audio", Audio(sampling_rate=EXPECTED_SR))[0]["audio"])
                if n == 0 or sr != EXPECTED_SR:
                    err(f"[{s}] decoded sample looks wrong: {n} samples @ {sr} Hz")
            except Exception as exc:
                err(f"[{s}] could not decode audio via `datasets`: {why(exc)}")
    except ImportError:
        warn("`datasets` not installed; skipped the load_dataset check")
    except Exception as exc:
        err(f"load_dataset('audiofolder') failed: {why(exc)}")

    # ---- spot-check list: sliced clips first (the risky ones), all three splits ----
    print("\nSpot-check by ear (sliced clips first):")
    for s in names:
        df = frames[s]
        seg = df[df["file_name"].str.contains(r"_seg_\d{4}\.wav$")]
        pool = seg if len(seg) >= SAMPLE_COUNT else df
        for _, r in pool.sample(min(SAMPLE_COUNT, len(pool)), random_state=SEED).iterrows():
            print(f"  {DATASET_DIR}/{s}/{r.file_name}  ({r.duration:.1f}s)\n      {r.transcription[:120]}")

    print(f"\n{'FAILED: ' + str(len(errors)) + ' error(s)' if errors else 'OK: no errors'}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
