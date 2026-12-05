# Medical ASR Project — Step 1: Audio & Transcript Splitting + Manifest

Organized, low-RAM Step 1 pipeline that splits long consultation recordings into Whisper-compatible audio clips (`<= 28 s`, 16 kHz mono WAV), splits transcripts the exact same way into matching `.txt` files, strips XML annotation tags and hesitation filler words (`um`, `uh`, `er`, `eh`), and writes a single mapped `manifest.csv`.

## Directory Structure

```text
ML_INTERN/
├── raw_audio/               # Input: original recordings (.wav, .mp3, .m4a, .flac, .ogg)
├── raw_transcripts/         # Input: matching per-recording .txt transcripts
├── raw_transcripts.csv      # Generated index pairing raw_audio/ + raw_transcripts/
├── split_audio/             # Output: Whisper-compatible 16 kHz mono PCM_16 .wav clips (<= 28 s)
├── split_transcripts/       # Output: matching per-clip .txt files (clean, no fillers/tags)
├── manifest.csv             # Output: 1-to-1 mapped CSV (audio_file, transcript_file, transcription, duration, source_file)
├── skipped.csv              # Audit log of dropped segments and reasons
├── build_manifest.py        # Pairs raw_audio/ + raw_transcripts/ -> raw_transcripts.csv
├── split_dataset.py         # Low-RAM Silero VAD + windowed Wav2Vec2 CTC splitter
├── verify_manifest.py       # Gate check verifying split_audio/, split_transcripts/, and manifest.csv
├── prepare_dataset.py       # (Optional later) Builds Hugging Face AudioFolder train/validation/test splits for AWS
├── verify_dataset.py        # (Optional later) Verifies AudioFolder train/validation/test splits
├── requirements-step1.txt   # Step 1 Python dependencies
├── ML_constraints.docx      # Step 1 constraints & reference notes
└── .venv/                   # Isolated Python virtual environment
```

## Runbook

### 1. Activate `.venv`
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Add new recordings & rebuild `raw_transcripts.csv`
Drop matching audio files in `raw_audio/` and `.txt` files with the same base name in `raw_transcripts/`, then run:
```powershell
python build_manifest.py
```

### 3. Split audio + transcripts and build `manifest.csv` (low RAM)
```powershell
python split_dataset.py
```
Flags:
- `--limit N` — process only the first `N` recordings
- `--keep-fillers` — keep `um`/`uh`/`er`/`eh` instead of stripping
- `--drop-unin` — drop chunks adjacent to `<UNIN/>` or `<INAUDIBLE_SPEECH/>`

### 4. Verify outputs
```powershell
python verify_manifest.py
```
Must print `OK: no errors` before proceeding to Step 2 (AWS S3 / training).
