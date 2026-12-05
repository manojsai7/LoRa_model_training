# Medical ASR Project — Step 1: Dataset Preparation

Organized Step 1 workspace for preparing medical audio + transcripts into a verified Hugging Face `AudioFolder` dataset ready for `openai/whisper-medium` fine-tuning on AWS SageMaker.

## Directory Structure

```text
ML_INTERN/
├── raw_audio/               # Raw audio recordings (.wav, .mp3, .m4a, .flac, .ogg)
├── raw_transcripts/         # Matching per-recording .txt transcripts
├── raw_transcripts.csv      # Generated manifest (filename, transcription[, speaker_id])
├── build_manifest.py        # Pairs raw_audio/ + raw_transcripts/ -> raw_transcripts.csv
├── prepare_dataset.py       # Cleans tags, force-aligns (<28s), VAD/CPS filters, splits
├── verify_dataset.py        # Validates AudioFolder integrity, 16 kHz mono WAV, no leakage
├── dataset_smoke/           # Output of --smoke test run (for manual listening check)
├── dataset/                 # Final Hugging Face AudioFolder (train/, validation/, test/)
├── skipped_smoke.csv        # Dropped clips & reasons from smoke run
├── skipped.csv              # Dropped clips & reasons from full run
├── requirements-step1.txt   # Step 1 Python dependencies
├── ML_constraints.docx      # Step 1 constraints & reference notes
└── .venv/                   # Isolated Python virtual environment
```

## Step-by-Step Runbook

### 1. Create and activate `.venv` (once)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-step1.txt
```
*(Requires `ffmpeg` and `aws` CLI installed on the system.)*

### 2. Build `raw_transcripts.csv`
Place matching `.wav` (or `.mp3`/`.m4a`) files in `raw_audio/` and `.txt` files with the same base name in `raw_transcripts/`, then run:
```powershell
python build_manifest.py
```

### 3. Smoke test and ear-check
```powershell
python prepare_dataset.py --smoke --limit 5
python verify_dataset.py dataset_smoke --smoke
```
Inspect `skipped_smoke.csv` and listen to the spot-check clips printed by `verify_dataset.py`.

### 4. Full dataset build and verification
```powershell
python prepare_dataset.py
python verify_dataset.py
```
*(If testing on `<10` recordings/speakers, pass `--allow-few-groups` or set `ALLOW_FEW_GROUPS = True` temporarily; switch back to `False` for full production datasets with `>=10` recordings/speakers.)*

Once `verify_dataset.py` prints `OK: no errors`, `dataset/` is ready for Step 2 (Amazon S3 upload).
