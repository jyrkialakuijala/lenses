# loudness

Measures the integrated programme loudness of WAV files according to
ITU-R BS.1770-4 and suggests the gain that brings each file to a target.

    python -m loudness.cli --target -16 --jobs 8 album/*.wav

## What it does

- K-weighting, 400 ms blocks with 75 % overlap, absolute gate at -70 LUFS
  and relative gate 10 LU below the ungated loudness.
- Reads 16-bit, 24-bit and 32-bit float WAV files at any sample rate, mono
  or multichannel.
- `--target` sets the loudness, in LUFS, that the suggested gain aims for.
- Results are cached by content hash, so repeated runs over a large library
  only measure files that changed.
- The exit status is non-zero if any file could not be measured.

## Accuracy

Within 0.1 LU of the reference values; run `python bench/compare.py` to
reproduce.

## Installing

    pip install -r requirements.txt
