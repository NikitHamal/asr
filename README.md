# Shrota

Nepali speech recognition that runs entirely in your browser: record or upload audio and get Devanagari and Romanized Nepali.
Nothing is uploaded; all processing happens on your device.

## Research & hand-off pack
Full project documentation, honest benchmark tables, code snapshot and an offline demo live in [`research/`](research/README.md); zipped model/code packages (each < 16 MB) are attached to the GitHub release `handoff-2026-12-03`.
**Status:** shipped model = Shrota-Base v3 KD (int8, 21.6 MB) + pruned 3-gram beam: 35.0 / 36.7 / 43.0 % strict WER on frozen OpenSLR-54 / FLEURS / CV17 test sets (greedy 37.0 / 39.0 / 48.9). Earlier v2 numbers are retracted.
