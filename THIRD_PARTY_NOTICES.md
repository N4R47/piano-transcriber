# Third-Party Notices

This project (`piano-transcriber` / `piano_transcriber`) is a Python wrapper library licensed under the **MIT License** (see `LICENSE`). That license applies **only** to the `piano_transcriber` source code in this repository. Upstream repositories, runtime dependencies, and pretrained model weights are governed by their own separate licenses.

---

## 1. Upstream Research Repository (Reference / Model Origin)

- **Repository:** https://github.com/bytedance/piano_transcription *(archived 2025-12-08)*
- **Role:** Original research and training implementation for *"High-resolution Piano Transcription with Pedals by Regressing Onsets and Offsets Times"* (Kong et al., 2020). Not vendored or directly imported by `piano_transcriber`.
- **Verified License Status:** Its `README.md` (`## LICENSE`) states **Apache 2.0**, although no standalone `LICENSE` file is present in the repository root.

---

## 2. Runtime Inference Dependency

- **Repository / Package:** https://github.com/qiuqiangkong/piano_transcription_inference (`piano-transcription-inference==0.0.6`)
- **Role:** Runtime Python dependency providing `Note_pedal`, `RegressionPostProcessor`, and `forward` used by `piano_transcriber`.
- **Verified License:** **MIT License** (`LICENSE` in repository root: `Copyright (c) 2026 Qiuqiang Kong`).

```text
MIT License

Copyright (c) 2026 Qiuqiang Kong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 3. Pretrained Model Weights (Downloaded Separately, Not Bundled)

- **Source:** Zenodo Record `4034264` — https://zenodo.org/record/4034264
- **File:** `CRNN_note_F1=0.9677_pedal_F1=0.9186.pth` (`171,966,578` bytes, MD5 `22b961b77c1878239fec963362097045`)
- **Role:** Pretrained `Note_pedal` model weights downloaded on demand to `~/.cache/piano_transcriber/` (never bundled inside the `piano-transcriber` wheel or sdist).
- **Verified License:** **CC-BY-4.0** (Creative Commons Attribution 4.0 International, verified via Zenodo record metadata).
  - Citation: Qiuqiang Kong, Bochen Li, Xuchen Song, Yuan Wan, and Yuxuan Wang, *"High-resolution Piano Transcription with Pedals by Regressing Onsets and Offsets Times"*, arXiv:2010.01815 (2020).

---

## 4. Other Runtime Dependencies & External Tools

`piano-transcriber` declares standard Python dependencies (`torch`, `torchlibrosa`, `librosa`, `mido`, `audioread`, `requests`) installed separately by the user's package manager, and relies on an external system `ffmpeg` binary (not bundled) for decoding compressed audio formats such as `.mp3`. Each dependency and external tool remains subject to its own respective license.
