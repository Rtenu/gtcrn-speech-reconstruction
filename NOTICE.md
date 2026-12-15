# Attribution and technical provenance

This educational project reimplements/adapts the GTCRN architecture from:

- Xiaobin Rong et al., **GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources**, ICASSP 2024. DOI: 10.1109/ICASSP48485.2024.10448310.
- Original PyTorch implementation: https://github.com/Xiaobin-Rong/gtcrn/blob/main/gtcrn.py (MIT license).
- Original loss structure: https://github.com/Xiaobin-Rong/gtcrn/blob/main/loss.py (MIT license).

The original authors' model is **16 kHz**, FFT=512, 65 low bands + 64 ERB
bands, two dual-path GRNN blocks of frequency width 33.

The adaptation here is **8 kHz**, FFT=256, 33 low bands + 32 ERB bands,
two dual-path GRNN blocks of frequency width 17. All five encoder and five
decoder stages, grouped channels, GRUs and temporal attention are kept.
These changes invalidate direct loading of the original 16-kHz weights.

No claim is made that this adaptation reproduces the published 16-kHz
metrics or has been validated for real-time 20-ms streaming.

The original dataset is provided by the University of Edinburgh under its
own terms; it is **not included** in the source-code archive.
