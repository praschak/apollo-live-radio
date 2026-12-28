# Apollo Audio Restoration — Reference-Based Quality Benchmark

**A controlled and real-world evaluation of 128 kbit/s MP3 audio restored with Apollo on Apple Silicon, using lossless FLAC references and Google ViSQOL.**

## Executive summary

**Apollo improved the measured perceptual quality of the tested material in both experiments.** The effect was substantially clearer in the controlled test than in the live broadcast capture, but it persisted in the broadcast comparison after level matching.

| Experiment | Paired segments | MP3 mean | Apollo mean | Apollo − MP3 | Approx. 95% CI | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live broadcast, original levels | 30 | 4.004 | 4.058 | **+0.054** | ±0.013 | 29 / 30 |
| Live broadcast, level-matched reference | 30 | 3.912 | 3.975 | **+0.063** | ±0.010 | **30 / 30** |
| Controlled FLAC → MP3 → Apollo | 74 | 4.319 | 4.537 | **+0.219** | ±0.018 | **74 / 74** |

The controlled result is the strongest evidence in this report: Apollo improved every evaluated segment and moved the compressed audio closer to its lossless original according to ViSQOL. The smaller broadcast improvement is useful confirmation under real playback conditions, but it is affected by the broadcaster’s mastering and level differences.

**What this does not establish:** it does not prove that Apollo recovers the original missing information, produces a true studio master, or sounds indistinguishable from lossless audio. High-frequency content is predicted by a model, not recovered verbatim.

![Benchmark design](assets/methodology.png)

## 1. Test design

Two complementary comparisons were used.

### 1.1 Live broadcast comparison

A single continuous radio source was captured in two forms:

- **Source:** 650.016 seconds, 128 kbit/s MP3, 48 kHz stereo.
- **Apollo output:** 600.004 seconds, 24-bit FLAC in Ogg, 44.1 kHz stereo.
- **Additional source context:** approximately 50 seconds for alignment.
- **Apollo source bypass:** **0 seconds before, during, and after the capture.**

The recording window was 16:28:07–16:38:07 local time in Europe/Berlin. Two supplied references could be matched reliably to this capture:

1. **Sophie and the Giants – Shut Up And Dance**
2. **Coldplay – Higher Power**

Thirty non-overlapping 10-second windows were evaluated: 9 for Sophie and 21 for Coldplay.

### 1.2 Controlled comparison

All four supplied lossless originals were independently encoded to 128 kbit/s MP3 at 48 kHz, decoded to 44.1 kHz stereo, and restored with the same PyTorch/MLX live-model path used for radio playback.

This comparison removes the broadcaster as a variable. The MP3 and Apollo outputs therefore share the same source, and all three versions can be compared directly with the original FLAC.

Seventy-four non-overlapping 10-second windows were evaluated:

| Track | Reference duration | Evaluated segments |
| --- | ---: | ---: |
| Sophie and the Giants – Shut Up And Dance | 177.268 s | 17 |
| Coldplay – Higher Power | 211.295 s | 20 |
| Robin Schulz – Oh Child, *Uncovered* (2017) | 197.542 s | 19 |
| Adéla – Ain't In LA | 184.928 s | 18 |

The controlled set uses the interior of each track, excluding the first and last two seconds. MP3s were encoded with `libmp3lame` at 128 kbit/s and 48 kHz. Restoration used the live path's 5.2-second chunks with 0.6 seconds of context per side and 0.2-second crossfades. A zero-valued 6.4-second processing tail was used only to flush the model and was removed before analysis.

### 1.3 Reference handling and exclusions

- **Robin Schulz – Oh Child, *Uncovered* (2017)** was excluded from the broadcast comparison. The station played **Robin Schulz & Piso 21**, which is a different release. Its inconsistent alignment results supported that exclusion. It remains a valid independent reference in the controlled experiment.
- **Adéla – Ain't In LA** began outside the restored capture window and therefore could not be evaluated in the live comparison. It is also included in the controlled experiment.
- Exact reference filenames, ISRCs, formats, and SHA-256 hashes are recorded in [`data/references.csv`](data/references.csv). The copyrighted reference audio is **not included** in this report.

## 2. Measurement method

- **Objective estimator:** [Google ViSQOL](https://github.com/google/visqol), version 3.3.3 JAX, audio support-vector-regression model, conformance version 333.
- **Analysis format:** stereo WAV, 48 kHz, signed 16-bit PCM. This is required by the installed ViSQOL reader and was applied consistently to reference, MP3, and Apollo clips.
- **Window length:** 10 seconds, non-overlapping.
- **Alignment:** normalized cross-correlation at an intermediate analysis rate, followed by independent window extraction at 48 kHz.
- **Primary metric:** mean opinion score–listening quality objective (**MOS-LQO**), where higher is better.
- **Delta:** Apollo MOS-LQO minus MP3 MOS-LQO for the **same reference window**.
- **ViSQOL alignment:** global alignment and per-patch fine realignment remained enabled, with the default search radius of 60.
- **Supporting analysis:** average power spectra, high-frequency band energy, integrated loudness, true peak, and alignment correlations.

ViSQOL is a model-based estimator, not a substitute for a human listening panel. The confidence intervals below are normal approximations around the mean paired delta. Adjacent windows are correlated and should not be interpreted as independent human subjects or as a full inferential study.

### Calibration checks

- The official ViSQOL conformance example returned **MOS-LQO 4.35099**.
- Comparing one selected reference clip with itself returned **4.73209**, with band similarity 1.000000. Absolute scores therefore should not be interpreted as a perfect linear scale to 5.0; paired differences against the same reference are more informative than absolute ratings alone.

## 3. Main results

![Absolute ViSQOL scores and paired changes](assets/quality-overview.png)

### 3.1 Controlled comparison

Apollo improved **all 74 controlled segments**. Its mean score increased from **4.3188 to 4.5373**, a paired gain of **0.2185 MOS-LQO** with an approximate 95% interval of ±0.0177.

| Track | Segments | MP3 mean | Apollo mean | Delta | Approx. 95% CI | Improved / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sophie and the Giants | 17 | 4.354 | 4.541 | **+0.187** | ±0.034 | 17 / 0 |
| Coldplay | 20 | 4.259 | 4.527 | **+0.268** | ±0.024 | 20 / 0 |
| Robin Schulz (2017) | 19 | 4.420 | 4.561 | **+0.140** | ±0.013 | 19 / 0 |
| Adéla | 18 | 4.245 | 4.520 | **+0.275** | ±0.024 | 18 / 0 |
| **Overall** | **74** | **4.319** | **4.537** | **+0.219** | **±0.018** | **74 / 0** |

The largest mean gains occurred for Adéla and Coldplay. Robin Schulz’s 2017 recording still improved consistently, but by a smaller amount. This demonstrates material dependence and is one reason not to project a single gain figure onto every track or genre.

### 3.2 Live broadcast comparison

At original levels, Apollo improved 29 of 30 segments:

| Track | Segments | MP3 mean | Apollo mean | Delta | Approx. 95% CI | Improved / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sophie and the Giants | 9 | 4.062 | 4.102 | **+0.040** | ±0.019 | 9 / 0 |
| Coldplay | 21 | 3.979 | 4.038 | **+0.060** | ±0.017 | 20 / 1 |
| **Overall** | **30** | **4.004** | **4.058** | **+0.054** | **±0.013** | **29 / 1** |

One Coldplay window scored lower after restoration, with a delta of **−0.102**. It is retained in all means, plots, and source CSVs; no outlier was removed to improve the conclusion.

### 3.3 Level-matched sensitivity test

The broadcast references were substantially louder than the compressed source and Apollo output. To prevent level from dominating the comparison, the reference was attenuated by a fixed amount per track while leaving MP3 and Apollo untouched:

- Sophie and the Giants: **−11.8 dB**
- Coldplay: **−10.7 dB**

Attenuating the reference, rather than amplifying the compressed versions, avoided introducing clipping.

| Track | MP3 mean | Apollo mean | Delta | Approx. 95% CI | Improved / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sophie and the Giants | 4.003 | 4.040 | **+0.037** | ±0.018 | 9 / 0 |
| Coldplay | 3.873 | 3.947 | **+0.074** | ±0.008 | 21 / 0 |
| **Overall** | **3.912** | **3.975** | **+0.063** | **±0.010** | **30 / 0** |

![Level-matching sensitivity](assets/level-sensitivity.png)

The positive effect therefore did not depend on the original level mismatch. The absolute scores changed after normalization, so only deltas within the same reference condition should be compared.

### 3.4 Segment-level distribution

![Per-segment Apollo minus MP3 deltas](assets/segment-deltas.png)

The heatmap exposes all windows rather than only favorable examples. Positive deltas dominate both experiments, including every controlled segment and every level-matched broadcast segment. Exact values are provided in [`data/broadcast-segments.csv`](data/broadcast-segments.csv) and [`data/controlled-segments.csv`](data/controlled-segments.csv).

## 4. Spectral analysis

The spectral analysis supports the expected restoration mechanism: the MP3 has sharply reduced high-frequency energy, while Apollo synthesizes additional energy in those regions and moves the result toward the reference.

### 4.1 Controlled high-frequency band energy

Values are relative to the reference for the same aligned windows.

| Track | Band | MP3 − reference | Apollo − reference | Apollo − MP3 |
| --- | --- | ---: | ---: | ---: |
| Sophie and the Giants | 15–20 kHz | −5.26 dB | −2.07 dB | +3.19 dB |
|  | 20–24 kHz | −16.55 dB | +1.38 dB | +17.93 dB |
| Coldplay | 15–20 kHz | −3.70 dB | −1.28 dB | +2.42 dB |
|  | 20–24 kHz | −18.46 dB | −1.92 dB | +16.55 dB |
| Robin Schulz (2017) | 15–20 kHz | −2.69 dB | −1.21 dB | +1.48 dB |
|  | 20–24 kHz | −32.73 dB | −5.39 dB | +27.34 dB |
| Adéla | 15–20 kHz | −3.80 dB | −1.78 dB | +2.02 dB |
|  | 20–24 kHz | −28.76 dB | −4.01 dB | +24.75 dB |

The 20–24 kHz figures show particularly strong energy synthesis. That does **not** prove the reconstructed phase, transients, or individual harmonics are correct. More energy in the expected band can be beneficial, neutral, or harmful depending on its structure and listener perception.

![Controlled average spectra](assets/spectra-controlled.png)

![Broadcast average spectra](assets/spectra-broadcast.png)

The broadcast plots also show a substantial broadband level difference between the supplied masters and the station material. This is why the report treats broadcast mastering as a confounder rather than attributing every difference to MP3 compression or Apollo.

### 4.2 Example spectrogram

The following example uses a median paired Coldplay window rather than the largest observed improvement:

![Coldplay reference, MP3, and Apollo spectrograms](assets/spectrogram-coldplay.png)

The MP3’s high-frequency cutoff is visible, as is Apollo’s synthesized high-frequency content. Full spectral data is available in [`data/spectra.json`](data/spectra.json) and [`data/spectral-bands.csv`](data/spectral-bands.csv).

## 5. Loudness and true peak

Integrated loudness was measured independently over identical aligned ranges using FFmpeg’s EBU R128 implementation.

### 5.1 Broadcast

| Track | Reference | MP3 | Apollo |
| --- | ---: | ---: | ---: |
| Sophie and the Giants | −7.0 LUFS | −18.8 LUFS | −18.5 LUFS |
| Coldplay | −7.8 LUFS | −18.5 LUFS | −18.1 LUFS |

The station versions are approximately 11 dB quieter than the supplied masters. The level-matched sensitivity test addresses this difference, but it cannot remove possible equalization, limiting, dynamic compression, or other station processing.

### 5.2 Controlled

| Track | Reference | MP3 | Apollo |
| --- | ---: | ---: | ---: |
| Sophie and the Giants | −7.3 LUFS | −7.6 LUFS | −7.4 LUFS |
| Coldplay | −7.8 LUFS | −8.2 LUFS | −8.0 LUFS |
| Robin Schulz (2017) | −10.4 LUFS | −10.7 LUFS | −10.3 LUFS |
| Adéla | −7.5 LUFS | −7.9 LUFS | −7.6 LUFS |

Controlled levels are closely matched. Most measured Apollo outputs have lower true peaks than their MP3 counterparts, although floating-point peaks above 0 dBFS should not automatically be interpreted as audible clipping.

![Integrated loudness comparison](assets/loudness.png)

Exact integrated-loudness and true-peak values are in [`data/loudness.csv`](data/loudness.csv).

## 6. Alignment and identity checks

### 6.1 Broadcast alignment

| Track | Source − reference | Apollo − source | Median correlation | Minimum correlation |
| --- | ---: | ---: | ---: | ---: |
| Sophie and the Giants | −40.620 s | +14.411 s | 0.615 | 0.432 |
| Coldplay | +229.017 s | +14.411 s | 0.596 | 0.558 |

Offsets were consistent across multiple independent windows. The moderate waveform correlations are compatible with different mastering or processing and are not treated as evidence that alignment failed. Station title history supplies approximate minute boundaries; correlation supplies the actual extraction offsets.

### 6.2 Controlled alignment

Controlled source-to-reference correlations were **0.9965–0.9987**. Restored-to-source correlations were **0.9987–0.9994**, with zero or sub-millisecond offsets. This supports direct paired comparison without hidden time shifts.

Exact alignment data is in [`data/alignment.csv`](data/alignment.csv).

## 7. Interpretation

### What the evidence supports

- **Apollo can improve objective perceptual quality on the tested material.** The controlled experiment shows a consistent, moderate positive effect across all four tracks and all 74 windows.
- **The effect also appears in a real broadcast pipeline.** The live gain is smaller, but remains positive after reference level matching.
- **Apollo synthesizes useful high-frequency energy.** Average spectra move toward the lossless reference, and the paired ViSQOL scores improve at the same time.
- **Results are material dependent.** Coldplay and Adéla benefit more than the other controlled tracks in this sample.

### What remains unproven

- **Authentic recovery of lost detail.** A generated high-frequency component may sound plausible without matching the original recording.
- **“Lossless,” “studio-master,” or “original-quality” output.** The 24-bit FLAC container does not make the source lossless, and these scores do not justify those labels.
- **Universal benefit across all music, speech, stations, codecs, and hardware.** Only two valid broadcast tracks and four controlled tracks were tested.
- **Human preference or audibility at a target rate.** No randomized ABX listening panel was performed.
- **Complete removal of broadcaster effects.** Level matching addresses gain, not EQ, dynamic compression, stereo processing, or alternative masters.
- **Long-term service reliability.** This is a quality benchmark, not an uptime or multi-user load test.

## 8. Recommended next steps before commercial claims

1. Expand the controlled set to 20–50 tracks across pop, rock, electronic, classical, jazz, spoken word, and different recording eras.
2. Test several bitrates and codecs rather than treating all compressed sources as equivalent.
3. Run a randomized, level-matched ABX listening study with a predefined scoring method and enough listeners to estimate listener variance.
4. Report both objective scores and listener results, including negative examples and confidence intervals.
5. Use claims such as **“improved measured perceptual quality on tested material”**, not “restores the original” or “indistinguishable from lossless.”

## 9. Reproducibility

### Model and runtime

- **Apollo:** [Kai Li and Yi Luo / Look2Hear](https://github.com/JusperLee/Apollo)
- **Model checkpoint:** [JusperLee/Apollo on Hugging Face](https://huggingface.co/JusperLee/Apollo)
- **Checkpoint snapshot:** `c68bd80fdd9c0d93d2f4a833cb154624f660a561`
- **Checkpoint SHA-256:** `99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76`
- **Live application revision:** `636984c63aef37edae289c1700a250bfceb25d1e`
- **Hardware:** Apple M3 Pro, 14-core GPU, 18 GB unified memory
- **Model runtime:** PyTorch 2.11.0 and MLX 0.32.5
- **Capture:** FFmpeg 9.1
- **Apollo Python:** 3.10
- **Analysis Python:** 3.12
- **ViSQOL revision:** `a1598b143e73441b19d7ca054f55cd8f920565bf`

### Included data files

- [`overall-summary.json`](data/overall-summary.json) — overall and per-track statistics
- [`broadcast-summary.csv`](data/broadcast-summary.csv) — broadcast per-track summary
- [`controlled-summary.csv`](data/controlled-summary.csv) — controlled per-track summary
- [`broadcast-segments.csv`](data/broadcast-segments.csv) — all 30 broadcast segment scores
- [`controlled-segments.csv`](data/controlled-segments.csv) — all 74 controlled segment scores
- [`level-sensitivity.csv`](data/level-sensitivity.csv) — original and level-matched results
- [`alignment.csv`](data/alignment.csv) — offsets and correlations
- [`loudness.csv`](data/loudness.csv) — integrated loudness and true peak
- [`spectral-bands.csv`](data/spectral-bands.csv) — frequency-band energy ratios
- [`spectra.json`](data/spectra.json) — aligned average power spectra
- [`references.csv`](data/references.csv) — reference metadata and SHA-256 hashes
- [`capture.json`](data/capture.json) — sanitized capture and environment metadata

All data necessary to audit the reported statistics is included. The original FLACs, MP3 captures, analysis WAVs, and other copyrighted audio are intentionally excluded.

The source identified in `data/capture.json` is solely the fixture used for this measurement; it is not a runtime dependency of Apollo Live Radio. No broadcaster or artist endorses this report or the application.
