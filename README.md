# Apollo Live Radio

[![Tests](https://github.com/praschak/apollo-live-radio/actions/workflows/tests.yml/badge.svg)](https://github.com/praschak/apollo-live-radio/actions/workflows/tests.yml)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC--BY--SA%204.0-lightgrey.svg)](LICENSE)

**Real-time Apollo audio restoration for live radio and offline files on Apple Silicon.**

Apollo Live Radio decodes MP3 audio, restores it with [Apollo](https://github.com/JusperLee/Apollo), and delivers 24-bit FLAC. Use it as a command-line file converter or as a local radio server for Roon, VLC, and other players.

![Apollo Live Radio architecture](docs/images/architecture.png)

## Features

- **Offline conversion:** MP3 to 24-bit FLAC with metadata preservation and bounded-memory processing.
- **Universal live radio:** Convert any FFmpeg-compatible web radio stream to Ogg-FLAC, with live artist and title updates when supplied by the source.
- **Apple Silicon acceleration:** PyTorch MPS for spectral processing and MLX for Apollo's compute-intensive model blocks.
- **Continuous playback:** Restored-audio buffering and sample-clock pacing decouple playback from inference windows.
- **Multiple listeners:** One capture and model pipeline, with an independent cursor and FLAC encoder for every client.
- **Bounded resources:** A fixed five-minute disk ring buffer and a short, fixed-size PCM output buffer.
- **Background operation:** Optional launchd service for automatic startup on macOS.

## Requirements

- Apple Silicon Mac with a current macOS release
- Native arm64 Python 3.10
- FFmpeg and FFprobe
- An internet connection for the source stream and the initial model download
- Roon only if you want to use the Roon integration

The official Apollo checkpoint is downloaded from [Hugging Face](https://huggingface.co/JusperLee/Apollo) during installation and cached locally.

## Quick start

Install the command-line prerequisites with [Homebrew](https://brew.sh):

```bash
brew install python@3.10 ffmpeg
```

Clone and install the project:

```bash
git clone https://github.com/praschak/apollo-live-radio.git
cd apollo-live-radio
./install.sh
```

The installer creates an isolated `.venv`, installs the pinned dependencies, and downloads the official Apollo checkpoint.

## Convert MP3 to 24-bit FLAC

```bash
./apollo-upscale input.mp3
```

This creates `input.flac` next to the source. You can also choose a different output path:

```bash
./apollo-upscale input.mp3 output.flac
```

To replace an existing output file explicitly:

```bash
./apollo-upscale --force input.mp3 output.flac
```

The converter decodes to 44.1 kHz stereo, restores the audio with Apollo, encodes 24-bit FLAC, copies the source metadata, and verifies the resulting audio format.

## Start the live radio server

```bash
./apollo-live \
  --source "https://stream.example.com/radio.mp3" \
  --station-name "Example Radio" \
  --host 0.0.0.0 \
  --port 8090 \
  --prebuffer 10
```

Replace the example URL with your station's direct stream URL. MP3, AAC, FLAC, and other formats supported by FFmpeg can be used. `--station-name` sets the name shown by players, and `--station-description` optionally changes the stream description. The first listener waits for the restored-audio reserve and receiver buffer to fill before playback starts.

Open the local stream with a compatible player:

```text
http://127.0.0.1:8090/stream.flac
```

For example, using FFplay from FFmpeg:

```bash
ffplay -nodisp http://127.0.0.1:8090/stream.flac
```

The server provides:

| Endpoint | Purpose |
| --- | --- |
| `/stream.flac` | Ogg-FLAC radio stream |
| `/station.m3u` | Simple playlist containing the requested host |
| `/healthz` | JSON status and stream counters |

## Add the station to Roon

1. Start the server with `--host 0.0.0.0` so Roon can reach it over your network.
2. In Roon, open **My Live Radio** and choose **Add station**.
3. Enter the following URL, replacing `<MAC_IP>` with the Mac's IPv4 address:

```text
http://<MAC_IP>.nip.io:8090/stream.flac
```

For example, a Mac at `192.168.1.50` uses:

```text
http://192.168.1.50.nip.io:8090/stream.flac
```

[nip.io](https://nip.io) turns the IP address into a resolvable hostname. Audio continues to travel directly between Roon and the Mac on your local network. A local DNS hostname can be used instead.

## Run as a macOS background service

After completing the installation:

```bash
./scripts/install-service.sh \
  --source "https://stream.example.com/radio.mp3" \
  --station-name "Example Radio"
```

This installs the user LaunchAgent `local.apollo-live`, starts the server on all interfaces at port `8090`, launches it at login, and restarts it automatically. The model checkpoint must already be cached by `install.sh`.

## Streaming architecture

![Continuous playback and independent listeners](docs/images/streaming.png)

The live server separates audio production from audio delivery:

1. **Capture:** FFmpeg decodes the source to 44.1 kHz stereo Float32 PCM and reads the source's ICY title updates.
2. **Input buffering:** A fixed 300-second disk ring buffer holds approximately 101 MB of decoded audio.
3. **Restoration:** Apollo processes overlapping windows with surrounding context and crossfades. MLX accelerates the six BSNet blocks on Apple Silicon.
4. **Real-time protection:** A single inference worker and a deadline-aware scheduler keep playback continuous. If a result misses its deadline, the corresponding window uses the synchronized decoded source instead.
5. **Output buffering:** Restored PCM is held in a short, bounded in-memory history. Playback starts with a reserve and then follows the audio sample clock.
6. **Delivery:** Each listener receives an independent cursor, a fresh FFmpeg encoder, a valid Ogg-FLAC header, and optional ICY metadata.

The service stops its capture and model pipeline after a short idle period when no listeners remain. Temporary audio is removed when the pipeline closes.

## Audio formats

| Stage | Format |
| --- | --- |
| Live input | Web radio stream supported by FFmpeg |
| Model input and output | 44.1 kHz stereo Float32 PCM |
| Live output | Ogg-FLAC, 44.1 kHz stereo, 24 bit |
| Offline output | Native FLAC, 44.1 kHz stereo, 24 bit |

FLAC provides lossless encoding of Apollo's output. It does not make the original MP3 lossless, and restored detail is a model prediction rather than a recovery of the original recording. Results depend on the source material.

## Technology

- Python 3.10
- PyTorch and Apple Metal Performance Shaders
- MLX on Apple Silicon
- FFmpeg and FFprobe
- NumPy, SoundFile, and Hugging Face Hub
- Python's threaded HTTP server, condition variables, and bounded ring buffers
- launchd and `unittest`

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The suite covers device selection, bounded-memory inference, sample-accurate window handling, ring-buffer behavior, multi-client playback, output pacing, ICY metadata, Ogg-FLAC encoding, and MLX numerical agreement with the original model blocks. CPU-only tests also run in GitHub Actions.

## Measured restoration quality

A [reference-based quality benchmark](docs/benchmarks/radio-quality-20261228/README.md) compared lossless originals with 128 kbit/s MP3 and Apollo restoration in both live and controlled tests:

- **Controlled:** ViSQOL improved from **4.319 to 4.537** (**+0.219**), with **74 of 74** paired segments improved.
- **Live broadcast:** **+0.054**, with **29 of 30** paired segments improved.
- **Level-matched broadcast:** **+0.063**, with **30 of 30** paired segments improved.

The report includes methodology, alignment checks, level-matched sensitivity analysis, per-segment data, spectra, loudness analysis, and limitations. These measurements apply to the tested material and do not establish authentic recovery of lost detail or lossless-equivalent output.

## Built on Apollo

Apollo Live Radio uses the model architecture, pretrained checkpoint, and inference foundation from **Apollo**, developed by **Kai Li and Yi Luo / Look2Hear**.

- [Apollo source code](https://github.com/JusperLee/Apollo)
- [Official model on Hugging Face](https://huggingface.co/JusperLee/Apollo)
- [Project demos](https://cslikai.cn/Apollo/)
- [Research paper](https://arxiv.org/abs/2409.08514)

If you use Apollo in research, cite the original work:

```bibtex
@inproceedings{li2025apollo,
  title={Apollo: Band-sequence Modeling for High-Quality Music Restoration in Compressed Audio},
  author={Li, Kai and Luo, Yi},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year={2025},
  organization={IEEE}
}
```

## License

This project and the adapted Apollo material are licensed under [Creative Commons Attribution-ShareAlike 4.0 International](LICENSE), matching the upstream project and model card. See [NOTICE](NOTICE) for attribution and modification notices.

Radio streams and other audio sources belong to their respective owners. Users are responsible for complying with the terms applicable to their sources.
