import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

import inference
import look2hear.models


DEFAULT_STATION_NAME = "Apollo Live Radio"
DEFAULT_STATION_DESCRIPTION = "Apollo restored 24-bit FLAC"
CHANNELS = 2
BYTES_PER_SAMPLE = 4
BLOCK_BYTES = 64 * 1024
BUFFER_SECONDS = 300
BUFFER_BYTES = BUFFER_SECONDS * inference.SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE


class BufferOverrun(Exception):
    pass


class DiskBuffer:
    def __init__(self, path, capacity=BUFFER_BYTES):
        if capacity <= 0:
            raise ValueError("Buffer capacity must be positive")
        self.capacity = capacity
        self._writer = open(path, "wb", buffering=0)
        self._writer.truncate(capacity)
        self._reader = open(path, "rb", buffering=0)
        self._condition = threading.Condition()
        self._writer_position = 0
        self._reader_position = 0
        self._total_written = 0
        self._total_read = 0
        self._readable_bytes = 0
        self._overrun_pending = False
        self._finished = False
        self._closed = False

    @property
    def readable_bytes(self):
        with self._condition:
            return self._readable_bytes

    def write(self, data):
        with self._condition:
            if self._closed or self._finished:
                raise ValueError("Cannot write to a closed buffer")
            remaining = memoryview(data)
            while remaining:
                chunk = remaining[: self.capacity]
                remaining = remaining[len(chunk) :]
                free_bytes = self.capacity - self._readable_bytes
                overwritten = max(0, len(chunk) - free_bytes)
                if overwritten:
                    self._reader_position = (
                        self._reader_position + overwritten
                    ) % self.capacity
                    self._total_read += overwritten
                    self._readable_bytes -= overwritten
                    self._overrun_pending = True

                first_length = min(
                    len(chunk), self.capacity - self._writer_position
                )
                self._writer.seek(self._writer_position)
                self._writer.write(chunk[:first_length])
                if first_length < len(chunk):
                    self._writer.seek(0)
                    self._writer.write(chunk[first_length:])
                self._writer_position = (
                    self._writer_position + len(chunk)
                ) % self.capacity
                self._total_written += len(chunk)
                self._readable_bytes += len(chunk)
            self._condition.notify_all()

    def read(self, size):
        with self._condition:
            while self._readable_bytes == 0 and not self._finished and not self._closed:
                self._condition.wait()
            if self._overrun_pending:
                self._overrun_pending = False
                raise BufferOverrun("Oldest live audio was overwritten")
            if self._readable_bytes == 0:
                return b""
            read_size = min(
                size, self._readable_bytes, self.capacity - self._reader_position
            )
            self._reader.seek(self._reader_position)
            data = self._reader.read(read_size)
            self._reader_position = (self._reader_position + len(data)) % self.capacity
            self._total_read += len(data)
            self._readable_bytes -= len(data)
            return data

    def read_exact(self, size):
        data = bytearray()
        while len(data) < size:
            block = self.read(size - len(data))
            if not block:
                return None
            data.extend(block)
        return bytes(data)

    def rewind(self, size):
        with self._condition:
            if self._closed:
                raise ValueError("Cannot rewind a closed buffer")
            oldest_available = max(0, self._total_written - self.capacity)
            if (
                size < 0
                or size > self._total_read
                or self._total_read - size < oldest_available
            ):
                raise BufferOverrun("Requested audio has left the ring buffer")
            self._reader_position = (self._reader_position - size) % self.capacity
            self._total_read -= size
            self._readable_bytes += size
            self._condition.notify_all()

    def wait_for_bytes(self, size):
        with self._condition:
            while (
                self._readable_bytes < size
                and not self._finished
                and not self._closed
            ):
                self._condition.wait()
            return self._readable_bytes >= size

    def finish(self):
        with self._condition:
            self._finished = True
            self._condition.notify_all()

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
            self._writer.close()
            self._reader.close()


class StreamingRestorer:
    def __init__(
        self,
        model,
        device,
        # 18 seven-tap time convolutions need 54 frames (540 ms) of
        # context per side. Keep 600 ms and crossfade 200 ms at each join.
        chunk_seconds=5.2,
        overlap_seconds=0.2,
        pad_seconds=0.6,
    ):
        self.model = model
        self.device = device
        self.chunk_samples = round(chunk_seconds * inference.SAMPLE_RATE)
        self.overlap_samples = round(overlap_seconds * inference.SAMPLE_RATE)
        self.pad_samples = round(pad_seconds * inference.SAMPLE_RATE)
        if self.overlap_samples <= 0 or self.overlap_samples * 2 > self.chunk_samples:
            raise ValueError("Live overlap must be positive and at most half a chunk")
        if self.pad_samples <= 0:
            raise ValueError("Live chunk padding must be positive")
        self.input_samples = self.chunk_samples + 2 * self.pad_samples
        self.pending_tail = None
        self.fade = torch.linspace(0.0, 1.0, self.overlap_samples).view(1, 1, -1)
        self.rewind_samples = self.overlap_samples + 3 * self.pad_samples

    @property
    def input_bytes(self):
        return self.input_samples * CHANNELS * BYTES_PER_SAMPLE

    def read_chunk(self, buffer):
        pcm = buffer.read_exact(self.input_bytes)
        if pcm is None:
            return None
        buffer.rewind(self.rewind_samples * CHANNELS * BYTES_PER_SAMPLE)
        self.rewind_samples = 2 * self.pad_samples + self.overlap_samples
        return pcm

    def decode(self, pcm_bytes):
        if len(pcm_bytes) != self.input_bytes:
            raise ValueError("Incorrect PCM chunk size")
        samples = np.frombuffer(pcm_bytes, dtype="<f4")
        audio = np.ascontiguousarray(samples.reshape(-1, CHANNELS).T)
        return torch.from_numpy(audio).unsqueeze(0)

    @torch.inference_mode()
    def infer(self, chunk):
        restored = self.model(chunk.to(self.device)).detach().to("cpu")
        expected_shape = (1, CHANNELS, self.input_samples)
        if tuple(restored.shape) != expected_shape:
            raise RuntimeError(
                f"Apollo returned {tuple(restored.shape)}, expected {expected_shape}"
            )
        if not torch.isfinite(restored).all():
            raise RuntimeError("Apollo returned NaN or infinite samples")

        return restored

    def process(self, pcm_bytes):
        return self.join(self.infer(self.decode(pcm_bytes)))

    def join(self, restored):
        if self.pending_tail is None:
            valid = restored[..., : self.chunk_samples]
            ready = valid[..., : -self.overlap_samples]
        else:
            valid = restored[
                ..., self.pad_samples : self.pad_samples + self.chunk_samples
            ]
            mixed = (
                self.pending_tail * torch.flip(self.fade, dims=(2,))
                + valid[..., : self.overlap_samples] * self.fade
            )
            ready = torch.cat(
                (mixed, valid[..., self.overlap_samples : -self.overlap_samples]),
                dim=2,
            )
        self.pending_tail = valid[..., -self.overlap_samples :]
        return (
            ready.squeeze(0)
            .numpy()
            .T.copy()
            .astype("<f4", copy=False)
            .tobytes()
        )

    def flush(self):
        if self.pending_tail is None:
            return b""
        tail = self.pending_tail
        self.pending_tail = None
        return tail.squeeze(0).numpy().T.copy().astype("<f4", copy=False).tobytes()


PCM_SECOND = inference.SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE
TICK_BYTES = PCM_SECOND // 10
BURST_SECONDS = 5
ICY_INTERVAL = 16384


class RestoredAudio:
    """One short history of restored PCM, with an independent cursor per listener."""

    def __init__(self, prebuffer_seconds):
        self.start_blocks = round((prebuffer_seconds + BURST_SECONDS) * 10)
        self.blocks = deque(maxlen=self.start_blocks + 150)
        self.condition = threading.Condition()
        self.end = 0
        self.finished = False

    def publish(self, pcm, title):
        with self.condition:
            for offset in range(0, len(pcm), TICK_BYTES):
                self.blocks.append((pcm[offset:offset + TICK_BYTES], title))
                self.end += 1
            self.condition.notify_all()

    def finish(self):
        with self.condition:
            self.finished = True
            self.condition.notify_all()

    def listen(self, stop):
        with self.condition:
            while self.end < self.start_blocks and not self.finished:
                if stop.is_set():
                    return
                self.condition.wait(0.25)
            cursor = max(0, self.end - self.start_blocks)
        start = time.monotonic()
        sent = 0
        while not stop.is_set():
            with self.condition:
                while cursor == self.end and not self.finished:
                    if stop.is_set():
                        return
                    self.condition.wait(0.25)
                if cursor == self.end:
                    return
                if cursor < self.end - len(self.blocks):
                    raise BufferOverrun("Listener fell behind restored audio")
                data, title = self.blocks[cursor - self.end]
                cursor += 1
            # Fill the receiver once, then follow the PCM sample clock. Never
            # expose the five-second inference boundaries to the receiver.
            delay = start + sent / PCM_SECOND - BURST_SECONDS - time.monotonic()
            if delay > 0 and stop.wait(delay):
                return
            yield data, title
            sent += len(data)


class LiveInference:
    """Allow at most one model call. Late results must never advance the crossfade."""

    def __init__(self, executor):
        self.executor = executor
        self.future = None
        self.elapsed = None

    def process(self, restorer, pcm, budget):
        chunk = restorer.decode(pcm)
        if budget <= 0 or (self.future is not None and not self.future.done()):
            return restorer.join(chunk), True
        started = time.monotonic()
        self.future = self.executor.submit(restorer.infer, chunk)
        try:
            result = self.future.result(timeout=budget)
        except FutureTimeout:
            return restorer.join(chunk), True
        self.elapsed = round(time.monotonic() - started, 3)
        return restorer.join(result), False


class LivePipeline:
    def __init__(
        self, source, model, device, prebuffer_seconds,
        station_name=DEFAULT_STATION_NAME,
    ):
        self.source = source
        self.model = model
        self.device = device
        self.audio = RestoredAudio(prebuffer_seconds)
        self.prebuffer_seconds = prebuffer_seconds
        self.titles = deque()
        self.title = station_name
        self.captured = 0
        self.process_seconds = None
        self.bypass_seconds = 0
        self.stop_event = threading.Event()
        self.tempdir = tempfile.mkdtemp(prefix="apollo-live-")
        self.input_buffer = DiskBuffer(Path(self.tempdir) / "input.pcm")
        self.capture = None
        self.threads = []

    def _start_capture(self):
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "verbose",
                "-nostats",
                "-icy",
                "1",
                "-rw_timeout",
                "12000000",
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_at_eof",
                "1",
                "-reconnect_on_network_error",
                "1",
                "-reconnect_delay_max",
                "5",
                "-i",
                self.source,
                "-map",
                "0:a:0",
                "-vn",
                "-ar",
                str(inference.SAMPLE_RATE),
                "-ac",
                str(CHANNELS),
                "-c:a",
                "pcm_f32le",
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        threading.Thread(
            target=self._capture_metadata, args=(process.stderr,), daemon=True
        ).start()
        return process

    def _capture_metadata(self, stderr):
        # FFmpeg reports ICY changes on the very connection it is decoding.
        with stderr:
            for raw in stderr:
                line = raw.decode("utf-8", "replace").strip()
                _, match, title = line.partition("StreamTitle")
                if match and title.lstrip().startswith(":"):
                    title = title.lstrip()[1:].strip()
                else:
                    continue
                if title:
                    self.titles.append((self.captured, title.strip()))

    def start(self):
        self.threads = [
            threading.Thread(target=self._capture_input, name="radio-capture"),
            threading.Thread(target=self._restore_audio, name="apollo-restore"),
        ]
        for thread in self.threads:
            thread.daemon = True
            thread.start()

    def _capture_input(self):
        try:
            while not self.stop_event.is_set():
                try:
                    if self.capture is None:
                        self.capture = self._start_capture()
                    if self.stop_event.is_set():
                        break
                    data = self.capture.stdout.read(BLOCK_BYTES)
                    if not data:
                        returncode = self.capture.wait()
                        self.capture.stdout.close()
                        self.capture = None
                        if self.stop_event.is_set():
                            break
                        print(
                            f"Radio capture ended with exit code {returncode}; "
                            "reconnecting in 1s",
                            file=sys.stderr,
                            flush=True,
                        )
                        self.stop_event.wait(1)
                        continue
                    self.input_buffer.write(data)
                    self.captured += len(data)
                except (BrokenPipeError, OSError, ValueError) as error:
                    if self.stop_event.is_set():
                        break
                    print(
                        f"Radio capture error: {error}; reconnecting in 1s",
                        file=sys.stderr,
                        flush=True,
                    )
                    if self.capture is not None:
                        if self.capture.poll() is None:
                            self.capture.kill()
                        self.capture.wait()
                        self.capture.stdout.close()
                        self.capture = None
                    self.stop_event.wait(1)
        finally:
            if self.capture is not None and self.capture.poll() is None:
                self.capture.kill()
            self.input_buffer.finish()

    def _restore_audio(self):
        restorer = StreamingRestorer(self.model, self.device)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self._produce(restorer, LiveInference(executor))

    def _produce(self, restorer, worker):
        try:
            position = 0
            deadline = None
            while not self.stop_event.is_set():
                try:
                    pcm = restorer.read_chunk(self.input_buffer)
                    if pcm is None:
                        break
                    # Once playback starts, allow the GPU to use the reserve
                    # but keep two seconds for encoding and network jitter.
                    budget = self.prebuffer_seconds
                    if deadline is not None:
                        budget = min(budget, deadline - time.monotonic())
                    restored, bypass = worker.process(restorer, pcm, budget)
                    self.process_seconds = worker.elapsed
                    if bypass:
                        self.bypass_seconds += len(restored) / PCM_SECOND
                        print("Apollo missed deadline; passing through one window",
                              file=sys.stderr, flush=True)
                except BufferOverrun:
                    print(
                        "Live audio fell five minutes behind; skipping oldest audio",
                        file=sys.stderr,
                    )
                    restorer = StreamingRestorer(self.model, self.device)
                    continue
                while self.titles and self.titles[0][0] <= position:
                    self.title = self.titles.popleft()[1]
                self.audio.publish(restored, self.title)
                position += len(restored)
                if deadline is None and self.audio.end >= self.audio.start_blocks:
                    deadline = time.monotonic() + self.prebuffer_seconds - 2
                elif deadline is not None:
                    # Rebase after an upstream outage instead of skipping
                    # restoration indefinitely as the input returns to live.
                    deadline = max(deadline, time.monotonic() - 1) + len(restored) / PCM_SECOND
            if not self.stop_event.is_set():
                self.audio.publish(restorer.flush(), self.title)
        except Exception as error:
            if not self.stop_event.is_set():
                print(f"Apollo restoration failed: {error}", file=sys.stderr)
        finally:
            self.audio.finish()

    def close(self):
        self.stop_event.set()
        self.input_buffer.finish()
        self.audio.finish()
        capture = self.capture
        if capture is not None and capture.poll() is None:
            capture.kill()
        for thread in self.threads:
            thread.join()
        if self.capture is not None:
            self.capture.wait()
            self.capture.stdout.close()
        self.input_buffer.close()
        shutil.rmtree(self.tempdir, ignore_errors=True)


class Station:
    """Share the model across probes, reconnects and playback."""

    def __init__(
        self, source, model, device, prebuffer_seconds,
        name=DEFAULT_STATION_NAME, description=DEFAULT_STATION_DESCRIPTION,
    ):
        self.source = source
        self.model = model
        self.device = device
        self.prebuffer_seconds = prebuffer_seconds
        self.name = name
        self.description = description
        self.lock = threading.Lock()
        self.pipeline = None
        self.listeners = 0
        self.idle_timer = None

    @contextmanager
    def subscribe(self):
        with self.lock:
            if self.idle_timer:
                self.idle_timer.cancel()
                self.idle_timer = None
            if self.pipeline is None or self.pipeline.audio.finished:
                if self.pipeline:
                    self.pipeline.close()
                self.pipeline = LivePipeline(
                    self.source, self.model, self.device, self.prebuffer_seconds,
                    self.name,
                )
                self.pipeline.start()
            audio = self.pipeline.audio
            self.listeners += 1
        try:
            yield audio
        finally:
            with self.lock:
                self.listeners -= 1
                if not self.listeners:
                    self.idle_timer = threading.Timer(30, self.close_idle)
                    self.idle_timer.daemon = True
                    self.idle_timer.start()

    def close_idle(self):
        with self.lock:
            if not self.listeners:
                self._close()

    def close(self):
        with self.lock:
            self._close()

    def _close(self):
        if self.idle_timer:
            self.idle_timer.cancel()
            self.idle_timer = None
        if self.pipeline:
            self.pipeline.close()
            self.pipeline = None


class ApolloLiveServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, station):
        super().__init__(address, LiveRequestHandler)
        self.station = station


class IcyWriter:
    def __init__(self, write):
        self.write = write
        self.remaining = ICY_INTERVAL
        self.last_title = None

    def send(self, data, title):
        while len(data) >= self.remaining:
            self.write(data[:self.remaining])
            data = data[self.remaining:]
            if self.last_title == title:
                self.write(b"\x00")
            else:
                clean = title.replace("'", "’").replace("\x00", "")[:900]
                payload = f"StreamTitle='{clean}';".encode()
                blocks = (len(payload) + 15) // 16
                self.write(bytes([blocks]) + payload.ljust(blocks * 16, b"\x00"))
                self.last_title = title
            self.remaining = ICY_INTERVAL
        if data:
            self.write(data)
            self.remaining -= len(data)


def encode_listener(audio, write, icy, station_name=DEFAULT_STATION_NAME):
    # A fresh encoder gives each connection a valid Ogg header and frame 0.
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "f32le", "-ar", str(inference.SAMPLE_RATE), "-ac", str(CHANNELS),
            "-probesize", "32", "-analyzeduration", "0", "-i", "pipe:0",
            "-map_metadata", "-1", "-metadata", f"title={station_name}",
            "-metadata", "genre=Radio",
            "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
            "-page_duration", "100000", "-flush_packets", "1", "-f", "ogg", "pipe:1",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    stop = threading.Event()
    title = station_name

    def feed():
        nonlocal title
        try:
            with encoder.stdin:
                for data, title in audio.listen(stop):
                    encoder.stdin.write(data)
                    encoder.stdin.flush()
        except (BufferOverrun, BrokenPipeError):
            pass

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    metadata = IcyWriter(write) if icy else None
    try:
        while data := encoder.stdout.read1(BLOCK_BYTES):
            if metadata:
                metadata.send(data, title)
            else:
                write(data)
    finally:
        stop.set()
        if encoder.poll() is None:
            encoder.kill()
        feeder.join()
        encoder.wait()
        encoder.stdout.close()


class LiveRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        station = self.server.station
        if self.path == "/healthz":
            pipeline = station.pipeline
            body = json.dumps({
                "status": "ok", "station": station.name,
                "source": station.source, "device": str(station.device),
                "ring_buffer_seconds": BUFFER_SECONDS,
                "client_connected": station.listeners > 0,
                "listeners": station.listeners,
                "output_seconds": pipeline.audio.end / 10 if pipeline else 0,
                "restored_seconds": (pipeline.audio.end / 10 - pipeline.bypass_seconds
                                     if pipeline else 0),
                "title": pipeline.title if pipeline else None,
                "bypass_seconds": pipeline.bypass_seconds if pipeline else 0,
                "inference_seconds": pipeline.process_seconds if pipeline else None,
                "input_seconds": round(pipeline.captured / PCM_SECOND, 1) if pipeline else 0,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)
            return
        if self.path == "/station.m3u":
            host = self.headers.get("Host")
            if host is None:
                address, port = self.server.server_address
                host = f"{address}:{port}"
            body = f"http://{host}/stream.flac\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "audio/x-mpegurl")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)
            return
        if self.path != "/stream.flac":
            self.send_error(404, "Use /stream.flac")
            return

        icy = self.headers.get("Icy-MetaData") == "1"
        self.send_response(200)
        self.send_header("Content-Type", "application/ogg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("icy-name", station.name)
        self.send_header("icy-description", station.description)
        if icy:
            self.send_header("icy-metaint", str(ICY_INTERVAL))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command == "HEAD":
            return
        self.connection.settimeout(12)
        self.log_message("Live client ICY=%s", icy)
        try:
            with station.subscribe() as audio:
                encode_listener(audio, self.wfile.write, icy, station.name)
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, format_string, *args):
        print(f"{self.client_address[0]} - {format_string % args}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description="Apollo 24-bit FLAC live radio server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument(
        "--source", required=True,
        help="Direct web radio stream URL supported by FFmpeg",
    )
    parser.add_argument("--station-name", default=DEFAULT_STATION_NAME)
    parser.add_argument("--station-description", default=DEFAULT_STATION_DESCRIPTION)
    parser.add_argument("--device", choices=inference.DEVICE_CHOICES, default="auto")
    parser.add_argument("--prebuffer", type=float, default=30.0, metavar="SECONDS")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.source.strip():
        parser.error("--source must not be empty")
    if not args.station_name.strip():
        parser.error("--station-name must not be empty")
    if not 8 <= args.prebuffer <= BUFFER_SECONDS:
        parser.error(f"--prebuffer must be between 8 and {BUFFER_SECONDS} seconds")

    device = inference.select_device(args.device)
    print(f"Loading Apollo on {device}...", file=sys.stderr)
    checkpoint = inference.resolve_checkpoint(inference.OFFICIAL_CHECKPOINT)
    model = (
        look2hear.models.BaseModel.from_pretrain(
            str(checkpoint), sr=inference.SAMPLE_RATE, win=20, feature_dim=256, layer=6
        )
        .to(device)
        .eval()
    )
    if device.type == "mps":
        from live_mlx import LiveBlocks
        model.net = LiveBlocks(model.net).eval()
    station = Station(
        args.source, model, device, args.prebuffer,
        name=args.station_name, description=args.station_description,
    )
    server = ApolloLiveServer((args.host, args.port), station)

    def request_shutdown(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    url = f"http://{args.host}:{args.port}/stream.flac"
    print(f"Apollo live FLAC: {url}", flush=True)
    print(
        f"Station: {args.station_name}; source: {args.source}; "
        f"prebuffer: {args.prebuffer:g}s; ring buffer: {BUFFER_SECONDS}s",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        station.close()
        server.server_close()


if __name__ == "__main__":
    main()
