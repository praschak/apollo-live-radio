from concurrent.futures import Future, ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
import platform
import shutil
import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

import torch

from live_server import (
    ApolloLiveServer, BURST_SECONDS, BufferOverrun, ICY_INTERVAL, IcyWriter,
    LiveInference, LivePipeline, PCM_SECOND, RestoredAudio, Station,
    StreamingRestorer, TICK_BYTES, build_parser, encode_listener,
)
from look2hear.models.apollo import BSNet


class LayoutTests(unittest.TestCase):
    @unittest.skipUnless(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "MLX playback runs on Apple Silicon",
    )
    @torch.inference_mode()
    def test_live_layout_matches_original_in_float32(self):
        import mlx.core as mx
        from live_mlx import LiveBlocks

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            layers = torch.nn.Sequential(BSNet(256), BSNet(256)).eval()
            x = torch.randn(2, 80, 256, 5)
            expected = layers(x)
            actual = LiveBlocks(layers, mx.float32)(x)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            mixed = LiveBlocks(layers)(x)
            torch.testing.assert_close(mixed, expected, atol=0.01, rtol=0.01)


class DeadlineTests(unittest.TestCase):
    def test_fallback_keeps_exact_sample_sequence(self):
        model = Mock(side_effect=lambda x: x)
        restorer = StreamingRestorer(model, "cpu")
        pipeline = LivePipeline("test", model, "cpu", 0)
        try:
            source = torch.linspace(-0.5, 0.5, 20 * PCM_SECOND // 4).numpy().tobytes()
            pipeline.input_buffer.write(source)
            with ThreadPoolExecutor(max_workers=1) as executor:
                worker = LiveInference(executor)
                chunks = []
                for budget in (5, 0, 5):
                    pcm = restorer.read_chunk(pipeline.input_buffer)
                    output, bypassed = worker.process(restorer, pcm, budget)
                    self.assertEqual(bypassed, budget == 0)
                    chunks.append(output)
            self.assertEqual(model.call_count, 2)
            actual = torch.frombuffer(bytearray(b"".join(chunks)), dtype=torch.float32)
            expected = torch.frombuffer(bytearray(source), dtype=torch.float32)
            self.assertEqual(actual.numel() * 4, 15 * PCM_SECOND)
            torch.testing.assert_close(actual, expected[:actual.numel()], atol=1e-7, rtol=0)
        finally:
            pipeline.close()

    def test_stalled_gpu_does_not_block_or_overwrite_the_next_window(self):
        executor = Mock()
        late = Future()
        executor.submit.return_value = late
        worker = LiveInference(executor)
        restorer = StreamingRestorer(None, "cpu", 0.1, 0.02, 0.01)
        silence = bytes(restorer.input_bytes)
        for _ in range(2):
            pcm, bypassed = worker.process(restorer, silence, 0.001)
            self.assertTrue(bypassed)
            self.assertEqual(pcm, bytes(len(pcm)))
        executor.submit.assert_called_once()
        late.set_result(torch.ones(1, 2, restorer.input_samples))
        recovered = Future()
        recovered.set_result(torch.zeros(1, 2, restorer.input_samples))
        executor.submit.return_value = recovered
        pcm, bypassed = worker.process(restorer, silence, 1)
        self.assertFalse(bypassed)
        self.assertEqual(pcm, bytes(len(pcm)))


class ListenerTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_ogg_flac_listener_outputs_24_bit_stereo(self):
        audio = RestoredAudio(0)
        audio.publish(bytes(PCM_SECOND), "Test")
        audio.finish()
        stream = io.BytesIO()
        encode_listener(audio, stream.write, icy=False)
        self.assertTrue(stream.getvalue().startswith(b"OggS"))
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries",
                "stream=codec_name,sample_rate,channels,bits_per_raw_sample",
                "-of", "json", "pipe:0",
            ],
            input=stream.getvalue(), capture_output=True, check=True, timeout=10,
        )
        self.assertEqual(json.loads(probe.stdout)["streams"], [{
            "codec_name": "flac", "sample_rate": "44100",
            "channels": 2, "bits_per_raw_sample": "24",
        }])

    def test_probe_and_playback_share_one_model_pipeline(self):
        station = Station("test", None, "cpu", 10)
        with patch("live_server.LivePipeline") as factory:
            pipeline = factory.return_value
            pipeline.audio.finished = False
            with station.subscribe() as playback:
                with station.subscribe() as probe:
                    self.assertIs(playback, probe)
                    self.assertEqual(station.listeners, 2)
                pipeline.close.assert_not_called()
            with station.subscribe():
                factory.assert_called_once()
                pipeline.start.assert_called_once()
            station.close()
            pipeline.close.assert_called_once()

    def test_two_cursors_read_their_own_contiguous_audio(self):
        audio = RestoredAudio(0)
        pcm = b"a" * PCM_SECOND * BURST_SECONDS
        audio.publish(pcm, "One")
        first = audio.listen(threading.Event())
        self.assertEqual(next(first), (b"a" * TICK_BYTES, "One"))
        audio.publish(b"b" * TICK_BYTES, "Two")
        audio.finish()
        second = audio.listen(threading.Event())
        expected = pcm[TICK_BYTES:] + b"b" * TICK_BYTES
        for stream in (first, second):
            blocks = list(stream)
            self.assertEqual(b"".join(data for data, _ in blocks), expected)
            self.assertEqual(blocks[-1][1], "Two")

    def test_lagging_client_cannot_block_or_skip_other_readers(self):
        audio = RestoredAudio(0)
        audio.publish(bytes(PCM_SECOND * BURST_SECONDS), "One")
        slow = audio.listen(threading.Event())
        next(slow)
        audio.publish(bytes(PCM_SECOND * 16), "Two")
        with self.assertRaises(BufferOverrun):
            next(slow)
        self.assertEqual(next(audio.listen(threading.Event()))[1], "Two")

    def test_burst_then_sample_clock(self):
        audio = RestoredAudio(0.5)
        audio.publish(bytes(PCM_SECOND * BURST_SECONDS + 5 * TICK_BYTES), "One")
        audio.finish()
        stop = Mock()
        stop.is_set.return_value = False
        stop.wait.return_value = False
        with patch("live_server.time.monotonic", return_value=100):
            list(audio.listen(stop))
        waits = [round(c.args[0], 3) for c in stop.wait.call_args_list]
        self.assertEqual(waits, [0.1, 0.2, 0.3, 0.4])


class ConfigurationTests(unittest.TestCase):
    def test_source_is_required(self):
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as result:
            build_parser().parse_args([])
        self.assertEqual(result.exception.code, 2)

    def test_custom_station_identity(self):
        args = build_parser().parse_args([
            "--source", "https://radio.example/live.aac",
            "--station-name", "Example Radio",
            "--station-description", "Independent music",
        ])
        self.assertEqual(args.source, "https://radio.example/live.aac")
        self.assertEqual(args.station_name, "Example Radio")
        self.assertEqual(args.station_description, "Independent music")

    def test_custom_station_reaches_http_headers(self):
        station = Station(
            "https://radio.example/live.mp3", None, "cpu", 10,
            name="Example Radio", description="Independent music",
        )
        server = ApolloLiveServer(("127.0.0.1", 0), station)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("HEAD", "/stream.flac")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("icy-name"), "Example Radio")
            self.assertEqual(response.getheader("icy-description"), "Independent music")
            response.read()
        finally:
            connection.close()
            server.shutdown()
            thread.join()
            server.server_close()
            station.close()


class PlaylistTests(unittest.TestCase):
    def test_playlist_uses_the_requested_host(self):
        station = Station("test", None, "cpu", 10)
        server = ApolloLiveServer(("127.0.0.1", 0), station)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request(
                "GET", "/station.m3u", headers={"Host": "radio.example:8090"}
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Type"), "audio/x-mpegurl")
            self.assertEqual(
                response.read(), b"http://radio.example:8090/stream.flac\n"
            )
        finally:
            connection.close()
            server.shutdown()
            thread.join()
            server.server_close()
            station.close()


class MetadataTests(unittest.TestCase):
    def test_metadata_across_split_writes_preserves_ogg_bytes(self):
        output = io.BytesIO()
        writer = IcyWriter(output.write)
        payload = bytes(range(256)) * (ICY_INTERVAL // 256)
        writer.send(payload[:123], "One")
        writer.send(payload[123:] + payload, "One")
        writer.send(payload, "Zwei – schön")
        output.seek(0)
        for title in ["One", None, "Zwei – schön"]:
            self.assertEqual(output.read(ICY_INTERVAL), payload)
            length = output.read(1)[0] * 16
            expected = f"StreamTitle='{title}';".encode() if title else b""
            self.assertEqual(output.read(length).rstrip(b"\x00"), expected)
        self.assertEqual(output.read(), b"")

    def test_capture_tracks_icy_changes_with_pcm_position(self):
        pipeline = LivePipeline("test", None, "cpu", 0)
        try:
            pipeline._capture_metadata(io.BytesIO(b"    StreamTitle   : Artist - Song\n"))
            pipeline.captured = 5 * PCM_SECOND
            pipeline._capture_metadata(io.BytesIO(
                b"[http @ 0xabc] Metadata update for StreamTitle: Artist - Part: Two\n"
            ))
            self.assertEqual(list(pipeline.titles), [
                (0, "Artist - Song"), (5 * PCM_SECOND, "Artist - Part: Two")
            ])
        finally:
            pipeline.close()
