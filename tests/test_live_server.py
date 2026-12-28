from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from live_server import (
    BYTES_PER_SAMPLE,
    CHANNELS,
    BufferOverrun,
    DiskBuffer,
    LivePipeline,
    StreamingRestorer,
)


class IdentityModel(torch.nn.Module):
    def forward(self, audio):
        return audio


class DiskBufferTests(unittest.TestCase):
    def test_rewind_makes_consumed_audio_readable_again(self):
        with tempfile.TemporaryDirectory() as directory:
            buffer = DiskBuffer(Path(directory) / "buffer.pcm")
            try:
                buffer.write(b"abcdefgh")
                self.assertEqual(buffer.read_exact(8), b"abcdefgh")
                buffer.rewind(3)
                self.assertEqual(buffer.read_exact(3), b"fgh")
                buffer.write(b"ij")
                self.assertEqual(buffer.read_exact(2), b"ij")
                buffer.finish()
                self.assertIsNone(buffer.read_exact(1))
            finally:
                buffer.close()

    def test_wraparound_preserves_all_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "buffer.pcm"
            buffer = DiskBuffer(path, capacity=8)
            try:
                buffer.write(b"abcdefgh")
                self.assertEqual(buffer.read_exact(4), b"abcd")
                buffer.write(b"ijkl")
                self.assertEqual(buffer.read_exact(8), b"efghijkl")
                self.assertEqual(path.stat().st_size, 8)
            finally:
                buffer.close()

    def test_full_buffer_discards_oldest_audio_and_reports_overrun(self):
        with tempfile.TemporaryDirectory() as directory:
            buffer = DiskBuffer(Path(directory) / "buffer.pcm", capacity=8)
            try:
                buffer.write(b"abcdefgh")
                self.assertEqual(buffer.read_exact(2), b"ab")
                buffer.write(b"ijkl")
                with self.assertRaises(BufferOverrun):
                    buffer.read(1)
                self.assertEqual(buffer.read_exact(8), b"efghijkl")
            finally:
                buffer.close()


class FakeCapture:
    def __init__(self, pipeline, chunks, stop_after=False):
        self.pipeline = pipeline
        self.chunks = list(chunks)
        self.stop_after = stop_after
        self.stdout = self
        self.stderr = self
        self.returncode = 0

    def read(self, _):
        if self.chunks:
            return self.chunks.pop(0)
        if self.stop_after:
            self.pipeline.stop_event.set()
        return b""

    def readline(self):
        return b""

    def wait(self):
        return self.returncode

    def close(self):
        pass

    def kill(self):
        pass

    def poll(self):
        return self.returncode


class CaptureRecoveryTests(unittest.TestCase):
    def test_capture_eof_restarts_without_finishing_the_audio_stream(self):
        pipeline = LivePipeline("test-source", None, "cpu", 0)
        first = FakeCapture(pipeline, [b"first", b""])
        second = FakeCapture(pipeline, [b"second"], stop_after=True)
        starts = []

        def start_capture():
            capture = (first, second)[len(starts)]
            starts.append(capture)
            return capture

        pipeline._start_capture = start_capture
        try:
            pipeline._capture_input()
            self.assertEqual(starts, [first, second])
            self.assertEqual(pipeline.input_buffer.read_exact(11), b"firstsecond")
            self.assertIsNone(pipeline.input_buffer.read_exact(1))
        finally:
            pipeline.close()


class StreamingRestorerTests(unittest.TestCase):
    def test_identity_model_preserves_samples_across_overlaps(self):
        restorer = StreamingRestorer(
            IdentityModel(),
            torch.device("cpu"),
            chunk_seconds=0.01,
            overlap_seconds=0.002,
            pad_seconds=0.002,
        )
        sample_count = restorer.input_samples * 3
        samples = np.linspace(-0.5, 0.5, sample_count, dtype=np.float32)
        stereo = np.stack((samples, -samples), axis=1)

        with tempfile.TemporaryDirectory() as directory:
            buffer = DiskBuffer(Path(directory) / "buffer.pcm")
            try:
                buffer.write(stereo.astype("<f4").tobytes())
                restored_chunks = []
                for _ in range(3):
                    chunk = restorer.read_chunk(buffer)
                    self.assertIsNotNone(chunk)
                    restored_chunks.append(restorer.process(chunk))
            finally:
                buffer.close()

        actual = np.frombuffer(b"".join(restored_chunks), dtype="<f4").reshape(
            -1, CHANNELS
        )
        expected_samples = 3 * (
            restorer.chunk_samples - restorer.overlap_samples
        )
        np.testing.assert_allclose(
            actual,
            stereo[:expected_samples],
            rtol=0,
            atol=1e-7,
        )
        self.assertEqual(
            len(restorer.flush()),
            restorer.overlap_samples * CHANNELS * BYTES_PER_SAMPLE,
        )

    def test_rejects_incorrect_chunk_size(self):
        restorer = StreamingRestorer(IdentityModel(), torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "chunk size"):
            restorer.process(b"not a complete chunk")


if __name__ == "__main__":
    unittest.main()
