import time
from pathlib import Path
from typing import Callable, Iterator, Optional

import av
import numpy as np

SAMPLE_RATE = 16000


class AudioExtractor:
    """
    Decodes the audio track of a video/audio file straight into memory, ready for Whisper.

    Uses PyAV (FFmpeg libraries bundled with faster-whisper's own dependency), so no separate
    ffmpeg.exe and no temporary .wav file are needed.
    """

    def load_audio(
        self,
        media_path: str | Path,
        progress_callback: Optional[Callable[[float, float], None]] = None,
    ) -> np.ndarray:
        """
        Returns the best audio track as 16 kHz mono float32 samples in [-1, 1].

        Args:
            media_path: Path to the input video or audio file.
            progress_callback: Optional callback(decoded_seconds, total_seconds).
        """
        input_path = Path(media_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input media file not found: {input_path}")

        pcm = bytearray()
        try:
            with av.open(str(input_path), mode="r", metadata_errors="ignore") as container:
                stream = container.streams.best("audio")  # same choice ffmpeg.exe makes
                if stream is None:
                    raise RuntimeError(f"음성 트랙이 없는 파일입니다: {input_path.name}")
                total_sec = (container.duration or 0) / av.time_base
                last_report = time.time()
                for block in self._resampled_blocks(container, stream):
                    pcm += block
                    if progress_callback and time.time() - last_report >= 1.0:
                        last_report = time.time()
                        progress_callback(len(pcm) / 2 / SAMPLE_RATE, total_sec)
        except av.FFmpegError as e:
            raise RuntimeError(f"오디오를 읽을 수 없습니다: {input_path.name} ({e})") from e

        if not pcm:
            raise RuntimeError(f"오디오를 읽을 수 없습니다: {input_path.name} (디코딩된 소리가 없음)")

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        audio /= 32768.0
        return audio

    @staticmethod
    def _resampled_blocks(container, stream) -> Iterator[bytes]:
        """Yields 16 kHz mono s16 PCM. Damaged packets are skipped, as ffmpeg.exe does."""
        fifo = resampler = source_format = None

        def drain(final: bool) -> Iterator[bytes]:
            if fifo is None:
                return
            frame = fifo.read()
            frames = resampler.resample(frame) if frame is not None else []
            if final:
                frames += resampler.resample(None)
            for out in frames:
                yield out.to_ndarray().tobytes()

        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.InvalidDataError:
                continue
            for frame in frames:
                fmt = (frame.format.name, frame.layout.name, frame.sample_rate)
                if fmt != source_format:  # first frame, or the track changes format midway
                    yield from drain(final=True)
                    source_format = fmt
                    fifo = av.AudioFifo()
                    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
                frame.pts = None  # the fifo joins frames back to back
                fifo.write(frame)
                if fifo.samples >= 500_000:  # resampling in large blocks is much faster
                    yield from drain(final=False)
        yield from drain(final=True)


# Quick singleton instance
audio_extractor = AudioExtractor()
