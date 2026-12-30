"""Bounded microphone capture and sentence/chunk PCM playback."""
from array import array
from io import BytesIO
from math import sqrt
import sys
import wave
from .spoken import spoken_text

RATE = 16000
MAX_SECONDS = 20
BLOCK = 320  # 20 ms at 16 kHz


class AudioError(RuntimeError):
    pass


def wav_bytes(pcm):
    with BytesIO() as buf:
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(pcm)
        return buf.getvalue()


def validate_audio(data):
    if not isinstance(data, bytes) or len(data) > RATE * MAX_SECONDS * 2 + 4096:
        raise AudioError("invalid audio size")
    try:
        with wave.open(BytesIO(data), "rb") as f:
            n = f.getnframes()
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, RATE):
                raise AudioError("expected mono 16-bit 16 kHz PCM")
            if n < RATE // 4 or n > RATE * MAX_SECONDS:
                raise AudioError("recording duration outside limits")
            pcm = f.readframes(n)
        if len(pcm) != n * 2:
            raise AudioError("truncated audio")
        samples = array("h", pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        if sqrt(sum(x*x for x in samples) / len(samples)) < 80:
            raise AudioError("recording is too quiet")
        return n / RATE
    except (wave.Error, EOFError, ValueError):
        raise AudioError("invalid WAV recording") from None


class Microphone:
    def __init__(self, sounddevice, device=None):
        self.sd = sounddevice
        self.device = device

    def record(self, stop):
        chunks = []
        with self.sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                                    blocksize=BLOCK, device=self.device) as stream:
            for _ in range(RATE * MAX_SECONDS // BLOCK):
                if stop.is_set():
                    break
                data, overflow = stream.read(BLOCK)
                if overflow:
                    raise AudioError("microphone overflow; repeat recording")
                chunks.append(bytes(data))
        return wav_bytes(b"".join(chunks))


class PiperSpeaker:
    """No external TTS calls; stream a verified answer one sentence at a time."""
    def __init__(self, voice, sounddevice, device=None):
        self.voice = voice
        self.sd = sounddevice
        self.device = device

    def speak(self, text, stop, first_audio):
        stream = None
        fmt = None
        started = False
        completed = False
        try:
            for chunk in self.voice.synthesize(spoken_text(text)):
                if stop.is_set():
                    return False
                this_fmt = (chunk.sample_rate, chunk.sample_width, chunk.sample_channels)
                if (this_fmt[1:] != (2, 1) or
                        not 8000 <= this_fmt[0] <= 96000):
                    raise AudioError("unexpected Piper audio format")
                if fmt is None:
                    fmt = this_fmt
                    stream = self.sd.RawOutputStream(samplerate=fmt[0], channels=1,
                                dtype="int16", latency="low", device=self.device)
                    stream.start()
                elif this_fmt != fmt:
                    raise AudioError("Piper format changed during utterance")
                raw = chunk.audio_int16_bytes
                if not isinstance(raw, bytes) or len(raw) % 2:
                    raise AudioError("invalid Piper PCM")
                step = max(2, (fmt[0] // 50) * 2)
                for offset in range(0, len(raw), step):
                    if stop.is_set():
                        return False
                    stream.write(raw[offset:offset+step])
                    if not started:
                        first_audio()
                        started = True
            if not started:
                raise AudioError("no synthesized audio")
            completed = not stop.is_set()
            return completed
        finally:
            if stream is not None:
                try:
                    # Abort buffered audio on interruption, drain only on success.
                    if stop.is_set() or not completed:
                        stream.abort()
                    else:
                        stream.stop()
                finally:
                    stream.close()
