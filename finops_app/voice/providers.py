"""Groq STT transport; no retries, no credentials in errors."""
from .audio import validate_audio

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"


class SpeechError(RuntimeError):
    pass


class GroqSTT:
    def __init__(self, api_key, language, transport=None):
        if not isinstance(api_key, str) or not api_key.strip():
            raise SpeechError("GROQ_API_KEY missing")
        if language not in ("en", "fr"):
            raise ValueError("voice language must be en or fr")
        self._key = api_key.strip()
        self.language = language
        self.transport = transport

    def transcribe(self, wav):
        validate_audio(wav)
        try:
            if self.transport is None:
                import requests as transport
            else:
                transport = self.transport
            with transport.post(URL, headers={"Authorization": "Bearer " + self._key},
                    files={"file": ("question.wav", wav, "audio/wav")},
                    data={"model": MODEL, "language": self.language,
                          "response_format": "json", "temperature": "0"},
                    timeout=(5, 25), allow_redirects=False) as response:
                if response.status_code != 200:
                    raise SpeechError(f"Groq transcription failed (HTTP {response.status_code})")
                text = response.json().get("text")
                if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                    raise SpeechError("Groq returned an invalid or empty transcription")
                return text.strip()
        except SpeechError:
            raise
        except Exception:
            raise SpeechError("Groq transcription failed") from None
