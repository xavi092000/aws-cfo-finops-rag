# FinOps Voice Agent V1 (Windows console)

The voice layer calls the already-tested FinOps application/harness. No frozen V3
runtime, corpus or evaluation is modified. Original Power BI link remains optional.

## Setup (in the original repo)
Install only the audio dependencies into the existing environment:
```powershell
& $py -m pip install sounddevice "piper-tts==1.9.3"
& $py -m pip check
New-Item -ItemType Directory -Force models/piper | Out-Null
& $py -m piper_tts.download_voices --data-dir models/piper en_US-lessac-medium
& $py -m unittest discover -s operator_tests -p "test_finops_voice.py" -v
& $py -m finops_app.voice --check
& $py -m finops_app.voice --speaker-test
```
This downloads a public voice model and installs packages. No Groq or OpenAI API
call is made by these checks. Piper 1.9.3 pinned; current Python API is
`piper_tts.PiperVoice.load` and `voice.synthesize`. No model weights are bundled.
If the device fails, use `& $py -m finops_app.voice --devices`, then pass
`--input-device N --output-device N` as appropriate.

Groq and OpenAI keys are read from the repository or parent .env without
overwriting environment variables. Do not enter keys in the CLI or share them.

## One explicitly live question
```powershell
& $py -m finops_app.voice --live --language en --weeks 3 4
```
- Enter starts a recording; Enter ends it (20-second cap), Escape discards it.
- The audio is sent to Groq Whisper Large V3 Turbo, as a bounded final WAV.
- Inspect the transcript. Enter confirms and allows the V3 OpenAI calls;
  Escape or Space discards/interrupts. No financial execution before confirmation.
- Only a released answer/clarification/abstention is spoken; text is passed unchanged
  to Piper. Optional `--include-report` prints the approved answer's report link.
- Space or Escape interrupts playback or suppresses a pending result. Q exits.
- Each completed turn prints timings for STT, confirmation, V3, TTS first PCM
  write, playback and total after recording. First PCM write is NOT measured
  acoustic first-sound latency. Confirmation time is included separately.
- English is the first demo language because V3's deterministic financial renderer
  uses English labels. For French, download `fr_FR-siwis-medium` using the same
  downloader and select `--language fr`; French transcription and voice are
  available, but bilingual V3 response quality and numeric pronunciation need
  live verification. No automatic translation is added.

## Boundaries
Push-to-talk (keyboard), bounded batch STT, sentence-streamed Piper PCM output,
manual interruption; no continuous duplex speech detection, automatic VAD,
echo cancellation or incremental STT. Existing V3 gates remain obligatory;
no streaming unverified financial tokens. An interrupted HTTP request can
continue until the provider responds/times out; no automatic retry. All audio
and conversation data are in process memory; audio sent to Groq and confirmed
transcript/approved evidence sent to OpenAI as applicable. No permanent audio
recordings, provider bodies or secrets logged by this layer.
No claim of zero API spend: Groq free quotas depend on account tier; OpenAI
V3 live calls may incur charges. No new LLM calls in offline tests or local
speaker test. No live hardware/provider tests were performed in the build
environment.

Sources: Groq audio API https://console.groq.com/docs/speech-to-text ;
Piper Python API https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md ;
Piper CLI https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/CLI.md .
