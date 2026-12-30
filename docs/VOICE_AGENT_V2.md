# Voice Agent V2 — local hands-free prototype

Add-on for existing Voice V1 and audio fix. V3 runtime/benchmark/corpus are
unchanged. No new dependencies. 14 targeted offline tests, plus 26 previous
audio/voice tests, passed; actual hardware behavior remains to validate.

Windows, from repository:
```powershell
& $py -m unittest discover -s operator_tests -p "test_finops_voice_v2.py" -v
& $py -m finops_app.voice.handsfree --check
& $py -m finops_app.voice.handsfree --live --language en --weeks 3 4 --max-turns 3
```
Talk after "Listening"; the local VAD ends after approximately 600 ms of quiet.
Confirm the displayed transcription/request with Enter. Escape/Space discards
or interrupts; Q exits. Speaker mode closes the microphone during STT,
inference and TTS. Use headphones for the optional full-duplex barge-in mode:
append `--headphones` only when wearing headphones. No acoustic echo canceller
is implemented, so speakers may falsely trigger interruption in that mode.

Optional `--auto-confirm` explicitly authorizes Groq/OpenAI live calls from
detected standalone speech without confirmation. Use in a quiet room,
preferably with `--max-turns 1` for initial testing. Contextual requests
always require explicit confirmation. No free usage is guaranteed.
`--threshold 350` is the default energy threshold (adjust to device/room;
larger values are less sensitive). Energy-based VAD is not a neural speech
classifier and may trigger on background sounds; recordings are bounded to
20 seconds, buffered locally and only final WAVs are sent to Groq.
Input queue bounded; overflow discards incomplete recording. At most one
completed recording waits for the prior worker to physically finish.

Context handling: the previous confirmed user question can be appended as
context for recognized short follow-ups or explicit dataset clarifications.
Never reuse prior generated numerical answers as evidence. The exact
augmented request is displayed and confirmed; both V3 gates still run.
No automatic change of selected period and no general coreference resolver;
nested context is intentionally not appended. Full conversational grounding
and French output semantics are not certified.

Automatic barge-in is conditional on headset, available microphone and
compatible Windows device routing. Running provider calls cannot be killed
by Python; late output is suppressed. No live device/API invocation was
performed during implementation.
