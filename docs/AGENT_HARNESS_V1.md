# Agent Harness V1 — FinOps Operator

## Purpose
A reusable async boundary for the forthcoming voice transport. The previously
evaluated V3 runtime, query/response gates, corpus and benchmark files remain unchanged.

## Contract
- Single asyncio event loop, single shared-model worker. At most two queued
  requests by default, plus one running. Additional turns get overload or
  session-busy responses rather than creating unbounded work.
- Explicit session period, validated by the existing V3 period schema.
  Session history is bounded in-memory (8 released turns per session, 32 sessions).
  It is isolated and available to the voice layer, but NOT injected into V3.
  Contextual follow-up resolution is not yet implemented.
- 45-second turn deadline including queue time. Cancel or timeout suppresses
  delivery and memory writes. A queued job can be prevented from starting;
  an already-running synchronous worker cannot be forcibly stopped, and retains
  its capacity slot until it finishes. Provider timeouts/validation repairs
  retain existing V3 behavior. No automatic whole-turn retries.
- Only released answers, clarifications or abstentions are exposed. No raw trace,
  failed generation or partial financial answer is returned. Power BI report
  attachment is explicit and never attached to a nonanswer.
- Bounded in-memory telemetry contains status, random session/request ID and
  elapsed duration, not prompts, answers or secrets.
- No mutating tools exposed. Refresh/publish actions need a separately designed
  approval and authorization flow before they can be added. No generic
  authorization bypass or automated refresh.
- Graceful shutdown returns whether physical workers drained; it cannot
  guarantee immediate process exit while a synchronous provider call is running.

## API for the voice layer
```python
from pathlib import Path
from finops_app.harness import build_live_harness

# Explicitly initialize live runtime, once per process, outside the realtime audio loop.
harness = build_live_harness(Path.cwd())
# From a coroutine on the owning event loop:
session = harness.open_session({"mode":"weeks","weeks":[3,4],"number_of_weeks":2})
reply = await harness.ask(session, "What was total product actual cost?")
# Only if reply["status"] == "released" and the voice turn is still current,
# speak reply["answer"]. Barge-in must also stop the audio transport.
# harness.cancel(session) interrupts a pending turn logically.
# harness.history(session) returns a copy for the UI.
# await harness.aclose() at shutdown.
```

The live factory loads repository .env first, then the parent .env without
overwriting existing environment variables, and reuses the existing V3 composition.
Actual provider calls and voice transport are not tested by this package.

## Offline validation
```powershell
& $py -m unittest discover -s operator_tests -p "test_finops_harness.py" -v
```

16 targeted tests pass with mock app, plus 10 existing connector tests. No API,
AWS, held-out or new model download. Next milestone: microphone/audio transport,
STT, TTS, interruption and latency instrumentation. Persistence, authenticated
multi-user tenancy, distributed concurrency and action approval are future
production work, not claims of this local harness.
