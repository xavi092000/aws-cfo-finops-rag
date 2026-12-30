# CFO FinOps — Local web client

From the existing Windows repo, with the existing .venv-finops:

    & $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log

Open http://127.0.0.1:8000/ui/ in Edge or Chrome. Stop any previous port-8000 server first. Select a period, Apply period, ask a text question or record and confirm its transcript. Enable browser microphone permission when requested. English Piper voice uses the already installed model. French requires the optional French model and the financial verbalization is English-oriented. Use the existing CLI for hands-free mode.

The UI uses actual API endpoints; the underlying frozen engine remains unchanged. Power BI opens the configured report separately; no period filter synchronization or refresh is performed. Local briefing uses the existing reporting/narration endpoint. Local .env and parent .env are loaded server-side only. Bearer mode uses API access button (tab memory only). Do not expose this demo on public interfaces. No paid API in tests; live questions and Groq transcription may incur charges. Browser recording is push-to-record, not full duplex. Audio is buffered before playback. No cloud deployment performed.

Run offline tests:
    & $py -m unittest discover -s operator_tests -p "test_finops_web.py" -v

This package adds files only. The API and its dependencies must already be present. No changes to datasets, Power BI, existing CLI, or evaluation artifacts.
