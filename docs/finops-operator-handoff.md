# FinOps AI Operator — development handoff

## Objective
Evolve the existing CFO FinOps assistant into an evaluated, observable, secure agentic application. Prioritize AI Engineering over infrastructure breadth. Portfolio / demonstration environment, not a claim of commercial production.

## Phase 0 — establish a baseline
Existing repository already implements financial analytics, hybrid lexical/semantic retrieval and reranking, a general/analytical/hybrid classifier, Polly output, JSONL logs, and analytics/RAG/hybrid evaluation suites. Preserve these capabilities; no legacy files changed.

Findings from source inspection:
- `run_finops_cfo_pipeline` is the actual interactive engine entry point, with optional audio. It eagerly loads models at module import, and loads analytical data before routing even general questions.
- The classifier requests a structured reason and subquestions but returns only the route string.
- `run_cfo_evaluation_question` uses different branching logic from the interactive pipeline, so existing scores cannot automatically be attributed to the live workflow.
- The existing keyword-based score does not independently establish financial accuracy or grounding.
- Legacy logs include the user question. Review redaction and permissions before exposing a service. This boundary only provides safe metrics; it does not fix existing logs.
- The existing CLI is a guided, fixed workflow, not a verified bidirectional streaming voice session.

## Checkpoint implemented
`operator_runtime.baseline` is a narrow typed boundary to the real engine. It validates weekly selections, disables audio, differentiates answers, abstentions and system failures, and measures elapsed wall time (including cold import). No external calls on module import. A dependency-injected pipeline enables no-cost contract tests. Week-only support (1–12), with week 1 standalone, is a deliberately limited first slice. New CLI requires explicit live opt-in.

Run from repository root (Python 3.11+):
```sh
python -m unittest discover -s operator_tests -v
```
No third-party dependencies or paid services for these tests. These tests verify the adapter, not LLM correctness.

Optional integration run after configuring the original project, dependencies and a budget:
```sh
python -m operator_runtime --live --weeks 9 10 --question "What is the total actual cost for the selected period?"
```
This command may incur external model charges and may print legacy diagnostic output. The real integration has not yet been exercised in this environment. No accuracy, speed or reliability claims from unit tests.

## Next action (Phase 1)
1. Build a versioned golden dataset for selected-period cost, ranking, budget variance, grounded policy, unsupported questions and hybrid requests. Compute numerical ground truth independently from the checked-in cost inputs; annotate document evidence. Separate development and held-out cases.
2. Execute the *same* baseline entry point on these cases; score route, numerical correctness, abstention and evidence, record latency and actual token/cost where available. Label missing telemetry instead of estimating it. Save run metadata and results.
3. Fix discrepancies without changing the held-out dataset. Add CI for offline cases.

## Later phases (not implemented)
- Harness: typed tool contracts, state/checkpointing, timeouts, bounded retries, cancellation, policy checks.
- Compare single-agent/tool orchestration vs specialized agents (cost analysis, anomaly investigation, optimization), with a consistent benchmark before choosing.
- Async API and session state; security tests and approval for privileged actions (simulation first).
- Observability and evaluation gates; Docker / local Kubernetes / Helm with measured load and recovery tests.
- Voice streaming and interruptions only after core reliability. AWS deployment optional, budget explicitly approved.

No cloud infrastructure provisioned, no credentials committed. Work incrementally, one tested checkpoint per commit. If switching assistants, start by reading this document and the new tests rather than regenerating the project.
