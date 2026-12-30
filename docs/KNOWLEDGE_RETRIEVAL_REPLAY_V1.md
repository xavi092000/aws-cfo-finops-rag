# Knowledge retrieval integration — targeted development replay
Reuse frozen GEO candidate V2, corpus D (63 chunks), local MiniLM embedding and cross-encoder, BM25 and semantic top-5, existing named-document facet selection, existing 4-chunk/404-token cap. Single validated knowledge question runs unchanged. Multiple questions run joint query plus each standalone query; round-robin their existing ranked outputs with deduplication, a single final budget, and no truncation. This merge policy is a new integration choice, not an optimized configuration.
Evaluate 5 knowledge/hybrid V4 cases (22 literal required passages). Entire D corpus contains 22/22; selected final context coverage still unknown. Expected passages used only after retrieval; matching requires correct file and actual normalized phrase. No claim of semantic support or final-answer score.
Run in project venv:
python -m unittest discover -s operator_tests -p "test_knowledge_retrieval.py" -v
python -m evaluations.knowledge_retrieval_replay --input outputs/query_understanding/geo2-v4-regression/results.json --output outputs/knowledge_retrieval/replay-v4.json
All new files additive. No live models/API, no AWS, no held-out access. Real cached embedding and cross-encoder inference must run on user's computer; builder tests use mock retrieval and validate frozen corpus evidence presence. Existing model loader reused.
