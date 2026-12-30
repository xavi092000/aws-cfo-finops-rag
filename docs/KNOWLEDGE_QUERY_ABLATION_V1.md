# GEO query formulation comparison
Five targeted V4 development knowledge/hybrid cases, 22 annotated required passages.
A = manually selected verbatim documentary span from the original question (not runtime extraction).
B = existing recorded V4 knowledge questions through unchanged knowledge retrieval V1.
C = equal RRF k=60 fusion of A/B selected chunks, deduplicated, one 4-chunk / 404-token final cap.
C latency is serial estimate: observed A + B retrieval latencies and fusion time; not API cost.
Frozen corpus, models, candidate V2 unchanged. Compare per-case and macro recall, passage counts, tokens and local latency. No paid API, no held-out, no final response score. Targeted cohort not generalization. All new files.
