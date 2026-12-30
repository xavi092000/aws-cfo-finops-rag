"""Explicit report attachment outside the frozen financial/semantic release gate."""


class FinOpsApplication:
    def __init__(self, operator, powerbi):
        self.operator = operator
        self.powerbi = powerbi

    def ask(self, question, selection, *, include_report=False):
        trace = self.operator.run(question, selection)
        result = trace["result"]
        response = {"result": result, "trace": trace}
        if (include_report and result.get("status") == "released"
                and result.get("behavior") == "answer"):
            response["powerbi"] = self.powerbi.report()
        return response


def live_operator(root):
    """Compose the same runtime and model ports used by the final candidate."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from openai import OpenAI
    from operator_runtime.query_catalog import LocalCatalog
    from operator_runtime.analytical_engine import AnalyticalEngine
    from operator_runtime.geo_candidate import Retriever
    from operator_runtime.retriever_title import TitleRetriever
    from operator_runtime.finops_operator_v3 import FinOpsOperatorV3
    from operator_runtime.query_understanding_cascade import run_cascade, PRIMARY, JUDGE
    # Reuse the established model-loading and response-port helpers, not benchmark execution.
    from evaluations.retrieval_experiment import load_retrieval_engines
    from evaluations.response_gate_pilot import port
    enc, rerank = load_retrieval_engines()
    client = OpenAI(max_retries=0, timeout=60)
    return FinOpsOperatorV3(
        catalog=LocalCatalog(root / "data"), engine=AnalyticalEngine(root / "data"),
        retriever=TitleRetriever(Retriever(enc, rerank)),
        understanding_runner=lambda q,p,c,cap: run_cascade(q,p,c,cap,client),
        response_ports=lambda: (port(client, PRIMARY), port(client, JUDGE)))
