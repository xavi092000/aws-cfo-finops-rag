# Power BI Connector V1

Application facade around FinOpsOperatorV3. No modification to frozen runtime
or benchmark datasets. Existing Power BI integration inspected in
agent_entree_finopsrag.py (GitHub default branch).

- `python -m finops_app check`: configuration presence and URL validation, no network.
- `python -m finops_app report`: return existing report URL, no network.
- `python -m finops_app history --live`: explicit OAuth client credentials
  and read-only latest refresh history. No refresh trigger, no Athena updates.
- `python -m finops_app ask --live --question "What was total product actual cost in weeks 3 and 4?" --selection-json <JSON> --include-report`:
  execute V3 and optionally attach the report link after an approved answer.
  This can incur LLM API charges. Does not access Power BI over the network.
  Example selection: {"mode":"weeks","weeks":[3,4],"number_of_weeks":2}.

Configuration: existing .env or environment variables POWERBI_REPORT_URL,
TENANT_ID, CLIENT_ID, CLIENT_SECRET, WORKSPACE_ID and DATASET_ID. Environment
takes precedence. No secrets are included. IDs must be UUIDs, report URL
must use https://app.powerbi.com. A link and refresh timestamp do not establish
that report filters or selected-period data correspond to the query.

Offline verification:
python -m unittest discover -s operator_tests -p "test_powerbi_connector.py" -v

The API transport and V3 facade were tested with mocks. Actual authentication,
permissions, report accessibility and the live composition on the Windows
repository have not been verified. The app is separate from the held-out
candidate, and no benchmark rerun is necessary for the connector.
The original scheduled refresh/Athena view publication remains separate:
neither is triggered by this connector.
