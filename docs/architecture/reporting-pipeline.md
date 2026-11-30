# Reporting Pipeline

Reports are generated in `mithridatium/report.py` and validated against `mithridatium/schemas/report_schema.json`.

## Report Flow

```mermaid
flowchart TD
    A[Defense returns results dict] --> B[build_report]
    B --> C[to_json_safe]
    C --> D[validate_report_data]
    D --> E{--out value}
    E -->|file path| F[Write JSON file]
    E -->|-| G[Print JSON to stdout]
    F --> H[Print compact summary]
    G --> H
```

## Top-Level Report Fields

| Field | Meaning |
| --- | --- |
| `mithridatium_version` | Package version from installed metadata or fallback |
| `timestamp_utc` | UTC report creation time |
| `model_path` | Local checkpoint path or Hugging Face model ID |
| `defense` | Selected defense |
| `dataset` | Dataset name passed to the CLI |
| `results` | Defense-specific output |

## Defense Results

Each defense returns its own result payload. Common fields include:

- `defense`
- `dataset`
- `verdict`
- `thresholds`
- `parameters`

The CLI default path is `reports/report.json`, or whatever `--out` is set to. MCP tools do not use that default. They write `reports/<checkpoint-stem>_<defense>.json` relative to the server's working directory and overwrite an existing file of the same name. See [MCP server and agents](mcp.md).

## Agent Run Summary

`mithridatium agent ... --report <path>` records the run as a whole: what the user asked, the agent used, the chat model, the steps that ran (each specialist, the request sent, and returned report and checkpoint paths), and the agent's final message.

The summary is built from the tool calls and tool results in the message history rather than parsed from the model's final message. See [MCP server and audit agent](mcp.md).

See the defense docs for defense-specific fields:

- [FreeEagle](../defenses/freeeagle.md)
- [STRIP](../defenses/strip.md)
- [MMBD](../defenses/mmbd.md)
- [AEVA](../defenses/aeva.md)

## Contributor Notes

- Keep report fields JSON-serializable. `to_json_safe()` converts NumPy arrays and NumPy scalar types.
- If a defense adds new required output fields, update `mithridatium/schemas/report_schema.json` and tests.
- `render_summary()` currently has explicit summaries for MMBD, STRIP, and FreeEagle, with fallback behavior for other outputs.
