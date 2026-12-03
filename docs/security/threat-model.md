# Mithridatium Threat Model

**Version:** 1.1  
**Date:** December 2026  
**Author(s):** Addison Thurston  
**Commit:** 0bbdb97 (release 0.2.0)  
<small>This is a living document, so whoever adds a new entry point, agent tool, or model provider should update it in the same pull request.</small>

## 1. Executive Summary

Mithridatium's purpose is to flag whether or not a pretrained model is safe to use. As such, its most important security property is that its verdicts can be trusted. In other words, one of the worst outcomes is if someone reading "likely clean" deploys a backdoored model, then points the blame to us. After mapping our attack surface, I came up with four categories of threats that need attention first, including false "clean" verdicts (T01), unpinned Hugging Face revisions (T02), contributions that quietly weaken detection (T03), and prompt injection against our new agents (T04). Even so, the project already has some good protections, such as the loader refusing to run code from any model checkpoints by loading weights with `weights_only=True`, CI downloading its test model by commit hash, the supervisor agent only repairing when asked, and our new PyPI release workflow publishing through Trusted Publishing instead of a stored API token. Most of the fixes I'm proposing are small, and many of them are straightforward enough to be good first issues.

## 2. Product Context

Mithridatium is a Python package and CLI that runs backdoor detection and repair methods on image classifiers. A user points it at a local PyTorch checkpoint or a Hugging Face model, picks a method (MMBD, STRIP, AEVA, and FreeEagle for audits, four detection methods, or three repair methods), and receives a JSON report. This semester we also added an MCP server with a supervisor agent that routes plain-English requests to audit, detect, and repair agents, and those agents remember past runs. There are also two UIs, a Streamlit app (also hosted as a public Hugging Face Space) and a Gradio app.

Our users are mostly researchers and students evaluating backdoor defenses, along with ML engineers vetting third-party models. We help inform a decision about whether a model gets used by providing research based markers of any indication of a backdoor. Beyond that, we also need to protect the user's machine (since it opens files that may be malicious on purpose), the user's LLM API key if they use the agent module, the repaired checkpoints it writes, and the integrity of the package that everyone installs. As of PR #216, every merge to `main` that bumps the version is automatically published to PyPI (0.2.0 was released this way), so what we merge reaches users without them ever looking at the repository.

## 3. Attack Surface Analysis

Figure 1 shows how data moves through Mithridatium and where it crosses trust boundaries.

```mermaid
---
config:
  layout: elk
---
flowchart TB
    classDef untrusted fill:#fde2e1,stroke:#b42318,color:#111
    classDef local fill:#e8f1fb,stroke:#1d4f91,color:#111
    classDef third fill:#fff4d6,stroke:#9a6700,color:#111
    classDef store fill:#eef2ee,stroke:#3b6e3b,color:#111
 
    subgraph B1["Untrusted model and data sources"]
        direction LR
        CK[/"Third-party checkpoint<br/>.pt / .pth"/]:::untrusted
        HF[("Hugging Face Hub")]:::untrusted
        DS[("CIFAR-10 mirror")]:::untrusted
    end
 
    subgraph B2["User machine or cluster node"]
        U(("User")):::local
        CLI["CLI<br/>audit, detect, repair"]:::local
        AG["Supervisor and<br/>specialist agents"]:::local
        GR["Gradio UI"]:::local
        ST["Streamlit app.py"]:::local
        MCP["mithridatium-mcp<br/>11 run_* tools"]:::local
        CORE["Loaders, defenses,<br/>detect, repair, report"]:::local
        OUT[("reports/, models/")]:::store
        MEMF[("memory.json, .env")]:::store
    end
 
    subgraph B3["Third-party AI services"]
        LLM[("LLM provider")]:::third
        EMB[("Embedding provider<br/>optional")]:::third
    end
 
    subgraph B4["Public internet"]
        V(("Remote visitor")):::untrusted
        SP["Hosted HF Space"]:::third
    end
 
    subgraph B5["GitHub and CI"]
        direction LR
        PR["External PR"]:::untrusted
        CI["GitHub Actions"]:::third
        REPO[("main branch")]:::store
        PYPI[("PyPI package<br/>publish.yml")]:::third
    end
 
    U -- "flags, paths" --> CLI
    U -- "prompt" --> AG
    U --> ST
    AG -- "prompt, tool results, memories" --> LLM
    LLM -- "tool calls, arguments" --> AG
    AG -- "run_* over stdio" --> MCP
    AG <-- "recall, record" --> MEMF
    MEMF -. "cloud embeddings only" .-> EMB
    CLI --> CORE
    MCP --> CORE
    GR -- "free-text paths" --> CORE
    ST --> CORE
    CK -- "weights" --> CORE
    HF -- "from_pretrained, no revision" --> CORE
    DS -- "reference images" --> CORE
    CORE -- "reports, repaired checkpoints" --> OUT
    V -- "uploads" --> SP
    V -. "--share URL" .-> GR
    PR -- "code change" --> CI
    CI -- "merge" --> REPO
    REPO -- "version bump publishes" --> PYPI
    PYPI -- "pip install" --> CORE
```
 
*Figure 1. Data flow diagram. Each outlined box is a trust boundary.*
 
The entry points that matter most are the CLI, the `mithridatium agent` command (where the LLM chooses which tools to call and with what arguments), the `mithridatium-mcp` server (whose tools accept any model path, and whose repair tools also accept an output path and `force=True`), the two UIs, and pull requests. The Streamlit app validates typed paths against traversal, but the Gradio app does not, and the CLI offers `--share` and `--host 0.0.0.0` flags that expose it beyond the local machine.

## 4. Threat Catalog

Impact and likelihood are rated **L**ow, **M**edium, or **H**igh.

| ID | Threat | Affected | Impact | Likelihood | Priority |
| --- | --- | --- | --- | --- | --- |
| T01 | Evasive backdoor or uncalibrated threshold produces a false "clean" verdict | Defenses, UIs, all users | H | M | **High** |
| T02 | A Hugging Face model gets new (possibly backdoored) weights after it was audited under the same name, and the "clean" report still appears to cover it because it doesn't record which version was checked | `loader_hf.py`, reports | H | M | **High** |
| T03 | Merged PR weakens a threshold, verdict rule, or loader safety check | Repo, all users | H | M | **High** |
| T04 | Prompt injection makes an agent write checkpoints to an attacker-chosen path or audit unintended files | Agents, MCP tools | M | M | **High** |
| T05 | Unsafe deserialization comes back (a `torch.load` without `weights_only`, or an old torch) | Loaders, scripts | H | L | Medium |
| T06 | Reports are not tied to the file that was audited (no hash) and can be edited | Reports, Streamlit | M | M | Medium |
| T07 | Injected text is saved to agent memory and recalled in later runs | `memory.py` | M | M | Medium |
| T08 | Exposed Gradio UI lets a remote user load any path and write report files anywhere | `gradio_app.py` | H | L | Medium |
| T09 | Compromised dependency, CI action, or release pipeline; most dependencies, including `torch`, are unpinned | `pyproject.toml`, workflows, PyPI | H | L | Medium |
| T10 | No private way to report vulnerabilities | Repo | M | M | Medium |
| T11 | Public demo exhausted by uploads or expensive defenses; temp uploads are never deleted | HF Space | L | H | Medium |
| T12 | Prompts, paths, verdicts, memory text, or API keys leak to providers, logs, or a shared cluster | Agents, `.env`, filesystem | M | L | Low |

**T01: False "clean" verdict.** Verdict thresholds are either research defaults or were tuned on a single clean/poisoned ResNet-18 pair, and the defense docs themselves describe the verdicts as uncalibrated, and the Gradio UI overstates them by showing 'Not backdoored. Even so, this can only be mitigated to an extent, and is why we have so many methods (though this only helps so long as users run more than one).
 
**T02: Unpinned Hugging Face revision.** `loader_hf.py` calls `from_pretrained(model_id)` without a `revision`, and the report only stores `model_path`, so a report still looks valid after the repo's weights change.
 
**T03: Weakening contribution.** A one-line threshold change can lower detection rates and still pass every test, and we have no CODEOWNERS file or clean-checkpoint regression test to catch it. This matters more after Hacktoberfest brought 9+ PRs from at least 6 outside contributors, and now that a version bump ships straight to PyPI.
 
**T04: Prompt injection against agents.** Any attacker-controlled string the LLM sees, like a crafted file name, can steer its tool calls, and the repair tools accept any `out` path plus `force=True`. The "only repair when asked" rule lives in the system prompt, which is the exact thing injection targets.

## 5. Risk Prioritization

T01 through T04 need attention at the start of next iteration (Spring 2027). Those either undermine the product's core promise, or they will grow as the agent features grow, which is the direction the project is heading. T05 through T11 can be taken care of later or by external contributors, since most of them are small, well-scoped fixes with medium priority. Finally, T12 is low priority right now, but it should be revisited if the deployment context changes, for example if the hosted Space moves to an organization account or the project ships a server mode.

## 6. Mitigation Strategy

| Threat | Mitigation | Owner |
| --- | --- | --- |
| T01 | Use hedged wording everywhere ("no backdoor detected by STRIP" instead of "Not backdoored") and add a limitations note to reports | Good first issue |
| T01 | Add a multi-defense audit that reports agreement, and calibrate thresholds on known clean and poisoned benchmark pairs | Internal team |
| T02 | Add `--hf-revision`, and record the resolved commit (or a local file's sha256) in every report | Internal team |
| T03 | Add CODEOWNERS for `defenses/`, `detect/`, `repair/`, the loaders, `mcp/`, and workflows; add a clean and poisoned regression test | Tech lead, internal team |
| T04 | Apply one path policy to every MCP tool (inputs and repair outputs must stay under `models/`), and drop `force` from the agent-facing repair tools | Internal team |
| T05–T12 | Add a test that fails on `torch.load` without `weights_only`, add `SECURITY.md` and private vulnerability reporting, reuse Streamlit's path validation in Gradio, add Dependabot and `pip-audit`, clean up temp uploads on the Space, and store structured memory fields instead of free text | Mostly good first issues |

These fixes have trade-offs. Hedged verdicts are less satisfying in a demo, and path allowlists will break workflows that point at scratch storage on a cluster. However, I think both are worth it, since over-trust is our main risk, and an environment variable for extra allowed paths keeps that flexibility without letting the LLM choose arbitrary ones.

**Open-source considerations.** Because our thresholds are public, an attacker can tune a backdoor against them. Hiding the code is not the answer, though; calibration and running several defenses are. On the other hand, our contribution model is a real risk, since events like Hacktoberfest compress a lot of review into a short time. CODEOWNERS and a detection regression test would let us keep saying yes to outside contributors safely. Continuity also matters, because the hosted demo lives on a contributor's personal account, and these fixes only last if the next team owns the accounts and knows this document exists.

## 7. Open Questions

First, I'm not certain I want branch protection on main to an extent since as tech lead, I sometimes need to be able to merge my own code (since it isn't any of the other internal developers' responsibility). Second, I don't yet know what verdict wording our client, Dr. Tourani, considers accurate enough for research use. Third, I'm not sure how far adaptive attack testing should go, since a full evaluation is a research project of its own, and a small set of known adaptive checkpoints may be enough for regression tests.