# Mithridatium System Design

**Version:** 1.0  
**Date:** December 2026  
**Author(s):** Addison Thurston  
**Commit:** 0bbdb97 (release 0.2.0)  
<small>This is a living document, so whoever changes an entry point, execution path, or agent routing should update these diagrams in the same pull request.</small>
 
These diagrams show how Mithridatium fits together. I wrote them in Mermaid so GitHub renders them and future teams can edit them alongside the code. For the security side of the same system, see the [threat model](https://github.com/oss-slu/mithridatium/blob/main/docs/security/threat-model.md).
 
 
## 1. Component architecture (current state)
 
```mermaid
flowchart TB
    classDef entry fill:#e8f1fb,stroke:#1d4f91,color:#111
    classDef agent fill:#efe8fb,stroke:#5b3a99,color:#111
    classDef path fill:#fff4d6,stroke:#9a6700,color:#111
    classDef debt fill:#fde2e1,stroke:#b42318,color:#111
    classDef core fill:#eef2ee,stroke:#3b6e3b,color:#111
    classDef ext fill:#f4f4f4,stroke:#666,color:#111
 
    subgraph ENTRY["Entry points"]
        CLI["mithridatium CLI<br/>audit · detect · repair · agent · ui · defenses"]:::entry
        ST["Streamlit app.py<br/>local and hosted HF Space"]:::entry
        GR["Gradio UI<br/>gradio_app.py"]:::entry
        EXT["Any MCP client"]:::entry
    end
 
    subgraph AGENTS["Agent layer · mithridatium/mcp"]
        SUP["supervisor_agent"]:::agent
        SPEC["audit_agent · detect_agent<br/>repair_agent"]:::agent
        MEM[("memory/memory.json<br/>semantic + episodic")]:::agent
        SRV["mithridatium-mcp<br/>FastMCP 3.x · 11 run_* tools"]:::agent
    end
 
    subgraph PATHS["Execution paths (three today)"]
        P1["cli.py audit / detect / repair<br/>source of truth"]:::path
        P2["service.py run_detection<br/>legacy, Gradio only"]:::debt
        P3["app.py inline dispatch<br/>Streamlit only"]:::debt
    end
 
    subgraph CORE["Core library · mithridatium/"]
        LD["loader.py<br/>local ResNet checkpoints"]:::core
        LHF["loader_hf.py<br/>HF AutoModel wrapper"]:::core
        UT["utils.py<br/>dataset configs, dataloaders"]:::core
        DEF["defenses/<br/>MMBD · STRIP · AEVA · FreeEagle"]:::core
        DET["detect/<br/>SCALE-UP · TED · TED++ · IBD-PSC"]:::core
        REP["repair/<br/>CLP · LMR · ANP"]:::core
        RPT["report.py<br/>+ schemas/report_schema.json"]:::core
    end
 
    subgraph EXTERNAL["External"]
        HF[("Hugging Face Hub")]:::ext
        LLM[("LLM provider")]:::ext
        DS[("CIFAR-10")]:::ext
        FS[("reports/ · models/")]:::ext
    end
 
    CLI --> P1
    CLI -- "agent" --> SUP
    CLI -- "ui" --> GR
    GR --> P2
    ST --> P3
    SUP -- "audit / detect / repair tools" --> SPEC
    SUP <--> MEM
    SPEC -. "read only" .-> MEM
    SPEC -- "stdio session" --> SRV
    EXT --> SRV
    SRV --> P1
    SUP & SPEC -.-> LLM
    P1 & P2 & P3 --> CORE
    LHF --> HF
    UT --> DS
    RPT --> FS
    REP --> FS
```
 
*Figure 1. Every entry point reaches the same core library, but through three different execution paths. The red boxes are the paths that duplicate `cli.py`.*
 
## 2. Request flow: "Check a model and repair it if it is poisoned"
 
```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as mithridatium agent
    participant S as supervisor_agent
    participant M as memory.json
    participant A as audit_agent
    participant D as detect_agent
    participant R as repair_agent
    participant X as mithridatium-mcp
    participant K as cli.audit / detect / repair
    participant F as reports/ and models/
 
    U->>C: "Check models/x.pth and repair it if it's poisoned"
    C->>S: prompt, chat model name
    S->>M: recall_context(prompt, agent="supervisor")
    M-->>S: <memories> block
    S->>A: audit("Audit models/x.pth")
    A->>X: start server, run_mmbd(model=models/x.pth)
    X->>K: audit(..., force=True)
    K->>F: write reports/x_mmbd.json
    X-->>A: {report_path, report}
    A-->>S: verdict summary + paths
    S->>D: detect("Run detection on models/x.pth")
    D->>X: start server, run_scaleup(model=models/x.pth)
    X->>K: detect(...)
    K->>F: write reports/x_scaleup.json
    X-->>D: {report_path, report}
    D-->>S: verdict summary + paths
    alt at least one audit or detect result flagged a backdoor
        S->>R: repair("Repair models/x.pth with CLP")
        R->>X: run_clp(model)
        X->>K: repair(...)
        K->>F: write repaired checkpoint + repair report
        X-->>R: {checkpoint, report_path, report}
        R-->>S: repaired checkpoint path
        S->>A: audit("Audit models/x_clp_repaired.pth")
        A->>X: run_mmbd(repaired checkpoint)
        X-->>A: follow-up report
        A-->>S: follow-up verdict
    else nothing flagged
        Note over S: says the model was not flagged and stops
    end
    S->>M: record run episode + one per specialist call
    S-->>C: final summary (verdicts, report paths)
    C-->>U: reply on stdout, progress on stderr, optional --report JSON
```
 
*Figure 2. Each specialist agent opens one MCP server session, and the tools (not the agents) write every report and checkpoint.*
 
## 3. Supervisor routing and the repair gate
 
```mermaid
flowchart TD
    classDef gate fill:#fde2e1,stroke:#b42318,color:#111
    classDef step fill:#e8f1fb,stroke:#1d4f91,color:#111
 
    START(["User prompt"]) --> RECALL["Recall memories into system prompt"]:::step
    RECALL --> Q{"What does the prompt ask for?"}
    Q -- "audit, or names MMBD / STRIP /<br/>AEVA / FreeEagle" --> AUD["audit agent<br/>MMBD if no defense named"]:::step
    Q -- "names SCALE-UP / TED /<br/>TED++ / IBD-PSC" --> DET["detect agent"]:::step
    Q -- "just 'check' or 'test'" --> AD["audit, then detect"]:::step
    Q -- "repair ... with a method" --> REP["repair agent"]:::step
    Q -- "check ... repair it if poisoned" --> AUD2["audit, then detect"]:::step
    AUD2 --> FLAG{"Any audit or detect<br/>result flagged?"}:::gate
    FLAG -- "no" --> STOP["Report 'not flagged' and stop"]:::step
    FLAG -- "yes" --> REP
    REP --> MISSING{"Specialist missing a value?<br/>e.g. LMR target class"}
    MISSING -- "yes" --> ASK["Pass the question back to the user"]:::step
    MISSING -- "no" --> REAUD["Audit the repaired checkpoint"]:::step
    AUD & DET & AD & REAUD & STOP & ASK --> SUM["Summarize verdicts and paths<br/>from tool results only"]:::step
    SUM --> REC["Record episodes in memory"]:::step
```
 
*Figure 3. Since repair writes a new checkpoint, the supervisor only reaches it when the prompt asks for repair. This rule lives in the system prompt, so the threat model treats it as a soft control.*
 
## 4. Intended architecture
 
```mermaid
---
config:
  layout: elk
---
flowchart TB
    classDef entry fill:#e8f1fb,stroke:#1d4f91,color:#111
    classDef new fill:#dcf3e3,stroke:#1a7f37,color:#111
    classDef core fill:#eef2ee,stroke:#3b6e3b,color:#111
 
    subgraph ENTRY["Thin entry points"]
        CLI["CLI"]:::entry
        ST["Streamlit"]:::entry
        GR["Gradio"]:::entry
        SRV["MCP server<br/>tools with bounded params"]:::entry
    end
 
    API["Core service API<br/>run_audit · run_detect · run_repair · run_suite"]:::new
 
    subgraph SHARED["Shared policy, applied once"]
        POL["Path policy<br/>allowed roots, extensions, output dirs"]:::new
        PROV["Provenance<br/>sha256 or HF commit, env metadata"]:::new
        VER["Verdict wording<br/>hedged, per-defense, agreement score"]:::new
    end
 
    subgraph CORE["Core library"]
        LOAD["loaders<br/>weights_only, HF revision pin"]:::core
        METH["defenses · detect · repair"]:::core
        RPT["report.py + schema"]:::core
    end
 
    CLI & ST & GR & SRV --> API
    API --> POL & PROV & VER
    API --> LOAD --> METH --> RPT
    PROV --> RPT
    VER --> RPT
```
 
*Figure 4. One core API replaces the three execution paths, so validation, provenance, and verdict wording only have to be written once.*
 
### Current vs. intended
 
| Area | Current | Intended |
| --- | --- | --- |
| Execution paths | `cli.py`, `service.py`, and `app.py` each dispatch defenses | One core service API |
| Input validation | Only Streamlit validates typed paths | One path policy for every entry point, including MCP tools |
| Report provenance | Reports store `model_path` only | Reports store a sha256 or Hugging Face commit |
| Verdict wording | "likely clean" in the core, "Not backdoored" in Gradio | The same hedged wording everywhere |
 
## Appendix: Code map

```mermaid
flowchart TD
    classDef audit fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef detect fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef repair fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef agent fill:#ffe4e6,stroke:#e11d48,color:#881337
    classDef shared fill:#e0e7ff,stroke:#4f46e5,color:#312e81

    subgraph AUDIT["Model auditing · defenses/"]
        MMBD["MMBD<br/>mmbd.py"]:::audit
        STRIP["STRIP<br/>strip.py"]:::audit
        AEVA["AEVA<br/>aeva.py"]:::audit
        FE["FreeEagle<br/>freeeagle.py"]:::audit
    end

    subgraph DETECT["Input detection · detect/"]
        SCALEUP["SCALE-UP<br/>scaleup.py"]:::detect
        TED["TED<br/>ted.py"]:::detect
        TEDPP["TED++<br/>tedpp.py"]:::detect
        IBD["IBD-PSC<br/>ibdpsc.py"]:::detect
    end

    subgraph REPAIR["Model repair · repair/"]
        ANP["ANP<br/>anp.py"]:::repair
        CLP["CLP<br/>clp.py"]:::repair
        LMR["LMR<br/>lmr.py"]:::repair
    end

    subgraph AGENTS["Agent workflow · mcp/"]
        SUP["Supervisor agent<br/>supervisor_agent.py"]:::agent
        AA["Audit agent<br/>audit_agent.py"]:::agent
        DA["Detect agent<br/>detect_agent.py"]:::agent
        RA["Repair agent<br/>repair_agent.py"]:::agent
        SRV["MCP server<br/>__init__.py · *_mcp.py"]:::agent
        MEM[("Agent memory<br/>memory.py")]:::agent
        LLM["Chat model<br/>llm.py"]:::agent
        PROG["Progress updates<br/>progress.py"]:::agent
    end

    subgraph SHARED["Shared runtime"]
        CLI["Command line<br/>cli.py"]:::shared
        LOAD["Model loader<br/>loader.py"]:::shared
        HFL["HF loader<br/>loader_hf.py"]:::shared
        DATA["Dataset pipeline<br/>utils.py"]:::shared
        RPT["Report builder<br/>report.py"]:::shared
        DEMO["Streamlit demo<br/>app.py"]:::shared
    end

    USER(("User"))
    MODEL["Pretrained model"]:::shared

    USER -->|"runs commands"| CLI
    USER -->|"provides model"| MODEL
    MODEL -->|"loads weights"| LOAD
    CLI -->|"loads model"| LOAD
    LOAD -->|"delegates HF models"| HFL
    CLI -->|"builds data"| DATA
    CLI -->|"runs defense"| AUDIT
    CLI -->|"runs detector"| DETECT
    CLI -->|"runs repair"| REPAIR
    CLI -->|"writes report"| RPT
    DEMO -->|"loads model"| LOAD
    DEMO -->|"runs defense"| AUDIT
    DEMO -->|"uses reports"| RPT
    CLI -->|"starts agent"| SUP
    SUP -->|"delegates"| AA & DA & RA
    AA & DA & RA -->|"calls run_* tools"| SRV
    SRV -->|"calls audit / detect / repair"| CLI
    AA & DA & RA -->|"recall context"| MEM
    AA & DA & RA -->|"select model"| LLM
    AA & DA & RA -->|"report progress"| PROG
```

*Figure 5. Where the main pieces of Figure 1 live in the code, one node per file. Adapted from the architecture diagram [SourceTour](https://sourcetour.vercel.app/oss-slu/mithridatium) generated for this repository at commit `0bbdb97`. SourceTour builds its diagrams with AI, so I checked the edges against the code and made three changes. I added the MCP server, since the agents only run defenses through it. I removed the "reuses audit" edges from the detect and repair agents, because they only import the shared `mithridatium_tools` helper from `audit_agent.py` and never call the audit agent. I also grouped the per-method edges into one edge per folder. SourceTour's interactive version links each node to its source file.*
