# Product Strategy

**Project:** Mithridatium ([oss-slu/mithridatium](https://github.com/oss-slu/mithridatium))  
**Team:** Mithridatium, Open Source with SLU  
**Version:** 1.1  
**Last Updated:** December 7, 2026

*Disclaimer: This document was drafted with help from an AI assistant (Claude), then reviewed and revised by me for this final version.*

## Executive Summary

Mithridatium is Open Source with SLU's toolkit for checking image models for backdoors and repairing them if needed. Backdoored models behave normally until they encounter a certain trigger, which is a huge problem given the fact that so many people are downloading and using models trained by others. Tools that exist other than Mithridatium either only scan a model file for malicious executable code, or are simply research playgrounds for testing defenses, without the capability to reliably test models in a real image classification pipeline.

Our users include researchers comparing backdoor defenses (including our client's lab) and ML engineers who deploy pretrained models. This semester we went from four audit methods to eleven methods across audit, detect, and repair. It's nice we have so many methods, but what matters most is whether those verdicts can be trusted, and our thresholds still need to be calibrated. As such, Spring 2027 focuses on calibrating the methods we have and fitting the CLI into real pipelines, so it can audit a model before deployment and check inputs at inference time, rather than adding more methods, while also getting the agentic system working end to end with a web interface.

## Problem Statement

Teams increasingly build image classifiers on pretrained weights they didn't train. A backdoored model passes normal accuracy checks, so these teams have no practical way to know whether a model is safe before deployment, or whether an input is setting off a backdoor once it's running. The defenses that can catch backdoors exist in research papers, but each lives in its own repository with its own assumptions, and none are built to run as a pipeline step.

## Product Vision

### Vision Statement

In one to two semesters, Mithridatium plugs into an existing image classification pipeline and uses the signals it already produces to catch backdoors, both before deployment (`mithridatium audit`) and at inference time (`mithridatium detect`).

### Mission

Our mission is to enable anyone using a pretrained image classifier to check whether it was backdoored, especially if they aren't an expert in the subject matter.

### Success Criteria

- Every audit and detect method has documented detection and false-positive rates against every backdoor attack in the repository.
- A team can add Mithridatium to their CI/CD pipeline to fail the build when a model is flagged, using their own data.
- A team can run detection on incoming inputs at inference time to flag potentially poisoned inputs.

## User Research and Needs

### Target Users

**Primary:** Researchers and students comparing backdoor defenses, including Dr. Reza Tourani's lab, who want to run many methods through one interface without rewriting each paper's code.

**Secondary:** ML engineers deploying image classifiers trained by others, who care less about how each method works and more about whether the model is safe.

### User Needs and Pain Points

1. **Defense code is scattered:** Almost every method came from its own paper repository, so without one tool, users stitch everything together themselves.
2. **Each method needs different things:** Some only need predictions, while others need weights or clean images, so users can't easily tell what they can run.
3. **Research tools don't fit real workflows:** Most backdoor tools are built for experiments, not for a pipeline step that passes or fails a model.
4. **Verdicts can be overstated:** Our methods can only say no backdoor was detected for the attacks they were tested against, yet "Not backdoored" reads as a guarantee.

### User Personas

**The Defense Researcher** is a student or researcher in ML security who wants to compare defenses on the same models but is frustrated by every paper's code having its own setup. Mithridatium helps by putting eleven methods behind one CLI with one report format.

**The ML Engineer** is building a system on a pretrained model and needs to know it's safe before deployment and whether an input looks like a trigger at runtime, but existing tools don't fit into a pipeline. Mithridatium helps with an audit that can fail a build (`--fail-on-backdoor`) and methods that check individual inputs.

### Research Methods

Most of our evidence comes from regular contact with our client rather than one round of research up front.

- **Weekly client meetings:** I met with Dr. Tourani every week, and those discussions shaped our technical approach and roadmap. He guided us to decide what type of methods we added this semester (repair & detect), and to understand how those should be deployed in a real image detection pipeline down the line.
- **Method research:** We compared 14 detection and repair methods by data needs, license, and effort (`docs/research/`).
- **Competitive analysis:** I reviewed the documentation of the tools below.
- **Using the tool ourselves and Hacktoberfest:** Running every method on our own clean and poisoned models, and watching outside contributors work in the repository.
- **User conversations:** We haven't interviewed users outside our client and team yet, so the ML Engineer persona is still an assumption the next team should test first.

### Stakeholder Alignment

Our client wants a research-grade tool his lab can build on, contributors need well-scoped issues and fast reviews, the program needs a project that survives handoff, and the technical vision is a CLI. Calibration, documentation, and a single code path serve all four. For Spring 2027, I chose calibration in addition to making the tool usable in an actual image classification pipeline/scientific workflow, which Dr. Tourani agrees with. He also asked that we get the agentic system working end to end with a web interface by May 2027.

### Opportunity Solution Tree

```mermaid
flowchart TD
    O["Outcome: teams can trust a pretrained image model before and during deployment"]
    O --> P1["Users can't tell which defenses they can run"]
    O --> P2["Verdicts can't be trusted or compared"]
    O --> P3["Research tools don't fit into pipelines"]
    O --> P4["A flagged model is a dead end"]
    P1 --> S1["One CLI and report format (built)"]
    P1 --> S2["Agents that pick a method (built)"]
    P2 --> S3["More attacks and calibration (Spring 2027)"]
    P2 --> S4["Multi-method audit and hedged verdicts (Spring 2027)"]
    P3 --> S5["--fail-on-backdoor (built)"]
    P3 --> S6["Pipeline data, CI step, inference hook (Spring 2027)"]
    P4 --> S7["Repair: CLP, LMR, ANP (built)"]
```

*Figure 1. Opportunity Solution Tree, built from client meetings, our own use, and our threat model.*

### Experiments and What We Learned

1. **Pick methods by what users have (worked):** We implemented SCALE-UP first because it only needs predicted labels, and CLP because it only needs weights. Both run on local and Hugging Face models, and this rule now guides every new method.
2. **Route agents through the CLI (mostly worked):** Agent results always match CLI results. However, after the 0.2.0 PyPI release, we found the agent looked for files inside the virtual environment (#217), which never happened from source. Lesson: test releases the way users install them.
3. **Web UIs lower the barrier (didn't work):** The previous team's Streamlit app, hosted demo, and Gradio UI drifted from the CLI without an owner (Gradio says "Not backdoored" and skips path validation), so we marked them unsupported in 0.2.1. Though our focus was entirely on the CLI this semester, we still learned things. Lesson: every interface needs an owner.
4. **Thresholds from one model pair (inconclusive):** Some thresholds were tuned on a single ResNet-18 pair, so we can't say how they generalize, which is why calibration leads the roadmap.
5. **Well-scoped issues bring contributors (partly worked):** All 7 good first issues were closed during Hacktoberfest, but no ML-heavy issue got a pull request (see the Community Strategy).

## Market and Competitive Analysis

### Existing Solutions

1. **BackdoorBox:** A large toolbox with many attacks and defenses (we use it as the reference for IBD-PSC), but it's a playground for experiments rather than a tool for testing real external models, and its GPL-2.0 license limits reuse. Mithridatium is built to run against a finished model in a real pipeline.
2. **BackdoorBench and TrojanZoo:** Thorough, widely cited benchmarks, but built for models you train yourself (and BackdoorBench is CC BY-NC 4.0). We audit models someone else trained and can use their benchmarks to check our results.
3. **Model file scanners (ModelScan, picklescan, Hugging Face's scanning):** Easy and widely used, but they only check for malicious code, so a backdoor trained into the weights passes through. The two kinds of tools complement each other.
4. **IBM Adversarial Robustness Toolbox:** A mature library, but its poisoning detectors require the training data, which someone downloading a model usually doesn't have.

### Market Opportunity

Model hubs have already accepted that uploaded models need scanning (Hugging Face partnered with Protect AI and JFrog to scan for malicious code), but nothing in those workflows checks whether a model's behavior was tampered with, which is exactly the gap we fill.

## Product Positioning

### Value Proposition

For users of pretrained image classifiers who need to know whether one hides a backdoor, Mithridatium is an open-source backdoor auditing tool that checks a model before deployment and its inputs at inference time. Unlike research playgrounds like BackdoorBox or file scanners like ModelScan, it checks how the model actually behaves and is built to run as a pipeline step.

### Key Features and Benefits

1. **Audit (MMBD, STRIP, AEVA, FreeEagle):** Checks a whole model before deployment, and `--fail-on-backdoor` can fail a build.
2. **Detect (SCALE-UP, TED, TED++, IBD-PSC):** Checks individual inputs, the base for inference-time detection.
3. **Repair (CLP, LMR, ANP):** Tries to remove a backdoor, so a flagged model isn't automatically thrown out.
4. **One report format:** Every method writes the same schema-validated JSON, so results can be compared and read by other tools.
5. **Agents and MCP server:** Lets users ask for a check in plain English, and lets other agent tools call Mithridatium.

## Product Roadmap

### Current Release (0.2.1, Fall 2026)

**Theme:** Breadth

**Key Features:**

- Detect and repair commands (7 new methods, 11 total): Released
- Agents with an MCP server: Released (known PyPI path issue, #217)
- Automated PyPI releases: Released
- Threat model, system design, and strategy docs: Released
- Web UIs and hosted demo: Marked unsupported

### Next Release (Spring 2027)

**Theme:** Trust and pipeline integration

**Planned Features:**

- A broader set of backdoor attacks (for example, blended, WaNet, and clean-label) beyond our current patch, invisible, semantic, and input-aware attacks, to see which attacks each defense catches and where gaps are
- Calibrated thresholds with published detection and false-positive rates
- A multi-method audit that reports agreement
- Hugging Face revision or file hash in every report, and hedged verdict wording
- Accepting a pipeline's own data and signals instead of only built-in datasets
- A ready-made CI/CD step and an inference-time detection hook
- The full agentic system working end to end, with one web interface built on the CLI

Trust comes first on purpose, since a pipeline step built on uncalibrated thresholds would block good models or pass bad ones. The trade-off is that pipeline integration may slip if calibration takes longer, and I would rather ship trustworthy verdicts late than untrustworthy ones on time.

### Future (Beyond Current Iteration)

**Theme:** Filling the gaps

**Ideas for exploration:**

- New defenses for any gaps the broader set of attacks reveals

### Not on Roadmap (and why)

- **Non-image models:** Our methods and expertise are all in image classification.
- **Training-time defenses:** Our users usually don't have the training data.
- **File scanning:** ModelScan and Hugging Face already do this well.
- **Reviving the old web UIs:** We will build one new interface on the CLI instead, so it can't drift again.
- **More defenses before calibration:** We can't measure what a new method adds until then.

## Technical Approach

### Architecture Overview

Mithridatium is a Python package built on PyTorch, and its Typer CLI is the source of truth for every method. Agents call MCP tools that call the same CLI functions a person would, and every result is validated against one JSON schema. For users, a result means the same thing however it was requested, and for future teams, there is one place to fix a method. Diagrams are in [`docs/architecture/system-design.md`](https://github.com/oss-slu/mithridatium/blob/main/docs/architecture/system-design.md).

### Technical Constraints

- Local checkpoints are limited to ResNet-18 and ResNet-34, and Hugging Face support covers image classifiers only.
- Only built-in datasets are supported, so pipeline integration depends on accepting users' own data.
- Several methods need white-box access or clean images, and AEVA and FreeEagle are slow without a GPU.
- Most reference implementations have no license, so each new method's license has to be checked first.

### Technical Risks

1. **False "clean" verdicts:** Mitigated by the broader attack set and calibration.
2. **Execution paths drifting apart:** Mitigated by moving all three behind one core API.
3. **Prompt injection against the agents:** Mitigated by one path policy for every MCP tool.

The full list is in our [threat model](https://github.com/oss-slu/mithridatium/blob/main/docs/security/threat-model.md).

## Go-to-Market and Adoption

### Launch Plan

Users install from PyPI (`pip install mithridatium`, with `[hf]` and `[agent]` extras). Every release gets release notes and a LinkedIn post, and once calibration is done, we will share published detection rates with research groups, since those results are what make us credible to researchers.

### User Onboarding

New users start from the README's install section and quickstart, then the docs index, glossary, and per-method docs. We point users to the CLI rather than the unsupported web UIs.

### Success Metrics

By the end of Spring 2027:

- Methods with published detection and false-positive rates: 11 of 11 (currently 0)
- Backdoor attack types in the repository: ~8-10 (currently 4)
- Teams or labs running Mithridatium in a pipeline: at least 1 (currently 0)
- PyPI releases per semester: at least 2 (currently 2)

## Risks and Mitigation

1. **User needs are still mostly assumptions**
   - Impact: High
   - Probability: Medium
   - Mitigation: The next team talks to at least three outside users in their first month.
2. **Spring 2027 tries to do too much**
   - Impact: Medium
   - Probability: Medium
   - Mitigation: Calibration comes first, and pipeline work can move a semester without breaking anything.
3. **Knowledge is lost at yearly handoff**
   - Impact: Medium
   - Probability: High
   - Mitigation: Keep this strategy and the handoff docs current in the repository.

## Open Questions

- Should we aim at researchers first or ML engineers, since the pipeline vision targets engineers?
- What pipeline signals should Mithridatium accept first, and in what format?
- How fast must inference-time detection be to be practical?
- Does the agent workflow belong in the core product or as a research direction for our client's lab?

## Appendix

### Research Data

[Method research](https://github.com/oss-slu/mithridatium/tree/main/docs/research), [threat model](https://github.com/oss-slu/mithridatium/blob/main/docs/security/threat-model.md), [system design](https://github.com/oss-slu/mithridatium/blob/main/docs/architecture/system-design.md), and [known issues](https://github.com/oss-slu/mithridatium/blob/main/docs/handoff/known-issues.md).

### Decision Log

- **Calibration before pipeline integration (Fall 2026):** A pipeline step is only as good as its verdicts.
- **Web UIs marked unsupported (Fall 2026):** They drifted from the CLI without an owner.
- **Pick methods by what users have (Fall 2026):** SCALE-UP and CLP came first.
- **Agents go through the CLI (Fall 2026):** Agents can't get different results than a person.

### Guidance for Future Teams

Before building something, ask:

1. Does it make verdicts more trustworthy or help Mithridatium fit a real pipeline? If not, it probably belongs on the Not on Roadmap list.
2. Does it work with only the model and, at most, a few clean images?
3. Is the reference implementation's license compatible?
4. Does it go through the CLI instead of reimplementing anything?
5. Who will own it after handoff?