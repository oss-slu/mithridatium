# Product Strategy

**Project:** Mithridatium ([oss-slu/mithridatium](https://github.com/oss-slu/mithridatium))  
**Team:** Mithridatium, Open Source with SLU  
**Version:** 0.1 (draft)  
**Last Updated:** December 4, 2026

Disclaimer: This draft was written with help from an AI assistant (Claude), then reviewed and revised by me.

## Executive Summary

Mithridatium is Open Source with SLU's toolkit for checking image models for backdoors and repairing them if needed. Backdoored models behave normally until they encounter a certain trigger, which is a huge problem given the fact that so many people are downloading and using models trained by others. Tools that exist other than Mithridatium either only scan a model file for malicious executable code, or are simply research playgrounds for testing defenses, without the capability to reliably test models in a real image classification pipeline.

Our users include researchers comparing backdoor defenses (including our client's lab) and ML engineers who deploy pretrained models. Within a few months, our goal is to have Mithridatium be able to take research signals from a real image classification pipeline so it can not only audit a model before deployment, but also check whether any given input sets off a backdoor at inference time. Beyond this, our goal also includes making this product more robust with more research-based tools, so as to let fewer backdoors fall through the cracks. 

## Product Vision

### Vision Statement

In one to two semesters, our goal is to have Mithridatium plug into an existing image classification pipeline. There, it will use the signals that pipeline already produces to catch backdoors, both before a model is deployed (with mithridatium audit) and at inference time (with mithridatium detect).

### Mission

Our mission is to enable anyone using a pretrained image classifier to check whether it was backdoored, especially if they aren't an expert in the subject matter.

### Success Criteria

- Every audit and detect method has documented detection and false-positive rates against every backdoor attack in the repository.
- A team can add Mithridatium as a step in their CI/CD pipeline that fails the build when a model is flagged, using their own data instead of only our built-in datasets.
- A team can run detection on incoming inputs at inference time to flag any potentially poisoned inputs.

## User Research and Needs

### Target Users

**Primary:** Researchers and students comparing backdoor defenses, including Dr. Reza Tourani's lab. They want to run many methods through one interface and get results they can reproduce without needing to rewrite the defenses in the research of others.

**Secondary:** ML engineers deploying image classifiers trained by others. They likely care less about how each method works and more about the safety/integrity of the model.

### User Needs and Pain Points

1. **Defense code is scattered:** Almost every method we added came from its own paper repository, each with its own framework and assumptions. Without one tool, a user has to stitch all of this together themselves.
2. **Each method needs different things:** Some methods only need the model's predictions, while others need its weights or a small set of clean images. A user shouldn't have to read every paper just to figure out which methods they can run.
3. **Research tools don't fit into real workflows:** Most backdoor tools are built for experiments, so they don't work well as a pipeline step that has to pass or fail a model automatically.

### User Personas

**The Defense Researcher** is a student or researcher in ML security who wants to compare defenses on the same models without rewriting each paper's code. Mithridatium helps them by putting eleven (so far) methods behind one CLI that all write the same report format.

**The ML Engineer** is building a system that uses a pretrained model and needs to know it's safe before deployment, as well as whether an input looks like a trigger once it's running. Mithridatium helps them with an audit that can fail a build (`--fail-on-backdoor`) and with methods that check individual inputs during runtime.

So far, what we know about these users comes from our client, from using the tool ourselves, from our research on 14 detection and repair methods (`docs/research/`), and from Hacktoberfest. We haven't interviewed any users outside of that yet.

## Market and Competitive Analysis

1. **BackdoorBox:** BackdoorBox is a large Python toolbox with many attacks and defenses, and we even use it as the reference for IBD-PSC. However, it's mostly a playground for running experiments, not for testing a real external model in a real scientific workflow. Also, its GPL-2.0 license limits how its code can be reused. In comparison, Mithridatium is built to run against a finished model in a real CI/CD or image detection pipeline, with a universal report format and functionality useful in these pipelines.
2. **BackdoorBench and TrojanZoo:** Both are thorough and widely cited benchmarks, but they are built for evaluating defenses on models you train yourself (and BackdoorBench's CC BY-NC 4.0 license rules out commercial use). Mithridatium audits a model someone else trained, so rather than competing with them, we can use their benchmarks to check our own results.
3. **Model file scanners (ModelScan, picklescan, and Hugging Face's built-in scanning):** These are easy to run and already part of many workflows, but they only check whether a file hides malicious code. Thus, a backdoor that was trained into the weights passes right through them. Since Mithridatium checks how the model behaves, the two kinds of tools complement each other.
4. **IBM Adversarial Robustness Toolbox:** ART is a mature adversarial ML library, but all of its poisoning detectors require the training data, which someone downloading a model usually doesn't have.

Given that model hubs have already accepted that uploaded models need to be scanned (Hugging Face partnered with Protect AI and JFrog to scan for malicious code), I think the timing is right for Mithridatium. Even with that scanning in place, nothing in those workflows checks whether a model's behavior was tampered with, which is exactly the gap we fill.

## Product Positioning

### Value Proposition

For users who use pretrained image classifiers and need to know whether it hides a backdoor, Mithridatium is an open-source backdoor auditing tool that checks a model before deployment and its inputs at inference time. Unlike research playgrounds like BackdoorBox or file scanners like ModelScan, Mithridatium checks how the model actually behaves and is built to run as a step in a real pipeline.

### Key Features and Benefits

1. **Audit (MMBD, STRIP, AEVA, FreeEagle):** Checks a whole model before it's deployed, and the `--fail-on-backdoor` flag lets a pipeline fail the build automatically.
2. **Detect (SCALE-UP, TED, TED++, IBD-PSC):** Checks individual inputs, which is what inference-time detection for scientific workflows will be built on.
3. **Repair (CLP, LMR, ANP):** Tries to remove a backdoor and writes a new checkpoint, so a user has an option besides throwing out a flagged model.
4. **One report format:** Every method writes the same JSON report, validated against one schema, so results can be compared with each other and read by other tools.
5. **Agents and MCP server:** Lets a user ask for a check in plain English, and lets other agent tools call Mithridatium directly.

### Current Release (0.2.0, Fall 2026)
 
**Theme:** Breadth 

This semester we released the new detect and repair commands (7 new methods in total), agents with an MCP server, automated PyPI releases, and our threat model and system design docs.
 
### Next Release (Spring 2027)
 
**Theme:** Trust and pipeline integration
 
- **Add a broader set of backdoor attacks to the repository.** Right now, we mainly test against a BadNets-style patch trigger, along with an invisible trigger, a semantic trigger, and an input-aware attack. By adding more types of attacks (for example, blended, warping-based ones like WaNet, and clean-label attacks), we will see which attacks each defense actually catches and whether there are gaps that new defenses need to fill.
- Calibrate every method's thresholds against that set of attacks, and publish each method's detection and false-positive rates.
- Add a multi-method audit that reports whether the defenses agree with each other.
- Record the Hugging Face revision or file hash in every report, and use hedged verdict wording everywhere.
- Take in the data and research signals that an upstream pipeline already produces (its inputs, predictions, and other analysis) instead of relying only on our built-in datasets.
- Provide a ready-made CI/CD step, such as a GitHub Action, that audits a model before deployment.
- Add an inference-time hook that runs detection on incoming inputs and flags any that set off a backdoor.
 
### Future (Beyond Current Iteration)
 
**Theme:** Filling the gaps
 
- Add new defenses to fill whatever gaps the broader set of attacks reveals.
## Technical Approach

### Architecture Overview

Mithridatium is a Python package built on PyTorch, and its Typer CLI (`cli.py`) is the source of truth for running every method. The agents never run methods themselves since they call MCP tools that call the same functions a person would through the CLI. Every result is then validated against one JSON report schema. The full set of diagrams is in [`docs/architecture/system-design.md`](https://github.com/oss-slu/mithridatium/blob/main/docs/architecture/system-design.md).

### Technical Constraints

- Local checkpoints are limited to ResNet-18 and ResNet-34, and our Hugging Face support only covers image classifiers.
- We only support built-in datasets (CIFAR-10, CIFAR-100, and a few ImageNet variants), so plugging into someone else's pipeline depends on accepting their own data first.
- Several methods need white-box access or a small set of clean images, and AEVA and FreeEagle are slow without a GPU.

### Technical Risks

1. **False "clean" verdicts:** Our thresholds are either research defaults or were tuned on a single ResNet-18 pair. To mitigate this, we will add the broader set of attacks and calibrate against it in Spring 2027.
2. **Execution paths drifting apart:** Three different code paths run methods, and they already validate inputs differently. To mitigate this, we will move all three behind one core API.
3. **Prompt injection against the agents:** The repair tools accept any output path, so a manipulated agent could write files where it shouldn't. To mitigate this, we will apply one path policy to every MCP tool.