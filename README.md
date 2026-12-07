# Mithridatium

**A framework for verifying the integrity of pretrained AI models**

Mithridatium is a research-driven project for detecting potential backdoors and data poisoning behavior in pretrained models. The project provides a modular command-line workflow for loading models, running defenses, and generating structured JSON reports.

---

## Project Overview

Modern ML pipelines often reuse pretrained weights from online repositories.  
This comes with risks:

- Backdoors: models behave normally until triggered by a specific pattern.
- Data poisoning: compromised training data leading to biased or malicious models.

**Mithridatium** analyzes pretrained models to flag potential compromises using multiple defenses from academic research.

---

## Documentation

The project documentation has been reorganized under [`docs/`](docs/README.md).

- New contributors should start with the [docs index](docs/README.md), [architecture overview](docs/architecture/overview.md), and [glossary](docs/glossary.md).
- Users running audits should see the [defenses overview](docs/defenses/overview.md) and [testing guide](docs/testing/overview.md).
- The MCP server and the agents (supervisor, audit, detect, repair) are documented in [MCP server and agents](docs/architecture/mcp.md).
- Future maintainers should read the [tech lead handoff](docs/handoff/tech-lead-handoff.md), [known issues](docs/handoff/known-issues.md), and [future work](docs/handoff/future-work.md).

## Install

Mithridatium is published on [PyPI](https://pypi.org/project/mithridatium/) and needs Python 3.11 or newer:

```bash
pip install mithridatium              # core CLI
pip install "mithridatium[hf]"        # + Hugging Face model loading
pip install "mithridatium[agent]"     # + MCP server and agents
```

The agent has a known path issue when installed from PyPI; see [known issues](docs/handoff/known-issues.md#agent-paths-when-installed-from-pypi). To work on the code, train the demo models, or run the tests, install from source as in the Quickstart below.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Optional extras:
# pip install -e ".[hf]"      # Hugging Face model loading
# pip install -e ".[agent]"   # MCP server and agents
# pip install -e ".[all]"     # Everything for development/demo work

# (A) Train demo models (fast settings)

# Clean model on 5 epochs (Increase epochs for better accuracy, but it will take longer)
python -m scripts.train_resnet18 --dataset clean --epochs 5 --output_path models/resnet18_clean.pth

# Poisoned model on 5 epochs (increase epochs for better accuracy)
python -m scripts.train_resnet18 --dataset poison --train_poison_rate 0.1 --target_class 0 \
  --epochs 5 --output_path models/resnet18_poison.pth

# Invisible-trigger model using a small universal perturbation
python -m scripts.train_resnet18 --dataset invisible --train_poison_rate 0.1 --target_class 0 \
  --uap-norm 2 --uap-xi 0.05 --poison_loss_weight 2.0 \
  --epochs 5 --output_path models/resnet18_invisible.pth

# (B) Run one supported defense (default architecture hint: resnet18)
mithridatium audit --model models/resnet18_poison.pth --defense mmbd --data cifar10 --out reports/mmbd.json

# (B2) Run FreeEagle detection with optional overrides
mithridatium audit --model models/resnet18_poison.pth --defense freeeagle --data cifar10 \
  --freeeagle-anomaly-threshold 2.5 --freeeagle-optimize-steps 100 --out reports/freeeagle.json

# (Optional) Specify architecture (supported: resnet18, resnet34)
mithridatium audit --model models/resnet18_poison.pth --defense mmbd --data cifar10 --arch resnet34 --out reports/mmbd.json

# (C) See report JSON
cat reports/mmbd.json

# (D) Optional: let the supervisor agent pick the checks (needs the [agent] extra,
#     langchain-openai, and OPENAI_API_KEY)
mithridatium agent "Check models/resnet18_poison.pth and repair it if it's poisoned"
```

The supervisor agent is the recommended entry point for the agent workflow. It sends your request to the audit, detect, and repair agents as needed, and only runs a repair when you ask for one. The agents remember past runs in `memory/memory.json`. Pass `--no-memory` to skip memory, or `--forget` to clear it. See [Supervisor agent](docs/architecture/mcp.md#supervisor-agent) and [Memory](docs/architecture/mcp.md#memory).

For more examples, see [`docs/testing/sample-commands.md`](docs/testing/sample-commands.md).

## CLI Help

To see all available options and arguments:

```bash
mithridatium --help          # list all commands (audit, detect, repair, defenses, agent, ...)
mithridatium audit --help
mithridatium agent --help
```

> **Upgrading from 0.1.x:** the model-level checks (MMBD, STRIP, AEVA, FreeEagle) moved from `mithridatium detect` to `mithridatium audit`. `detect` now runs the input-level methods (SCALE-UP, TED, TED++, IBD-PSC).

Defense-specific options are documented in [`docs/defenses/`](docs/defenses/overview.md). Keeping the full CLI help in the command output avoids stale duplicated option lists in this README.
