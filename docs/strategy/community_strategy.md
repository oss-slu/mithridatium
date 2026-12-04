# Community Strategy

**Project:** Mithridatium ([oss-slu/mithridatium](https://github.com/oss-slu/mithridatium))  
**Team:** Mithridatium, Open Source with SLU  
**Version:** 0.1 (draft)  
**Last Updated:** December 4, 2026

*Disclaimer: This draft was written with help from an AI assistant (Claude), then reviewed and revised by me.*

## Executive Summary

Until this fall, Mithridatium was really an internal project that happened to be public, since every line of code was written by someone on our team. For my Community Building checkpoint, I wrote 13 issues for new contributors, added a contributor checklist to our pull request template, and announced the issues on LinkedIn during Hacktoberfest. As a result, at least 6 outside contributors got pull requests merged, every one of the 7 "good first issue" tasks was claimed and closed, and 2 contributors came back to open a second pull request.

Even so, that work also showed me the limits of our community. The interest we attracted is real, but it is mostly focused on smaller tasks, the issues that need PyTorch or ML security experience got no pull requests, and my own reviews became the bottleneck. As such, this strategy focuses on contributors first and users second. We will keep a steady supply of well-scoped issues, share review across the team, give contributors a path from small tasks to the core ML work, and only start reaching out to users once our verdicts are calibrated well enough to recommend.

## Community Vision

### Vision Statement

In one to two years, Mithridatium is maintained by a mix of SLU students and outside contributors, including a few who work on the core defenses, so the project keeps improving no matter who is on the internal team that year.

### Community Goals

- Keep outside contributors coming after Hacktoberfest ends, not only during it.
- Grow a small group of outside contributors who can work on attacks and defenses.
- Give every new pull request a first response within one week.

### Success Metrics
Targets are by the end of Spring 2027.
- External contributors with a merged PR: Current: 6, Target: 10-15 total
- Repeat external contributors: Current: 2, Target: 5
- Time to first review: Current: several weeks for some PRs, Target: within one week
- Open good first issues: Current: none left after Hacktoberfest, Target: at least 3 at all times
- External PRs on core ML issues: Current: 0, Target: at least 1

## Target Community Members

### Contributor Personas

**The First-Time Contributor** is a student or early-career developer who often finds us through Hacktoberfest or LinkedIn. They need small issues that say which files to touch and what "done" means, along with a quick review. Their biggest barrier is that the ML security side of the project can make it look much harder than it is, so we support them with the good first issue template, the PR checklist, and our glossary.

**The ML Security Contributor** has experience with PyTorch and backdoor research, and these people are rare. They need substantial issues with enough context to work on attacks and defenses, which our ML issues haven't really had so far (none of them got a pull request during Hacktoberfest). Thus, we will write those issues with the same level of detail as our good first issues and invite repeat contributors to take them on.

**The Next Internal Team** is the group of SLU students who inherit the project each year. They need handoff docs, a clean backlog, and architecture diagrams, since anything that only lives in someone's head is lost at handoff.

### User Personas

Our users are researchers comparing backdoor defenses (including our client's lab) and ML engineers checking models they didn't train, both of which are described in the Product Strategy. Right now, most of our users are also contributors or are close to the team.

## Community Health Assessment

### Current State

At least 6 outside contributors had pull requests merged during Hacktoberfest, and 2 of them came back for a second one. The Hacktoberfest LinkedIn post reached 821 impressions, with 16 reactions, 1 comment, and 2 reposts. Engagement was high for small tasks, but no outside contributor has taken on an ML-heavy issue yet. Overall, sentiment seems positive, since one contributor even asked for more issues after finishing two or three.

### Strengths

- `CONTRIBUTING.md` has clear rules for claiming issues, and we have a code of conduct.
- Internal and outside contributors follow the same issue templates and PR checklist.
- Releases go to PyPI automatically, so contributors get to see their work actually ship.

### Opportunities for Improvement

- Review depends heavily on me, and some PRs waited a few weeks for a response.
- No outside contributor has picked up an ML-heavy issue, so the core of the project still depends on the internal team.
- Users have nowhere to ask questions other than opening an issue.
- The code of conduct's enforcement contacts still list a past tech lead.

## Contributor Journey

### Discovery

Most of our contributors likely found us through Hacktoberfest and our `hacktoberfest` labels, along with my LinkedIn post. Going forward, we will post on LinkedIn with every release and plan for Hacktoberfest 2027 early. However, I didn't ask contributors how they found us, so the first step is simply to ask them.

### First Impression

Our README explains the project, has a quickstart, and points new contributors to the docs index, architecture overview, and glossary, and we also have a contributing guide and a code of conduct. To improve this, we will add a short "start here" section to the README that links straight to open good first issues, and we will update the code of conduct's contacts.

### First Contribution

Our good first issues were well-defined, since each one says which files to touch and what "done" means, and setup is easy for docs and tests (`pip install -e ".[dev]"`). However, all 7 were closed during Hacktoberfest, and response times ranged from a few days to a few weeks. Thus, we will keep at least 3 good first issues open at all times and aim to respond to every new PR within one week.

### Ongoing Engagement

To keep the contributors we already have, we will invite repeat contributors to take on the ML issues (a new attack, a benchmark script, and the Hugging Face compatibility list). We will also briefly ask contributors what slowed them down, so we can keep improving the checklist and issue templates.

## Community Engagement Tactics

### Communication Channels

GitHub issues and pull requests are our main channel, and our goal is a first response within one week. I this, with review shared across the internal team. We also plan to turn on GitHub Discussions for user questions. On the other hand, LinkedIn is for announcements, like new releases and Hacktoberfest.

### Content and Outreach

For every release, we will publish release notes on GitHub and PyPI and a LinkedIn post that explains one method or finding in plain terms, like the Hacktoberfest post did for backdoors. Once calibration is done, we will also share the results with research groups working on backdoor defenses.

### Recognition

Every outside contributor will be added to `CONTRIBUTORS.md` and thanked by name in the release notes. Repeat contributors will also get a path to more substantial ML issues.

## Governance and Decision-Making

Right now, product direction comes from our client, Dr. Tourani, and me, our tech lead and developer, while the internal team does most of the work. Issues labeled `internal team` are reserved for internal developers, while `good first issue` and `help wanted` issues are open to anyone, and every PR is reviewed by me or another member of the internal team before it is merged. Next iteration, I plan to add a `CODEOWNERS` file so changes to the defenses, loaders, agents, and workflows always get a maintainer's review, and to require passing checks on `main`. Furthermore, anyone proposing a new method should fill out the same table we used in `docs/research/` (effort, license, and data needed), so every method is judged the same way.

## Sustainability and Handoff

Mithridatium changes hands every year. The project was started in Fall 2025 by a previous team, and our team took over in Fall 2026, so nothing important can live only in someone's head or on someone's personal account. Before we hand it off after next spring, we will:

1. Update the handoff, known issues, and future work docs, which already sit next to the threat model and system design in the repository.
2. Move the hosted demo and the PyPI project to the `oss-slu` organization.
3. Leave a backlog with clear issues for the next team and at least 3 good first issues for outside contributors.
4. Share external review duty across the whole team, so the next tech lead doesn't inherit the same bottleneck that I did.