# Community Strategy

**Project:** Mithridatium ([oss-slu/mithridatium](https://github.com/oss-slu/mithridatium))  
**Team:** Mithridatium, Open Source with SLU  
**Version:** 1.0
**Last Updated:** December 7, 2026

*Disclaimer: This document was written with help from an AI assistant (Claude), then reviewed and revised by me.*

## Executive Summary

Until this fall, Mithridatium was really an internal project that happened to be public, since every line of code was written by someone on our team. For my Community Building checkpoint, I wrote 13 issues for new contributors, added a contributor checklist to our pull request template, and announced the issues on LinkedIn during Hacktoberfest. As a result, at least 6 outside contributors got pull requests merged, every one of the 7 "good first issue" tasks was claimed and closed, and 2 contributors came back to open a second pull request.

Even so, that work also showed me the limits of our community. The interest we attracted is real, but it is mostly focused on smaller tasks, the issues that need PyTorch or ML security experience got no pull requests, and my own reviews became the bottleneck. As such, this strategy focuses on contributors first while laying the groundwork for users. We will keep a steady supply of well-scoped issues, share review across the team, give contributors a path from small tasks to the core ML work, and give users a clear place to start and ask questions, but we will only start actively reaching out to users once our verdicts are calibrated well enough to recommend. This supports the Product Strategy, since calibration and pipeline integration are exactly the kind of work we need more capable contributors for.

## Community Vision

### Vision Statement

In one to two years, Mithridatium is maintained by a mix of SLU students and outside contributors, including a few who work on the core defenses, so the project keeps improving no matter who is on the internal team that year.

### Community Goals

- Keep outside contributors coming after Hacktoberfest ends, not only during it.
- Grow a small group of outside contributors who can work on attacks and defenses.
- Give every new pull request a first response within one week.
- Give users a clear place to start and ask questions, so the user community can grow once calibration is done.

### Success Metrics

These follow the community health indicators in our course materials (time to first response, active contributors, retention, documentation effectiveness, and satisfaction). Targets are by the end of Spring 2027.

- External contributors with a merged PR: Current: 6, Target: 10-15 total
- Repeat external contributors: Current: 2, Target: 5
- Time to first review: Current: several weeks for some PRs, Target: within one week
- Open good first issues: Current: none left after Hacktoberfest, Target: at least 3 at all times
- External PRs on core ML issues: Current: 0, Target: at least 1
- Questions or issues opened by users (not contributors): Current: **[Addi: count]**, Target: **[Addi: target]**

## Target Community Members

### Contributor Personas

**The First-Time Contributor** is a student or early-career developer who often finds us through Hacktoberfest or LinkedIn. They need small issues that say which files to touch and what "done" means, along with a quick review. Their biggest barrier is that the ML security side of the project can make it look much harder than it is, so we support them with the good first issue template, the PR checklist, and our glossary.

**The ML Security Contributor** has experience with PyTorch and backdoor research, and these people are rare. They need substantial issues with enough context to work on attacks and defenses, which our ML issues haven't really had so far (none of them got a pull request during Hacktoberfest). Thus, we will write those issues with the same level of detail as our good first issues and invite repeat contributors to take them on.

**The Next Internal Team** is the group of SLU students who inherit the project each year. They need handoff docs, a clean backlog, and architecture diagrams, since anything that only lives in someone's head is lost at handoff.

### User Personas

**The Defense Researcher** is a student or researcher comparing backdoor defenses, including those in our client's lab. They need methods they can reproduce and a way to report problems or ask how a method works. They are also the users most likely to become contributors, since they already know PyTorch and the research, so they are our best source of ML Security Contributors.

**The ML Engineer** is checking a model they didn't train before deploying it. They need clear install instructions, plain explanations of what a verdict means, and somewhere to ask questions without filing a bug report. Right now we have no way to hear from these users, which is why GitHub Discussions is part of this strategy.

Both personas are described in more detail in the Product Strategy. Right now, most of our users are also contributors or are close to the team.

## Community Health Assessment

### Current State

At least 6 outside contributors had pull requests merged during Hacktoberfest, and 2 of them came back for a second one. The Hacktoberfest LinkedIn post reached 821 impressions, with 16 reactions, 1 comment, and 2 reposts. Engagement was high for small tasks, but no outside contributor has taken on an ML-heavy issue yet. Overall, sentiment seems positive, since one contributor even asked for more issues after finishing two or three.

Since the draft, the community side of the project has changed in a few ways. We released 0.2.1 on PyPI with updated install docs, so users can now start from `pip install mithridatium` instead of cloning the repository. We also marked the web UIs and hosted demo as unsupported, which means new users all land on the same CLI and docs, and we added this strategy and the Product Strategy to the repository under `docs/strategy/` so future teams and contributors can read them. **[Addi: add any other changes since December 4, like new outside PRs, review times, or feedback.]**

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

Our README explains the project, has install instructions and a quickstart, and points new contributors to the docs index, architecture overview, and glossary, and we also have a contributing guide and a code of conduct. To improve this, we will add a short "start here" section to the README that links straight to open good first issues, and we will update the code of conduct's contacts.

### First Contribution

Our good first issues were well-defined, since each one says which files to touch and what "done" means, and setup is easy for docs and tests (`pip install -e ".[dev]"`). However, all 7 were closed during Hacktoberfest, and response times ranged from a few days to a few weeks. Thus, we will keep at least 3 good first issues open at all times and aim to respond to every new PR within one week.

### Ongoing Engagement

To keep the contributors we already have, we will invite repeat contributors to take on the ML issues (a new attack, a benchmark script, and the Hugging Face compatibility list). We will also briefly ask contributors what slowed them down, so we can keep improving the checklist and issue templates.

## Community Engagement Tactics

### Communication Channels

GitHub issues and pull requests are our main channel, and our goal is a first response within one week. I own this, with review shared across the internal team. We also plan to turn on GitHub Discussions for user questions, so users can ask how something works without it showing up as a bug. On the other hand, LinkedIn is for announcements, like new releases and Hacktoberfest.

### Content and Outreach

For every release, we will publish release notes on GitHub and PyPI and a LinkedIn post that explains one method or finding in plain terms, like the Hacktoberfest post did for backdoors. Once calibration is done, we will also share the results with research groups working on backdoor defenses.

### Recognition and Rewards

Every outside contributor will be added to `CONTRIBUTORS.md` and thanked by name in the release notes. Repeat contributors will also get a path to more substantial ML issues, and eventually to reviewing others' work in the areas they know (see the Evolution Plan below).

## Governance and Decision-Making

### Current Model

Like most Open Source with SLU projects, Mithridatium uses the "benevolent dictator" model described in our course materials, where the tech lead has the final say while seeking input from the team, the client, and the community. Right now, product direction comes from our client, Dr. Tourani, and me, our tech lead and developer, while the internal team does most of the work. Major decisions are recorded in GitHub issues and pull requests, and the reasoning behind the bigger ones is in the Product Strategy's decision log.

### Roles and Responsibilities

- **Maintainer (tech lead):** Merges PRs, assigns issues, cuts releases, and makes final product decisions with the client.
- **Core contributors (internal team):** Own issues labeled `internal team` and review PRs.
- **Contributors:** Anyone who claims a `good first issue` or `help wanted` issue and opens a PR.
- **Users:** Researchers and engineers who run Mithridatium and report issues or ask questions.

### Evolution Plan

Next iteration, I plan to add a `CODEOWNERS` file so changes to the defenses, loaders, agents, and workflows always get a maintainer's review, and to require passing checks on `main`. Furthermore, anyone proposing a new method should fill out the same table we used in `docs/research/` (effort, license, and data needed), so every method is judged the same way. Over time, I would like to move toward the meritocracy model, where an outside contributor who keeps contributing to one area (for example, the detect methods) can become a reviewer for that area. That would directly address our review bottleneck, but only once someone has shown they understand that part of the code well.

## Code of Conduct and Moderation

### Code of Conduct

- **Status:** Published as [`CODE_OF_CONDUCT.md`](https://github.com/oss-slu/mithridatium/blob/main/CODE_OF_CONDUCT.md), adapted from the Contributor Covenant 2.1, which is the template our course materials recommend.
- **What it covers:** Expected and unacceptable behavior, maintainers' responsibilities, scope, and how to report problems.
- **What needs fixing:** The enforcement contacts still list the previous tech lead, so I will replace them with the current tech lead and program staff. Our adapted version also left out the Contributor Covenant's graduated consequences (correction, warning, temporary ban, and permanent ban), so we will add those back so contributors know what happens after a report.

### Moderation Guidelines

- **Spam:** As `CONTRIBUTING.md` already says, low-effort or spam PRs (whitespace-only changes, PRs for issues not assigned to the author, or unreviewed AI-generated changes) are labeled `spam` or `invalid` and closed.
- **Declined contributions:** When we decline a PR that was made in good faith, we explain why and point to issues where the contributor's help is welcome, following our course materials' guidance on declining contributions constructively.
- **Inappropriate behavior:** Reported to the contacts in the code of conduct and handled by its enforcement process.
- **Escalation path:** The tech lead escalates to program staff and the client.

## Onboarding and Documentation

### Contributor Documentation

- [x] README with a clear project description and install instructions
- [x] `CONTRIBUTING.md` with step-by-step guide and rules for claiming issues
- [x] Developer setup instructions
- [x] Architecture documentation and system design diagrams
- [ ] Code style guide (only the `codespell` check so far)
- [x] Testing guide (`docs/testing/`)
- [x] Release process (in the tech lead handoff doc)

### Issue and PR Templates

- [x] Bug report template
- [x] Feature request template
- [x] Good first issue template
- [x] PR template with contributor checklist

### Onboarding Resources

- [x] Getting started guide (README quickstart and docs index)
- [x] Glossary of backdoor and project terms
- [ ] Short "start here" guide linking to open good first issues (planned)
- [ ] Video walkthrough (not planned yet, since our docs have been enough for Hacktoberfest contributors)

## Community Building Activities

### Regular Rhythms

- **Every sprint:** Groom the backlog so at least 3 good first issues are open, and rotate review duty across the internal team.
- **Every release:** Publish release notes and a LinkedIn post that thanks contributors by name.

### Special Events

- **Hacktoberfest (every October):** Our main recruiting event for new contributors. Planning should start in September, with issues written before October 1.
- **Handoff (end of each academic year):** Pass the project to the next team using the plan below.

## Sustainability and Handoff

### Long-term Maintenance

Mithridatium changes hands every year. The project was started in Fall 2025 by a previous team, and our team took over in Fall 2026, so nothing important can live only in someone's head or on someone's personal account. Our own handoff showed why: we inherited three web interfaces that nobody on our team had been maintaining, and they had drifted far enough from the CLI that we had to mark them unsupported.

### Succession Planning

- **Documentation:** The handoff, known issues, future work, threat model, system design, and both strategy documents all live in the repository, so the next team reads them alongside the code.
- **Knowledge that still needs to be written down:** Who owns which accounts (PyPI, the Hugging Face Space), and the context behind each open ML issue.
- **Future maintainer criteria:** Someone who has merged several PRs, reviewed others' work, and understands at least one area of the core well.

### Handoff Plan

Before we hand it off after next spring, we will:

1. Update the handoff, known issues, and future work docs, which already sit next to the threat model and system design in the repository, since these are the first thing the next tech lead will read.
2. Move the hosted demo and the PyPI project to the `oss-slu` organization, since accounts tied to one person disappear when that person graduates.
3. Leave a backlog with clear issues for the next team and at least 3 good first issues for outside contributors, so neither group has to wait for someone to write issues before they can start.
4. Share external review duty across the whole team, so the next tech lead doesn't inherit the same bottleneck that I did.

## Risks and Mitigation

1. **Outside interest fades after Hacktoberfest**
   - Impact: Medium
   - Probability: High
   - Mitigation: Keep good first issues open year-round and post with every release.
2. **Review stays a bottleneck**
   - Impact: High
   - Probability: Medium
   - Mitigation: Rotate review across the internal team and aim for a first response within one week.
3. **No one outside the team can work on the core**
   - Impact: Medium
   - Probability: High
   - Mitigation: Write ML issues with the same detail as good first issues, and invite repeat contributors and researchers from our client's lab.
4. **Knowledge and accounts are lost at handoff**
   - Impact: High
   - Probability: Medium
   - Mitigation: Move accounts to the organization and keep handoff docs current.

## Resource Requirements

### Time Commitment

- Reviewing issues and PRs: **[Addi: hours per week]**, shared across the internal team
- Backlog grooming for outside contributors: about an hour per sprint
- Release notes and a LinkedIn post: about an hour per release
- Hacktoberfest preparation: **[Addi: estimate, e.g., writing 13 issues took you how long?]**

### Tools and Services

- GitHub (issues, PRs, Discussions, Actions): Free
- PyPI: Free
- LinkedIn: Free

None of this strategy depends on paid tools, so the next team can continue it without a budget.

## Measurement and Iteration

### How We'll Track Progress

- **Metrics:** The success metrics above, checked from GitHub at the end of every sprint.
- **Review cadence:** A short review at mid-semester and a full review at handoff.
- **Decision criteria:** If time to first review stays over a week, or no outside contributor has picked up an ML issue by mid-semester, we change tactics, for example by pairing a repeat contributor with an internal developer on one ML issue.

### Retrospective Questions

- Are we attracting the right contributors?
- Are first contributions getting easier?
- Are we responsive enough?
- Are users finding answers without needing to open a bug report?
- What's working that we should do more of, and what should we stop?

## Appendix

### Community Member Feedback

- One contributor asked for more issues after finishing two or three, which suggests the issue format worked.
- Two of six contributors came back for a second pull request.
- **[Addi: add any feedback from contributors, Dr. Tourani, or your Strategy Draft reviewers.]**

### Community Decision Log

- **Contributors before active user outreach (Dec 2026):** Users should be invited once verdicts are calibrated, while contributors can help us get there.
- **Web UIs marked unsupported (Dec 2026):** New users all start from the same CLI and docs.
- **One checklist for everyone (Oct 2026):** Internal and outside contributors follow the same PR checklist, added in PR #168.
- **Use Hacktoberfest to recruit (Oct 2026):** Timing the first community push with Hacktoberfest gave us a quick, real test of who is interested.