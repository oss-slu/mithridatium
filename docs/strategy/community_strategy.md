# Community Strategy

**Project:** Mithridatium ([oss-slu/mithridatium](https://github.com/oss-slu/mithridatium))  
**Team:** Mithridatium, Open Source with SLU  
**Version:** 1.1  
**Last Updated:** December 7, 2026

*Disclaimer: This document was drafted with help from an AI assistant (Claude), then reviewed and revised by me for this final version.*

## Executive Summary

Until this fall, Mithridatium was really an internal project that happened to be public, since every line of code was written by someone on our team. For my Community Building checkpoint, I wrote 13 issues for new contributors, added a contributor checklist to our pull request template, and announced the issues on LinkedIn during Hacktoberfest. As a result, at least 6 outside contributors got pull requests merged, all 7 "good first issue" tasks were claimed and closed, and 2 contributors came back for a second pull request.

Even so, the interest we attracted was mostly for smaller tasks, the issues that need PyTorch or ML security experience got no pull requests, and my own reviews became the bottleneck. As such, this strategy focuses on contributors first while laying the groundwork for users: a steady supply of well-scoped issues, shared review, a path from small tasks to core ML work, and a clear place for users to start, with active user outreach waiting until our verdicts are calibrated. Our client, Dr. Tourani, also cautioned that until Mithridatium is a finished product, others may see it as a small pilot, so we will keep community effort modest until the end-to-end prototype is ready in May 2027. This supports the Product Strategy, since calibration and pipeline integration need exactly the kind of capable contributors we are trying to grow.

## Community Vision

### Vision Statement

In one to two years, Mithridatium is maintained by a mix of SLU students and outside contributors, including a few who work on the core defenses, so it keeps improving no matter who is on the internal team.

### Community Goals

- Keep outside contributors coming after Hacktoberfest ends.
- Grow a small group of outside contributors who can work on attacks and defenses.
- Give every new pull request a first response within one week.
- Give users a clear place to start and ask questions.

### Success Metrics

Based on the community health indicators in our course materials, with targets for the end of Spring 2027:

- External contributors with a merged PR: Current: 6, Target: 10-15 total
- Repeat external contributors: Current: 2, Target: 5
- Time to first review: Current: several weeks for some PRs, Target: within one week
- Open good first issues: Current: 0, Target: at least 3 at all times
- External PRs on core ML issues: Current: 0, Target: at least 1

## Target Community Members

### Contributor Personas

**The First-Time Contributor** is a student or early-career developer who finds us through Hacktoberfest or LinkedIn. They need small issues that say which files to touch and what "done" means, plus a quick review. Their biggest barrier is that the ML security side can make the project look harder than it is, so we support them with the good first issue template, the PR checklist, and our glossary.

**The ML Security Contributor** has PyTorch and backdoor research experience, and these people are rare and often busy with their own projects. They need substantial issues with enough context to work on attacks and defenses, which our ML issues haven't had so far. Thus, we will write those issues with the same detail as our good first issues and invite repeat contributors to them.

**The Next Internal Team** inherits the project each year and needs handoff docs, a clean backlog, and architecture diagrams, since anything that only lives in someone's head is lost at handoff.

### User Personas

**The Defense Researcher** (including our client's lab) needs reproducible methods and a way to ask how they work, and is also our best source of future ML Security Contributors. **The ML Engineer** checking a model they didn't train needs clear install steps, plain explanations of verdicts, and somewhere to ask questions without filing a bug, which is why GitHub Discussions is part of this strategy. Both are described in the Product Strategy.

## Community Health Assessment

### Current State

- **Contributors:** Our internal team, the previous year's team, and at least 6 outside contributors.
- **Active contributors:** 8 people committed in the last 30 days, including our internal team.
- **Community size:** 821 impressions on the Hacktoberfest LinkedIn post (16 reactions, 1 comment, 2 reposts).
- **Engagement level:** Medium. It was high for small tasks, but no outside contributor has taken on an ML-heavy issue.
- **Community sentiment:** Positive, since 2 contributors came back and one asked for more issues.

Since the draft, we released 0.2.1 on PyPI with updated install docs, marked the web UIs unsupported so new users all land on the same CLI and docs, and added both strategies to `docs/strategy/`.

### Strengths

- Clear rules for claiming issues in `CONTRIBUTING.md`, plus a code of conduct
- One set of issue templates and one PR checklist for internal and outside contributors
- Automatic PyPI releases, so contributors see their work ship

### Opportunities for Improvement

- Review depends heavily on me, and some PRs waited weeks.
- No outside contributor has taken an ML-heavy issue.
- Users can only ask questions by opening an issue.
- The code of conduct still lists a past tech lead as a contact.

## Contributor Journey

### Discovery

Most contributors likely found us through Hacktoberfest and my LinkedIn post, though I didn't ask, so the first step is asking them. We will post with every release and plan Hacktoberfest 2027 early.

### First Impression

The README explains the project and has install steps and a quickstart, and we have a contributing guide and code of conduct. We will add a "start here" section linking to open good first issues and update the code of conduct contacts.

### First Contribution

Our good first issues were well-defined and setup is easy (`pip install -e ".[dev]"`), but all 7 were closed during Hacktoberfest and response times ranged from days to weeks. Thus, we will keep at least 3 open and respond within one week.

### Ongoing Engagement

We will invite repeat contributors to the ML issues (a new attack, a benchmark script, and the Hugging Face compatibility list) and briefly ask contributors what slowed them down.

## Community Engagement Tactics

### Communication Channels

**GitHub:** Issues and PRs are our main channel, and we will turn on Discussions for user questions. The goal is a first response within one week, owned by me with review shared across the team.

**LinkedIn:** Announcements for releases and Hacktoberfest, with replies to comments within a few days, owned by me.

### Content and Outreach

- **Documentation:** A "start here" README section, a CI example once pipeline integration exists, and published calibration results, all reviewed before each release and handoff.
- **Social media:** One LinkedIn post per release explaining a method or finding in plain terms, plus sharing calibration results with research groups once they exist.
- **Events:** Hacktoberfest every October.

### Recognition and Rewards

Every outside contributor is added to `CONTRIBUTORS.md` and thanked by name in release notes, and repeat contributors get a path to ML issues and eventually to reviewing.

## Governance and Decision-Making

### Current Model

Like most Open Source with SLU projects, we use the "benevolent dictator" model from our course materials: product direction comes from our client, Dr. Tourani, and me as tech lead, with input from the team and community. Major decisions are recorded in issues, PRs, and the Product Strategy's decision log.

### Roles and Responsibilities

- **Maintainer (tech lead):** Merges PRs, assigns issues, cuts releases, and makes final product decisions with the client.
- **Core contributors (internal team):** Own `internal team` issues and review PRs.
- **Contributors:** Anyone who claims a `good first issue` or `help wanted` issue.
- **Users:** Researchers and engineers who run Mithridatium and report issues.

### Evolution Plan

Next iteration, I plan to add a `CODEOWNERS` file for the defenses, loaders, agents, and workflows, require passing checks on `main`, and have anyone proposing a new method fill out our `docs/research/` table (effort, license, and data needed). Over time, I'd like to move toward a meritocracy, where an outside contributor who keeps contributing to one area can become a reviewer for it, which would also ease our review bottleneck.

## Code of Conduct and Moderation

### Code of Conduct

- **Status:** Published, adapted from the Contributor Covenant 2.1, which our course materials recommend.
- **Link:** [`CODE_OF_CONDUCT.md`](https://github.com/oss-slu/mithridatium/blob/main/CODE_OF_CONDUCT.md)
- **Enforcement:** Reports go to the listed maintainers, who still include the previous tech lead. We will update the contacts and add back the Covenant's graduated consequences (correction, warning, temporary ban, permanent ban), which our version left out.

### Moderation Guidelines

- **Spam:** As `CONTRIBUTING.md` says, low-effort or spam PRs are labeled `spam` or `invalid` and closed.
- **Inappropriate behavior:** Handled through the code of conduct's enforcement process. Good-faith PRs we decline get an explanation and a pointer to issues where help is welcome.
- **Escalation path:** The tech lead escalates to program staff and the client.

## Onboarding and Documentation

### Contributor Documentation

- [x] README with project description and install steps
- [x] `CONTRIBUTING.md` with step-by-step guide
- [x] Developer setup instructions
- [x] Architecture documentation and system design diagrams
- [ ] Code style guide (only a `codespell` check so far)
- [x] Testing guide (`docs/testing/`)
- [x] Release process (in the tech lead handoff doc)

### Issue and PR Templates

- [x] Bug report template
- [x] Feature request template
- [x] Good first issue template
- [x] PR template with checklist

### Onboarding Resources

- [x] Getting started guide (README quickstart, docs index, glossary)
- [ ] "Start here" guide to open good first issues (planned)
- [ ] Video walkthrough, office hours, or mentorship (not planned yet, since the docs have been enough so far)

## Community Building Activities

### Regular Rhythms

- **Every sprint:** Keep at least 3 good first issues open and rotate review duty, owned by the tech lead.
- **Every release:** Release notes and a LinkedIn post thanking contributors, owned by the tech lead.

### Special Events

- **Hacktoberfest (October):** Our main recruiting event, with issues written before October 1.
- **Handoff (end of each academic year):** Pass the project to the next team using the plan below.

## Sustainability and Handoff

### Long-term Maintenance

Mithridatium changes hands every year (the previous team started it in Fall 2025, and we took over in Fall 2026), so nothing important can live only in someone's head or on a personal account. Our own handoff showed why, since we inherited three web interfaces nobody on our team had maintained, and they had drifted far enough that we marked them unsupported.

### Succession Planning

- **Documentation completeness:** Strong. Handoff, known issues, future work, threat model, system design, and both strategies are in the repository.
- **Knowledge transfer needs:** Who owns which accounts (PyPI, the Hugging Face Space) and the context behind open ML issues.
- **Future maintainer criteria:** Someone who has merged several PRs, reviewed others' work, and knows one area of the core well.

### Handoff Plan

Before we hand off after next spring, we will:

1. Update the handoff docs, since they are the first thing the next tech lead reads.
2. Move the hosted demo and PyPI project to the `oss-slu` organization, since personal accounts disappear at graduation.
3. Leave clear issues for the next team and at least 3 good first issues, so neither group waits to start.
4. Share review across the team, so the next tech lead doesn't inherit my bottleneck.

## Risks and Mitigation

1. **Interest fades after Hacktoberfest**
   - Impact: Medium
   - Probability: High
   - Mitigation: Keep good first issues open year-round and post with every release.
2. **Review stays a bottleneck**
   - Impact: High
   - Probability: Medium
   - Mitigation: Rotate review and aim for a one-week first response.
3. **No one outside the team works on the core**
   - Impact: Medium
   - Probability: High
   - Mitigation: Write detailed ML issues and invite repeat contributors and researchers from our client's lab.

## Resource Requirements

### Time Commitment

- Community management and backlog grooming: about an hour per sprint
- Response to issues/PRs: ~8 hours per week, shared across the team
- Content creation: about an hour per release

### Tools and Services

GitHub, PyPI, and LinkedIn, all free, so the next team can continue this strategy without a budget.

## Measurement and Iteration

### How We'll Track Progress

- **Metrics to monitor:** The success metrics above, checked on GitHub every sprint.
- **Review cadence:** At mid-semester and at handoff.
- **Decision criteria:** If first responses stay over a week, or no outside contributor takes an ML issue by mid-semester, we change tactics, for example by pairing a repeat contributor with an internal developer.

### Retrospective Questions

- Are we attracting the right contributors?
- Are first contributions getting easier?
- Are we responsive enough?
- Are users finding answers without opening bug reports?
- What should we do more of, and what should we stop?

## Appendix

### Community Member Feedback

One contributor asked for more issues after finishing two or three, and two of six contributors came back for a second PR. Dr. Tourani believes we shouldn't focus as heavily on outside contributors, since we're still trying to make a working prototype of implementing Mithridatium into a real image classification pipeline. 

### Competitive Community Analysis

BackdoorBox and BackdoorBench are maintained mainly by the labs that published them, with contributions mostly from researchers already in the field. Mithridatium can't rely on that alone, since our pool of ML security contributors is small and our team changes yearly, so we lean on well-scoped good first issues and Hacktoberfest to bring in general developers.

### Community Decision Log

- **Contributors before active user outreach (Dec 2026):** Users are invited once verdicts are calibrated.
- **Web UIs marked unsupported (Dec 2026):** New users all start from the same CLI and docs.
- **One checklist for everyone (Oct 2026):** Added to the PR template in PR #168.
- **Recruit through Hacktoberfest (Oct 2026):** A quick, real test of who is interested.