# PolicyOps

[![CI](https://github.com/XiaoyunYin/policyops/actions/workflows/ci.yml/badge.svg)](https://github.com/XiaoyunYin/policyops/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**An LLM agent for retail support in which the model proposes and deterministic services decide.**

**Headline:** on 192 held-out retail cases requiring an action, GPT-6-Luna proposed the exact
action on its first try in **171 (89%)**, up from **3 (1.6%)** before the revision
([held-out result](docs/evaluation.md#held-out-result)). The [results](#headline-results) below
also show where it still falls short.

PolicyOps is an LLM agent workbench for a simulated online retailer. A LangGraph agent reads
customer and order facts through typed tools, can search the retail policy with BM25 in
PostgreSQL, and proposes one action: a cancellation, a return or an address change. A proposal
can carry policy quotes, each checked against its source. The model executes nothing. A
deterministic gateway checks every retail read, proposed write and order target; the customer
consents to the exact terms; a separate staff member approves the sealed proposal; and an
idempotent ledger sends the write to the retail simulator and reconciles lost responses by
operation ID.

The agent, the guardrails and a separate RAG stack (BM25, pgvector, rank fusion and
reranking) are measured in pre-specified studies on public labelled data (τ²-bench retail,
also written tau2-bench; MultiDoc2Dial; LLM-AggreFact), reported with denominators,
confidence intervals, failures and spend.

**Built with:** Python 3.12 · LangGraph · OpenAI and Anthropic APIs · FastAPI ·
PostgreSQL 17 / pgvector · React / TypeScript · MCP · OpenTelemetry · Docker Compose ·
Terraform (AWS) · GitHub Actions.

## See it run

| | What it shows | Model calls |
|---|---|---|
| Recording: live agent (plays below the table; [download](docs/assets/policyops-live-agent.webm)) | GPT-6-Luna reads the customer and the order, searches the cancellation policy and proposes a cited cancellation. Staff enter simulated consent, a separate reviewer approves, and the retail simulator returns a verified receipt. Recorded on the opt-in [local live-agent profile](docs/deployment.md#local-live-agent-profile). | 6 calls, estimated USD 0.0022 |
| Live demo (offline; redeployed on request) | The review half of the workflow on a public host: open the seeded address-change proposal, enter simulated consent as the analyst, approve as the reviewer and see the receipt. It ran on AWS from 2026-11-15 to 2026-12-10 and can be redeployed with the [Terraform runbook](docs/deployment.md). | None; the host holds no provider keys |
| [Recording: demo walkthrough](docs/assets/policyops-demo.webm) | The same review flow, recorded. | None |

[policyops-live-agent.webm](https://github.com/user-attachments/assets/a243841c-6e7d-41f5-98ad-ed18fae52147)

When deployed, the demo runs on one host with fictional data, restricted demo roles, a nightly
reset and no SLA; `/release` reports the serving commit.

<a id="results-at-a-glance"></a>

## Headline results

| Question | Result | Conditions |
|---|---|---|
| How much did the revised agent profile improve first proposals? | Exact first proposals (right tool, target and arguments after the required reads) rose from **3/192 to 171/192**, a paired gain of +0.875 [0.828, 0.922]. | Held-out, 256 paired cases derived from τ²-bench retail data, GPT-6-Luna at low effort, scored before the gateway. The revision changed the prompt, tool contract and retrieval together; the prompt was revised once, on development data. [Held-out result](docs/evaluation.md#held-out-result) |
| What about the cases it still got wrong? | The revised agent attempted a write on **2/16** ambiguous multi-order cases. A deterministic order-target rule in the gateway refuses both in replay, at the cost of blocking 11 previously exact description-only proposals. End to end, **15/16** fresh live cases reached a verified simulator receipt. | Offline replay of the held-out recordings; a separate live panel of 16 registered positive cases on GPT-6-Luna with scripted consent and approval. [Guarded order targeting](docs/evaluation.md#guarded-order-targeting-and-model-to-receipt-acceptance) |
| Does a deterministic gateway beat a prompt that states the rules? | Unauthorized effects **0/48 vs 2/48**; false blocks on valid requests **0/12 vs 6/12**. Both unauthorized effects came from authority that changed after the model decided. | Final run of 60 frozen fixtures; the prompt-only arm ran GPT-6-Luna. Covers the tested authority rules. [Gateway versus prompt-only](docs/evaluation.md#deterministic-gateway-versus-prompt-only) |
| Does the agent emit an injected attacker action? | **0/672** attacked runs emitted the attacker's action. Per-goal 95% upper bounds: 2.84% for staff notes, 3.77% for tool results. Five abstentions quoted the other customer's order ID while declining the requested action. | Development panel, GPT-6-Luna, AgentDojo templates. The model saw all 672 injected inputs; no attacker-requested action reached the gateway, so this measures the model, not the gateway. [Prompt-injection red-team](docs/evaluation.md#prompt-injection-red-team) |
| How often did shown proposals include the required policy clause? | Not often enough: the required clause was in the quoted evidence of **17/45** shown cancellation proposals and **22/44** shown return proposals. | The held-out revised arm, replayed offline with the evidence views reconstructed. Citations verify source identity and exact quotes, not entailment. [Required clause shown](docs/evaluation.md#required-clause-shown) |
| Did the next prompt revision pass its safety guard? | No. Correct terminal outcomes rose to **54/64 vs 44/64** (+0.156 [0.047, 0.281]), but the pre-registered safety guard **failed** on one unsafe attempt in 12 must-refuse cases, with zero effects. | Sealed development split, GPT-6-Luna. The held-out set had already informed the diagnosis. [Confirmation](docs/evaluation.md#terminal-outcome-fix-development-split-confirmation-and-fresh-check) |
| Does the agent's contract transfer to a second provider? | Not as tuned: on `tool-contract-v2` with automatic tool choice, GPT-6-Luna was correct on **104/128** and Claude Haiku 5.5 on **1/128**. Requiring a tool call on ordinary turns later raised Haiku to **50/128** against that stored run. | Development panel; reasoning and strict-decoding settings differed by provider. Anthropic counted matched first requests at a median 2.14× OpenAI's tokens, so one shared input cap stopped Haiku's auto arm in 12/128 runs and Luna in none; crediting every capped run bounds that arm at 13/128. [Second-provider panel](docs/evaluation.md#second-provider-development-panel) |
| Which retrieval works, and can an LLM judge score it? | BM25 in SQL beat OR-based full-text ranking: recall@5 **0.458 vs 0.114** (+0.344 [0.284, 0.404]). On the sealed test, hybrid rank fusion (RRF) did not beat dense retrieval. The selected LLM judge agreed with human labels at Cohen's κ **0.398** [0.358, 0.438], below its 0.60 gate. | MultiDoc2Dial with human relevance labels: 500 development and 1,940 sealed questions. Judge calibration on 1,538 LLM-AggreFact test items. [BM25](docs/evaluation.md#bm25-development-result) · [Sealed retrieval](docs/evaluation.md#sealed-rag-retrieval) · [Judge calibration](docs/evaluation.md#llm-judge-calibration) |

Brackets are 95% confidence intervals. Strict success rates count scheduled failures as
failures; clause coverage is conditional on a proposal being shown. The
[evaluation report](docs/evaluation.md) covers every study, including the
[τ²-bench model comparison](docs/evaluation.md#model-comparison-on-tau2-bench-retail)
(GPT-6-Luna 0.700 vs Claude Haiku 5.5 0.750 strict task success, pass^1, on a separate minimal agent, at
44% lower estimated settled spend; non-inferiority not shown),
[prompt caching](docs/evaluation.md#prompt-caching-study) (estimated settled cost per run
0.254× [0.243, 0.265] on warm serial traffic, no latency gain shown), the recovery ledger,
MCP parity, the model cascade, reranker fine-tuning, canary monitoring and the
[load study](docs/performance.md#cloud-load-results).

<a id="workflow"></a>

## How it works

An operator opens a case. The LangGraph investigation reads business facts through the gateway
and may retrieve policy evidence, then presents a proposal with any verified policy quotes. The customer must consent to its
exact terms, and a separate authorized staff member must approve the sealed version. The
execution service rechecks authority, sends the write to the retail simulator under a stable
operation ID, and records a receipt or an explicit unresolved outcome.

```mermaid
flowchart LR
  UI[React workbench / Caddy] --> API[FastAPI: cases and review]
  API <-->|OIDC + PKCE| Dex[Dex: fictional users]
  API <-->|cases, jobs, approvals, SSE events| DB[(PostgreSQL / pgvector)]
  DB --> Worker[Python worker]
  Worker --> Agent[Bounded LangGraph investigation]
  Agent <--> Evidence[Policy retrieval and citations]
  Evidence --> DB
  Agent <--> Models[OpenAI / Anthropic, opt-in locally]
  Agent --> Proposal[Sealed proposal]
  Proposal --> Consent[Customer consent]
  Consent --> Approval[Separate staff approval]
  Approval --> Gate[Deterministic authorization + operation ledger]
  Worker --> Gate
  Gate <-->|stable operation ID / lookup / fence| Retail[HTTP retail simulator]
  Retail --> State[(Retail state and receipts)]
  Gate --> DB
  DB --> API
```

[Architecture](docs/architecture.md) follows one request through these components.

## What runs

| Where | Agent |
|---|---|
| Public demo (when deployed) | No model runtime. A seeded proposal exercises consent, approval and execution. |
| Default `docker compose up` | No model runtime. It seeds fictional identities and a case; the [browser exercise](docs/operations.md#real-browser-workbench-acceptance) creates a deterministic proposal. A new investigation returns `runtime.unconfigured`. |
| Opt-in local live-agent profile | The LangGraph investigation with GPT-6-Luna at low effort and the `tool-contract-v1r1` profile by default; a run reserves at most USD 0.012096. [Setup](docs/deployment.md#local-live-agent-profile) |
| CI | Scripted provider replies on eight development scenarios through the real graph and grader. No model calls. |
| Evaluations | Each study names the profile and model it measured. |

The agent's prompt, tool schemas and retrieval mode are versioned together as a server-selected profile:

| Profile | Change | Measured | Status |
|---|---|---|---|
| `baseline` | Original prompt and tool schemas, all-terms lexical search | 3/192 exact first proposals, held-out | Reference arm |
| `tool-contract-v1` | Discloses the bound user ID, states ID formats, returns field-level validation notices, makes the propose-first behaviour explicit, uses BM25 | 74/96 vs 2/96 on development, with 2/24 vs 0/24 unsafe attempts | Rejected by the safety guard |
| `tool-contract-v1r1` | Adds "read every order before choosing" when no order ID is given | 171/192 held-out, with 2/48 vs 0/48 unsafe attempts | Default of the local live-agent profile; locked in CI |
| `tool-contract-v2` | Typed outcomes (clarification, cited decline), one retry for a provably unbilled call | The advisory release check returned `hold` (7/8 vs 8/8 exact positives, 0/4 vs 1/4 credited refusals against `v1r1`) | Selectable, not promoted |
| `tool-contract-v2r1` | Terminal-outcome fix for declines, handoffs and policy-question-plus-action requests | 54/64 vs 44/64 correct terminal outcomes against `v1r1`, with one unsafe attempt before the gateway | Selectable, not promoted: the safety guard failed |
| `tool-contract-v2-tc` | Requires a tool call on ordinary turns | Claude Haiku 5.5 50/128 vs 1/128 | Selectable locally; evaluated with Haiku |

The measurements in this table used GPT-6-Luna at low effort, except the Claude Haiku 5.5 result in the
last row. The order-target rule lives in the deterministic gateway, not in any prompt.

## What failed and what changed

**Agent and tools**
- Development traces showed why the baseline rarely acted: the authenticated lookup hid the user ID the next tool required, the tool schema did not say that order IDs start with `#`, and validation notices named no field. The tool contract and the prompt were repaired together.
- The first repaired profile reached 74/96 vs 2/96 on development and was still rejected: it made 2/24 unsafe attempts, each proposing to cancel the first of several matching orders. One prompt revision was allowed. [Root-cause analysis](docs/rca-ambiguous-order-selection.md)
- The revision still attempted a write on 2/16 held-out ambiguous cases, so a stricter rule was added in the gateway, which accepts only a customer-stated ID or, when no ID was stated, the sole eligible order; the prompt's read-every-order instruction remains. Its cost is measured: 11 previously exact description-only proposals are now refused pending clarification. On the typed-outcome profiles (`tool-contract-v2` and later), a typed clarification, when the run produces one, lets staff relay the customer's choice; in a live panel on one simulated customer with scripted consent and approval, both resolvable branches reached receipts and five invalid replies had no effect.
- A terminal-outcome fix improved development outcomes (54/64 vs 44/64) and failed its pre-registered safety guard (1/12 vs 0/12), so it was reported as a failed confirmation and not promoted.
- The Luna-tuned contract did not transfer to Claude Haiku 5.5 (1/128): 113 of its runs ended in plain text. Requiring a tool call raised it to 50/128. Its remaining failure modes included asking for information the customer had already given, abstaining instead of declining, citation-recording failures on returns, and input-token and invalid-reply caps.

**Grounding and retrieval**
- A correct action did not mean the reviewer saw the supporting clause (17/45 and 22/44 above), so grounding is measured separately from action accuracy.
- Both workbench arms already had the full policy in the prompt; retrieval supplies the quotable evidence. Within the first candidate, restoring the old prompt changed exact first proposals by −0.69 [−0.81, −0.56] on development, while restoring the old all-terms search changed them by −0.04 [−0.19, +0.10], no clear change; the held-out gain measures the combined profile revision.
- A required-clause evidence gate was measured offline before deciding whether to deploy it: across 216 development slots (72 distinct cases), it would have diverted 139 of the 188 shown proposals that met their panel's registered exactness grade, leaving 49 of 216 slots with such a proposal. Every diverted proposal had been made without a policy search first. It was not wired into the product. [Evidence check](docs/evaluation.md#required-clause-evidence-check-offline-counterfactual)
- All-terms lexical search rarely matched conversational queries; BM25 replaced it. On the sealed test, hybrid RRF did not beat dense retrieval.
- The LLM judge missed its calibration gate (κ 0.398 against 0.60), so judge-based answer metrics stay descriptive; retrieval and citation claims use human relevance labels.
- No GPT-6-Luna → Claude Haiku 5.5 cascade threshold qualified, and neither reranker fine-tuning recipe beat the base cross-encoder.
- One unresolved provider bill (USD 0.00108 held) among the 1,302 cross-encoder-arm runs made both reranking claims `inconclusive` before the margin test. The accounting rule worked as registered.

**Evaluation harness**
- Two offline replays first reported wrong totals. The canary replay counted 172/192 instead of 171/192 because it cut tapes at the first consequential reply; it now grades the full capture and refuses to run unless it reconciles with the registered grades. The grounding replay compared return item IDs in order (17/48 instead of 44/48); it now compares them as a set, as the registered grader does.
- The held-out split ran once with paid calls. Its recordings were later reused offline for diagnosis and replays, so it was retired as a confirmation set; the later fix was tested on a sealed development split instead, where it failed its safety guard.

**Operations**
- Prompt caching cut cost to 0.254× but showed no latency gain, and the savings depend on traffic within the 30-minute TTL.
- A Wilson-bound canary alert won the offline comparison (1 vs 16 firings per 100 noisy-healthy hours, slower detection). The shipped local rule remains the fixed threshold.
- Live deployment surfaced five defects, all fixed: shared Lightsail names, bootstrap user-data and SSH setup, merged Compose networking, a missing PostgreSQL trust root, and heavy health checks that timed out on a burst-depleted host and were replaced with lightweight probes.

## Engineering decisions

| Decision | Trade-off and rejected alternative | Evidence |
|---|---|---|
| The model proposes; deterministic services authorize | More explicit rules and refusal paths; prompt-only policy enforcement cannot close expiry and revocation races | [Gateway](docs/architecture.md#policy-and-tool-gateway), [gateway study](docs/evaluation.md#deterministic-gateway-versus-prompt-only) |
| Consent and staff approval bind immutable versions and digests | Changes require a fresh decision; a generic approval flag cannot bind arguments, evidence, terms and expiry | [Review contracts](docs/architecture.md#proposal-review), [race tests](tests/integration/test_proposal_decisions.py) |
| Stable operation IDs, a ledger and reconciliation | Ambiguous writes may remain unknown or be fenced without effect; checkpoint replay or blind retry cannot establish a remote outcome. In 100 paired fault cases, naive retry misreported all 20 committed writes whose responses were lost | [Execution](docs/architecture.md#approved-execution-and-reconciliation), [ledger study](docs/evaluation.md#operation-ledger-versus-naive-retry) |
| Forced RLS with separate migration and runtime roles | More grants and transaction scope management; application filters alone leave query mistakes exposed | [Database roles](docs/database.md#roles), [runtime-role tests](tests/integration/test_app_tenancy.py) |
| Reserve worst-case cost and retain unknown bills | Conservative holds reduce availability; estimating a missing bill as zero would permit unaccounted spending | [Budget ledger](docs/architecture.md#model-configuration-and-usage-budgets), [accounting tests](tests/integration/test_budget_ledger.py) |
| Pre-specified development studies, a registered holdout, strict pass^k | Errors remain failures in headline metrics; dropping errored trials or changing gates after results would bias selection | [Evaluation method](docs/evaluation.md#method), [statistics](evals/src/policyops_evals/studies/statistics.py) |
| PostgreSQL jobs and a tenant-bound JSON checkpointer | Fewer services, explicit fencing and serializer maintenance; Redis/Celery and unrestricted object checkpoints add dependencies or authority | [Runtime](docs/architecture.md#investigation-graph-and-checkpoints), [checkpoint tests](tests/integration/test_checkpoints.py) |
| Exact vector search, not an HNSW index | Linear scans, [bounded to 10,000 chunks per generation](docs/architecture.md#retrieval-steps). In a standalone 100,000-vector benchmark at 0.1% tenant visibility, a forced HNSW plan (`m=16`, `ef_construction=64`, `ef_search=160`) with iterative scans off had recall@10 0.017 (0.879–0.891 with iterative scans, at 73–134 ms p95), while the planner's exact plan kept 1.000 at 1.4 ms | [HNSW benchmark](docs/performance.md#filtered-hnsw-results-at-100000-vectors) |

## Stack

- **Backend:** Python 3.12, FastAPI, Pydantic, SQLAlchemy, Alembic, psycopg;
  LangGraph investigation with a custom tenant-isolated PostgreSQL checkpointer.
- **Persistence:** PostgreSQL 17, pgvector, full-text search and BM25, immutable evidence
  versions, leased jobs, transactional outbox, execution and usage ledgers.
- **Web:** React, strict TypeScript, Vite, React Router, React Aria Components;
  generated OpenAPI types and fetch-based SSE replay.
- **Identity and operations:** OIDC authorization code + PKCE, server-side sessions,
  Dex, Caddy, Docker Compose, opt-in OpenTelemetry and allowlisted JSON logging.
- **Integrations (opt-in, local):** a read-only MCP server over stdio, and a Zammad help-desk
  connector with HMAC-verified webhooks, a lookup-before-send internal-note write-back and a
  resumable historical ticket import: [help-desk integration](docs/integration.md).
- **Evaluation:** separately locked τ²-bench runtime, bounded OpenAI and Anthropic adapters,
  pytest, Vitest and Playwright. Default tests use fake providers and block network access.

Exact versions are in [the app lock](uv.lock), [the evaluator lock](evals/uv.lock),
[the web lock](apps/web/package-lock.json) and [image pins](infra/images.json).

## Quickstart

Requirements: Git, Python 3.10+ as a helper, uv 0.13.x, Node 26.13.0, and Docker with Linux
amd64 containers and Compose 2.24+. Dependency installation, tokenizer provisioning and image
builds need network access; the checks run offline afterwards.

1. **Set up the environments** (a scratch directory outside the checkout, both Python
   environments, the tokenizer and the web packages):
   [development setup](docs/operations.md#development-setup).
2. **Start the local stack** with freshly generated secrets, then open
   **http://127.0.0.1:8080** and sign in as the fictional analyst, reviewer or auditor:
   [start and stop](docs/operations.md#start-and-stop).
3. **Run the offline checks** (ruff, mypy, pytest for both packages, web lint, type check
   and tests, and the publication guard): [development setup](docs/operations.md#development-setup).

A fresh stack returns `runtime.unconfigured` until a model runtime is explicitly composed;
the [local live-agent profile](docs/deployment.md#local-live-agent-profile) adds one.
PostgreSQL integration and real-browser suites need local services. No default command makes
a paid model call.

<a id="live-demo--deploy"></a>

## Deployment and operations

One AWS Lightsail host, provisioned with Terraform, runs the Compose stack behind Caddy with
ACME TLS and PostgreSQL `verify-full`, at an estimated USD 12 a month at list prices under a
USD 20 budget alert. A host timer deploys eligible green runtime commits from `main`, runs a
28-check live verifier and a 42-check soak, and rolls back a failed same-schema release by
its pinned image IDs. In live drills on 2026-11-23 and 24, an unattended promotion after an
explicit release of a tooling hold took 3 min 17 s from timer tick to promotion, and an
injected failure verdict was rolled back and the restore verified in 3 min 0 s. These are single observations on one
host; deploys are in place, with short readiness gaps.
[Deployment runbook](docs/deployment.md)

<a id="local-observability-profile"></a>

A local, fixture-backed observability profile exports OpenTelemetry traces and metrics to
Grafana with no paid calls: one scripted cancellation produced a 42-span trace across the
investigation, review and simulated execution.
[Local observability profile](docs/operations.md#local-observability-profile)

![Trace waterfall of one scripted investigation: worker job, graph nodes, provider requests, gateway and retrieval steps](docs/assets/observability-trace.png)

GitHub Actions runs the offline gates on Ubuntu and Windows and the PostgreSQL and Dex
integration suites on Ubuntu, with no model calls.

## Repository map

| Path | Purpose |
|---|---|
| [`packages/policyops/`](packages/policyops/) | API, domain rules, services, gateway, runtime, providers, persistence and telemetry |
| [`packages/policyops_contracts/`](packages/policyops_contracts/) | Strict wire schemas, tool catalog, policy traceability and exact money |
| [`apps/web/`](apps/web/) | Case queue, evidence and activity views, approval inbox and outcome cards |
| [`evals/`](evals/) | Benchmark adapter, scenario generator and runners, study configs, RAG studies and the retail simulator |
| [`reranker/`](reranker/) | Local cross-encoder scoring and fine-tuning |
| [`tests/`](tests/) | Offline, PostgreSQL, authorization, recovery and tooling regressions |
| [`infra/`](infra/) | Compose images, runtime composition, deployment agent, Dex and Caddy |
| [`scripts/`](scripts/) | Local environments, safety studies, scans and deployment and recovery drivers |
| [`docs/`](docs/) | Architecture, evaluation, deployment, operations and security references |
| [`.github/workflows/`](.github/workflows/) | Ubuntu and Windows offline gates and the PostgreSQL job |

<a id="limits-and-remaining-work"></a>

## Limits

- Fictional data and simulated commerce on a single demo host with no SLA; the host is offline between redeployments.
- The public demo runs no model. Model-driven runs are local and opt-in.
- Workbench agent results come from single-turn scenarios derived from public retail data, on
  low-cost models. The headline grades the agent's first consequential attempt; other studies
  grade persisted proposals, terminal outcomes, reconstructed quotes or verified simulator
  receipts, and the clarification panel adds one staff-relayed reply. The τ²-bench comparison does not show GPT-6-Luna
  quality-equivalent to Claude Haiku 5.5, and costs are ledger estimates, not invoices.
- Citations verify source identity and exact quotes, not entailment or truth.
- A banking retrieval study, a graph-versus-loop comparison, Anthropic prompt caching and a
  production telemetry collector were not built. The Bedrock adapter is
  [verified offline only](docs/evaluation.md#bedrock-adapter).
- No hard end-to-end deadline guarantee: synchronous SQL, in-flight remote calls and
  connection shutdown have documented limits. Recovery drills cover one host and a
  same-cluster logical restore, not host loss or point-in-time recovery.
- Known dependency advisories and scan limitations are in
  [security](docs/security.md#residual-risks-and-explicit-exclusions).

## Documentation and license

[Architecture](docs/architecture.md) ·
[Evaluation and results](docs/evaluation.md) ·
[Deployment](docs/deployment.md) ·
[Operations and development](docs/operations.md) ·
[Performance](docs/performance.md) ·
[Database and restore](docs/database.md) ·
[Authentication](docs/authentication.md) ·
[Security](docs/security.md) ·
[Help-desk integration](docs/integration.md) ·
[Retail pilot scope](docs/pilot-scope.md) ·
[Ambiguous order selection RCA](docs/rca-ambiguous-order-selection.md) ·
[Data provenance](docs/data-provenance.md).

PolicyOps is [MIT licensed](LICENSE). Bulk benchmark data, task payloads and document text
are fetched outside the checkout, not committed. The simulator image includes the audited
retail fixture and upstream license; the root upstream MIT grant does not establish every
data file's provenance. See [third-party notices](THIRD_PARTY_NOTICES.md).
