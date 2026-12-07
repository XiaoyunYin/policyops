# Performance: cloud load study and filtered HNSW benchmark

<a id="n10-cloud-results"></a>

## Cloud load results

Browse traffic was stable at **8 requests/s** in short trials, with mixed outcomes at **16 requests/s** and saturation at **32 requests/s**. The formal capacity bracket remains uncertified. The worker-loop A/B was **inconclusive**.

### Environment

Each session used one disposable Lightsail `small_3_0` system under test (SUT) in `us-west-2` with 2 vCPUs and 2 GB of RAM. The study targeted baseline CPU availability. Observed SUT burst credits started at 0% and reached at most 1.98% in session 1 and 0.11% in session 2. The same-region `nano_3_0` generator drove session 1 and the initial A/B sequence. After two send-lag aborts on nano, the generator was replaced with `micro_3_0` and the full sequence was restarted. [Lightsail bundle specifications](https://docs.aws.amazon.com/lightsail/latest/userguide/amazon-lightsail-bundles.html)

Session 1 used release `1d70f97`. Both A/B arms used the same image from `ee5895b`. The workstation's five TCP connect measurements (31.7–39.3 ms) were excluded. Session 1 used about 7.7 instance-hours, and session 2 used 5.1, including the aborted sequence and generator replacement. Both sessions were torn down. The total was about 12.8 instance-hours and $0.15 at Lightsail list rates, before any billing credits. [Lightsail pricing](https://aws.amazon.com/lightsail/pricing/)

The retail API and packaged worker used fictional data without provider or model calls. This cloud study did not measure approximate vector search. The standalone filtered HNSW benchmark below covers it.

### Browse capacity (W1)

The table gives the p95 for successful browse requests, including partial observations from invalid trials. The study ran no qualifying soak, so these are short-run burst observations. Among passing 8 and 16 rps trials, estimated credit burn ranged from −0.43 to +2.76 percentage points/hour. Negative values indicate credit accrual.

| Offered rps | Attempt | Browse p95 (ms) | Outcome |
|---:|---|---:|---|
| 1 | Sweep | 24.2 | Passed |
| 2 | Sweep | 30.3 | Passed |
| 4 | Sweep | 35.4 | Passed |
| 8 | Sweep | 39.6 | Passed |
| 8 | Repeat 1 | 30.5 | Passed |
| 8 | Repeat 2 | 38.0 | Unverified. All 1,440 requests succeeded. An operator SSH timeout lost the credit readings, and the PostgreSQL sampler series had a coverage gap. |
| 8 | Repeat 3 | 37.8 | Passed |
| 16 | Sweep | 36.0 | Passed |
| 16 | Repeat 1 | 45.5 | Passed |
| 16 | Repeat 2 | 212.6 | Invalid. The sampler timed out during SUT degradation, truncating the run. The driver logged 39 deadlines. |
| 16 | Repeat 3 | 102.4 | Invalid. The generator aborted at 6.92 ms send-lag p99 against the 5 ms limit. |
| 32 | Sweep | 41.5 | Invalid. Repeated readiness loss, request deadlines and a sampler timeout. |
| 32 | Replacement | — | Invalid. A sampler timeout and generator send-lag abort left no successful measured requests. |

The three 8 rps repeats had a median p95 of 37.8 ms and a range of 30.5–38.0 ms, including the unverified repeat. The two passes at the 16 rps boundary had a median of 40.7 ms and a range of 36.0–45.5 ms. Peak sampled CPU steal reached 74.8% in the first 32 rps attempt and 77.3% in its replacement. Both attempts starved the sampler, whose subprocess timed out. The reporter treated the incomplete checker output from the first aborted 32 rps attempt as a correctness stop and withheld the formal bracket. The checker recorded no correctness violations in either attempt.

### Stream hold (W2)

All 50 SSE streams held through the test, with one reconnect per stream around 300 s. The checker reconciled event continuity with the database and recorded no violations. All 360 background browse requests succeeded at 2 rps with 58.4 ms p95. The stage is **unverified** because the PostgreSQL sampler series had a coverage gap.

### Simultaneous write batches (W3)

Each batch ran with 2 rps of background browse traffic. Decision HTTP p95 includes all recorded decision attempts. Approval-to-terminal p95 describes the observed completions, including the partial samples in invalid trials.

| Batch size | Attempt | Completed / offered | Approval-to-terminal p95 (s) | Decision HTTP p95 (ms) | Outcome |
|---:|---|---:|---:|---:|---|
| 1 | Sweep | 1/1 | 4.08 | 34 | Passed |
| 1 | Repeat 1 | 1/1 | 3.10 | 38 | Unverified. PostgreSQL sampler gap. |
| 1 | Repeat 2 | 1/1 | 4.09 | 38 | Passed |
| 5 | Sweep | 4/5 | 12.34 | 91 | Failed. Terminal latency and dispatch miss. PostgreSQL sampler gap. |
| 5 | Repeat 1, reseeded | 3/5 | 10.19 | 69 | Invalid. Generator send-lag abort. |
| 5 | Repeat 2 | 4/5 | 12.23 | 99 | Failed. Terminal latency and dispatch miss. |
| 5 | Repeat 3 | 4/5 | 12.60 | 95 | Failed. Terminal latency and dispatch miss. |
| 20 | Sweep | 5/20 | 22.44 | 127 | Invalid. Generator send-lag abort. |

For batch 1, the median and range across all three observations were 4.08 s (3.10–4.09 s) to terminal and 38 ms (34–38 ms) for decisions. The three batch-5 attempts that passed the generator validity gate had a median of 12.34 s (12.23–12.60 s) to terminal and 95 ms (91–99 ms) for decisions.

Simultaneous release exposed a generator limit. Each generator-valid session-1 batch of five missed one dispatch out of five offers, with an allowance of zero. This alone fails the stage, and those batches also exceeded the 10 s terminal limit. The checker verified zero effects for the undispatched cases and the reporter counted zero started-workflow failures. The invalid repeat of batch 5 and the invalid batch of 20 missed two and 15 dispatches, respectively, and exceeded the 5 ms send-lag p99 limit.

Wave seeding failed before timed load at the first 0.1 workflow/s stage, twice for the third batch-1 repeat, and once for the first batch-5 repeat. Each failed with `simulator initialization failed`. The batch-5 repeat subsequently seeded on a fresh volume and produced the invalid trial above. In session 2, the first throwaway `initialize()` after a fresh start timed out and the retry succeeded. This establishes a cold-start timeout in that setup. The underlying cause is undetermined. The rest of the rate ladder has no timed results.

### Worker cadence diagnosis

Approval-to-terminal p95 rose as more approvals were released together. A separate signal came from the sampler. Across the batch-1, batch-5 and batch-20 sweeps, peak due-job counts were 1, 4 and 5, and the oldest due job reached 0.94, 7.05 and 15.64 s, respectively. Median host CPU idle time was about 86% in all three windows. The batch-20 timing and queue samples are diagnostic because the stage aborted.

The packaged loop claims one job and one execution per pass (`batch=1`) and unconditionally waits 1 s between passes. This cadence can leave work waiting even while CPU is available. The candidate keeps the batch size and starts another pass immediately after work, with a periodic yield. It is opt-in and defaults off. Before the A/B, the prediction for batch 5 at 2 rps browse was a reduction of at least 20% in approval-to-terminal p95 in every pair, from about 12 s to 4–6 s, with lower oldest-due age. Decision and browse p95 were predicted to rise by at most 20%, with correctness and success counts preserved.

### Worker-loop A/B

The predeclared five-pair gate was **inconclusive**. Only pair 5 was complete and valid. A workstation-side orchestrator moved the workstation copies of the aborted sequence's artifacts aside and left stale sampler outputs on the SUT. The sampler refused to overwrite them, so three restarted trials never reached stage start. Two other A trials were invalid on generator send lag. Pair 5 also missed the success-count guardrail because B completed four workflows and A completed five.

The table is descriptive. A is the default loop and B enables drain. A timed trial can have valid generator and sampler evidence and still fail the workload rule. The aborted nano sequence is excluded from the pairs. It ended during setup of the next trial after a generator SSH timeout.

| Generator | Arm / trial | Completed / offered | Approval-to-terminal p95 (s) | Decision HTTP p95 (ms) | Outcome and validity |
|---|---|---:|---:|---:|---|
| Nano | A1 | 3/5 | 9.18 | 65 | Invalid. Generator send lag. |
| Nano | B1 | 5/5 | 5.24 | 138 | Unverified. Sampler coverage gap. |
| Nano | B2 | 3/5 | 4.13 | 64 | Invalid. Generator send lag. |
| Nano | A2 | — | — | — | No stage. Generator SSH timeout during setup. |
| Micro | A1 | — | — | — | No stage. Stale SUT sampler output. |
| Micro | B1 | — | — | — | No stage. Stale SUT sampler output. |
| Micro | B2 | — | — | — | No stage. Stale SUT sampler output. |
| Micro | A2 | 4/5 | 11.31 | 115 | Failed. Terminal latency and dispatch miss. Sampler coverage gap. |
| Micro | A3 | 3/5 | 10.20 | 122 | Invalid. Generator send lag. |
| Micro | B3 | 4/5 | 5.20 | 101 | Failed. Dispatch miss. Sampler coverage gap. |
| Micro | B4 | 4/5 | 6.23 | 99 | Valid. Failed on dispatch miss. |
| Micro | A4 | 4/5 | 11.17 | 102 | Invalid. Generator send lag. |
| Micro | A5 | 5/5 | 14.31 | 141 | Valid. Failed on terminal latency. |
| Micro | B5 | 4/5 | 5.25 | 115 | Valid. Failed on dispatch miss. |

Each generator-valid micro trial with 4/5 completions had one dispatch miss against an allowance of zero. A5 had zero misses. The reporter counted zero started-workflow failures in every restarted trial that ran. **No worker-loop effect is claimed.** A certified rerun would need a larger generator validated at simultaneous release, clean SUT output paths, and all five counterbalanced pairs with matched workload, seed and credits in the predeclared 0–10% band. It would also need complete sampler and checker evidence and preserved success counts.

### Limitations

The bracket depends on a single burstable SUT per session, short trials and synthetic traffic. The study covered one stream count and a subset of the write matrix. The sampler can lose evidence under CPU starvation, and small generators can drop simultaneous offers before the SUT sees them. The cloud orchestrator used for the study is outside this repository. These observations do not establish sustained capacity, production traffic performance or a service-level objective.

<a id="n16-filtered-hnsw-protocol"></a>

## Filtered HNSW protocol

The filtered HNSW benchmark measures cosine nearest-neighbor recall and client latency on a standalone PostgreSQL table with forced workspace and ready-generation RLS. Live PolicyOps ranks documents by their best eligible chunk. Exact dense search preserves that ranking on the 4,110-passage MultiDoc2Dial corpus without maintaining an approximate index.

- **Corpus.** Use the pinned Supabase Simple English Wikipedia OpenAI archive. The fetcher verifies the published SHA-256 and retains the card and original licence privately. Import only source IDs and 1,536-dimensional `text-embedding-ada-002` vectors under the embeddings' MIT grant. The source article text is covered by Wikipedia CC BY-SA and is discarded during parsing. Keep the archive and raw evidence outside the checkout. These document embeddings measure index mechanics and differ from the live `text-embedding-3-small` embeddings. [Dataset card](https://huggingface.co/datasets/Supabase/wikipedia-en-embeddings) · [Pinned archive checksum](https://huggingface.co/datasets/Supabase/wikipedia-en-embeddings/commit/a46c85b41829b8c94ec939e1402c3f45133cd717) · [Original licence](https://huggingface.co/datasets/Supabase/wikipedia-en-embeddings/blob/main/Original_License)
- **Sampling and visibility.** Reserve 500 queries by seeded source-ID hash, then select 100,000 indexed vectors and optionally extend the same prefix to 200,000. Use the same insertion order and queries in both physical layouts. One layout places all vectors in one ready workspace. The other hash-assigns exactly 10%, 1% and 0.1% to three ready workspaces and places the remainder in a filler workspace. Tenant placement is independent of vector content, which stresses post-filtering. The table owner also queries the shared graph in the filtered layout as an unfiltered control.
- **Truth.** Before building an HNSW index on a loaded layout, query exact cosine distance as the application runtime inside `workspace_transaction`, or as the table owner for its control. Sort by distance plus zero and source ID. Keep eleven neighbors to detect ties touching or crossing rank ten. Cross-check 50 deterministically chosen queries per scope with float32 NumPy brute force. Keep the exact PostgreSQL ranking authoritative when numerical differences fall within the registered tolerance at the cutoff.
- **Plans.** Use the pinned PostgreSQL 17.11 and pgvector 0.8.7 image in a disposable, owned local Docker environment. Per physical layout and size, build three `vector_cosine_ops` graphs at `m=16, ef_construction=64` and one at `m=32, ef_construction=128`. Sweep `ef_search` at 20, 40, 80, 160 and 400 with iteration off, strict and relaxed. Query with bare cosine distance ordering and a limit of ten. Re-sort the materialized relaxed candidates. Capture untimed `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, FORMAT JSON)` for the first query in each cell and pass. An executed node must name the HNSW index for the cell to count as HNSW. Report exact when the planner picks an exact path. Keep diagnostics with competing plan methods discouraged distinct from natural planner cells. Exact has both the natural baseline and a B-tree preference diagnostic for selective tenants, with actual index use taken from the plan.
- **Timing.** Run the 100k build pilot first and use its sampled container memory and graph-spill notices to set the study budget. Run three seeded, shuffled passes per independent build with one active warm client. Use a small untimed warm-up prefix per cell. Time only execute through fetch and retain IDs, distances, milliseconds, errors and plan digests for each query. Missing neighbors contribute zero recall. Report scheduled samples, errors, short results, recall@10, and nearest-rank p50 and p95 latency. Report the median and min–max across passes, without a confidence interval. Record the hardware, Docker VM allocation, database versions, settings, build time, heap and TOAST sizes, index size, configured worker cap and sampled peak cgroup memory including file cache.

The versioned protocol and benchmark-only DDL live in `evals/ann/`. Run `scripts.n16_ann_fetch`, `scripts.n16_ann_benchmark` and `scripts.n16_ann_report` as Python modules from the checkout root through `scripts/devenv.py`. Use the evaluator's frozen uv environment for NumPy. The runner also accepts `--fixture` for a 2,000-vector smoke with one build and pass per layout. At 0.1% visibility the fixture has two eligible rows. The optional MultiDoc2Dial development replay requires both an existing generation and cached query vectors. Its labelled recall@5 comparison remains unverified until that cache-backed replay is run.

<a id="n16-100k-results"></a>

### Filtered HNSW results at 100,000 vectors

The run completed both layouts at 100,000 vectors on one Windows 11 host with 32 logical CPUs and a
12 GB Docker Desktop WSL2 VM. With about 5 GB of host memory free at setup, the run reduced the
predeclared container memory, shared memory and `maintenance_work_mem` settings from 4,096 MiB,
1,280 MiB and 1,024 MB to 3,072 MiB, 1,024 MiB and 768 MB, respectively. The parallel maintenance
worker cap was zero. Host free memory dropped to 0.35 GB around 12:55 local and Windows paged the
client. An unrelated offline test suite overlapped the filtered layout from about 16:25 to 16:42 local.
The run recorded revision `dbb96c5` with a modified working tree: the corpus reader already read the
`text-embedding-ada-002` field. The committed reader differs from the one that ran only by a code comment.

**Builds.** Every index was 819,208,192 bytes. Sampled peak container memory, including file cache,
ranged from 3,004.7 to 3,071.9 MiB. The reported container lifetime high-water mark reached the 3,072 MiB
cap, and the builds recorded no graph spills. The table gives build time in seconds as median [min, max]
for the repeated graph and elapsed time for the single build per layout at the larger setting.

| Layout | `m / ef_construction` 16 / 64 | `m / ef_construction` 32 / 128 |
|---|---:|---:|
| Filtered | 62.783 [62.090, 64.735] | 181.843 |
| Single workspace | 63.536 [61.786, 63.548] | 165.389 |

Search entries give the median [min, max] across started passes for the observed plan. Latency is
client execute-through-fetch p95 for successful queries. Recall@10 is over all scheduled queries.

**Unfiltered owner control.** With iteration off, increasing `ef_search` improved recall and raised
latency for both graphs. At each `ef_search`, the higher `m` and `ef_construction` setting improved
recall and took longer.

| `ef_search` | 16 / 64 recall@10 / p95 ms | 32 / 128 recall@10 / p95 ms |
|---:|---|---|
| 20 | 0.926 [0.919, 0.927] / 2.198 [2.073, 2.775] | 0.968 [0.968, 0.968] / 2.921 [2.837, 3.263] |
| 40 | 0.962 [0.959, 0.963] / 2.749 [2.645, 3.113] | 0.986 [0.986, 0.986] / 3.936 [3.861, 4.185] |
| 80 | 0.982 [0.981, 0.984] / 3.885 [3.751, 4.533] | 0.995 [0.995, 0.995] / 6.061 [5.733, 6.146] |
| 160 | 0.991 [0.991, 0.991] / 6.261 [5.646, 6.555] | 0.998 [0.998, 0.998] / 9.343 [9.297, 10.024] |
| 400 | 0.998 [0.998, 0.998] / 11.233 [10.904, 12.826] | 0.999 [0.999, 0.999] / 19.131 [18.466, 20.206] |

**Tenant-filtered RLS.** Across the sweep, the natural planner chose B-tree access plus exact sort at
1% and 0.1% visibility and kept recall at 1.000 with iteration off, strict or relaxed. At 10% visibility,
both planners chose HNSW for the approximate query. The table holds the graph at 16 / 64 and `ef_search`
at 160 to compare iteration modes. Every `prefer-hnsw` entry used HNSW.

| Visible share | Iteration | Natural plan | Natural recall@10 / p95 ms | `prefer-hnsw` recall@10 / p95 ms |
|---:|---|---|---|---|
| 10% | Off | HNSW | 0.970 [0.970, 0.971] / 6.330 [6.117, 6.904] | 0.970 [0.970, 0.971] / 6.372 [6.054, 7.086] |
| 10% | Strict | HNSW | 0.974 [0.974, 0.975] / 6.653 [6.388, 7.848] | 0.974 [0.974, 0.975] / 6.633 [6.328, 7.699] |
| 10% | Relaxed | HNSW | 0.975 [0.975, 0.976] / 6.661 [6.187, 7.771] | 0.975 [0.975, 0.976] / 69.717 [68.746, 76.845] |
| 1% | Off | B-tree + exact sort | 1.000 [1.000, 1.000] / 4.479 [4.292, 5.681] | 0.162 [0.162, 0.162] / 6.327 [6.048, 7.181] |
| 1% | Strict | B-tree + exact sort | 1.000 [1.000, 1.000] / 4.486 [4.134, 5.804] | 0.945 [0.944, 0.946] / 33.032 [31.987, 37.371] |
| 1% | Relaxed | B-tree + exact sort | 1.000 [1.000, 1.000] / 4.663 [4.259, 5.293] | 0.977 [0.975, 0.977] / 96.368 [95.209, 107.684] |
| 0.1% | Off | B-tree + exact sort | 1.000 [1.000, 1.000] / 1.406 [1.301, 2.131] | 0.017 [0.017, 0.017] / 10.564 [10.362, 11.452] |
| 0.1% | Strict | B-tree + exact sort | 1.000 [1.000, 1.000] / 1.370 [1.270, 1.574] | 0.879 [0.876, 0.880] / 72.764 [72.297, 80.840] |
| 0.1% | Relaxed | B-tree + exact sort | 1.000 [1.000, 1.000] / 1.411 [1.316, 2.041] | 0.891 [0.888, 0.891] / 133.729 [132.128, 145.399] |

At that setting, forcing HNSW with iteration off returned fewer than ten neighbors for all 500 queries per
pass at 1% and 0.1% visibility. At 10%, both planners recorded a median of 17 short queries per pass
[17, 18] with iteration off. At 1% and 0.1%, strict and relaxed scans restored most of the lost recall
at a latency cost. Both iterative modes eliminated short results at the settings shown.

**Exact baselines.** All exact rows had recall@10 of 1.000 [1.000, 1.000]. The owner used a sequential
scan and sort. The runtime baselines used B-tree access and exact sort. The table gives p50 / p95 in ms,
grouped by the graph build setting in the report.

| Scope | Planner | 16 / 64 p50 / p95 ms | 32 / 128 p50 / p95 ms |
|---|---|---:|---:|
| Unfiltered owner | Natural | 471.766 [470.221, 482.710] / 493.417 [486.742, 519.597] | 502.297 [483.713, 502.913] / 521.266 [502.625, 523.935] |
| Single workspace (100%) | Natural | 498.978 [489.362, 515.728] / 528.012 [506.668, 541.458] | 487.160 [486.601, 488.082] / 503.904 [500.952, 508.252] |
| 10% | Natural | 42.597 [42.283, 45.648] / 45.401 [43.863, 47.875] | 44.249 [43.510, 45.373] / 46.342 [45.828, 47.720] |
| 10% | `prefer-btree` | 43.383 [42.325, 46.408] / 46.001 [44.136, 48.776] | 44.655 [44.331, 46.564] / 46.703 [46.623, 49.096] |
| 1% | Natural | 5.555 [5.397, 5.993] / 6.305 [5.998, 7.152] | 5.626 [5.399, 5.927] / 6.523 [6.112, 6.973] |
| 1% | `prefer-btree` | 5.472 [5.374, 6.118] / 6.115 [5.899, 7.490] | 5.710 [5.542, 6.023] / 6.641 [6.223, 7.437] |
| 0.1% | Natural | 1.387 [1.329, 1.429] / 1.613 [1.519, 2.107] | 1.391 [1.346, 1.431] / 1.726 [1.672, 1.816] |
| 0.1% | `prefer-btree` | 1.382 [1.304, 1.600] / 1.561 [1.484, 2.179] | 1.415 [1.399, 1.421] / 1.656 [1.646, 1.759] |

The Wikipedia `text-embedding-ada-002` vectors differ from live embeddings. The optional 200,000-vector
extension was not run, and the cache-backed MultiDoc2Dial replay remains unverified. PolicyOps keeps
live dense search exact. Using HNSW with selective tenant filters would require iterative scan or
per-tenant partitioning to address short results. The benchmark exercised iterative scan on a shared graph.

## Targets and limits

- The live demo receives zero study traffic, including readiness and token probes. CD builds and probes share burst credits with visitors. Periodic seeding, reset, visitor writes and the public rate limit would change the workload during a trial.
- A dedicated loopback Compose project and volume are used for the harness pilot, correctness checks and query plans. Label those observations **workstation**. Record the hardware, Docker VM allocation, version and competing load.
- The SUT is one disposable Ubuntu 24.04 Lightsail `small_3_0` in `us-west-2`. Use the unchanged deploy script and public profile, then start a fresh study project with the load overlay. Record the release, image IDs, memory limits, swap, TLS and project name. Omit the CD agent and keep both demo timers disabled. The load overlay disables the public limiter for the main study and mounts the `policyops_auth_runtime` secret on the worker for the seed and check tools.
- The generator is a second disposable Ubuntu 24.04 host in the same region. Begin with `nano_3_0`, the smallest IPv4 bundle proposed for a Python process, six or seven sessions and at most 164 HTTP connections. Check the currently offered regional bundles and costs before provisioning. Keep that size only if the 32 rps and 100-stream validity pilots pass on it. Record generator CPU and send lag as the justification. A larger bundle requires the same checks and must fit the cap.
- Cap incremental spend at **$3** and total instance time at **16 instance-hours**. The time cap was raised from 10 instance-hours before session 2. Before applying, include the existing roughly $12/month demo host in the read-only AWS month-to-date check against **$20/month**. Defer or obtain approval if the total would exceed the budget. Tear down the same day and verify deletion of both instances and their static IPs. Keep provider credentials off both hosts.

Provision into a separate local backend and configuration directory under the study temp root. Retain the source layout `infra/terraform/aws` and `infra/deploy/bootstrap.sh.tftpl` in that directory. Copy `infra/load/budget_override.tf` into its `infra/terraform/aws` directory and set `name_suffix = "-load"`, `create_budget = false`, and `create_loadgen = true`. The override avoids moving the live budget to an indexed resource address. Initialize and plan with a dedicated state path and private variables. Review that the plan adds no budget and restricts SUT HTTPS on port 443 to the generator static IPv4 address and operator /32. Port 80 stays open to `0.0.0.0/0` in both plans for the redirect and ACME HTTP-01. The generator accepts the operator /32 on SSH only. In a separate live-state plan with the new variables left at defaults, verify that the six existing resources keep their addresses and arguments.

Use the stock IP-derived hostname and let Caddy obtain its trusted certificate over HTTP-01 on port 80. Confirm HTTPS readiness and the HTTP redirect. Preserve the default Caddy configuration and certificate storage when switching to the study project.

After provisioning, privately record the study run ID, instance name and IP-derived hostname. On the verified disposable instance, the operator provisions `/var/lib/policyops/hostname` and writes root-owned mode-0600 `/var/lib/policyops/n10-instance.json` with `run_id`, `instance`, `machine_id` from `/etc/machine-id` and `docker_id` from the local Docker daemon's `info --format '{{.ID}}'`. Before calling the deploy script or any host Compose command, run `python3 -B scripts/load_preflight.py --run-id "$N10_RUN_ID" --instance "$N10_INSTANCE" --hostname "$N10_HOSTNAME" --deny-host-file "$PRIVATE_DENY_HOST_FILE"`. The preflight checks that record, refuses denied hostnames and any `/var/lib/policyops/cd` entry, and verifies the Docker daemon over `unix:///var/run/docker.sock`. Stop on refusal. Run the deploy script with that `DOCKER_HOST` and use a wrapper that reruns the preflight before every `docker --host unix:///var/run/docker.sock compose` command, including teardown. Use the same endpoint for the sampler.

## Fixtures and auth

Start a fresh Compose project and database volume with the load overlay. The unchanged public deploy seeds a scenario, so switch to a fresh volume after deploy and before enrollment. Give the study project the recorded `n10-...` run ID, a fresh 32-byte hex token file without a trailing newline and an external denied-hostnames file. Set `POLICYOPS_N10_TOKEN_SHA256` to the token file hash and `POLICYOPS_N10_ISSUER` to the disposable Dex issuer, including `/dex` and the published port on loopback. On initial volume creation, the load-only PostgreSQL bootstrap hook writes a catalog marker binding the run ID, hash, issuer and application database name. After app bootstrap, use the guarded Compose wrapper to run `run --rm --no-deps load-init init` once. The initializer verifies the catalog marker and stored issuer before taking enrollment locks, checks the bootstrap rows, and grants the runtime roles read-only access to the enrolled identity. Both seeding and checking require the matching identity and reject hosts in the private deny list.

`infra.compose.loadseed base --seed 10` creates approximately 2,000 browsable cases per accessible workspace and a separate foreign canary. It uses the shipped fictional customer, seeded message counts of 1–20, and runtime repositories. Each accessible workspace has up to 100 browse proposals and waiting-input runs. Closed historical cases provide selectivity for the status filter. The three fixture users share the same roles across the two accessible workspaces and have no foreign membership. Retain the emitted manifest with actual case, message, run, proposal and event counts.

Before each write stage, use `infra.compose.loadseed wave` with the same seed, a stage-specific name, the scheduled workflow count including warm-up, and `--warm-slots`. It creates independent simulator state and a fresh 15-minute proposal per relevant case, with known refusal controls. An advisory lock serializes wave admission under the 900-binding cap. The expiry control has a persisted presentation and an elapsed proposal timestamp. Its worker expiry job is deferred past the control window. Use a fresh volume for each repeat, with the same logical wave name and seed. Keep the raw stage-start expiry observations. Treat a partial seed as a failed setup and use a fresh disposable volume for a rerun.

Pass the private denied IP and hostname lists on every invocation. For a non-loopback target, DNS must return exactly the privately recorded `--expect-ip` IPv4 address. The driver rejects any IPv6 answer and dials the checked numeric address with the original Host and TLS server name. It requires the overlay-only 32-byte hex token and verifies the limiter setting. The public profile has no token mount and answers 404 at the marker path. The generator makes no proxy or cross-origin redirect requests.

Setup uses the deploy verifier's real Dex form flow, paced at roughly one login per second. Each session has an in-memory cookie jar and selects a workspace through the API. It verifies `/me`, observes Origin and CSRF requirements, and sends expected context headers. The setup reports login latency separately and discloses three unique principals. Two demo Bob sessions provide the W3 race. Case pages use precomputed, server-issued bounded cursors in both workspaces, and depth is recorded per request. The client-IP header always comes from Caddy. The locked HTTPX client uses HTTP/1.1 and validates SSE frames using the shared wire contract.

## Workloads and pass rules

| Workload | Offered work | Stage rule |
|---|---|---|
| W1 browse | 1, 2, 4, 8, 16 and 32 rps. Absolute caps of 50 rps and 64 in flight. Twenty-slot shuffled blocks contain five case lists, three case details, three message pages, two case-proposal pages, five exact-version proposal details and two run snapshots. Each block adds one Bob inbox read within the overall offered rate. | p95 ≤500 ms, at least 99% of offered slots succeed within 2 s and achieved completion rate ≥95% of offered. |
| W2 SSE hold | 10, 25, 50 and 100 distinct nonterminal streams with 2 rps W1. Record time to headers, first event, heartbeat gaps, connection errors, reconnects and continuity. Reconnect requests resume with the last event ID. | W1 probe meets its rule. Each stream is reconciled with its database sequence and canonical payload digest. |
| W3 writes | 0.1, 0.2, 0.5 and 1 workflow/s with 2 rps W1. Analyst consent uses `If-Match` and a stable idempotency key. Bob reads the bound proposal and records a decision. Completion is observed via the terminal SSE event and receipt. Run separate batches of 1, 5 and 20 distinct cases, all released together after warm-up. | W1 probe meets its rule. All decision HTTP p95 ≤1 s and approval acknowledgement to terminal p95 ≤10 s. Allow at most ⌊1% × offered measured workflow slots⌋ dispatch drops. Require zero started workflow failures. |

The W3 dispatch accounting rule was adopted before any SUT measurement data was collected. Slots dropped as `missed_slot` or `overflow` stay in the offered denominator. The checker lists them under `not_dispatched` with their slot index and reason and verifies zero effects, including consent, decision or approval, execution, jobs and simulator version changes. Any effect is a correctness violation. Reports show measured dispatch misses and their allowance, warm-up drops, and started workflow failures across the stage. The send-lag p99 limit remains 5 ms. The workstation pilot requires zero W3 misses across all 26 offers, including two warm-up offers. At 0.5 workflows/s over a 180 s measurement window, 90 measured offers also give an allowance of zero. The allowance first reaches one at 100 measured offers.

All stages require zero correctness violations and no growing due-job backlog. Setup checks foreign REST and SSE canaries with all fixture sessions. Each limiter-off stage repeats one REST and one SSE canary during measurement and records them as instrumentation outside the workload mix. The checker verifies tenant isolation, race and replay outcomes, stale 409s, response-to-row accounting, exact database event sequences, terminal projections, local and simulator receipt hashes, and a simulator version increment of one per approved case. Before and after inventories cover decisions and approvals, executions, jobs in every state, and messages across both accessible workspaces and the foreign canary. The checker independently counts dead jobs, overdue queued jobs and expired leases in all three workspaces. A prior wave's expiry job may finish when the same run and proposal version have a matching persisted decision. Refusals require zero execution and no simulator version increment. The race cohort is 10% and replay cohort 5%, rounded with a minimum of one. The same reviewer identity uses two concurrent sessions and conflicting request reasons so the losing request encounters a genuine 409. The consent replay repeats the same key and body. Decision replay repeats the same bound request under the same reviewer identity. The expected byte-identical bodies and one audit row are checked for each logical write.

The versioned profiles are in `infra/load/`. Timed trial defaults are 60 s warm-up, 180 s measurement and 90 s drain. The short pilot uses workstation-only durations. Stop an exploratory workload at its first failing stage. Repeat the highest passing and first failing stages three times each. Report every planned attempt, including missing evidence and retries. For a capacity aggregate, use `--attempts` with a chronological JSON array of objects carrying `run`, `stage`, and `rate` (W1 rps). A correctness failure disqualifies the rate and stops subsequent trials. If a replacement is authorized after investigating the cause, append the retry using the same environment, full stage configuration, profile, target and seed, plus `replaces` (the original run label) and a `reason` recording the authorization. Retain both artifacts. Only a replacement with verified evidence clears the earlier failure. Replacement of invalid generator evidence uses the same record. Abort on a correctness failure, SUT OOM or restart, two consecutive readiness losses, measured send-lag p99 above 5 ms or generator CPU above 50%. The rate-limiter run expects public-rule 429s and is excluded from capacity.

Each offered slot has a precomputed monotonic intended time. At the first send, drop any arrival more than the smaller of 5 ms and a quarter of its period late. Late drops and in-flight overflow stay unsent. Their dispatch lateness contributes to the generator validity gate. Reports regenerate the schedule and require exactly one record for every warm-up and measured slot. Generator CPU evidence must cover the measured window at 1 s cadence, with a maximum 1.5 s gap and at least two distinct samples. The dispatcher does not queue load for a later burst. Latency for W1 is intended arrival through completion. W3 reports decision HTTP latency across all attempts, including expected 409s and errors, with a breakdown by status or no response. A missing or mismatched attempt latency row invalidates the stage before decision p95 is computed. Time from approval acknowledgement to terminal receipt is a separate metric. JSONL stores timing, status and bounded error codes. Unknown rule IDs are recorded as `unrecognized`. REST and SSE error responses must match the closed error envelope, including foreign-canary 404s. SSE evidence contains sequence, identifiers and a canonical payload digest. Extra fields in the closed event schema are a correctness violation. Every repeat is shown with median and range. Three repeats give no confidence interval.

## Reproduction and diagnosis

On the generator, from the study checkout:

```bash
python3.12 -m venv "$RUN/gen-venv"
"$RUN/gen-venv/bin/python" -m pip install --require-hashes --only-binary=:all: -r infra/load/requirements.txt
export PYTHONPATH="$PWD/packages/policyops_contracts/src"
"$RUN/gen-venv/bin/python" -B -m scripts.loadgen \
  --target "$SUT_ORIGIN" --expect-ip "$SUT_IPV4_FROM_PRIVATE_CONFIG" \
  --deny-ip "$LIVE_IP_FROM_PRIVATE_CONFIG" --deny-host "$LIVE_HOST_FROM_PRIVATE_CONFIG" \
  --token-file "$RUN/load-token" --password-dir "$RUN/fixture-users" \
  --manifest "$RUN/manifest.json" --profile infra/load/sweep.json --stage w1-8 \
  --run w1-8-trial --environment lightsail --output "$RUN/w1-8-trial.jsonl"
```

Repeat `--deny-ip` and `--deny-host` for all denied addresses and hostnames. Copy only the three public fictional password files to the generator. Use the same guarded driver from the workstation with `--rtt-only`, `--target`, `--expect-ip`, `--deny-ip`, `--deny-host`, `--token-file` and `--output` to record five TCP connect times to the disposable SUT. Exclude workstation RTT from the capacity result. Use `--rate` with repeat, soak and fix profiles, and `--rate 2 --workflow-rate <rate>` for a W3 repeat or fix comparison.

Start the standard-library sampler on the SUT before the generator's setup. Stop the generator immediately if the sampler exits nonzero or AWS shows a host fault. Run the checker inside the load worker after drain, using the exact seed manifest as the first stdin line followed by the client's unchanged JSONL. The report verifies the checker's SHA-256 against that JSONL.

```bash
sudo env DOCKER_HOST=unix:///var/run/docker.sock python3 -B scripts/load_sampler.py \
  --project "$COMPOSE_PROJECT_NAME" --seconds 400 \
  --token-file "$POLICYOPS_N10_TOKEN_FILE" --output "$RUN/w1-8-trial.sampler.jsonl"
cat "$RUN/manifest.json" "$RUN/w1-8-trial.jsonl" | "${compose[@]}" exec -T worker \
  python -B -m infra.compose.loadcheck check > "$RUN/w1-8-trial.check.json"
cat "$RUN/manifest.json" | "${compose[@]}" exec -T worker \
  python -B -m infra.compose.loadcheck explain > "$RUN/static-plans.json"
"$RUN/gen-venv/bin/python" -B -m scripts.load_report "$RUN/w1-8-trial.jsonl" --output-prefix "$RUN/report"
```

The sampler collects 1 s CPU, steal, iowait, memory and swap data, 5 s Docker stats and container state, 1 Hz PostgreSQL activity by app/auth application name, wait events and due-job age, and PostgreSQL counter snapshots for deltas. The report compares median due count and age in the first and last 30 measured seconds and checks the end-of-drain count. For certification, host and database observations must cover measured start through drain end at 1 s cadence with a maximum 1.5 s gap. Container observations must span the same interval at 5 s cadence with a maximum 6.5 s gap. Each series must bracket the window with the required measurement fields present. Counter deltas use complete snapshots bracketing measurement. A coverage gap leaves the stage unverified. Use an isolated diagnostic run for `pg_stat_statements`. Take `EXPLAIN (ANALYZE, BUFFERS)` outside timed runs after at least one real login. The checker captures the repositories' bound SELECTs for the case pages, messages, event poll, session lookup, roles, inbox and bindings. It runs the app SELECTs under runtime workspace scope and the identity SELECTs through the auth role.

Capture timestamped Lightsail `CPUUtilization` and `BurstCapacityPercentage` from the study's AWS account. Save adjacent `<trial>.credits.json` with `before` and `after` objects, each containing `utc` in ISO 8601, `CPUUtilization` and `BurstCapacityPercentage` as numbers. Both timestamps must be within the trial, from generator setup through stage end, with `before` at or before measured start and `after` at or after measured end. For a soak, also include `samples` in the same format at 60 s intervals, covering the entire measured interval. Preserve the AWS datapoints and measure clock alignment. Use a passing 30-minute W1 soak with no credit decline to support a sustained headline. Otherwise label the result burst and report credit burn in percentage points per hour. Publish a passing/failing bracket, or a lower bound when the configured sweep ceiling passes.

A fix requires a repeated knee, two independent signals supporting one mechanism, and a predicted effect written down before measuring. Look for worker cadence with due-job age and receipt lag, or database round trips and pool pressure with activity, wait events and diagnostic plans. The packaged worker uses batch 1 and an unconditional 1 s wait. Treat this as a configured throttle if the evidence agrees. Any later fix leaves authentication, SSE re-authorization and the API contracts intact. Compare five counterbalanced A/B pairs in the `fix-AB.json` order on the same host at the same offered load with matched schedule, seed, data and credit band. Pass `--pairs` to the report with a JSON object containing `metric` (the name of the p95 metric predicted to improve), `credit_band` (two percentage bounds), `"arms": {"A": "drain=0", "B": "drain=1"}`, and five `pairs` of baseline and candidate run labels in pair-number order. The ten labels must be distinct, their stages must match the predeclared A/B assignment, and their recorded start times must follow the profile's ABBA counterbalance. Claim an effect only when all five pairs agree in sign, the paired bootstrap 95% interval excludes zero, median improvement is at least 20%, and correctness and success counts hold. Publish a negative or inconclusive comparison if that gate fails. Stop after one candidate.

### Candidate fix

The unconditional 1 s wait after every pass lets due jobs age while the host has CPU available. The candidate keeps `batch=1` for jobs and executions and immediately starts another pass when work was reported, with a 50 ms yield every 50 consecutive busy passes. On the disposable SUT, use the same image for both arms and recreate only the worker with `POLICYOPS_N10_WORKER_DRAIN=0 "${compose[@]}" up -d --no-deps --no-build --force-recreate worker` for A and `POLICYOPS_N10_WORKER_DRAIN=1` for B. Use a study copy of `infra/load/fix-AB.json` with `"batch": 5` on each stage and run at `--rate 2`. The prediction is that approval-to-terminal p95 improves by at least 20% in each pair, from about 12 s to 4–6 s, and oldest-due age falls. Decision HTTP and browse p95 should rise by at most 20%, with the same correctness and success counts. Analyze with `--pairs` and `"metric": "approval_to_terminal"`.

