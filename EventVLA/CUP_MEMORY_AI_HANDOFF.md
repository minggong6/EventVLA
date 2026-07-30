# AI Handoff: CUP-Memory Validation on EventVLA / RoboTwin-MeM

## Material Passport

- Origin Skill: ars-codex experiment-agent
- Origin Mode: implementation-handoff
- Origin Date: 2026-07-30T00:00:00+08:00
- Verification Status: UNVERIFIED
- Version Label: cup_memory_eventvla_handoff_v1
- Upstream Dependencies:
  - `eventvla_upstream_4b5b26030abddf83bc60e1a6b067de8f521fd0ec`
  - `cup_memory_code_plan_v1`
  - `vla_memory_literature_report_v1`
- Repro Lock: null
- Experiment Intake Declaration:
  - Status: experiments_declared
  - Declared At: 2026-07-30
  - Declared By: scholar

## Handoff Status

**Current stage**: local implementation complete; simulator validation not run.

**What is verified**:

- the retention selector's pure Python behavior;
- default FIFO compatibility at the selector level;
- Python syntax for all added/modified Python files;
- Bash syntax for the modified `eval.sh`.

**What is not verified**:

- EventVLA checkpoint loading with this patch;
- RoboTwin-MeM closed-loop execution;
- equality with the released FIFO benchmark result;
- any success-rate improvement from action-aware retention;
- statistical significance, confidence intervals, or paper-level novelty.

Do not claim that the research idea works until the paired-seed closed-loop
experiment described below has completed.

## User Goal

The broader research direction is to build hierarchical short-term and
long-term robot memory, with memory maintenance guided by action priors rather
than only recency or visual similarity.

The current low-cost research question is:

> Under EventVLA's fixed four-keyframe budget, does retaining keyframes that
> represent distinct action phases improve memory-dependent manipulation
> success relative to FIFO?

The current implementation is intentionally a **training-free screening
proxy**, not the final method.

## Conceptual Scope

EventVLA already provides two temporal scales:

- **Short-term memory**: temporal anchor images such as the first frame,
  `t-30`, `t-15`, and the current observation.
- **Long-term memory**: a fixed bank of at most four event keyframes.

The patch leaves short-term anchors, the event detector, checkpoint weights,
image encoder, VLM, and action decoder unchanged. It modifies only long-term
keyframe retention.

### Implemented policies

1. `fifo`
   - Official behavior.
   - Retains the most recent four event keyframes.

2. `confidence_topk`
   - Retains the four highest event-confidence keyframes.
   - Controls for the possibility that confidence alone explains gains.

3. `action_diversity`
   - Builds a normalized signature from the predicted action chunk that led to
     an event.
   - Signature components: net displacement, accumulated path length, and
     per-action-dimension motion variability.
   - Greedily balances event confidence with minimum cosine distance from
     already retained action signatures.
   - Default weights: confidence `0.35`, diversity `0.65`.

### Important terminology constraint

`action_diversity` uses a retrospective action-chunk descriptor. It is a proxy
for action-aware maintenance, not a learned estimate of future action utility.
The stronger proposed method belongs to Stage 2:

```text
utility(memory_i) =
    future_action_loss(without memory_i)
    - future_action_loss(with memory_i)
```

Do not describe the current proxy as a complete causal-utility or future-action
prior model.

## Local Repository

Repository root:

```text
C:\Users\苏宇航\Documents\yuhang\experiments\EventVLA
```

EventVLA code root:

```text
C:\Users\苏宇航\Documents\yuhang\experiments\EventVLA\EventVLA
```

Upstream:

```text
https://github.com/InternRobotics/EventVLA.git
```

Upstream base commit:

```text
4b5b26030abddf83bc60e1a6b067de8f521fd0ec
```

The worktree contains uncommitted user-requested changes. Preserve them. Do not
reset, checkout over them, or regenerate the repository.

## Modified and Added Files

### Core selector

```text
EventVLA/eventvla/model/memory_retention.py
```

Provides:

- `validate_retention_policy`
- `build_action_signature`
- `retain_keyframes`
- deterministic FIFO, confidence, and action-diversity selection
- per-decision trace metadata

### EventVLA integration

```text
EventVLA/examples/RoboTwin-Mem/eval_files/model2robotwin_mem_interface.py
```

Changes:

- reads retention policy and weights;
- stores an action signature with each event keyframe;
- applies the selector after every write;
- preserves `fifo` as the default;
- logs candidate/retained/evicted steps;
- measures selector latency;
- writes per-episode memory-retention JSON traces.

### Runtime configuration

```text
EventVLA/examples/RoboTwin-Mem/eval_files/deploy_policy.yml
EventVLA/examples/RoboTwin-Mem/eval_files/eval.sh
```

Environment-variable overrides:

```text
KEYFRAME_RETENTION_POLICY
KEYFRAME_RETENTION_CONFIDENCE_WEIGHT
KEYFRAME_RETENTION_DIVERSITY_WEIGHT
```

### Tests

```text
EventVLA/tests/test_memory_retention.py
```

Seven tests cover:

- FIFO behavior;
- confidence Top-K;
- action-phase diversity;
- missing-signature fallback;
- signature normalization and direction sensitivity;
- zero capacity;
- invalid policy rejection.

### Trace summarizer

```text
EventVLA/examples/RoboTwin-Mem/eval_files/summarize_memory_retention.py
```

Aggregates:

- episode and write counts;
- overflow decisions;
- newest-candidate rejection rate;
- eviction count;
- mean and p95 selector latency.

### Full validation instructions

```text
EventVLA/examples/RoboTwin-Mem/CUP_MEMORY_VALIDATION.md
```

Read this file before running the simulator.

## Local Verification Already Completed

Working directory:

```text
C:\Users\苏宇航\Documents\yuhang\experiments\EventVLA\EventVLA
```

Unit-test command:

```text
python tests/test_memory_retention.py -v
```

Observed result:

```text
Ran 7 tests
OK
```

Syntax compilation:

```text
python -m py_compile eventvla/model/memory_retention.py examples/RoboTwin-Mem/eval_files/model2robotwin_mem_interface.py examples/RoboTwin-Mem/eval_files/summarize_memory_retention.py tests/test_memory_retention.py
```

Observed result: exit code `0`.

Bash syntax:

```text
bash -n EventVLA/examples/RoboTwin-Mem/eval_files/eval.sh
```

Observed result: exit code `0`.

`git diff --check` also exited with code `0`. Git emitted only Windows
LF-to-CRLF advisory warnings.

## Required Server Inputs

The scholar will run the experiment on a Linux server and has stated that an
existing RoboTwin environment can be reused.

Before execution, obtain or discover:

- server-side EventVLA code root;
- RoboTwin-MeM root;
- EventVLA Python executable;
- RoboTwin Python executable;
- released RoboTwin-MeM EventVLA checkpoint;
- available GPU ID;
- writable result directory with sufficient disk space.

Do not request or record passwords, private keys, tokens, or other secrets in
this handoff. Do not place model/data downloads on a nearly full system disk.

## Execution Order

### Gate 1: Transfer and inspect

Copy or apply the local modified files to a clean checkout at the exact upstream
base commit. Then:

1. inspect `git diff`;
2. confirm only the seven listed files changed/appeared;
3. run the seven selector tests in the EventVLA model environment;
4. confirm `deploy_policy.yml` defaults to `fifo`.

Do not begin with `action_diversity`.

### Gate 2: FIFO smoke reproduction

Set:

```bash
export EVENTVLA_ROOT=/path/to/EventVLA/EventVLA
export ROBOTWIN_MEM_ROOT=/path/to/RoboTwin-Mem
export EVENTVLA_PYTHON=/path/to/eventvla/bin/python
export ROBOTWIN_MEM_PYTHON=/path/to/robotwin/bin/python
export POLICY_CKPT_PATH=/path/to/RoboTwin-MeM/final_model/pytorch_model.pt
export UNNORM_KEY=robotwin_mem
export PORT=5840
cd "${EVENTVLA_ROOT}"
```

Run one FIFO smoke rollout:

```bash
KEYFRAME_RETENTION_POLICY=fifo \
bash examples/RoboTwin-Mem/eval_files/eval.sh \
  press_button_keyframe demo_clean fifo 0 0
```

Acceptance checks:

- checkpoint and simulator load without error;
- log prints `keyframe_retention_policy=fifo`;
- result files are produced;
- a JSON trace is produced under
  `examples/RoboTwin-Mem/eval_files/memory_retention/`;
- trace has finite `selector_latency_ms`;
- retained steps match latest-four FIFO behavior after overflow.

If this run fails, stop and report the exact error. Do not automatically retry,
change dependencies, or modify the checkpoint.

### Gate 3: Paired-seed screening

Tasks:

1. `press_button_keyframe`
2. `pick_objects_in_order`
3. `reproduce_route`

Policies:

1. `fifo`
2. `confidence_topk`
3. `action_diversity`

Use the exact same seeds for all policies. Start with seeds `0–9`. Keep all
other variables fixed:

- checkpoint;
- event threshold and temporal NMS;
- `max_keyframe_images=4`;
- simulator/task configuration;
- instruction type;
- sampling and replan settings;
- dependency versions.

Example one-seed commands:

```bash
KEYFRAME_RETENTION_POLICY=fifo \
bash examples/RoboTwin-Mem/eval_files/eval.sh \
  pick_objects_in_order demo_clean fifo 0 0

KEYFRAME_RETENTION_POLICY=confidence_topk \
bash examples/RoboTwin-Mem/eval_files/eval.sh \
  pick_objects_in_order demo_clean confidence_topk 0 0

KEYFRAME_RETENTION_POLICY=action_diversity \
KEYFRAME_RETENTION_CONFIDENCE_WEIGHT=0.35 \
KEYFRAME_RETENTION_DIVERSITY_WEIGHT=0.65 \
bash examples/RoboTwin-Mem/eval_files/eval.sh \
  pick_objects_in_order demo_clean action_diversity 0 0
```

Do not tune weights on the same seeds used for the final comparison.

### Gate 4: Aggregate traces

```bash
"${EVENTVLA_PYTHON}" \
  examples/RoboTwin-Mem/eval_files/summarize_memory_retention.py \
  examples/RoboTwin-Mem/eval_files/memory_retention \
  --output /path/to/results/memory_retention_summary.csv
```

Also preserve official per-rollout success/progress results and rollout videos.

## Required Result Table

The receiving AI should produce one row per task, policy, and seed:

| Field | Description |
|---|---|
| task | RoboTwin-MeM task name |
| seed | environment seed |
| policy | FIFO, confidence, or action diversity |
| success | binary task success |
| progress | available stage/progress metric |
| event_count | number of detected event writes |
| overflow_writes | writes when candidates exceeded capacity |
| newest_rejected | number of rejected new events |
| evicted_entries | total eviction count |
| mean_selector_latency_ms | selector overhead |
| result_path | official result directory |
| trace_path | retention JSON path |

Use paired-seed differences. Report:

- success-rate difference from FIFO;
- bootstrap 95% confidence interval;
- number of discordant seed pairs;
- effect size;
- mean/p95 selector latency;
- failure slices separating detection, retention, and downstream action failure.

Do not use only a p-value, and do not describe a 10-seed screen as a definitive
benchmark result.

## Go / No-Go Criteria

### Go to a learned utility head

Proceed when all are true:

- `action_diversity` improves success by at least 5 percentage points over FIFO
  on `pick_objects_in_order` or `reproduce_route`;
- gain is larger under higher memory pressure/event count;
- action diversity beats or provides a distinct gain over `confidence_topk`;
- `press_button_keyframe` regresses by no more than 2 percentage points;
- selector latency is negligible relative to VLA inference;
- trace inspection shows plausible retention behavior rather than a logging or
  seed artifact.

### No-Go or redesign

Stop or redesign when:

- FIFO is not reproducible;
- action diversity is no better than confidence Top-K;
- gains appear only on one seed;
- new candidates are rejected indiscriminately;
- event detection misses dominate, so retention cannot affect outcomes;
- retained evidence is correct but downstream action generation still fails;
- the selector adds non-negligible control latency.

## Stage 2 If the Screen Is Positive

Implement a small learned utility head while freezing EventVLA. Suggested
target:

```text
utility_target(memory_i) =
    L_action(mask memory_i) - L_action(full memory)
```

Required ablations:

- confidence-only;
- action-diversity proxy;
- learned positive-action utility;
- positive + failed-action/correction memory;
- learned utility without uncertainty;
- learned utility with uncertainty-triggered fallback to FIFO.

The final method should distinguish:

- visual evidence value;
- action-phase coverage;
- expected future reuse;
- negative/corrective action evidence;
- confidence/trust in the maintenance decision.

## Known Risks and Open Questions

1. **Retrospective, not future-looking**
   - The current action signature describes the action chunk that produced the
     event. It does not predict which memory future actions will need.

2. **Event detector bottleneck**
   - If EventVLA fails to detect a necessary event, no retention policy can
     recover it.

3. **Replanning interaction**
   - Event commits trigger replanning according to upstream logic. A candidate
     rejected by Top-K still corresponds to an event trigger; interpret changes
     carefully.

4. **Small memory pressure**
   - If a task rarely exceeds four event keyframes, all policies will behave
     similarly. Report overflow counts.

5. **Confidence calibration**
   - Event confidence may be uncalibrated across task phases. This is why
     `confidence_topk` is a control, not assumed ground truth.

6. **Documentation mismatch**
   - The upstream top-level documentation mentions batch-evaluation resources
     that may not exist in this checkout. Prefer the verified single-task
     `eval.sh` path unless the server checkout contains additional scripts.

7. **No closed-loop evidence yet**
   - Local tests verify selector mechanics only. Verification Status remains
     `UNVERIFIED` until a reproducible FIFO run and paired-seed results exist.

## Research Context

Local literature report:

```text
C:\Users\苏宇航\Documents\yuhang\papers\VLA记忆机制研究综述与Idea.md
```

Local paper directory:

```text
C:\Users\苏宇航\Documents\yuhang\papers
```

Relevant local PDFs include EventVLA, RoboMemArena, MemoryVLA, MemER,
OptimusVLA, and MEM.

The first benchmark is RoboTwin-MeM because it has only eight tasks, a released
EventVLA checkpoint, and an explicit four-keyframe capacity bottleneck.
RoboMemArena is the proposed second benchmark for cross-benchmark validation,
especially its Counting, Sequence, and Occlusion categories.

## Expected Handoff Back

When returning results, provide:

1. exact repository commit plus patch/diff hash;
2. exact commands executed;
3. environment package lock or `conda env export`;
4. checkpoint identifier/hash;
5. tasks, seeds, and policies completed;
6. raw official result paths;
7. raw memory trace paths;
8. aggregate CSV;
9. crashes or deviations from plan;
10. negative/null results without filtering.

If any required item is missing, mark the return handoff:

```text
HANDOFF_INCOMPLETE
```

and list the missing fields rather than filling them by inference.
