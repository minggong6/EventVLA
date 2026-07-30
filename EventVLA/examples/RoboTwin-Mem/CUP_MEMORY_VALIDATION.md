# CUP-Memory: Low-Cost Validation on EventVLA

## Material Passport

- Origin Skill: ars-codex experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-30
- Verification Status: UNVERIFIED
- Version Label: cup_memory_eventvla_probe_v1

## What This Patch Tests

EventVLA already has two temporal scales:

- short-term memory: temporal anchor images such as the first frame, `t-30`,
  `t-15`, and the current frame;
- long-term memory: at most four event keyframes.

The released evaluator maintains the long-term bank with FIFO eviction. This
patch leaves the checkpoint, event detector, short-term anchors, image inputs,
and action decoder unchanged. It changes only the capacity-maintenance rule.

The central screening hypothesis is:

> Under the same four-keyframe budget, retaining memories that cover distinct
> action phases improves success on action-order and route-reproduction tasks
> relative to FIFO.

`action_diversity` is a training-free proxy for an action-prior memory
controller. It describes the action chunk that led to each event using net
motion, path length, and motion variability, then greedily keeps confident
events with diverse action signatures.

This is not yet the full future-action utility model. Its purpose is to cheaply
determine whether action structure provides useful signal for memory
maintenance before training a utility head.

## Available Retention Policies

| Policy | Behavior |
|---|---|
| `fifo` | Official EventVLA behavior: keep the latest four keyframes |
| `confidence_topk` | Keep the four highest event-confidence keyframes |
| `action_diversity` | Balance event confidence and action-phase diversity |

The default remains `fifo`, so applying the patch does not change released
behavior unless a different policy is explicitly selected.

## Server Setup

From the EventVLA code root:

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

Run the selector unit tests before simulation:

```bash
"${EVENTVLA_PYTHON}" tests/test_memory_retention.py -v
```

## Stage 0: Reproduce FIFO

Start with one seed on the simplest memory task:

```bash
KEYFRAME_RETENTION_POLICY=fifo \
bash examples/RoboTwin-Mem/eval_files/eval.sh \
  press_button_keyframe demo_clean fifo 0 0
```

Confirm:

1. the policy server and RoboTwin-MeM evaluator both start;
2. the evaluator prints `keyframe_retention_policy=fifo`;
3. the rollout produces the same behavior as the unmodified evaluator;
4. a memory trace appears under
   `examples/RoboTwin-Mem/eval_files/memory_retention/`.

## Stage 1: Paired-Seed Selector Screen

Use identical seeds for every policy. The initial screen uses:

- `press_button_keyframe` as a non-regression sanity task;
- `pick_objects_in_order` for ordered action memory;
- `reproduce_route` for trajectory/action-history memory.

Example commands for one seed:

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

Repeat with the same seed set. Use 10 paired seeds for screening and 25–50
paired seeds only for the final estimate. Do not tune weights on the test seeds.

## Experimental Controls

Keep all of the following identical:

- released EventVLA checkpoint;
- event threshold and temporal NMS;
- `max_keyframe_images=4`;
- task configuration and instruction type;
- environment seeds;
- action sampling and replan settings;
- simulator and model dependency versions.

Only `KEYFRAME_RETENTION_POLICY` may change in the primary comparison.

## Outputs

Official task results remain in RoboTwin-MeM's normal `eval_result/` directory.
The patch additionally writes per-episode JSON traces to:

```text
examples/RoboTwin-Mem/eval_files/memory_retention/
  <checkpoint>_<timestamp>_<policy>/
    episode_<index>_<task>.json
```

Each write record contains:

- candidate, retained, and evicted keyframe steps;
- event confidence and selector score;
- whether an action signature was available;
- whether the newest candidate was retained.
- selector latency in milliseconds.

Aggregate all retention traces with:

```bash
"${EVENTVLA_PYTHON}" \
  examples/RoboTwin-Mem/eval_files/summarize_memory_retention.py \
  examples/RoboTwin-Mem/eval_files/memory_retention \
  --output /path/to/results/memory_retention_summary.csv
```

These traces distinguish three failure modes:

1. event detector missed the useful event;
2. event was detected but the maintenance policy evicted it;
3. useful memory was retained but the action policy still failed.

## Decision Rule

Proceed to a learned future-action utility head only when:

- `action_diversity` improves success on `pick_objects_in_order` or
  `reproduce_route` by at least 5 percentage points over paired-seed FIFO;
- the gain is larger when more events compete for the four slots;
- newly detected events are not rejected indiscriminately;
- `press_button_keyframe` regresses by no more than 2 percentage points;
- selector latency is negligible relative to VLA inference.

Stop or redesign when action diversity is no better than
`confidence_topk`. That result would indicate that event confidence or visual
evidence, rather than action structure, explains the available gain.

## Next Version If Stage 1 Is Positive

Replace the hand-designed action signature with a learned utility head:

```text
utility(memory_i) =
    action_loss(without memory_i) - action_loss(with memory_i)
```

Train only the utility head while freezing EventVLA. Then add negative action
memory containing failed actions, correction actions, and recovery outcomes.
The trust controller should fall back to FIFO or confidence retention when the
utility head is uncertain.
