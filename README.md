# Asynchronous GRPO for tool-using agents

This project examines how rollout scheduling affects training time when agents make different numbers of tool calls. The experiment compares synchronous and asynchronous Group Relative Policy Optimization (GRPO) on Number Search.

## Scheduling

The synchronous learner waits for a full batch of rollouts before it starts an update. The asynchronous version lets workers sample the next groups while the learner processes earlier ones.

Each worker captures a policy snapshot and its version at the start of a group. All attempts in that group use the same snapshot. The worker places the completed group in a bounded Python `asyncio.Queue`. Once the queue fills, workers wait for space.

The learner checks the age of each group when it removes it from the queue. Age is the difference between the current policy version and the version used for sampling. A group remains eligible at the age limit. For example, at version 10 with a limit of two updates, version 8 is eligible and version 7 is too old.

Background evaluation records the policy version it started with. This keeps the score associated with the correct snapshot when an evaluation finishes after the next update.

## Number Search results

| Sampling mode | Mean wall time per step | Final validation success | Stale groups discarded |
| --- | ---: | ---: | ---: |
| Synchronous | 57.8 s | 99.5% | — |
| Asynchronous | 34.4 s | 100.0% | 49 |

Mean step time fell by 23.4 seconds (40.5%) in this comparison. The asynchronous run also discarded 49 groups that had already consumed compute. The experiment notes do not give the total number of groups sampled, so the discard rate remains unknown.

These measurements cover one pair of runs. Estimating the cost of reaching a given validation score would require repeated trials and measurements of total compute, including discarded rollouts.

## Project materials

The experiment used the ScottyRL framework and a Tinker-compatible training service in Carnegie Mellon University's 11-768 AI Agents course. This repository currently contains the design and results from Assignment 3, Parts 2b and 3. The original implementation and raw logs are not included.
