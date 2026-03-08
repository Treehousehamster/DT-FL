# DT-FL Training Remediation Plan

## Goal
Fix unstable/implausible training curves and long runtime by making the pipeline use real health-model losses, removing silent fallback behavior, and correcting RL training logic.

## Confirmed Decisions
- Device policy: prefer GPU, auto-fallback to CPU if CUDA unavailable.
- Error policy: local fail-fast. If a satellite/ES health-training step fails, terminate current episode with explicit error info.
- No silent fallback for core health-model training errors.

## Progress Snapshot
### Completed
1. Centralized device source in `config/system_config.py` with GPU-first selection.
2. Removed hard CPU forcing from `main.py` (no CUDA masking, no monkey patch).
3. Updated `main.py` training loop to:
- cache per-agent action once per step,
- avoid repeated `agent.act(...)` calls per satellite,
- stop per-step expensive local gradient extraction,
- store `next_local_q_values` in replay experiences.
4. Started `environments/entities.py` fail-fast rewrite:
- replaced `train_epoch` usage with real trainer API usage,
- removed random global-loss injection path,
- removed silent loss-decay fallback in key health training path,
- introduced explicit `HealthTrainingError`.

### In Progress
1. `environments/rl_env.py` local fail-fast integration:
- propagate health training errors as episode termination signals,
- add explicit `info["error"]`, `info["error_stage"]`, `info["terminated_by_error"]`.
2. `policy/qmix.py` correctness fixes:
- remove fallback `next_local_q_values = local_q_values`,
- add independent QMIX update counter for target update cadence.
3. `policy/pdqn.py` / `policy/mpdqn.py` dimension/device cleanup:
- remove hardcoded state dim `10`, use `observation_space.shape[0]`,
- remove hardcoded CPU map-loading.

## Execution Order
1. Stabilize environment error propagation (`rl_env.py`).
2. Fix QMIX TD target and target-network update scheduling (`qmix.py`).
3. Align PDQN/MPDQN state dimension and model loading device.
4. Run static checks and a short smoke training run.
5. Validate metric changes against old run.

## Validation Checklist
1. Startup logs show active device (`cuda` when available, else CPU fallback warning).
2. Health-model failure ends current episode and is visible in `info`/logs.
3. No random global loss generation path remains.
4. Replay batch always has true `next_local_q_values` from next state.
5. QMIX target network updates at configured interval via internal counter.
6. `total_reward` no longer flat-locks near a constant negative value.
7. Per-episode runtime decreases due to reduced repeated inference.

## Risk Notes
- Removing fallback behavior can expose many latent issues immediately.
- First smoke run may fail fast by design; that is expected and useful for debugging.
- After correctness fixes, reward-scale retuning may still be needed.

## Next Actions
1. Finish `rl_env.py` local fail-fast wiring.
2. Finish `qmix.py` TD/update fixes.
3. Finish `pdqn.py`/`mpdqn.py` dim+device cleanup.
4. Run `get_errors` and adjust compile/runtime blockers.

## Smoke Test Results (2026-03-07)
Command executed:
- `D:/Anacondainstall/Scripts/conda.exe run -n wenxiPyTorch --no-capture-output python scripts/smoke_train.py`

Minimal smoke settings:
- `num_episodes=1`
- `max_steps_per_episode=2`
- `batch_size=2`

Observed results:
- Device in run log: `cuda`
- Training completed end-to-end successfully.
- Output artifacts generated:
	- `train_results_20260307_170838/training_metrics.json`
	- `train_results_20260307_170838/training_curves.png`
	- `train_results_20260307_170838/models/*`
- Runtime: `SMOKE_TEST_DURATION_SEC=4.52`

Runtime issue found and fixed during smoke run:
- `UnboundLocalError: next_global_state_np` in `main.py` (use-before-assignment).
- Fix applied: move `next_global_state_np = next_global_state.cpu().numpy()` to immediately after `env.step(...)`.

## Validation Update (2026-03-07)
### Medium attempt (10x100)
- Command: `python scripts/medium_validate.py`
- Observation: run was significantly slow and repeatedly interrupted before completion.
- Last observed hot path before interrupt: `sat.train_local()` -> `HealthModelTrainer.train_one_epoch(...)` in `health_model/trainer.py`.
- Conclusion: slowness is still dominated by per-step local health-model training loops, even with GPU enabled.

### Completed short-medium run (3x20)
- Command: `python scripts/validate_3x20.py`
- Output directory: `train_results_20260307_171534`
- Completion: success (metrics/curves/models generated)
- Device: `cuda`
- Metrics summary:
	- episodes: `3`
	- rewards: `[-5.3259, -5.3917, -6.5335]`
	- final_global_loss: `[1.3643, 1.3962, 1.6236]`
	- avg training_loss: `[20.6001, 7.5632, 6.3768]`
	- timestamps: `17:15:42` -> `17:15:54` (about 12 seconds)

Interpretation:
- Training chain now runs end-to-end on GPU with strict error exposure behavior.
- Rewards are no longer locked around the previous `-550` regime, indicating major reward-path behavior changed.
- Full medium-scale runtime remains heavy because health model training is still performed frequently inside environment steps.

## Time Cost Analysis (User Run: 10 Episodes in ~50 Minutes)
Run statement from user:
- `main.py` full training, 10 episodes consumed about 50 minutes.

Derived timing:
- Average per episode: about `300s`.
- With current default `max_steps_per_episode = 1000`, average per step is about `0.30s`.

Primary time consumers (by code path):
1. Environment-step embedded model training (dominant):
	- `environments/rl_env.py` -> `_execute_action(...)` calls
	- `LEO_Satellite.train_local()` and `Edge_Server.train_dt()` in `environments/entities.py`
	- both call `HealthModelTrainer.train_one_epoch(...)` over DataLoader batches.
2. High training frequency:
	- one health-model training call per satellite per step (20 satellites total).
	- at ~200 samples, batch size 32, roughly ~7 mini-batches per satellite per step.
	- rough order-of-magnitude: `20 * 7 = 140` mini-batches per step.
	- for 1000 steps/episode: about `140k` mini-batches/episode.
3. Per-episode reinitialization overhead:
	- `env.reset()` rebuilds multiple models/trainers/data bindings each episode.
4. Console I/O overhead:
	- frequent printing (especially model creation info) adds measurable latency in long runs.

Observed evidence in this workspace:
- Incomplete long-run folder: `train_results_20260307_171937` contains best checkpoints up to episode 6 but no final metrics file, indicating interruption before normal final save.
- Completed shorter validation: `train_results_20260307_171534` confirms pipeline correctness and GPU usage, but does not remove long-run compute burden.

Conclusion:
- Current bottleneck is no longer RL action selection logic.
- Dominant bottleneck is realistic health-model training embedded at very high frequency inside each environment step.

## Current Project Progress (Handoff Summary)
State at end of this session:
1. Device path unified and GPU active in validated runs.
2. Silent fallback masking removed from core health-model paths; local fail-fast behavior introduced.
3. QMIX `next_local_q_values` and target update cadence issues fixed.
4. Main-loop repeated action inference reduced and runtime bug (`next_global_state_np` ordering) fixed.
5. Smoke and short-medium validations completed; artifacts generated.

Open items for next session:
1. Long-run performance tuning without abandoning real-loss semantics.
2. Add periodic metric checkpointing during training (save metrics every episode), so interrupted runs still preserve timing/progress evidence.
3. Introduce configurable health-training frequency controls (e.g., train every N steps) and/or sample-size caps for long runs.
4. Silence non-essential per-model print output in production training mode.

Suggested immediate next experiment:
- Run 20 episodes with:
  - health training every `N=5` steps,
  - reduced per-step sampled training data,
  - per-episode metric flush,
  then compare wall-clock and reward/loss trend against current baseline.
