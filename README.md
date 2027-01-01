# Bimanual SO-101 Robot Handoff with Imitation Learning

Two SO-101 robot arms pass a cube from one to the other. I trained an **ACT (Action Chunking with
Transformers)** policy on teleoperated demonstrations with [LeRobot](https://github.com/huggingface/lerobot),
and it now does the pick, handoff and place by itself from camera images.

![Trained ACT policy doing the handoff](videos/bimanual_handoff_act_policy.gif)

Full video: [videos/bimanual_handoff_act_policy.mp4](videos/bimanual_handoff_act_policy.mp4) (the trained policy, no human input).

This was a team project. My part: teleoperated data collection, cleaning the dataset, training the ACT policy,
and evaluating it offline and on the robot.

## Setup
- **Robots:** 2 SO-101 follower arms, controlled during data collection by 2 SO-101 leader arms.
- **Cameras:** 3 RGB cameras: one overhead (Intel RealSense D435) and one wrist camera on each follower arm.
- **Task:** arm 1 picks the cube from the start square and hands it to arm 2 mid-air; arm 2 places it in the target square.

## Pipeline
1. **Teleoperation** ([`teleop/`](teleop)): `auto_teleop.py` reads each arm's stored calibration from its motors
   and matches it to the 4 calibration files, so it finds which USB port is which arm without unplugging cables,
   then starts two-arm teleoperation. `check_setup.py`, `camera_preview.py` and `identify_arms.py` check the setup.
2. **Dataset** ([`data/`](data)):
   - `run_merge.sh` merges the 16 recording sessions and removes one bad episode.
   - `find_humans.py` samples 2 frames per second from every camera and runs a Faster R-CNN person detector,
     flagging frames where a person is in view for manual review (`episode_check.csv`).
   - `count_episodes.py` counts the usable episodes.
   - Final dataset: **111 episodes, 68,937 frames**.
3. **Training** ([`training/`](training)): `colab_train_act.ipynb` trains ACT on a Colab GPU
   (100,000 steps, batch size 8, 100-step action chunks, **51.6M parameters**), with checkpoints saved to
   Google Drive so a disconnect loses nothing. `parse_log.py` and `plot_training_loss.m` turn the training log
   into the loss curve below.
4. **Offline evaluation** ([`eval/`](eval)): `eval_offline.py` feeds recorded episodes to the trained model and
   compares its predicted actions with what the operator did; `eval_horizon.py` checks how the error grows
   over the action chunk. No robot needed.

## Results

**Training:** total loss fell from 7.345 to 0.077 (99%) over 100,000 steps.

![ACT training loss](training/loss_curves.png)

**On the real robot:** 70 trials, 10 per condition.

| Condition | Success rate | Avg. time (successful trials) |
|---|---|---|
| Baseline (green cube, centred) | **90%** | 16 s |
| Unseen colour (purple cube) | **100%** | 17.8 s |
| Visual distractions | 70% | 21 s |
| Cube rotated 45° | 60% | 22 s |
| Cube raised 20 mm | 50% | n/a |
| Different cube sizes (20 trials) | 35% | 29.3 s |
| **All 70 trials** | **62.9%** | 20.2 s |

Pickup succeeded in 94.3% of trials; the handoff was the hardest stage (64.3%). The policy handled a new colour
and distractions well, but struggled when the cube's position or size changed, which suggests it learned the
cube's usual position more than how to find the cube visually. More varied demonstrations are the next step.

## Repository
| folder | contents |
|---|---|
| `teleop/` | arm detection, setup checks, camera preview, two-arm teleoperation |
| `calibration/` | calibration files for the 2 leader and 2 follower arms |
| `data/` | merging, cleaning and checking the dataset |
| `training/` | Colab training notebook (with its output), loss log and plots |
| `eval/` | offline evaluation of the trained policy |
| `scripts/`, `configs/`, `requirements.txt` | environment setup (LeRobot pinned to a fixed commit) |
| `videos/` | the trained policy running on the robot |

## Run it
```bash
python3.12 -m venv .venv && source .venv/bin/activate
python scripts/install_dependencies.py        # or follow the notes at the top of requirements.txt
python teleop/check_setup.py
python teleop/auto_teleop.py --run            # two-arm teleoperation
```
Hugging Face names like `your-hf-org/...` are placeholders: set them to your own account. The recorded dataset
and trained model are kept private.

## Credits
[LeRobot](https://github.com/huggingface/lerobot) (ACT implementation, recording and training tools),
[SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arms, and the ACT paper:
Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023.
