# Roadmap

## Near-term

- Keep `.venv` as the only official environment path, with profile-based recreation for `base`, `maniskill`, and `lerobot`.
- Close one known-good Ubuntu + NVIDIA ManiSkill host and pin its driver / CUDA / package versions in the supported-host doc.
- Replace the remaining demo-oriented LeRobot bundle assumptions with a verified local pretrained model example.
- Bind `ROS2Transport` to a real `rclpy` implementation without changing the fixed topic/service contract.
- Add a small replay viewer for `events.jsonl` plus frame references.

## Later

- Real OpenVLA adapter loading path.
- Joint-space backends.
- Multi-camera observation support with synchronized replay.
- Latency and safety benchmarking across real policies.
