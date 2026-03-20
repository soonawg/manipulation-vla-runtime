from __future__ import annotations

import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from vla_runtime.adapters.lerobot import LeRobotPolicyAdapter
from vla_runtime.adapters.openvla import OpenVLAAdapter
from vla_runtime.core.registry import build_default_registry
from vla_runtime.core.runtime import RuntimeConfig, RuntimeSession
from vla_runtime.core.types import Observation
from vla_runtime.integrations.dummy import DummyBackend
from vla_runtime.integrations.ros2 import InMemoryTransport, ROS2RobotBackend, ROS2RuntimeBridge, ROS2_SERVICES, ROS2_TOPICS


class AdaptersAndRos2Test(unittest.TestCase):
    def test_smoke_mode_adapters_emit_actions(self) -> None:
        observation = Observation.from_mapping(
            {
                "instruction": "pick the object",
                "rgb_front": [[[0, 0, 0]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0, 0, 0.1, 0, 0, 0],
                "gripper_state": 0.0,
                "timestamp_ms": 1,
            }
        )
        for adapter_cls in (LeRobotPolicyAdapter, OpenVLAAdapter):
            adapter = adapter_cls()
            adapter.load({"smoke_mode": True})
            adapter.warmup()
            action = adapter.predict(observation)
            action.validate()

    def test_lerobot_real_mode_loads_demo_bundle(self) -> None:
        bundle_path = Path(__file__).resolve().parents[1] / "examples" / "lerobot_demo_bundle"
        observation = Observation.from_mapping(
            {
                "instruction": "pick the object",
                "rgb_front": [[[0, 0, 0]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0, -0.15, 0.18, 0, 0, 0],
                "gripper_state": 0.0,
                "timestamp_ms": 1,
            }
        )
        adapter = LeRobotPolicyAdapter()
        adapter.load({"smoke_mode": False, "model_path": str(bundle_path), "device": "cpu"})
        adapter.warmup()
        action = adapter.predict(observation)
        action.validate()
        self.assertEqual(adapter.capabilities()["mode"], "real")
        self.assertGreater(action.gripper, 0.0)
        self.assertEqual(adapter.capabilities()["loader_kind"], "bundle")

    def test_lerobot_real_mode_uses_upstream_loader_contract(self) -> None:
        observation = Observation.from_mapping(
            {
                "instruction": "pick the object",
                "rgb_front": [[[0, 0, 0], [255, 64, 32]]],
                "joint_positions": [0, 1, 2, 3, 4, 5],
                "ee_pose": [0, -0.15, 0.18, 0.1, 0.2, 0.3],
                "gripper_state": 0.4,
                "timestamp_ms": 1,
            }
        )

        class FakePolicyConfig:
            def __init__(self) -> None:
                self.type = "smolvla"
                self.device = "cpu"
                self.use_amp = False
                self.pretrained_path = None

            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

        class FakePolicy:
            def __init__(self) -> None:
                self.reset_calls = 0

            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

            def reset(self) -> None:
                self.reset_calls += 1

        fake_factory_module = mock.Mock()
        fake_factory_module.get_policy_class.return_value = FakePolicy
        fake_factory_module.make_pre_post_processors.return_value = ("pre", "post")

        observed_payload: dict[str, object] = {}

        def fake_predict_action(**kwargs):
            observed_payload.update(kwargs)
            return np.asarray([[0.1, 0.2, 0.3, 0.01, 0.02, 0.03, 0.8, 9.9]], dtype=np.float32)

        class FakeTorchModule:
            @staticmethod
            def device(name: str) -> str:
                return name

        def fake_import_module(name: str):
            modules = {
                "torch": FakeTorchModule,
                "lerobot.configs.policies": mock.Mock(PreTrainedConfig=FakePolicyConfig),
                "lerobot.policies.factory": fake_factory_module,
                "lerobot.utils.control_utils": mock.Mock(predict_action=fake_predict_action),
            }
            if name not in modules:
                raise ImportError(name)
            return modules[name]

        adapter = LeRobotPolicyAdapter()
        adapter.load(
            {
                "smoke_mode": False,
                "model_path": str(Path("/tmp/not-a-demo-bundle")),
                "device": "cpu",
            }
        )
        with mock.patch("vla_runtime.adapters.lerobot.import_module", side_effect=fake_import_module):
            adapter.warmup()
            action = adapter.predict(observation)

        self.assertEqual(adapter.capabilities()["loader_kind"], "upstream")
        for actual, expected in zip(action.delta_xyz, [0.1, 0.2, 0.3]):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(action.delta_rpy, [0.01, 0.02, 0.03]):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertAlmostEqual(action.gripper, 0.8)
        self.assertEqual(observed_payload["task"], "pick the object")
        flat_observation = observed_payload["observation"]
        assert isinstance(flat_observation, dict)
        self.assertIn("front_image", flat_observation)
        self.assertIn("agent_pos", flat_observation)
        self.assertEqual(flat_observation["front_image"].dtype, np.uint8)
        self.assertEqual(len(flat_observation["agent_pos"]), 13)

    def test_lerobot_invalid_upstream_output_returns_hold_action(self) -> None:
        observation = Observation.from_mapping(
            {
                "instruction": "pick the object",
                "rgb_front": [[[0, 0, 0]]],
                "joint_positions": [0, 0, 0, 0, 0, 0],
                "ee_pose": [0, 0, 0.18, 0, 0, 0],
                "gripper_state": 0.6,
                "timestamp_ms": 1,
            }
        )

        class FakePolicyConfig:
            def __init__(self) -> None:
                self.type = "smolvla"
                self.device = "cpu"
                self.use_amp = False
                self.pretrained_path = None

            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

        class FakePolicy:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                return cls()

        def fake_import_module(name: str):
            modules = {
                "torch": mock.Mock(device=lambda value: value),
                "lerobot.configs.policies": mock.Mock(PreTrainedConfig=FakePolicyConfig),
                "lerobot.policies.factory": mock.Mock(
                    get_policy_class=lambda _name: FakePolicy,
                    make_pre_post_processors=lambda **_kwargs: ("pre", "post"),
                ),
                "lerobot.utils.control_utils": mock.Mock(
                    predict_action=lambda **_kwargs: np.asarray([[np.nan] * 7], dtype=np.float32)
                ),
            }
            if name not in modules:
                raise ImportError(name)
            return modules[name]

        adapter = LeRobotPolicyAdapter()
        adapter.load(
            {
                "smoke_mode": False,
                "model_path": str(Path("/tmp/not-a-demo-bundle")),
                "device": "cpu",
            }
        )
        with mock.patch("vla_runtime.adapters.lerobot.import_module", side_effect=fake_import_module):
            adapter.warmup()
            action = adapter.predict(observation)

        self.assertEqual(action.delta_xyz, [0.0, 0.0, 0.0])
        self.assertEqual(action.delta_rpy, [0.0, 0.0, 0.0])
        self.assertEqual(action.gripper, 0.6)
        self.assertEqual(action.source_policy, "lerobot_invalid_output")

    def test_ros2_backend_and_bridge_use_fixed_topics_and_services(self) -> None:
        transport = InMemoryTransport()
        sample_observation = {
            "instruction": "pick",
            "rgb_front": [[[0, 0, 0]]],
            "joint_positions": [0, 0, 0, 0, 0, 0],
            "ee_pose": [0, 0, 0.1, 0, 0, 0],
            "gripper_state": 0.0,
            "timestamp_ms": 1,
        }
        transport.state["observation"] = sample_observation
        transport.register_service(ROS2_SERVICES["reset_episode"], lambda _: {"observation": sample_observation})

        backend = ROS2RobotBackend(transport=transport)
        backend.connect()
        reset_obs = backend.reset_episode()
        self.assertEqual(reset_obs["instruction"], "pick")

        with tempfile.TemporaryDirectory() as tmpdir:
            runtime = RuntimeSession(
                backend=DummyBackend(),
                policy=build_default_registry().create("mock", {"seed": 7}),
                registry=build_default_registry(),
                runtime_config=RuntimeConfig(max_steps=1, log_dir=tmpdir, control_hz=20.0, policy_hz=5.0),
            )
            bridge = ROS2RuntimeBridge(runtime, transport)
            bridge.start()

            response = transport.call_service(
                ROS2_SERVICES["set_policy"],
                {"name": "openvla", "config": {"smoke_mode": True}},
            )
            self.assertTrue(response["ok"])

            transport.publish(ROS2_TOPICS["e_stop"], {"active": True})
            status = asyncio.run(runtime.run_episode(max_steps=1))
            self.assertTrue(status.e_stop_active)
            self.assertIn(ROS2_TOPICS["status"], transport.topics)

    @unittest.skipUnless(os.getenv("VLA_RUNTIME_LEROBOT_MODEL_PATH"), "opt-in local real model test")
    def test_opt_in_local_real_model_path(self) -> None:
        model_path = Path(os.environ["VLA_RUNTIME_LEROBOT_MODEL_PATH"]).expanduser()
        if not model_path.exists():
            self.skipTest("configured local model path does not exist")
        adapter = LeRobotPolicyAdapter()
        adapter.load({"smoke_mode": False, "model_path": str(model_path), "device": "cpu"})
        adapter.warmup()
        action = adapter.predict(
            Observation.from_mapping(
                {
                    "instruction": "pick the object",
                    "rgb_front": np.zeros((4, 4, 3), dtype=np.uint8),
                    "joint_positions": [0, 0, 0, 0, 0, 0],
                    "ee_pose": [0, 0, 0.18, 0, 0, 0],
                    "gripper_state": 0.0,
                    "timestamp_ms": 1,
                }
            )
        )
        action.validate()


if __name__ == "__main__":
    unittest.main()
