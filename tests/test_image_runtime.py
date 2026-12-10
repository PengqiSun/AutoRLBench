"""Compatibility and containment checks for the fixed Miles image runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autorlbench.evaluation.image_environment import DEFAULT_PATH, parse_image_metadata
from autorlbench.evaluation.worker_broker import worker_argv
from autorlbench.runtimes import agent_isolation, agent_namespace
from autorlbench.tasks.runtime_inputs import finalize_runtime_inputs


FIXTURE = Path(__file__).parent / "fixtures/miles_image_inspect.json"


class ImageRuntimeTests(unittest.TestCase):
    def metadata(self, value):
        return json.dumps([{"Id": "sha256:" + "0" * 64, "Config": {"Env": ["PATH=" + value]}}])

    def test_official_miles_environment(self):
        identity, env = parse_image_metadata(FIXTURE.read_text())
        self.assertEqual(identity, "sha256:d73e5b29f3e3f72a571e731e1390d6632f6cd7dae338dcd8d20529823f35fa03")
        self.assertTrue(env["PATH"].startswith("/opt/sglang/bin:"))
        self.assertNotIn("/root/", env["PATH"])
        self.assertEqual(env["NVIDIA_DRIVER_CAPABILITIES"], "compute,utility")
        self.assertEqual(env["PYTHONPATH"], "")
        self.assertEqual(env["SGLANG_BUILD_URL"], "")

    def test_only_leading_exact_cargo_prefixes_are_removed(self):
        for prefixes in ("", "/root/.cargo/bin:", "/root/.cargo/bin:" * 3):
            with self.subTest(prefixes=prefixes):
                _, env = parse_image_metadata(self.metadata(prefixes + "/opt/sglang/bin:/usr/bin"))
                self.assertEqual(env["PATH"], "/opt/sglang/bin:/usr/bin")
        for value in ("/usr/bin:/root/.cargo/bin:/opt/sglang/bin", "/root/.cargo/bin",
                      "/root/.local/bin:/usr/bin", "/opt/private/bin:/usr/bin",
                      "/opt/sglang/../private/bin:/usr/bin", "/opt/sglang/bin:",
                      ":/opt/sglang/bin", "/home/author/bin:/usr/bin"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_image_metadata(self.metadata(value))

    def test_image_path_metadata_keeps_exact_runtime_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image-path"
            path.write_text("/opt/sglang/bin:/usr/bin:/bin")
            agent_isolation.validate_image_path(path)
            for value in ("/opt/private/bin:/usr/bin", "/opt/sglang/../private/bin", "/home/author/bin"):
                path.write_text(value)
                with self.subTest(value=value), self.assertRaises(RuntimeError):
                    agent_isolation.validate_image_path(path)

    def test_agent_runtime_is_explicit_and_on_neutral_path(self):
        self.assertIn("/opt/sglang", agent_namespace.SYSTEM_TREES)
        self.assertNotIn("/opt", agent_namespace.SYSTEM_TREES)
        env = agent_namespace.agent_environment({"PATH": "/root/private/bin", "PYTHONPATH": "/private"}, [])
        self.assertIn("/opt/sglang/bin", env["PATH"].split(":"))
        self.assertNotIn("/root", env["PATH"])
        self.assertNotIn("PYTHONPATH", env)

    def test_runtime_links_allow_sglang_but_keep_private_links_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / "python"
            good.symlink_to("/opt/sglang/bin/python3")
            private = root / "private"
            private.symlink_to("/root/author/secret")
            arbitrary = root / "arbitrary"
            arbitrary.symlink_to("/opt/unreviewed/python")
            self.assertEqual(set(agent_namespace.private_runtime_links(root, [])), {private, arbitrary})

    def test_prepared_runtime_link_admits_only_bound_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, prepared = (Path(directory) / name for name in ("workspace", "prepared"))
            workspace.mkdir()
            prepared.mkdir()
            link = prepared / "python3"
            link.symlink_to("/opt/sglang/bin/python3")
            finalize_runtime_inputs(workspace, prepared)
            self.assertEqual(os.readlink(link), "/opt/sglang/bin/python3")
            link.unlink()
            link.symlink_to("/opt/unreviewed/python3")
            with self.assertRaisesRegex(RuntimeError, "escapes exported inputs"):
                finalize_runtime_inputs(workspace, prepared)

    def test_prepared_runtime_still_rejects_private_truth_and_comparison_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace, prepared = (Path(directory) / name for name in ("workspace", "prepared"))
            workspace.mkdir()
            prepared.mkdir()
            oracle = prepared / "oracle.md"
            oracle.write_text("private diagnosis")
            with self.assertRaisesRegex(RuntimeError, "private comparison sources"):
                agent_isolation.verify_prepared_inputs(workspace, prepared)
            oracle.unlink()
            comparison = prepared / "renamed-copy"
            comparison.mkdir()
            for index in range(2):
                source = "# ordinary source fixture " + str(index) + "\n" + "result = 1\n" * 40
                (workspace / f"module{index}.py").write_text(source)
                (comparison / f"module{index}.py").write_text(source)
            (comparison / "old_behavior.py").write_text("value = 'different reference version'\n")
            with self.assertRaisesRegex(RuntimeError, "private comparison sources"):
                agent_isolation.verify_prepared_inputs(workspace, prepared)

    def test_miles_tree_is_scanned_masked_and_bound_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            workspace, prepared, scratch, logs, launcher = (parent / name for name in
                ("workspace", "prepared", "scratch", "logs", "launcher"))
            for path in (workspace, prepared, scratch, logs, launcher):
                path.mkdir()
            (logs / "agent").mkdir()
            (logs / "artifacts").mkdir()
            root = parent / "namespace"
            original_exists, original_readlink = Path.exists, os.readlink
            def exists(path):
                if str(path) == "/etc/autorlbench-image-path":
                    return False
                return str(path) == "/opt/sglang" or original_exists(path)
            def readlink(path, *args, **kwargs):
                if Path(path) == root / "proc/self":
                    return str(os.getpid())
                return original_readlink(path, *args, **kwargs)
            private = Path("/opt/sglang/lib/private/oracle.md")
            def inventory(path, *args, **kwargs):
                return [private] if path == Path("/opt/sglang") else []
            with patch.object(Path, "exists", exists), patch.object(os, "readlink", readlink), \
                 patch.object(agent_namespace, "load_isolation_module", return_value=agent_isolation), \
                 patch.object(agent_namespace, "new_filesystem"), \
                 patch.object(agent_namespace, "bind") as bind, \
                 patch.object(agent_namespace, "private_runtime_links", return_value=[]), \
                 patch.object(agent_isolation, "verify_prepared_inputs"), \
                 patch.object(agent_isolation, "image_private_paths", side_effect=inventory) as scan, \
                 patch.object(agent_namespace, "mask_runtime_paths") as mask, \
                 patch.object(os, "chroot"), patch.object(os, "chdir"):
                agent_namespace.enter_mounts(workspace, prepared, scratch, root=root, logs=logs, launcher=launcher)
            self.assertTrue(any(call.args[0] == Path("/opt/sglang") for call in scan.call_args_list))
            bind.assert_any_call(Path("/opt/sglang"), root / "opt/sglang", readonly=True)
            self.assertTrue(any(call.args[0] == Path("/opt/sglang") and private in call.args[2]
                                for call in mask.call_args_list))

    def test_worker_bootstrap_uses_reviewed_runtime_path(self):
        request = {"version": 1, "command": ["python3", "-c", "print('ok')"],
                   "targets": ["/workspace"], "env": {}, "cwd": "/workspace", "timeout": 10, "gpus": False}
        argv = worker_argv({"image": "sha256:" + "0" * 64}, request, "worker", Path("/inputs"), Path("/outputs"))
        image_index = argv.index("sha256:" + "0" * 64)
        bootstrap = argv[image_index + 2]
        self.assertEqual(bootstrap, "PATH=" + DEFAULT_PATH)
        self.assertIn("/opt/sglang/bin", DEFAULT_PATH.split(":"))


if __name__ == "__main__":
    unittest.main()
