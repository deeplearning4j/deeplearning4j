"""Offline unit tests for release/central/stage_release.py (no network/gh execution)."""

import json
from pathlib import Path
import tempfile
import unittest

from release.central import stage_release


class FakeGitHubRunner(stage_release.GitHubRunner):
    def __init__(self, *, receipts=None, upload_mbs=None, fail_runs=None):
        self.dispatched = []
        self.watched = []
        self._next_id = 1000
        self._receipts = dict(receipts or {})
        self._upload_mbs = dict(upload_mbs or {})
        self._fail_runs = set(fail_runs or ())

    def dispatch_and_locate(self, cmd, workflow, ref, timeout_s=60):
        self._next_id += 1
        rid = self._next_id
        self.dispatched.append((rid, cmd))
        return rid

    def watch_run(self, run_id, interval=20):
        self.watched.append(run_id)
        return "failure" if run_id in self._fail_runs else "success"

    def download_open_staging_receipt(self, run_id):
        if run_id in self._receipts:
            return self._receipts[run_id]
        return {
            "stagingProfileId": stage_release.DEFAULT_PROFILE,
            "stagingRepositoryId": f"org.eclipse.deeplearning4j--repo-{run_id}",
            "state": "open",
        }

    def view_run(self, run_id):
        return {"status": "completed", "conclusion": "failure" if run_id in self._fail_runs else "success"}

    def fetch_deploy_upload_mb(self, run_id):
        return self._upload_mbs.get(run_id, 125.5)


class StageReleaseTests(unittest.TestCase):
    def test_init_plan_and_set_repo_and_dry_run(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / "plan.json"
            runs_path = Path(directory) / "runs.json"
            runs_path.write_text(json.dumps({
                "windows-arm64-cuda-13.5": "52511544304",
                "vulkan": "52511530600",
                "vulkan-mlir": "52511535233",
                "android-arm64": "52511520925",
                "tpu": "52516710048",
                "hexagon": "52506474981",
            }), encoding="utf-8")

            rc = stage_release.main([
                "init-plan",
                "--plan", str(plan_path),
                "--release-version", "1.0.0-rewrite-alpha",
                "--runs-file", str(runs_path),
            ])
            self.assertEqual(0, rc)
            plan = stage_release.load_plan(plan_path)
            self.assertIn("vulkan-tpu-hexagon", plan["lanes"])
            self.assertIn("tokenizers", plan["lanes"])
            self.assertEqual(
                "libtokenizers,tokenizers-native-preset,tokenizers-native",
                plan["lanes"]["tokenizers"]["onlyArtifacts"],
            )
            self.assertEqual(4, len(plan["lanes"]["tokenizers"]["steps"]))
            self.assertIn("sdx-aot", plan["lanes"])
            self.assertIn("nd4j-sdx", plan["lanes"])
            self.assertEqual(2, len(plan["lanes"]["sdx-aot"]["steps"]))
            self.assertEqual("52511530600,52511535233", plan["lanes"]["vulkan-tpu-hexagon"]["steps"][0]["sourceRunId"])

            # Bind existing OPEN repo to update/top-up a lane
            rc = stage_release.main([
                "set-repo",
                "--plan", str(plan_path),
                "--lane", "cuda-13.5",
                "--repository-id", "org.eclipse.deeplearning4j--existing-open",
            ])
            self.assertEqual(0, rc)
            plan = stage_release.load_plan(plan_path)
            self.assertEqual("org.eclipse.deeplearning4j--existing-open", plan["lanes"]["cuda-13.5"]["stagingRepositoryId"])

            # Dry-run dispatches nothing
            runner = FakeGitHubRunner()
            rc = stage_release.main(
                ["run", "--plan", str(plan_path), "--lane", "cuda-13.5", "--dry-run"],
                runner=runner,
            )
            self.assertEqual(0, rc)
            self.assertEqual([], runner.dispatched)

    def test_end_to_end_open_upload_resume_and_stage_portal(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / "plan.json"
            plan = stage_release.build_default_plan(
                "1.0.0-rewrite-alpha",
                "ag_new_release_updates_2",
                runs={"windows-arm64-cuda-13.5": "52511544304"},
            )
            stage_release.save_plan(plan_path, plan)

            # Run 1001 = open, 1002 = base upload, 1003 = compile upload (fails once),
            # then resume runs ONLY 1004 = compile upload, then 1005 = stage-portal.
            runner = FakeGitHubRunner(
                fail_runs={1003},
                upload_mbs={1002: 580.0, 1004: 590.0},
                receipts={
                    1005: {
                        "portalDeploymentId": "dep-cuda135",
                        "postState": "closed",
                        "portalStatus": {"deploymentState": "VALIDATED"},
                    }
                },
            )
            with self.assertRaises(RuntimeError):
                stage_release.main(
                    ["run", "--plan", str(plan_path), "--lane", "cuda-13.5"],
                    runner=runner,
                )

            mid = stage_release.load_plan(plan_path)
            lane = mid["lanes"]["cuda-13.5"]
            self.assertEqual("org.eclipse.deeplearning4j--repo-1001", lane["stagingRepositoryId"])
            self.assertEqual("completed", lane["steps"][0]["status"])
            self.assertEqual("failed", lane["steps"][1]["status"])

            # Resume: skips open AND skips completed step 0, retries ONLY step 1, then stage-portal!
            rc = stage_release.main(
                ["run", "--plan", str(plan_path), "--lane", "cuda-13.5"],
                runner=runner,
            )
            self.assertEqual(0, rc)
            done = stage_release.load_plan(plan_path)["lanes"]["cuda-13.5"]
            self.assertEqual("dep-cuda135", done["portalDeploymentId"])
            self.assertEqual("VALIDATED", done["portalState"])
            self.assertEqual(1170.0, stage_release.lane_uploaded_mb(done))
            # Exactly 5 dispatches total (open + base + failed compile + retried compile + stage-portal)
            self.assertEqual(5, len(runner.dispatched))
            # Never automatic!
            self.assertIn('"publishingType":"user_managed"', " ".join(runner.dispatched[-1][1]))

    def test_stage_portal_refuses_oversize_and_forbids_automatic(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / "plan.json"
            plan = stage_release.build_default_plan(
                "1.0.0-rewrite-alpha",
                "ag_new_release_updates_2",
                portal_max_size_mb=1800.0,
                runs={"windows-arm64-cuda-13.5": "52511544304"},
            )
            lane = plan["lanes"]["cuda-13.5"]
            lane["stagingRepositoryId"] = "org.eclipse.deeplearning4j--big-repo"
            for step in lane["steps"]:
                step["status"] = "completed"
                step["uploadedMb"] = 1200.0  # 2400 MB total > 1800 MB guard
            stage_release.save_plan(plan_path, plan)

            runner = FakeGitHubRunner()
            with self.assertRaisesRegex(RuntimeError, "portalMaxSizeMb"):
                stage_release.main(
                    ["stage-portal", "--plan", str(plan_path), "--lane", "cuda-13.5"],
                    runner=runner,
                )
            self.assertEqual([], runner.dispatched)

            with self.assertRaisesRegex(ValueError, "never automatic"):
                stage_release.build_stage_portal_command(plan, "cuda-13.5", publishing_type="automatic")

    def test_parse_uploaded_mb_handles_upload_and_empty_skip(self):
        log = "[ossrh:upload] [3/3] Completed upload into 'org.eclipse.deeplearning4j--abc' in 33s (170 files, 446.52 MB; state=open)."
        self.assertEqual(446.52, stage_release.parse_uploaded_mb(log))
        empty = "[ossrh:upload] [3/3] No artifacts remain after filtering; skipping Maven upload into 'abc'."
        self.assertEqual(0.0, stage_release.parse_uploaded_mb(empty))

    def test_mobile_step_commands_forward_filters_and_step_overrides(self):
        plan = stage_release.build_default_plan(
            "1.0.0-rewrite-alpha",
            "ag_new_release_updates_2",
            runs={"mobile-ios-sdx": "52634551141", "mobile-android-sdx": "52634546442"},
        )
        plan["lanes"]["sdx-aot"]["stagingRepositoryId"] = "org.eclipse.deeplearning4j--sdx-open"
        ios_step = [s for s in plan["lanes"]["sdx-aot"]["steps"] if s["id"] == "mobile-ios-sdx"][0]
        cmd = " ".join(stage_release.build_upload_command(plan, "sdx-aot", ios_step))
        self.assertIn("workflow=mobile-ios-sdx", cmd)
        self.assertIn("publishSourceRunId=52634551141", cmd)
        self.assertIn("publishArtifactPattern=mobile-ios-sdx-arm64", cmd)
        self.assertIn('"onlyArtifacts":"sdx-aot"', cmd)
        self.assertIn('"skipPublished":"true"', cmd)

    def test_upload_no_wait_respects_concurrency_cap_and_sync_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / "plan.json"
            plan = stage_release.build_default_plan(
                "1.0.0-rewrite-alpha",
                "ag_new_release_updates_2",
                runs={
                    "linux-arm64-cuda-13.1": "52511549101",
                    "linux-x86_64-cuda-13.1": "52511563604",
                    "windows-x86_64-cuda-13.1": "52511581901",
                },
            )
            plan["lanes"]["cuda-13.1-cudnn"]["stagingRepositoryId"] = "org.eclipse.deeplearning4j--open-131"
            stage_release.save_plan(plan_path, plan)

            runner = FakeGitHubRunner(upload_mbs={1001: 140.00, 1002: 584.10})
            rc = stage_release.main(
                ["upload", "--plan", str(plan_path), "--lane", "cuda-13.1-cudnn", "--no-wait", "--max-steps", "5"],
                runner=runner,
            )
            self.assertEqual(0, rc)
            # Capped strictly at 2 concurrent steps per repo (2 in_progress, 1 pending)
            self.assertEqual(2, len(runner.dispatched))
            self.assertEqual([], runner.watched)
            self.assertIn('"splitHelpers":"true"', " ".join(runner.dispatched[0][1]))

            mid = stage_release.load_plan(plan_path)["lanes"]["cuda-13.1-cudnn"]
            self.assertEqual("in_progress", mid["steps"][0]["status"])
            self.assertEqual("in_progress", mid["steps"][1]["status"])
            self.assertEqual("pending", mid["steps"][2]["status"])

            # Sync refreshes both completed steps and records uploadedMb
            rc = stage_release.main(["sync", "--plan", str(plan_path), "--lane", "cuda-13.1-cudnn"], runner=runner)
            self.assertEqual(0, rc)
            after = stage_release.load_plan(plan_path)["lanes"]["cuda-13.1-cudnn"]
            self.assertEqual("completed", after["steps"][0]["status"])
            self.assertEqual(140.00, after["steps"][0]["uploadedMb"])
            self.assertEqual("completed", after["steps"][1]["status"])
            self.assertEqual(584.10, after["steps"][1]["uploadedMb"])

    def test_publish_validated_triggers_only_validated_lanes_in_batches_and_updates_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "plan.json"
            plan = stage_release.build_default_plan("1.0.0-rewrite-alpha", "ag_new_release_updates_2")
            plan["lanes"]["java"]["portalDeploymentId"] = "dep-java"
            plan["lanes"]["java"]["portalState"] = "PUBLISHED"
            plan["lanes"]["cuda-13.5"]["portalDeploymentId"] = "dep-135"
            plan["lanes"]["cuda-13.5"]["portalState"] = "VALIDATED"
            plan["lanes"]["sdx-aot"]["portalDeploymentId"] = "dep-sdx"
            plan["lanes"]["sdx-aot"]["portalState"] = "VALIDATED"
            plan["lanes"]["nd4j-sdx"]["portalDeploymentId"] = "dep-nd4j-sdx"
            plan["lanes"]["nd4j-sdx"]["portalState"] = "VALIDATED"
            stage_release.save_plan(plan_path, plan)

            runner = FakeGitHubRunner(
                receipts={
                    1001: {
                        "action": "publish-validated",
                        "deployments": [
                            {"deploymentId": "dep-135", "action": "published", "preState": "VALIDATED", "postState": "PUBLISHED"},
                            {"deploymentId": "dep-sdx", "action": "published", "preState": "VALIDATED", "postState": "PUBLISHED"},
                        ],
                    },
                    1002: {
                        "action": "publish-validated",
                        "deployments": [
                            {"deploymentId": "dep-nd4j-sdx", "action": "published", "preState": "VALIDATED", "postState": "PUBLISHED"},
                        ],
                    },
                }
            )
            rc = stage_release.main(
                [
                    "publish-validated",
                    "--plan", str(plan_path),
                    "--lane", "java",
                    "--lane", "cuda-13.5",
                    "--lane", "sdx-aot",
                    "--lane", "nd4j-sdx",
                    "--batch-size", "2",
                    "--wait-seconds", "600",
                ],
                runner=runner,
            )
            self.assertEqual(0, rc)
            self.assertEqual(2, len(runner.dispatched))
            cmd1 = " ".join(runner.dispatched[0][1])
            cmd2 = " ".join(runner.dispatched[1][1])
            self.assertIn('"action":"publish-validated"', cmd1)
            self.assertIn('"deploymentId":"dep-135,dep-sdx"', cmd1)
            self.assertIn('"waitSeconds":600', cmd1)
            self.assertIn('"deploymentId":"dep-nd4j-sdx"', cmd2)
            self.assertNotIn("dep-java", cmd1 + cmd2)
            after = stage_release.load_plan(plan_path)
            self.assertEqual("PUBLISHED", after["lanes"]["cuda-13.5"]["portalState"])
            self.assertEqual("PUBLISHED", after["lanes"]["sdx-aot"]["portalState"])
            self.assertEqual("PUBLISHED", after["lanes"]["nd4j-sdx"]["portalState"])


if __name__ == "__main__":
    unittest.main()
