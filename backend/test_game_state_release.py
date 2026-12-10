"""Tests for game-state files on the GitHub release and the NBA_Data commit path list."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from admin import cli as admin_cli  # noqa: E402
from admin import game_state_release as gsr  # noqa: E402


class RemoteUrlTests(unittest.TestCase):
    def test_game_state_files_come_from_release(self):
        url = config.build_pbp_remote_url("game_states/regular/2025-26/_states_2025-26_regular.parquet")
        self.assertEqual(
            url,
            "https://github.com/millxing/NBA_Data/releases/download/game-states/_states_2025-26_regular.parquet",
        )

    def test_other_pbp_files_come_from_raw(self):
        url = config.build_pbp_remote_url("/winprob_models/wpm_2025-26.json")
        self.assertEqual(url, f"{config.PBP_GITHUB_RAW_BASE_URL}/winprob_models/wpm_2025-26.json")


class FakeRelease(gsr.GameStateRelease):
    """In-memory release. Records every change."""

    def __init__(self, assets: dict[str, bytes]):
        super().__init__(repo="owner/repo", tag="game-states", gh=self._no_gh)
        self.files = dict(assets)
        self.ids = {name: i for i, name in enumerate(assets, start=1)}
        self.next_id = 100
        self.calls: list[tuple] = []

    @staticmethod
    def _no_gh(args):
        raise AssertionError(f"unexpected gh call {args}")

    def ensure_release(self, create):
        self.release_id = 1
        return True

    def list_assets(self):
        return {
            name: {"id": self.ids[name], "name": name, "digest": "sha256:" + __import__("hashlib").sha256(data).hexdigest()}
            for name, data in self.files.items()
        }

    def upload(self, path):
        self.calls.append(("upload", path.name))
        self.files[path.name] = path.read_bytes()
        self.ids[path.name] = self.next_id
        self.next_id += 1

    def _name_for(self, asset_id):
        return next(n for n, i in self.ids.items() if i == asset_id)

    def delete_asset(self, asset_id):
        name = self._name_for(asset_id)
        self.calls.append(("delete", name))
        del self.files[name], self.ids[name]

    def rename_asset(self, asset_id, name):
        old = self._name_for(asset_id)
        self.calls.append(("rename", old, name))
        self.files[name] = self.files.pop(old)
        self.ids[name] = self.ids.pop(old)


def _write_season(repo: Path, season: str, phase: str, states: bytes, metrics: bytes) -> None:
    d = repo / "PBPdata" / "game_states" / phase / season
    d.mkdir(parents=True, exist_ok=True)
    (d / f"_states_{season}_{phase}.parquet").write_bytes(states)
    (d / f"_timeline_metrics_{season}_{phase}.json").write_bytes(metrics)
    (d / f"_index_{season}_{phase}.json").write_bytes(b"{}")  # not published


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        _write_season(self.repo, "2025-26", "regular", b"S25", b"M25")
        _write_season(self.repo, "2026-27", "regular", b"S26-new", b"M26")

    def tearDown(self):
        self.tmp.cleanup()

    def test_uploads_only_changed_and_new_files(self):
        release = FakeRelease({
            "_states_2025-26_regular.parquet": b"S25",
            "_timeline_metrics_2025-26_regular.json": b"M25",
            "_states_2026-27_regular.parquet": b"S26-old",
            "_states_2024-25_regular.parquet.uploading": b"leftover",
        })
        rc = gsr.publish_game_states(self.repo, seasons=None, phases=("regular",), release=release)
        self.assertEqual(rc, 0)
        self.assertEqual(release.files["_states_2026-27_regular.parquet"], b"S26-new")
        self.assertEqual(release.files["_timeline_metrics_2026-27_regular.json"], b"M26")
        self.assertNotIn("_states_2024-25_regular.parquet.uploading", release.files)
        self.assertNotIn("_index_2026-27_regular.json", release.files)
        uploaded = [c[1] for c in release.calls if c[0] == "upload"]
        self.assertEqual(
            uploaded,
            ["_states_2026-27_regular.parquet.uploading", "_timeline_metrics_2026-27_regular.json.uploading"],
        )
        # The old file is deleted only after the new one is uploaded.
        order = [c for c in release.calls if "_states_2026-27" in "".join(c[1:])]
        self.assertEqual([c[0] for c in order], ["upload", "delete", "rename"])

    def test_dry_run_changes_nothing(self):
        release = FakeRelease({"_states_2025-26_regular.parquet": b"old"})
        rc = gsr.publish_game_states(self.repo, seasons=None, phases=("regular",), dry_run=True, release=release)
        self.assertEqual(rc, 0)
        self.assertEqual(release.calls, [])

    def test_named_season_with_missing_file_fails(self):
        release = FakeRelease({})
        rc = gsr.publish_game_states(self.repo, seasons=["2026-27"], phases=("playoffs",), release=release)
        self.assertEqual(rc, 1)
        self.assertEqual(release.calls, [])

    def test_failed_upload_keeps_old_file(self):
        release = FakeRelease({"_states_2026-27_regular.parquet": b"S26-old"})

        def broken_upload(path):
            raise RuntimeError("network down")

        release.upload = broken_upload
        with self.assertRaises(RuntimeError):
            gsr.publish_game_states(self.repo, seasons=["2026-27"], phases=("regular",), release=release)
        self.assertEqual(release.files["_states_2026-27_regular.parquet"], b"S26-old")


class GhRetryTests(unittest.TestCase):
    def _run(self, args, results):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            code, err = results[len(calls) - 1]
            return subprocess.CompletedProcess(cmd, code, stdout="ok" if code == 0 else "", stderr=err)

        sleeps = []
        with mock.patch.object(gsr.subprocess, "run", fake_run), mock.patch.object(gsr, "_find_gh", return_value="gh"):
            try:
                out = gsr.run_gh(args, sleep=sleeps.append)
            except RuntimeError as e:
                out = e
        return out, calls, sleeps

    def test_read_only_call_retries_after_504(self):
        out, calls, sleeps = self._run(["api", "repos/o/r/releases"], [(1, "HTTP 504"), (0, "")])
        self.assertEqual(out, "ok")
        self.assertEqual(len(calls), 2)
        self.assertEqual(sleeps, [5])

    def test_404_is_not_retried(self):
        out, calls, _ = self._run(["api", "repos/o/r/releases/tags/x"], [(1, "HTTP 404: Not Found")])
        self.assertIsInstance(out, RuntimeError)
        self.assertEqual(len(calls), 1)

    def test_changing_call_is_not_retried(self):
        out, calls, _ = self._run(["api", "-X", "DELETE", "repos/o/r/releases/assets/1"], [(1, "HTTP 504")])
        self.assertIsInstance(out, RuntimeError)
        self.assertEqual(len(calls), 1)


class GhPaginationTests(unittest.TestCase):
    def test_list_assets_joins_pages(self):
        pages = [[{"id": 1, "name": "a"}], [{"id": 2, "name": "b"}]]
        release = gsr.GameStateRelease(repo="o/r", tag="t", gh=lambda args: json.dumps(pages))
        release.release_id = 5
        self.assertEqual(sorted(release.list_assets()), ["a", "b"])


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


class CommitPathTests(unittest.TestCase):
    def test_commit_adds_only_pipeline_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            remote = tmp / "remote.git"
            repo = tmp / "NBA_Data"
            _git(tmp, "init", "--bare", "-b", "main", str(remote))
            _git(tmp, "init", "-b", "main", str(repo))
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Test")
            (repo / "team_game_logs").mkdir()
            (repo / "team_game_logs" / "a.csv").write_text("x\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "init")
            _git(repo, "remote", "add", "origin", str(remote))
            _git(repo, "push", "-u", "origin", "main")

            (repo / "team_game_logs" / "a.csv").write_text("y\n")
            (repo / "contributions").mkdir()
            (repo / "contributions" / "c.json").write_text("{}")
            (repo / "stray_notes.txt").write_text("work in progress")
            states = repo / "PBPdata" / "game_states" / "regular"
            states.mkdir(parents=True)
            (states / "_states_x.parquet").write_text("big")

            rc = admin_cli.commit_and_push("update", repo)
            self.assertEqual(rc, 0)
            committed = set(_git(repo, "show", "--name-only", "--format=", "HEAD").split())
            self.assertEqual(committed, {"team_game_logs/a.csv", "contributions/c.json"})
            untracked = _git(repo, "status", "--porcelain")
            self.assertIn("stray_notes.txt", untracked)
            self.assertIn("PBPdata/", untracked)
            self.assertEqual(_git(repo, "rev-parse", "HEAD"), _git(repo, "rev-parse", "origin/main"))

            # Only changes outside the pipeline folders: no commit.
            head = _git(repo, "rev-parse", "HEAD")
            self.assertEqual(admin_cli.commit_and_push("noop", repo), 0)
            self.assertEqual(_git(repo, "rev-parse", "HEAD"), head)


if __name__ == "__main__":
    unittest.main()
