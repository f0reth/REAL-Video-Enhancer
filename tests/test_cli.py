import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.cli import HandleApplication, main
from backend.batch import plan_jobs, run_jobs
from backend.models import resolve_model


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.mp4"
        self.source.write_bytes(b"video")
        # Never read the real rve.toml: it could start an actual render.
        config = patch("backend.config.DEFAULT_CONFIG", self.root / "rve.toml")
        config.start()
        self.addCleanup(config.stop)

    def parse(self, *args):
        app = HandleApplication.__new__(HandleApplication)
        app.args = app.handleArguments(list(args))
        return app

    def test_cancelled_batch_preserves_partial_and_stops(self):
        destination = self.root / "output.mkv"
        existing = self.root / "output.partial.mkv"
        existing.write_bytes(b"previous")
        def render(*args, **kwargs):
            import json
            payload = json.loads(kwargs["input"])
            Path(payload["args"]["output"]).write_bytes(b"finalized")
            return argparse.Namespace(returncode=131)
        with patch("subprocess.run", side_effect=render) as run:
            with self.assertRaises(KeyboardInterrupt):
                run_jobs(argparse.Namespace(overwrite=False), "ffmpeg",
                         [(self.source, destination), (self.source, self.root / "next.mkv")])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(existing.read_bytes(), b"previous")
        self.assertEqual((self.root / "output.partial.1.mkv").read_bytes(), b"finalized")
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".rve-*")), [])

    def test_cancel_before_finalization_does_not_publish_output(self):
        with patch("subprocess.run", return_value=argparse.Namespace(returncode=130)):
            with self.assertRaises(KeyboardInterrupt):
                run_jobs(argparse.Namespace(overwrite=False), "ffmpeg",
                         [(self.source, self.root / "output.mkv")])
        self.assertEqual(list(self.root.glob("*.mkv")), [])
        self.assertEqual(list(self.root.glob(".rve-*")), [])

    def test_defaults_and_subtitles(self):
        app = self.parse("--no-merge-subtitles")
        self.assertEqual(app.args.backend, "tensorrt")
        self.assertFalse(app.args.merge_subtitles)

    def test_input_validation_before_loading_inference(self):
        for flags in [[], ["-i", str(self.source)],
                      ["-i", str(self.source), "-o", str(self.source), "--overwrite"],
                      ["-i", str(self.source), "-o", str(self.root / "out.mkv"), "--interpolate-factor", "nan"]]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(flags)
                self.assertEqual(error.exception.code, 2)

    def test_model_resolved_and_passed_as_restoration(self):
        with patch("backend.cli.resolve_model", return_value="C:/models/drunet.pth") as resolve, \
             patch("shutil.which", return_value="ffmpeg"), \
             patch.object(HandleApplication, "renderVideo") as render:
            app = HandleApplication(["-i", str(self.source), "-o", str(self.root / "out.mkv"), "--denoise-model", "drunet"])
        self.assertEqual(app.args.extra_restoration_models, ["C:/models/drunet.pth"])
        self.assertEqual(resolve.call_args.args[1:3], ("denoise", "tensorrt"))
        render.assert_called_once()

    def test_invalid_scene_detection_fails_before_model_loading(self):
        with patch("backend.cli.resolve_model") as resolve, contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit) as result:
                HandleApplication(["--no-config", "-i", str(self.source),
                                   "-o", str(self.root / "out.mp4"),
                                   "--interpolate-model", "rife-4.26", "--interpolate-factor", "2",
                                   "--scene-detect-method", "sudo_scene_detect"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("model-based detection requires", errors.getvalue())
        resolve.assert_not_called()

    def test_hdr_is_rejected_for_sdr_only_backends(self):
        model = self.root / "model.onnx"
        model.write_bytes(b"model")
        for backend, name, args in (("ncnn", "NCNN", []), ("directml", "DirectML", ["--upscale-model", str(model)])):
            with self.subTest(backend=backend), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as result:
                    HandleApplication(["--no-config", "-i", str(self.source), "-o", str(self.root / "out.mkv"),
                                       "--backend", backend, "--hdr-mode", *args])
                self.assertEqual(result.exception.code, 2)
                self.assertIn(f"{name} does not support HDR", errors.getvalue())

    def test_directml_allows_hdr_without_a_model(self):
        with patch("backend.cli.shutil.which", return_value="ffmpeg"), \
                patch.object(HandleApplication, "renderVideo") as render:
            HandleApplication(["--no-config", "-i", str(self.source), "-o", str(self.root / "out.mkv"),
                               "--backend", "directml", "--hdr-mode"])
        render.assert_called_once()

    def test_recursive_plan_preserves_hierarchy_and_avoids_collisions(self):
        source = self.root / "input"
        (source / "sub").mkdir(parents=True)
        for relative in ["clip.mp4", "other.mkv", "sub/clip.mp4", "notes.txt"]:
            (source / relative).touch()
        jobs = plan_jobs(source, self.root / "output", True)
        self.assertEqual(len(jobs), 3)
        self.assertEqual(len({str(output) for _, output in jobs}), 3)
        self.assertEqual(len(plan_jobs(source, self.root / "output")), 2)
        same_folder = plan_jobs(source, source, extension="mp4", operations=("denoise",))
        self.assertEqual(same_folder[0][1].name, "clip_denoise.mp4")
        (source / "clip_denoise.mp4").touch()
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            plan_jobs(source, source, extension="mp4", operations=("denoise",))
        with self.assertRaises(ValueError):
            plan_jobs(source, source / "output", True)

    def test_batch_continues_after_failure(self):
        jobs = [(self.source, self.root / "a.mkv"), (self.source, self.root / "b.mkv")]
        with patch("subprocess.run", side_effect=[argparse.Namespace(returncode=1), argparse.Namespace(returncode=0)]) as run, contextlib.redirect_stderr(io.StringIO()):
            result = run_jobs(argparse.Namespace(overwrite=False), "ffmpeg", jobs)
        self.assertEqual(result, 1)
        self.assertEqual(run.call_count, 2)
        self.assertFalse((self.root / "a.mkv").exists())
        self.assertTrue((self.root / "b.mkv").exists())
        self.assertFalse(list(self.root.glob(".rve-*")))

    def test_failed_overwrite_preserves_existing_output(self):
        output = self.root / "out.mkv"
        output.write_bytes(b"original")
        with patch("subprocess.run", return_value=argparse.Namespace(returncode=1)), contextlib.redirect_stderr(io.StringIO()):
            result = run_jobs(argparse.Namespace(overwrite=True), "ffmpeg", [(self.source, output)])
        self.assertEqual(result, 1)
        self.assertEqual(output.read_bytes(), b"original")

    def test_download_is_cached(self):
        response = io.BytesIO(b"weights")
        response.headers = {"Content-Length": "7"}
        with patch("urllib.request.urlopen", return_value=response) as download:
            first = resolve_model("drunet", "denoise", "tensorrt", self.root)
            second = resolve_model("drunet", "denoise", "tensorrt", self.root)
        self.assertEqual(first, second)
        self.assertEqual(Path(first).read_bytes(), b"weights")
        download.assert_called_once()

    def test_download_uses_catalog_url_and_filename(self):
        for name, task, url in [
            ("drunet", "denoise", "https://github.com/TNTwise/real-video-enhancer-models/releases/download/models/drunet_color.pth"),
            ("realesr-animevideov3", "upscale", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"),
        ]:
            with self.subTest(name=name):
                response = io.BytesIO(b"weights")
                response.headers = {"Content-Length": "7"}
                with patch("urllib.request.urlopen", return_value=response) as download, contextlib.redirect_stderr(io.StringIO()):
                    path = resolve_model(name, task, "tensorrt", self.root)
                self.assertEqual(download.call_args.args[0], url)
                self.assertEqual(Path(path).name, url.rsplit("/", 1)[-1])

    def test_incomplete_download_is_not_published(self):
        response = io.BytesIO(b"short")
        response.headers = {"Content-Length": "100"}
        with patch("urllib.request.urlopen", return_value=response), self.assertRaises(OSError):
            resolve_model("drunet", "denoise", "tensorrt", self.root)
        self.assertFalse((self.root / "drunet_color.pth").exists())
        self.assertFalse(list(self.root.glob("*.part")))


if __name__ == "__main__":
    unittest.main()
