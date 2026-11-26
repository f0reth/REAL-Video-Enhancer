import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.cli import HandleApplication, main
from backend.batch import plan_jobs, run_jobs


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "rve.toml"
        self.discovery = patch("backend.config.DEFAULT_CONFIG", self.config)
        self.discovery.start()
        self.addCleanup(self.discovery.stop)

    def parse(self, *args):
        app = HandleApplication.__new__(HandleApplication)
        return app.handleArguments(list(args))

    def write(self, text):
        self.config.write_text(text, encoding="utf-8")

    def test_automatic_loading_and_explicit_cli_precedence(self):
        self.write('[rve]\nbackend="pytorch"\n[output]\ncrf=25\noverwrite=true\n[render]\nrecursive=true\n')
        args = self.parse("--crf", "17", "--no-overwrite", "--no-recursive")
        self.assertEqual(args.backend, "pytorch")
        self.assertEqual(args.crf, 17)
        self.assertFalse(args.overwrite)
        self.assertFalse(args.recursive)
        self.assertEqual(args.config, str(self.config))

    def test_no_config_and_missing_automatic_config(self):
        self.assertEqual(self.parse().backend, "tensorrt")
        self.write('bad TOML')
        self.assertEqual(self.parse("--no-config").backend, "tensorrt")

    def test_explicit_file_replaces_automatic_file(self):
        self.write('[rve]\nbackend="pytorch"')
        alternate = self.root / "alternate.toml"
        alternate.write_text('[output]\ncrf=29', encoding="utf-8")
        args = self.parse("--config", str(alternate))
        self.assertEqual(args.crf, 29)
        self.assertEqual(args.backend, "tensorrt")

    def test_relative_paths_use_config_directory_but_cli_paths_do_not(self):
        self.write('''[render]
input="videos"
denoise_model="drunet"
upscale_model="custom/model.pth"
extra_restoration_models=["deh264", "custom/restore.pth"]
[output]
output="results"
[rve]
models_dir="weights"
[ffmpeg]
ffmpeg_path="bin/ffmpeg.exe"
''')
        args = self.parse("--output", "cli-output")
        self.assertEqual(args.input, str(self.root / "videos"))
        self.assertEqual(args.output, "cli-output")
        self.assertEqual(args.denoise_model, "drunet")
        self.assertEqual(args.upscale_model, str(self.root / "custom/model.pth"))
        self.assertEqual(args.models_dir, str(self.root / "weights"))
        self.assertEqual(args.ffmpeg_path, str(self.root / "bin/ffmpeg.exe"))
        self.assertEqual(args.extra_restoration_models, ["deh264", str(self.root / "custom/restore.pth")])

    def test_cli_arrays_replace_file_arrays(self):
        self.write('''[render]
extra_restoration_models=["deh264"]
[ffmpeg]
encoder_args=["-c:v", "libx265"]
output_args=["-metadata", "title=Video with spaces"]
''')
        args = self.parse("--extra-restoration-models", "first.pth", "--extra-restoration-models", "second.pth", "--encoder-args", "[]")
        self.assertEqual(args.extra_restoration_models, ["first.pth", "second.pth"])
        self.assertEqual(args.encoder_args, [])
        self.assertEqual(args.output_args, ["-metadata", "title=Video with spaces"])

    def test_invalid_configs_fail_with_argument_error(self):
        documents = ['[unknown]\na=1', '[rve]\nbacknd="pytorch"',
                     '[rve]\nbackend="bad"', '[output]\ncrf=true',
                     '[render]\nrecursive="false"', '[render]\ninterpolate_factor=nan',
                     '[ffmpeg]\noutput_args="-preset fast"',
                     '[ffmpeg]\nencoder_args=["-crf", 18]', 'invalid TOML']
        for document in documents:
            with self.subTest(document=document), contextlib.redirect_stderr(io.StringIO()):
                self.write(document)
                with self.assertRaises(SystemExit) as error:
                    self.parse()
                self.assertEqual(error.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--config", str(self.root / "missing.toml"))

    def test_show_config_does_not_start_processing(self):
        self.write('[output]\ncrf=23')
        with contextlib.redirect_stdout(io.StringIO()) as output, patch.object(HandleApplication, "renderVideo") as render:
            self.assertEqual(main(["--show-config"]), 0)
        self.assertEqual(json.loads(output.getvalue())["crf"], 23)
        render.assert_not_called()

    def test_batch_keeps_selected_container_in_worker_output(self):
        source = self.root / "input"
        source.mkdir()
        (source / "clip.mkv").touch()
        jobs = plan_jobs(source, self.root / "out", extension="mp4")
        self.assertEqual(jobs[0][1].name, "clip.mkv.enhanced.mp4")
        with patch("subprocess.run", return_value=argparse.Namespace(returncode=0)) as run, contextlib.redirect_stderr(io.StringIO()):
            args = argparse.Namespace(overwrite=False, output_args=["-metadata", "title=Hello world"])
            self.assertEqual(run_jobs(args, "ffmpeg", jobs), 0)
        values = json.loads(run.call_args.kwargs["input"])["args"]
        self.assertTrue(values["output"].endswith(".mp4"))
        self.assertEqual(values["output_args"], args.output_args)
