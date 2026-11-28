import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.cli import HandleApplication, main
from backend.models import import_upscale_model, list_imported_models, resolve_model, validate_model


class ModelImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "Model with spaces.PTH"
        self.source.write_bytes(b"test weights")
        self.directory = self.root / "models"

    def test_import_resolve_and_list_preserve_original(self):
        name = import_upscale_model(self.source, self.directory, "anime-2x")
        self.assertEqual(name, "custom:anime-2x")
        path = Path(resolve_model(name, "upscale", "tensorrt", self.directory))
        self.assertEqual(path.read_bytes(), self.source.read_bytes())
        self.assertNotEqual(path, self.source)
        self.assertEqual(list(list_imported_models(self.directory)), [(name, path)])
        with self.assertRaises(ValueError):
            validate_model(name, "denoise", "tensorrt", self.directory)
        with self.assertRaises(ValueError):
            validate_model(name, "upscale", "ncnn", self.directory)

    def test_duplicate_does_not_replace_existing_model(self):
        name = import_upscale_model(self.source, self.directory, "anime")
        self.source.write_bytes(b"changed weights")
        with self.assertRaises(ValueError):
            import_upscale_model(self.source, self.directory, "anime")
        self.assertEqual(Path(resolve_model(name, "upscale", "pytorch", self.directory)).read_bytes(), b"test weights")

    def test_invalid_sources_names_and_missing_imports(self):
        for name in ["../outside", "", "name/child", "CON", "nul.pth", "trailing."]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                import_upscale_model(self.source, self.directory, name)
        for source in [self.root / "missing.pth", self.root / "empty.pth", self.root / "model.txt"]:
            if source.name != "missing.pth":
                source.write_bytes(b"" if source.name == "empty.pth" else b"weights")
            with self.assertRaises(ValueError):
                import_upscale_model(source, self.directory, "model")
        with self.assertRaises(ValueError):
            resolve_model("custom:missing", "upscale", "tensorrt", self.directory)

    def test_failed_copy_does_not_publish_model(self):
        with patch("backend.models.shutil.copyfile", side_effect=OSError("copy failed")), self.assertRaises(OSError):
            import_upscale_model(self.source, self.directory, "broken")
        self.assertEqual(list((self.directory / "imported").iterdir()), [])
        self.assertTrue(self.source.exists())

    def test_supported_extensions_and_default_name(self):
        for suffix in [".pth", ".pt", ".pkl", ".safetensors"]:
            source = self.root / (suffix[1:] + suffix)
            source.write_bytes(b"weights")
            self.assertEqual(import_upscale_model(source, self.directory), "custom:" + suffix[1:])

    def test_cli_import_needs_no_video_or_ffmpeg(self):
        with contextlib.redirect_stdout(io.StringIO()) as output, patch.object(HandleApplication, "renderVideo") as render:
            result = main(["--no-config", "--import-upscale-model", str(self.source), "--model-name", "anime", "--models-dir", str(self.directory)])
        self.assertEqual(result, 0)
        self.assertIn("custom:anime", output.getvalue())
        render.assert_not_called()

    def test_config_resolves_import_with_cli_model_directory(self):
        name = import_upscale_model(self.source, self.directory, "anime")
        config = self.root / "config.toml"
        config.write_text('[render]\nupscale_model="custom:anime"\n[rve]\nmodels_dir="missing"', encoding="utf-8")
        source = self.root / "input.mp4"
        source.touch()
        with patch("shutil.which", return_value="ffmpeg"), patch.object(HandleApplication, "renderVideo"):
            app = HandleApplication(["--config", str(config), "--models-dir", str(self.directory), "-i", str(source), "-o", str(self.root / "out.mkv")])
        self.assertEqual(app.args.upscale_model, resolve_model(name, "upscale", "tensorrt", self.directory))
