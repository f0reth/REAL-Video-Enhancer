"""Qt editor acceptance tests without dependency installation or network."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import importlib.util
import subprocess
import sys
import types
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from src.Settings import Settings
from src.Command import RuntimePaths
from src.Jobs import VideoInfo, JobState
from src.ModelSpec import ModelSpec
from src.ui.Editor import Editor
from src.ui.ModelPicker import ModelTable, ModelFilter

APP = QApplication.instance() or QApplication([])


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.editor = Editor(RuntimePaths('', '', '', '', self.temp.name, ''),
                             ['pytorch (cpu)', 'ncnn'], Settings(self.root / 'settings.json', self.temp.name))
        self.editor.resize(1280, 650)
        self.editor.show()
        self.addCleanup(self.editor.close)
        for name in ('a.mkv', 'b.mkv'):
            path = self.root / name
            path.write_bytes(b'input')
            self.editor.add_video(str(path), VideoInfo(640, 360, 29.97, 300))
        APP.processEvents()

    def test_video_state_and_job_are_independent(self):
        e = self.editor
        e.inputs.setCurrentRow(0)
        e.controls['quality'].setValue(23)
        e.commit(False)
        job = e.queue.queue[0]
        e.controls['quality'].setValue(30)
        e.inputs.setCurrentRow(1)
        self.assertEqual(e.controls['quality'].value(), 18)
        e.inputs.setCurrentRow(0)
        self.assertEqual(e.controls['quality'].value(), 30)
        self.assertEqual(job.options.encoding.quality, 23)
        e.commit(False)
        self.assertEqual(len(e.queue.queue), 1)
        self.assertIn('reserved', e.status.text())

    def test_encoder_and_model_changes_clear_invalid_values(self):
        e = self.editor
        e.controls['codec'].setCurrentText('prores_ks')
        self.assertIsNone(e.drafts[e.current].encoding.quality)
        self.assertEqual(e.drafts[e.current].encoding.pixel_format, 'yuv422p10le')
        self.assertFalse(e.controls['quality'].isEnabled())
        e.controls['codec'].setCurrentText('h264_nvenc')
        self.assertEqual(e.drafts[e.current].encoding.preset, 'p4')
        self.assertIn('-cq:v', e.arguments.toPlainText())
        rife = ModelSpec('rife', 'RIFE', 'interpolate', '/rife', 1, ('pytorch',), ('ensemble',), 'rife.zip')
        e.set_model('interpolate', rife)
        e.controls['ensemble'].setChecked(True)
        e.controls['interpolate_factor'].setValue(2)
        e.set_model('interpolate', replace(rife, id='other', options=()))
        self.assertFalse(e.drafts[e.current].processing.ensemble)
        e.set_model('interpolate', None)
        self.assertEqual(e.drafts[e.current].processing.interpolate_factor, 1)

    def test_validation_and_common_submission(self):
        e = self.editor
        e.controls['container'].setCurrentText('mp4')
        self.assertFalse(e.render_button.isEnabled())
        e.controls['audio_codec'].setCurrentText('aac')
        e.controls['subtitle_codec'].setCurrentText('mov_text')
        self.assertTrue(e.render_button.isEnabled())
        with patch.object(e.executor, 'submit') as submit:
            e.commit(True)
            self.assertIs(submit.call_args.args[0][0], e.queue.queue[0])
        e.output.setText(e.drafts[e.current].inputFile)
        e.commit(False)
        self.assertEqual(len(e.queue.queue), 1)

    def test_layout_and_search(self):
        e = self.editor
        APP.processEvents()
        self.assertTrue(e.render_button.isVisible())
        self.assertLessEqual(e.render_button.mapTo(e, e.render_button.rect().bottomRight()).y(), e.height())
        self.assertLessEqual(e.summary.mapTo(e, e.summary.rect().bottomRight()).y(), e.height())
        e.toggle_inputs()
        self.assertTrue(e.inputs.isHidden())
        e.search_settings('CRF')
        self.assertEqual(sum(not group.isHidden() for group in e.groups), 1)
        model = ModelSpec('local', 'Compact', 'upscale', '/model', 2, ('pytorch',), download='model')
        table = ModelTable([model])
        proxy = ModelFilter()
        proxy.setSourceModel(table)
        proxy.query = 'compact'
        proxy.invalidateFilter()
        self.assertEqual(proxy.rowCount(), 1)
        proxy.query = 'rife'
        proxy.invalidateFilter()
        self.assertEqual(proxy.rowCount(), 0)

    def test_main_window_uses_editor(self):
        root = Path(__file__).resolve().parents[1]
        uic = Path(sys.executable).parent / ('pyside6-uic.exe' if os.name == 'nt' else 'pyside6-uic')
        code = subprocess.check_output([str(uic), str(root / 'testRVEInterface.ui')], text=True, encoding='utf-8')
        code = '\n'.join(line for line in code.splitlines() if not (line.startswith('import ') and line.endswith('_rc')))
        designer = types.ModuleType('mainwindow')
        exec(code, designer.__dict__)
        with patch.dict(sys.modules, mainwindow=designer), patch('requests.head'):
            from src import Util
            with patch.object(Util, 'createDirectory'), patch.object(Util, 'log'):
                spec = importlib.util.spec_from_file_location('application', root / 'REAL-Video-Enhancer.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            with patch.object(module, 'Settings', return_value=self.editor.settings), \
                 patch.object(module, 'IS_INSTALLED', True), \
                 patch.object(module.Dependency, '__subclasses__', return_value=[]), \
                 patch.object(module, 'DownloadTab'), patch.object(module, 'HomeTab'), \
                 patch.object(module, 'DownloadDependencies'), patch.object(module, 'log'), \
                 patch.object(module.FileHandler, 'createDirectory'), \
                 patch.object(module.BackendHandler, 'getAvailableBackends', return_value=(['pytorch (cpu)'], '')), \
                 patch.object(module.Python, 'get_version', return_value='test'):
                window = module.MainWindow()
                window.resize(1366, 768)
                window.show()
                APP.processEvents()
                self.assertIs(window.stackedWidget.currentWidget(), window.editor)
                self.assertTrue(window.editor.render_button.isVisible())
                self.assertLessEqual(window.editor.render_button.mapTo(window, window.editor.render_button.rect().bottomRight()).y(), 768)
                window._closing = True
                window.close()


if __name__ == '__main__':
    unittest.main()
