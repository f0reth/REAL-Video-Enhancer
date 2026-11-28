"""Per-video editing with immutable snapshots and a single submission path."""
from dataclasses import replace, fields
from pathlib import Path
import shlex

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSplitter,
    QScrollArea, QListWidget, QLabel, QPushButton, QLineEdit, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QGroupBox, QPlainTextEdit, QFileDialog, QMessageBox, QSizePolicy)

from ..Jobs import RenderOptions, VideoInfo, ProcessingSettings, ExecutionSettings, JobState
from ..GenerateFFMpegCommand import build_encoder_command
from ..EncoderCapabilities import ENCODERS, encoder_defaults
from ..Execution import Executor
from .RenderQueue import RenderQueue, STATE_LABELS
from .ModelPicker import ModelPicker


THEME = '''
QWidget { background: #20242b; color: #eef0f4; font-size: 12px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget, QTableView {
 background: #15181e; border: 1px solid #596273; padding: 4px; }
QPushButton { background: #343f50; border: 1px solid #68768c; padding: 6px; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
 border: 2px solid #83baff; }
QWidget:disabled { color: #9299a5; }
QGroupBox { border: 1px solid #596273; margin-top: 12px; padding-top: 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; }
'''


class VideoProbe(QThread):
    loaded = Signal(str, object, str)

    def __init__(self, paths, parent):
        super().__init__(parent)
        self.paths = paths

    def run(self):
        from ..VideoInfo import VideoLoader
        for path in self.paths:
            try:
                loader = VideoLoader(path)
                loader.loadVideo()
                if not loader.isValidVideo():
                    raise ValueError('動画を読み取れません')
                loader.getData()
                info = VideoInfo(loader.width, loader.height, loader.fps, loader.total_frames,
                                 loader.color_space, loader.color_primaries, loader.color_transfer)
                self.loaded.emit(path, info, f'{loader.pixel_format} / {loader.bit_depth} bit / HDR: {loader.is_hdr}')
            except Exception as error:
                self.loaded.emit(path, None, str(error))


class Editor(QWidget):
    def __init__(self, paths, backends, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.drafts = []
        self.baselines = []
        self.input_details = []
        self.current = -1
        self.loading = False
        self.probes = []
        self.controls = {}
        self.groups = []
        self.setStyleSheet(THEME)
        root = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        root.addLayout(toolbar)
        self.button(toolbar, '入力一覧を開閉', self.toggle_inputs)
        self.button(toolbar, '動画を追加', self.open_files)
        self.modified = QLabel('動画を追加してください')
        toolbar.addWidget(self.modified, 1)
        self.button(toolbar, '初期値へ戻す', self.reset_current)
        self.splitter = QSplitter()
        root.addWidget(self.splitter, 1)
        self.inputs = QListWidget()
        self.inputs.setMinimumWidth(130)
        self.splitter.addWidget(self.inputs)
        center = QWidget()
        middle = QVBoxLayout(center)
        self.info = QLabel('入力情報')
        self.info.setWordWrap(True)
        middle.addWidget(self.info)
        comparison = QLabel('入力／処理後・A／B 比較\n工程3で接続予定')
        comparison.setAlignment(Qt.AlignmentFlag.AlignCenter)
        middle.addWidget(comparison, 1)
        comparison_controls = QHBoxLayout()
        middle.addLayout(comparison_controls)
        for title in ('試し書き出し', 'Aに保存', 'Bに保存', '等倍'):
            button = self.button(comparison_controls, title, lambda: None)
            button.setEnabled(False)
            button.setToolTip('工程3で比較・区間プレビューを実装します')
        self.splitter.addWidget(center)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(370)
        content = QWidget()
        self.form_root = QVBoxLayout(content)
        search = QLineEdit()
        search.setPlaceholderText('設定内検索')
        search.textChanged.connect(self.search_settings)
        self.form_root.addWidget(search)
        order = QLabel('固定順: 圧縮劣化除去 → ノイズ除去 → 補間 → 拡大 → 最終リサイズ')
        order.setWordWrap(True)
        self.form_root.addWidget(order)
        model_form = self.group('処理モデル')
        self.model_buttons = {}
        for kind, title in (('decompress', '圧縮劣化除去'), ('denoise', 'ノイズ除去'), ('interpolate', 'フレーム補間'), ('upscale', 'アップスケール')):
            row = QHBoxLayout()
            self.model_buttons[kind] = self.button(row, '未選択', lambda checked=False, k=kind: self.choose_model(k))
            self.model_buttons[kind].setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.button(row, '解除', lambda checked=False, k=kind: self.set_model(k, None))
            model_form.addRow(title, row)
        process = self.group('倍率・処理設定')
        self.number(process, 'interpolate_factor', '補間倍率', 1, 16, 1, True)
        self.number(process, 'upscale_factor', '最終拡大倍率', 1, 8, 1)
        for key, title in [('slow_motion', 'スローモーション'), ('ensemble', 'Ensemble'), ('dynamic_flow', '動的光学フロー'), ('tiling_enabled', 'タイル処理'), ('hdr', 'HDR処理')]:
            self.check(process, key, title)
        self.number(process, 'tile_size', 'タイルサイズ px（0: 自動）', 0, 8192, 0)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        process.addRow(self.reason)
        execution = self.group('GPU・推論設定')
        self.combo(execution, 'backend', 'バックエンド', backends)
        self.combo(execution, 'precision', '精度', ['auto', 'float16', 'float32'])
        self.number(execution, 'pytorch_gpu_id', 'PyTorch / TensorRT GPU ID', 0, 64, 0)
        self.number(execution, 'ncnn_gpu_id', 'NCNN GPU ID', 0, 64, 0)
        self.number(execution, 'tensorrt_optimization_level', 'TensorRT 最適化', 0, 5, 3)
        for key, title in [('dynamic_tensorrt_engine', 'TensorRT 動的形状'), ('uhd_mode', 'UHD モード'), ('auto_border_cropping', '黒帯自動検出'), ('scene_change_detection_enabled', 'シーン検出')]:
            self.check(execution, key, title)
        self.combo(execution, 'scene_change_detection_method', 'シーン検出方式', ['sudo_scene_detect', 'mean', 'mean_segmented', 'pyscenedetect', 'none'])
        self.number(execution, 'scene_change_detection_threshold', 'シーン検出しきい値', 0, 100, 3.5, True)
        encode = self.group('出力・エンコード')
        self.combo(encode, 'codec', '映像エンコーダー', list(ENCODERS))
        self.number(encode, 'quality', 'CRF / CQ', 0, 63, 18)
        self.combo(encode, 'preset', '速度', [])
        self.number(encode, 'profile', 'ProRes プロファイル (0–5)', 0, 5, 3)
        self.combo(encode, 'pixel_format', '出力画素形式', [])
        self.combo(encode, 'container', 'コンテナ', ['mkv', 'mp4', 'mov', 'webm', 'avi'])
        self.combo(encode, 'audio_codec', '音声', ['copy', 'aac', 'libopus', 'flac', 'pcm_s16le', 'none'])
        self.combo(encode, 'audio_bitrate', '音声ビットレート', ['128k', '192k', '256k', '320k'])
        self.combo(encode, 'subtitle_codec', '字幕', ['copy', 'mov_text', 'srt', 'webvtt', 'none'])
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        encode.addRow(self.notice)
        self.arguments = QPlainTextEdit()
        self.arguments.setReadOnly(True)
        self.arguments.setMaximumHeight(90)
        encode.addRow('実際の FFmpeg エンコード引数', self.arguments)
        self.form_root.addStretch()
        scroll.setWidget(content)
        self.splitter.addWidget(scroll)
        self.splitter.setSizes([180, 450, 440])
        self.summary = QLabel('出力: 動画未選択')
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        output_row = QHBoxLayout()
        root.addLayout(output_row)
        self.output = QLineEdit()
        self.output.setPlaceholderText('出力ファイルの絶対パス')
        output_row.addWidget(self.output, 1)
        self.button(output_row, '保存先', self.select_output)
        self.add_button = self.button(output_row, 'キューへ追加', lambda: self.commit(False))
        self.render_button = self.button(output_row, '書き出す', lambda: self.commit(True))
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(100)
        root.addWidget(self.queue_list)
        self.queue = RenderQueue(self.queue_list)
        self.executor = Executor(paths, self.queue.reservations, self)
        actions = QHBoxLayout()
        root.addLayout(actions)
        self.button(actions, '待機キューを開始', lambda: self.executor.submit(self.queue.queue))
        self.pause_button = self.button(actions, '一時停止', self.executor.pause)
        self.resume_button = self.button(actions, '再開', self.executor.resume)
        self.button(actions, '選択ジョブを取消', self.cancel_selected)
        self.confirm_button = self.button(actions, '出力置換を再確認', self.confirm_current)
        self.retry_button = self.button(actions, '出力確定を再試行', self.executor.retry_commit)
        self.executor.changed.connect(self.job_changed)
        self.executor.finished.connect(self.job_changed)
        self.executor.idle.connect(self.update_actions)
        self.executor.confirmation.connect(lambda job: self.job_changed(job))
        self.inputs.currentRowChanged.connect(self.switch_video)
        self.output.textChanged.connect(self.changed)
        self.update_actions()
        self.add_button.setEnabled(False)
        self.render_button.setEnabled(False)

    def button(self, layout, title, callback):
        button = QPushButton(self.tr(title))
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def group(self, title):
        box = QGroupBox(self.tr(title))
        form = QFormLayout(box)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form_root.addWidget(box)
        self.groups.append(box)
        return form

    def combo(self, form, key, title, choices):
        control = QComboBox()
        control.addItems(choices)
        control.currentTextChanged.connect(lambda: self.changed(key))
        self.controls[key] = control
        form.addRow(self.tr(title), control)

    def number(self, form, key, title, low, high, value, decimal=False):
        control = QDoubleSpinBox() if decimal else QSpinBox()
        if decimal:
            control.setDecimals(3)
        control.setRange(low, high)
        control.setValue(value)
        control.valueChanged.connect(lambda: self.changed(key))
        self.controls[key] = control
        form.addRow(self.tr(title), control)

    def check(self, form, key, title):
        control = QCheckBox(self.tr(title))
        control.toggled.connect(lambda: self.changed(key))
        self.controls[key] = control
        form.addRow(control)

    def value(self, key):
        control = self.controls[key]
        if isinstance(control, QComboBox):
            return control.currentText()
        if isinstance(control, QCheckBox):
            return control.isChecked()
        return control.value()

    def put(self, key, value):
        control = self.controls[key]
        if isinstance(control, QComboBox):
            control.setCurrentText(value or '')
        elif isinstance(control, QCheckBox):
            control.setChecked(bool(value))
        else:
            control.setValue(value or 0)

    def toggle_inputs(self):
        self.inputs.setVisible(self.inputs.isHidden())

    def reset_current(self):
        if self.current >= 0:
            self.drafts[self.current] = self.baselines[self.current]
            self.switch_video(self.current)

    def search_settings(self, text):
        for group in self.groups:
            labels = ' '.join(label.text() for label in group.findChildren(QLabel))
            checks = ' '.join(label.text() for label in group.findChildren(QCheckBox))
            group.setVisible(text.casefold() in (group.title() + labels + checks).casefold())

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, self.tr('動画を追加'), '', '動画 (*.mp4 *.mkv *.mov *.webm *.avi);;すべて (*)')
        self.load_paths(paths)

    def load_paths(self, paths):
        if not paths:
            return
        worker = VideoProbe(paths, self)
        self.probes.append(worker)
        worker.loaded.connect(self.add_video)
        def finished():
            self.probes.remove(worker)
            worker.deleteLater()
        worker.finished.connect(finished)
        worker.start()

    def add_video(self, path, info, details=''):
        if info is None:
            self.status.setText(f'{path}: {details}')
            return
        path = str(Path(path).resolve())
        for index, draft in enumerate(self.drafts):
            if draft.inputFile == path:
                self.inputs.setCurrentRow(index)
                return
        values = self.settings.values
        execution = ExecutionSettings(**{f.name: getattr(values, f.name) for f in fields(ExecutionSettings)})
        folder = Path(path).parent if values.use_same_output_folder_as_input_file_enabled else Path(values.output_folder_location or Path(path).parent)
        draft = RenderOptions(path, str(folder / (Path(path).stem + '_enhanced.mkv')), info,
                              backend=self.value('backend'), execution=execution)
        self.drafts.append(draft)
        self.baselines.append(draft)
        self.input_details.append(details)
        self.inputs.addItem(Path(path).name)
        self.inputs.setCurrentRow(len(self.drafts) - 1)

    def switch_video(self, index):
        self.current = index
        if index < 0:
            return
        self.loading = True
        draft = self.drafts[index]
        self.controls['interpolate_factor'].setDecimals(0 if draft.backend.startswith('ncnn') else 3)
        for obj in (draft.processing, draft.execution):
            for field in fields(obj):
                if field.name in self.controls:
                    self.put(field.name, getattr(obj, field.name))
        self.put('backend', draft.backend)
        self.notice.clear()
        self.apply_encoder(draft.encoding)
        self.put('container', Path(draft.outputPath).suffix[1:])
        self.output.setText(draft.outputPath)
        self.loading = False
        self.refresh()

    def apply_encoder(self, encoding):
        spec = ENCODERS[encoding.codec]
        for key, items in [('preset', spec.presets), ('pixel_format', spec.pixels)]:
            self.controls[key].clear()
            self.controls[key].addItems(items)
        for field in fields(encoding):
            if field.name in self.controls:
                self.put(field.name, getattr(encoding, field.name))
        self.controls['quality'].setMaximum(spec.maximum)
        self.controls['quality'].setEnabled(spec.quality is not None)
        self.controls['quality'].setToolTip(spec.quality or 'この形式は品質値を使用しません')
        self.controls['preset'].setEnabled(bool(spec.presets))
        self.controls['profile'].setEnabled(encoding.codec == 'prores_ks')

    def changed(self, key=''):
        if self.loading or self.current < 0:
            return
        draft = self.drafts[self.current]
        self.loading = True
        if key == 'codec':
            encoding = encoder_defaults(self.value('codec'))
            self.apply_encoder(encoding)
            self.notice.setText('エンコーダー変更: 品質・速度・プロファイル・画素形式・音声・字幕を有効な初期値へ戻しました')
        if key == 'container':
            self.output.setText(str(Path(self.output.text()).with_suffix('.' + self.value('container'))))
        else:
            self.put('container', Path(self.output.text()).suffix.lower().lstrip('.'))
        models = draft.models
        if key == 'backend':
            models = ()
            self.notice.setText('バックエンド変更: モデルを解除しました。対応モデルを選び直してください')
            if not self.value('backend').startswith('tensorrt'):
                self.put('dynamic_tensorrt_engine', False)
                self.put('tensorrt_optimization_level', 3)
        process = replace(draft.processing, **{f.name: self.value(f.name) for f in fields(ProcessingSettings) if f.name in self.controls})
        execution = replace(draft.execution, **{f.name: self.value(f.name) for f in fields(ExecutionSettings) if f.name in self.controls})
        codec = self.value('codec')
        spec = ENCODERS[codec]
        encoding = replace(encoder_defaults(codec), quality=self.value('quality') if spec.quality else None,
                           preset=self.value('preset') or None, profile=self.value('profile') if codec == 'prores_ks' else None,
                           pixel_format=self.value('pixel_format'), audio_codec=self.value('audio_codec'),
                           audio_bitrate=self.value('audio_bitrate'), subtitle_codec=self.value('subtitle_codec'), hdr=process.hdr,
                           color_space=draft.video.color_space if process.hdr else None,
                           color_primaries=draft.video.color_primaries if process.hdr else None,
                           color_transfer=draft.video.color_transfer if process.hdr else None)
        self.drafts[self.current] = replace(draft, backend=self.value('backend'), models=models,
            processing=process, execution=execution, encoding=encoding, outputPath=self.output.text())
        self.loading = False
        self.normalize()
        self.refresh()

    def normalize(self):
        draft = self.drafts[self.current]
        kinds = {m.kind: m for m in draft.models}
        interpolation = kinds.get('interpolate')
        options = interpolation.options if interpolation else ()
        process = replace(draft.processing,
            interpolate_factor=draft.processing.interpolate_factor if interpolation else 1,
            upscale_factor=min(draft.processing.upscale_factor, kinds['upscale'].scale) if 'upscale' in kinds else 1,
            slow_motion=draft.processing.slow_motion if interpolation else False,
            ensemble=draft.processing.ensemble if 'ensemble' in options else False,
            dynamic_flow=draft.processing.dynamic_flow if 'dynamic_flow' in options else False)
        self.drafts[self.current] = replace(draft, processing=process)
        self.loading = True
        self.controls['interpolate_factor'].setDecimals(0 if draft.backend.startswith('ncnn') else 3)
        for key in ('interpolate_factor', 'upscale_factor', 'slow_motion', 'ensemble', 'dynamic_flow'):
            self.put(key, getattr(process, key))
        self.loading = False

    def choose_model(self, kind):
        if self.current < 0 or not self.value('backend'):
            return
        from ..ModelHandler import getModels, selected_specs
        backend = self.value('backend')
        tables = dict(zip(('interpolate', 'upscale', 'deblur', 'denoise', 'decompress', 'scene'), getModels(backend)))
        models = [selected_specs(backend, {kind: name})[0] for name in tables[kind]]
        dialog = ModelPicker(models, self)
        if dialog.exec() and dialog.selected:
            self.set_model(kind, dialog.selected)

    def set_model(self, kind, model):
        if self.current < 0:
            return
        draft = self.drafts[self.current]
        models = {m.kind: m for m in draft.models}
        models.pop(kind, None)
        if model:
            models[kind] = model
        self.drafts[self.current] = replace(draft, models=tuple(models[k] for k in ('decompress', 'denoise', 'interpolate', 'upscale', 'scene') if k in models))
        self.normalize()
        self.refresh()

    def snapshot(self):
        draft = self.drafts[self.current]
        models = tuple(m for m in draft.models if m.kind != 'scene')
        if any(m.kind == 'interpolate' for m in models) and draft.execution.scene_change_detection_enabled and draft.execution.scene_change_detection_method == 'sudo_scene_detect':
            from ..ModelHandler import selected_specs
            models += selected_specs(draft.backend, {'scene': 'sudo_scene_detect'})
        return replace(draft, models=models)

    def refresh(self):
        if self.current < 0:
            return
        draft = self.drafts[self.current]
        video, process = draft.video, draft.processing
        kinds = {m.kind: m for m in draft.models}
        for kind, button in self.model_buttons.items():
            button.setText(kinds[kind].name if kind in kinds else '未選択')
            button.setToolTip(button.text())
        interpolation = kinds.get('interpolate')
        for key in ('interpolate_factor', 'slow_motion', 'ensemble', 'dynamic_flow'):
            enabled = bool(interpolation) and interpolation.supports(draft.backend, key if key in ('ensemble', 'dynamic_flow') else None)
            self.controls[key].setEnabled(enabled)
            self.controls[key].setToolTip('' if enabled else '選択モデルに対応しません。対応する補間モデルを選択してください')
        self.controls['upscale_factor'].setEnabled('upscale' in kinds)
        for key in ('dynamic_tensorrt_engine', 'tensorrt_optimization_level'):
            self.controls[key].setEnabled(draft.backend.startswith('tensorrt'))
            self.controls[key].setToolTip('TensorRT のみ対応')
        self.controls['ncnn_gpu_id'].setEnabled(draft.backend.startswith('ncnn'))
        self.controls['pytorch_gpu_id'].setEnabled(not draft.backend.startswith('ncnn'))
        self.reason.setText('モデル倍率: ' + (f'{kinds["upscale"].scale}× / 最終倍率: {process.upscale_factor}×' if 'upscale' in kinds else '拡大モデル未選択') + '\n無効な補間オプションは解除されます')
        self.info.setText(f'入力: {Path(draft.inputFile).name}\n{video.width}×{video.height} / {video.fps:g} FPS / {video.frame_count / video.fps:.3f} 秒\n{self.input_details[self.current]}')
        fps = video.fps if process.slow_motion else video.fps * process.interpolate_factor
        duration = video.frame_count / video.fps * (process.interpolate_factor if process.slow_motion else 1)
        missing = sum(bool(m.download) and not Path(m.path).exists() for m in draft.models)
        depth = 10 if draft.encoding.pixel_format in ('yuv420p10le', 'yuv422p10le', 'yuv444p10le', 'p010le') else 8
        self.summary.setText(f'出力: {video.width * process.upscale_factor}×{video.height * process.upscale_factor} / {fps:g} FPS / {duration:.3f} 秒 / {draft.encoding.pixel_format} ({depth} bit) / HDR: {process.hdr} / {Path(draft.outputPath).suffix} / 未導入モデル {missing} 件'
                             + (' / 黒帯検出後に解像度を確定' if draft.execution.auto_border_cropping else ''))
        self.summary.setToolTip(draft.outputPath)
        self.modified.setText('変更済み ●' if draft != self.baselines[self.current] else '初期設定')
        try:
            draft.validate()
            self.arguments.setPlainText(shlex.join(build_encoder_command(draft.encoding)))
            self.status.setText('未導入モデルは実行準備時に取得します' if missing else '設定は有効です')
            valid = True
        except ValueError as error:
            self.status.setText('設定を確認: ' + str(error))
            self.arguments.setPlainText(str(error))
            valid = False
        self.add_button.setEnabled(valid)
        self.render_button.setEnabled(valid)

    def select_output(self):
        path, _ = QFileDialog.getSaveFileName(self, '保存先', self.output.text(), options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            self.output.setText(path)

    def commit(self, run):
        if self.current < 0:
            return
        try:
            options = self.snapshot()
            job = self.queue.create_job(options)
            self.queue.queue.append(job)
            self.queue.refresh()
            busy = self.executor.current is not None
            if run:
                self.executor.submit([job])
            self.status.setText('処理中のため待機キューへ追加しました' if run and busy else ('書き出しを開始しました' if run else '設定を固定してキューへ追加しました'))
        except (ValueError, OSError) as error:
            self.status.setText(str(error))

    def job_changed(self, job):
        selected = self.queue_list.currentRow()
        self.queue.refresh()
        self.queue_list.setCurrentRow(selected)
        self.status.setText(f'{STATE_LABELS[job.state]}: {job.error or job.progress}')
        self.update_actions()

    def update_actions(self):
        job = self.executor.current
        state = job.state if job else None
        self.pause_button.setEnabled(state == JobState.RUNNING)
        self.resume_button.setEnabled(state == JobState.PAUSED)
        self.confirm_button.setEnabled(state == JobState.AWAITING_REPLACEMENT)
        self.retry_button.setEnabled(state == JobState.FINALIZE_FAILED)

    def confirm_current(self):
        job = self.executor.current
        if job and job.state == JobState.AWAITING_REPLACEMENT:
            answer = QMessageBox.question(self, '出力置換の確認', f'{job.options.outputPath}\nこのジョブで置換しますか？検証済み出力の完成までは既存ファイルを保持します。',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                self.executor.approve(job, job.pending_identity)

    def cancel_selected(self):
        row = self.queue_list.currentRow()
        if 0 <= row < len(self.queue.queue):
            job = self.queue.queue[row]
            if job.state == JobState.WAITING and job not in self.executor.pending:
                job.state = JobState.CANCELLED
                self.queue.reservations.release(job.id)
                self.job_changed(job)
            else:
                self.executor.cancel(job)

    def shutdown(self, callback):
        for job in self.executor.pending[:]:
            self.executor.cancel(job)
        self.executor.cancel()
        def drained():
            if self.executor.current or self.probes:
                QTimer.singleShot(100, drained)
            else:
                callback()
        drained()
