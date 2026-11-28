"""Searchable model/view selection; model capabilities remain in ModelSpec."""
from pathlib import Path
from PySide6.QtCore import Qt, QAbstractTableModel, QSortFilterProxyModel
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QLineEdit, QComboBox,
                              QTableView, QLabel, QDialogButtonBox, QHeaderView)


class ModelTable(QAbstractTableModel):
    def __init__(self, models, parent=None):
        super().__init__(parent)
        self.models = models

    def rowCount(self, parent=None):
        return len(self.models)

    def columnCount(self, parent=None):
        return 5

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        model = self.models[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return model
        if role == Qt.ItemDataRole.DisplayRole:
            return (model.name, model.kind, f'{model.scale}×', ', '.join(model.backends),
                    'カスタム' if model.files else ('導入済み' if Path(model.path).exists() else '未導入'))[index.column()]

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return ('名前・説明', '用途', 'モデル倍率', '環境', '導入状態')[section]


class ModelFilter(QSortFilterProxyModel):
    query = ''
    state = ''

    def filterAcceptsRow(self, row, parent):
        model = self.sourceModel()
        values = [str(model.data(model.index(row, col))) for col in range(5)]
        spec = model.models[row]
        return (self.query.casefold() in (' '.join(values) + ' ' + spec.path).casefold()
                and (not self.state or self.state == values[4]))


class ModelPicker(QDialog):
    def __init__(self, models, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr('モデルを選択'))
        self.resize(850, 480)
        self.selected = None
        layout = QVBoxLayout(self)
        search = QLineEdit()
        search.setPlaceholderText(self.tr('名前・系列・用途・ファイルを検索'))
        state = QComboBox()
        state.addItems(['すべて', '導入済み', '未導入', 'カスタム'])
        layout.addWidget(search)
        layout.addWidget(state)
        self.proxy = ModelFilter(self)
        self.proxy.setSourceModel(ModelTable(models, self))
        table = QTableView()
        table.setModel(self.proxy)
        table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)
        detail = QLabel(self.tr('モデルを選択するとファイルと対応オプションを表示します'))
        detail.setWordWrap(True)
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(detail)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr('選択'))
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        layout.addWidget(buttons)
        def filter_models():
            self.proxy.query = search.text()
            self.proxy.state = '' if state.currentIndex() == 0 else state.currentText()
            self.proxy.invalidateFilter()
        def select(current, previous):
            self.selected = current.data(Qt.ItemDataRole.UserRole)
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.selected is not None)
            if self.selected:
                m = self.selected
                detail.setText(f'{m.name}\n{m.path}\n対応: {", ".join(m.options) or "追加オプションなし"}\n'
                               + ('実行準備時に取得します' if m.download and not Path(m.path).exists() else 'ローカルファイルを使用'))
        search.textChanged.connect(filter_models)
        state.currentIndexChanged.connect(filter_models)
        table.selectionModel().currentChanged.connect(select)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
