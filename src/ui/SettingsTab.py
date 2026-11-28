"""Application preferences; processing settings belong to the editor."""
from PySide6.QtWidgets import QFileDialog


class SettingsTab:
    def __init__(self, parent):
        self.parent = parent
        self.settings = parent.settings
        values = self.settings.values
        for key in ('output_folder_location', 'last_input_folder_location'):
            control = getattr(parent, key, None)
            if control is not None:
                control.setText(getattr(values, key))
        for key in ('pytorch_version', 'pytorch_backend'):
            control = getattr(parent, key)
            control.setCurrentText(getattr(values, key))
            control.currentTextChanged.connect(lambda value, name=key: self.settings.update(**{name: value}))
        parent.select_output_folder_location_btn.clicked.connect(self.selectOutputFolder)

    def selectOutputFolder(self):
        folder = QFileDialog.getExistingDirectory(self.parent, "既定の保存先")
        if folder:
            self.settings.update(output_folder_location=folder)
            self.parent.output_folder_location.setText(folder)
