"""Asynchronous local-model inspection and verified registration."""
import os
from dataclasses import asdict
from PySide6.QtCore import QProcess, QTimer, QThread, Signal
from .QTcustom import RegularQTPopup
from ..constants import BACKEND_PATH, PYTHON_EXECUTABLE_PATH, CWD
from ..ModelSpec import local_model, ModelRegistry
from ..Protocol import Notifications


class RegisterModel(QThread):
    result = Signal(str)

    def __init__(self, path, backend, scale, files, parent):
        super().__init__(parent)
        self.path, self.backend, self.scale = path, backend, scale
        self.files = files

    def run(self):
        try:
            model = local_model(self.path, self.backend, self.scale)
            if [asdict(file) for file in model.files] != self.files:
                raise ValueError("Model changed since inspection; register it again")
            ModelRegistry(os.path.join(CWD, "models.json")).register(model)
            self.result.emit("")
        except Exception as error:
            self.result.emit(str(error))


class ModelRegistration:
    def __init__(self, parent):
        self.parent = parent
        self.registration = None
        self.registration_worker = None

    def shutdown(self, callback):
        if self.registration:
            self.registration.kill()
        def drained():
            if self.registration or self.registration_worker:
                QTimer.singleShot(100, drained)
            else:
                callback()
        drained()

    def registerModel(self, path, backend):
        if self.registration or self.registration_worker:
            RegularQTPopup("Model registration is already running")
            return
        process = QProcess(self.parent)
        self.registration = process
        parser = Notifications()
        records = []
        errors = []
        def read():
            try:
                records.extend(parser.feed(bytes(process.readAllStandardOutput())))
            except Exception as error:
                errors.append(str(error))
        process.readyReadStandardOutput.connect(read)
        process.readyReadStandardError.connect(lambda: errors.append(bytes(process.readAllStandardError()).decode("utf-8", errors="replace")))
        def finished(code, status):
            read()
            try:
                parser.feed(b"", final=True)
                if code or status != QProcess.ExitStatus.NormalExit:
                    raise ValueError("Model inspection failed: " + "".join(errors)[-3000:])
                result = next(record for record in records if record["event"] == "model")
                worker = RegisterModel(path, backend, result["scale"], result["files"], self.parent)
                self.registration_worker = worker
                worker.result.connect(lambda error: RegularQTPopup(error) if error else None)
                def registered():
                    self.registration_worker = None
                    worker.deleteLater()
                worker.finished.connect(registered)
                worker.start()
            except Exception as error:
                RegularQTPopup(str(error))
            self.registration = None
            process.deleteLater()
        process.finished.connect(finished)
        def start_error(error):
            if error == QProcess.ProcessError.FailedToStart:
                RegularQTPopup(process.errorString())
                self.registration = None
                process.deleteLater()
        process.errorOccurred.connect(start_error)
        process.start(PYTHON_EXECUTABLE_PATH, [os.path.join(BACKEND_PATH, "model-probe.py"), backend, path])
