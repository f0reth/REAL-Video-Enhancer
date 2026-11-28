from src.constants import CUSTOM_MODELS_PATH, IS_STEAM, MODELS_PATH, CWD,  IS_INSTALLED, TEMP_DOWNLOAD_PATH, USE_LOCAL_BACKEND, PLATFORM
import os
try: 
    os.makedirs(CWD) if not os.path.exists(CWD) else None
    # os.chdir(CWD) # need to actually chdir into the directory to have everything run correctly
except:
    pass
import sys
import os
import time
os.environ["PYTHONNOUSERSITE"] = "1" # Prevents python from installing packages in user site
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP"] = "0"
os.environ["PYTHON_JIT"] = "1" # enable python's experimental JIT for better performance in python 3.13
from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QFileDialog,
    QMessageBox,
    QWidget, QFormLayout,

)
from PySide6.QtGui import QIcon

from mainwindow import Ui_MainWindow
from PySide6 import QtSvg  # Import the QtSvg module so svg icons can be used on windows
from src.version import version

# other imports
from src.Util import (
    getOSInfo,
    getRAMAmount,
    getCPUInfo,
    getAvailableDiskSpace,
    FileHandler,
    log,
    createDirectory
)

createDirectory(os.path.join(CWD, "python"))
createDirectory(os.path.join(CWD, "bin"))


from src.DownloadDeps import Dependency, Python, DownloadDependencies
from src.ui.Editor import Editor
from src.ui.ModelRegistration import ModelRegistration
from src.Command import RuntimePaths
from src.constants import PYTHON_EXECUTABLE_PATH, BACKEND_PATH, FFMPEG_PATH
from src.ui.DownloadTab import DownloadTab
from src.ui.SettingsTab import SettingsTab
from src.Settings import Settings
from src.ui.HomeTab import HomeTab
from src.Backendhandler import BackendHandler
from src.ui.AnimationHandler import AnimationHandler
from src.ui.QTstyle import Palette
from src.ui.QTcustom import RegularQTPopup, NotificationOverlay, TextOutputPopup

svg = (
    QtSvg.QSvgRenderer()
)  # utilize the imported QtSvg module to render svg icons on windows


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self, file_to_open=None):
        super().__init__()

        # set up base variables
        self.homeDir = os.path.expanduser("~")
        self.pipeInFrames = None
        self.latestPreviewImage = None
        self.videoWidth = None
        self.videoHeight = None
        self.isVideoLoaded = False
        self.anyBackendsInstalled = True
        self.videoLength = 1
        self.batchVideos = []


        settings = Settings()
        self.settings = settings


        # setup application
        FileHandler.createDirectory(TEMP_DOWNLOAD_PATH)

        # Set up the user interface from Designer.
        start_time = time.time()
        self.setupUi(self)
        end_time = time.time()
        log("Setup ui time: " + str(end_time - start_time))
        #self.VideoPreview.setVisible(False)

        # remove false hope
        self.directMLBackendInstallerContainer.setVisible(False)

        start_time = time.time()
        backendHandler = BackendHandler(self, self.settings)
        end_time = time.time()
        log("Backend handler time: " + str(end_time - start_time))

        start_time = time.time()
        end_time = time.time()
        log("Render queue time: " + str(end_time - start_time))

        start_time = time.time()
        if not IS_INSTALLED:
            for dep in Dependency.__subclasses__():
                d = dep()
                d.download()
        end_time = time.time()
        log("Dependency download time: " + str(end_time - start_time))
        
        #popupthread = create_independent_process(IndependentQTPopup, "Checking for dependency updates...")
        #popupthread.start() 

        start_time = time.time()
        for dep in Dependency.__subclasses__():
            d = dep()
            if d.get_if_update_available():
        #        popupthread.terminate()
                d.update_if_updates_available()
        end_time = time.time()
        log("Dependency update time: " + str(end_time - start_time))
        #try:
        #    popupthread.terminate()
        #except Exception:
        #    pass

        start_time = time.time()
        self.backends, self.fullOutput = (
            backendHandler.getAvailableBackends()
        )
        end_time = time.time()
        

        # set default home page
        self.stackedWidget.setCurrentIndex(0)

        self.anyBackendsInstalled = len(self.backends) > 0
        if not self.anyBackendsInstalled:
            reply = QMessageBox.question(
            self,
            "",
            "Do you want to use simple installation?\n(Recommended for most users)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,  # type: ignore
            )
            automaticInstall = reply == QMessageBox.Yes  # type: ignore
            if automaticInstall:
                self.downloadTab = DownloadTab(parent=self, backends=self.backends, skip_info_popup=True)
                self.downloadTab.installRecommended()
                self.backends, self.fullOutput = (
                    backendHandler.getAvailableBackends()
                )
                self.anyBackendsInstalled = len(self.backends) > 0
            else:
                self.processBtn.setEnabled(False) # disable process button if no backends are available
                self.stackedWidget.setCurrentIndex(4)
                self.homeBtn.setChecked(False)
                self.downloadBtn.setChecked(True)
                self.processBtn.setToolTip("Please install at least one backend to enable processing.")
                self.processBtn.setToolTipDuration(0)



        
        icon_path = ":/icons/icons/logo-v2.svg"
        self.setWindowIcon(QIcon(icon_path))
        QApplication.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle("REAL Video Enhancer")
        self.setPalette(QApplication.style().standardPalette())
        self.setMinimumSize(950, 600)

        self.aspect_ratio = self.width() / self.height()

        self.QConnect()
        # set up tabs
        self.backendComboBox.addItems(self.backends)
        printOut = (
            "System Information:\n"
            + "OS: "
            + getOSInfo()
            + "\n"
            + "CPU: "
            + getCPUInfo()
            + "\n"
            + "RAM: "
            + getRAMAmount()
            + "\n"
            + "Available Disk Space: "
            + str(round(getAvailableDiskSpace(), 2))
            + "GB"
            + "\n"
            + "\nSoftware Information:\n"
            + f"REAL Video Enhancer Version: {version}\n"
            + f"Python Version: {Python().get_version()}\n"
            + f"Utilizing local backend: {USE_LOCAL_BACKEND}\n"
            + f"Working Directory: {CWD}\n"
            + self.fullOutput
        )
        self.systemInfoText.setText(printOut)
        log(printOut)

        self.homeTab = HomeTab(parent=self)
        self.downloadTab = DownloadTab(parent=self, backends=self.backends)
        self.settingsTab = SettingsTab(self)
        downloadDeps = DownloadDependencies(False)
        self.downloadTab.hideUninstallButtons()
        self.downloadTab.showUninstallButton(self.backends)

        # Startup Animation
        self.animationHandler = AnimationHandler()
        self.animationHandler.fadeInAnimation(self)

        if not self.anyBackendsInstalled:
            RegularQTPopup("Welcome to REAL Video Enhancer!\nPlease install at least one backend to get started.")

        paths = RuntimePaths(PYTHON_EXECUTABLE_PATH, BACKEND_PATH, MODELS_PATH, CUSTOM_MODELS_PATH, CWD, FFMPEG_PATH)
        self.editor = Editor(paths, self.backends, self.settings, self)
        self.registration = ModelRegistration(self)
        index = self.stackedWidget.indexOf(self.procPage)
        self.stackedWidget.removeWidget(self.procPage)
        self.procPage.deleteLater()
        self.procPage = self.editor
        self.stackedWidget.insertWidget(index, self.editor)
        app_page = QWidget()
        app_form = QFormLayout(app_page)
        app_form.addRow("既定の保存先", self.output_folder_location)
        app_form.addRow(self.select_output_folder_location_btn)
        app_form.addRow("PyTorch バージョン", self.pytorch_version)
        app_form.addRow("PyTorch 実行環境", self.pytorch_backend)
        old_settings = self.settingsPage
        settings_index = self.stackedWidget.indexOf(old_settings)
        self.stackedWidget.removeWidget(old_settings)
        old_settings.deleteLater()
        self.settingsPage = app_page
        self.stackedWidget.insertWidget(settings_index, app_page)
        self.processBtn.setText("編集")
        self.downloadBtn.setText("モデル・実行環境")
        self.settingsBtn.setText("アプリ設定")
        self.homeBtn.setText("ヘルプ")
        self.stackedWidget.setCurrentWidget(self.editor)
        self.setButtonsUnchecked(self.processBtn)
        if file_to_open:
            self.editor.load_paths([file_to_open])

    def QConnect(self):
        self.homeBtn.clicked.connect(self.switchToHomePage)
        self.processBtn.clicked.connect(self.switchToProcessingPage)
        self.settingsBtn.clicked.connect(self.switchToSettingsPage)
        self.downloadBtn.clicked.connect(self.switchToDownloadPage)

    def setButtonsUnchecked(self, buttonToIgnore):
        buttons = [
            self.homeBtn,
            self.processBtn,
            self.settingsBtn,
            self.downloadBtn,
        ]
        for button in buttons:
            if button != buttonToIgnore:
                button.setChecked(False)
            else:
                button.setChecked(True)

    # switch menus
    def switchToHomePage(self):
        self.animationHandler.fadeOutAnimation(self.stackedWidget)
        self.stackedWidget.setCurrentWidget(self.homePage)
        self.setButtonsUnchecked(self.homeBtn)
        self.animationHandler.fadeInAnimation(self.stackedWidget)

    def switchToProcessingPage(self):
        self.animationHandler.fadeOutAnimation(self.stackedWidget)
        self.stackedWidget.setCurrentWidget(self.procPage)
        self.setButtonsUnchecked(self.processBtn)
        self.animationHandler.fadeInAnimation(self.stackedWidget)

    def switchToSettingsPage(self):
        self.animationHandler.fadeOutAnimation(self.stackedWidget)
        self.stackedWidget.setCurrentWidget(self.settingsPage)
        self.setButtonsUnchecked(self.settingsBtn)
        self.animationHandler.fadeInAnimation(self.stackedWidget)

    def switchToDownloadPage(self):
        self.animationHandler.fadeOutAnimation(self.stackedWidget)
        self.stackedWidget.setCurrentWidget(self.downloadPage)
        self.setButtonsUnchecked(self.downloadBtn)
        self.animationHandler.fadeInAnimation(self.stackedWidget)

    def importCustomModel(self, format):
        if format == "pytorch":
            path, _ = QFileDialog.getOpenFileName(self, "PyTorch モデルを登録", self.homeDir, "Models (*.pth *.safetensors)")
        else:
            path = QFileDialog.getExistingDirectory(self, "NCNN モデルフォルダを登録", self.homeDir)
        if path:
            self.registration.registerModel(path, format)

    def closeEvent(self, event):

        if getattr(self, "_closing", False):
            event.accept()
            return
        reply = QMessageBox.question(
            self,
            "",
            "Are you sure you want to exit?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,  # type: ignore
        )
        if reply == QMessageBox.Yes:  # type: ignore
            if hasattr(self, "editor"):
                event.ignore()
                def close_when_drained():
                    self._closing = True
                    self.close()
                self.editor.shutdown(lambda: self.registration.shutdown(close_when_drained))
            else:
                event.accept()
        else:
            event.ignore()



def main(file_to_open=None):
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(Palette())

    """if not "--unlock" in sys.argv:
        lock_file = QLockFile(LOCKFILE)
        if not lock_file.tryLock(10):
            QMessageBox.warning(None, "Instance Running", "Another instance is already running.")
            sys.exit(0)"""

    # setting the pallette
    window = MainWindow(file_to_open=file_to_open)

    if "--fullscreen" in sys.argv:
        window.showFullScreen()
    window.show()
    sys.exit(app.exec())


"""
custom command args
--debug: runs the app in debug mode
--fullscreen: runs the app in fullscreen
--swap-flatpak-checks: swaps the flatpak checks, ex if the app is running in flatpak, it will run as if it is not
"""

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    if "--debug" in sys.argv:
        import trace

        tracer = trace.Trace(
            ignoredirs=[sys.prefix, sys.exec_prefix], trace=True, count=False
        )
        tracer.run("main()")
    else:
        file_to_open = sys.argv[1] if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) else None
        main(file_to_open)
