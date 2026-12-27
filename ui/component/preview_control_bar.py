from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget, QHBoxLayout
from qfluentwidgets import (PushButton, ToolButton, CaptionLabel, CompactDoubleSpinBox,
                            FluentIcon, Theme)

from backend.config import tr


def format_time(seconds):
    """把秒数格式化为 时:分:秒.毫秒"""
    total_ms = int(round(max(0, seconds) * 1000))
    hours, rest = divmod(total_ms, 3600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


class PreviewControlBar(QWidget):
    """预览下方的控制列: 时间显示, 前后跳转, 当前画面字幕提取测试"""

    step_requested = Signal(int)  # 方向: -1 后退, 1 前进
    ocr_test_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 控制列固定在黑色背景上, 图标和文字固定用浅色
        self.backward_button = ToolButton(self)
        self.backward_button.setIcon(FluentIcon.LEFT_ARROW.icon(Theme.LIGHT))
        self.backward_button.setToolTip(tr['SubtitleExtractorGUI']['StepBackward'])
        self.backward_button.clicked.connect(lambda: self.step_requested.emit(-1))

        self.time_label = CaptionLabel(self)
        self.time_label.setTextColor(Qt.white, Qt.white)

        self.forward_button = ToolButton(self)
        self.forward_button.setIcon(FluentIcon.RIGHT_ARROW.icon(Theme.LIGHT))
        self.forward_button.setToolTip(tr['SubtitleExtractorGUI']['StepForward'])
        self.forward_button.clicked.connect(lambda: self.step_requested.emit(1))

        step_label = CaptionLabel(tr['SubtitleExtractorGUI']['StepSeconds'], self)
        step_label.setTextColor(Qt.white, Qt.white)
        self.step_spinbox = CompactDoubleSpinBox(self)
        self.step_spinbox.setRange(0.1, 600)
        self.step_spinbox.setSingleStep(0.5)
        self.step_spinbox.setDecimals(1)
        self.step_spinbox.setValue(1.0)

        self.ocr_test_button = PushButton(tr['SubtitleExtractorGUI']['TestCurrentFrame'], self)
        self.ocr_test_button.clicked.connect(self.ocr_test_requested)

        # 按钮不抢焦点, 以免影响方向键快捷键
        for button in (self.backward_button, self.forward_button, self.ocr_test_button):
            button.setFocusPolicy(Qt.NoFocus)

        layout.addWidget(self.backward_button)
        layout.addWidget(self.time_label)
        layout.addWidget(self.forward_button)
        layout.addWidget(step_label)
        layout.addWidget(self.step_spinbox)
        layout.addStretch(1)
        layout.addWidget(self.ocr_test_button)
        self.set_time(0, 0)

    @property
    def step_seconds(self):
        return self.step_spinbox.value()

    def set_time(self, current, total):
        self.time_label.setText(f"{format_time(current)} / {format_time(total)}")
