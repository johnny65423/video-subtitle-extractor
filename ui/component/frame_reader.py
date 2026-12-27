import threading
import traceback

import cv2
from PySide6.QtCore import QObject, Signal

# 目标帧在当前解码位置之后且距离不超过该值时, 顺序 grab() 比重新定位快
MAX_SEQUENTIAL_GRAB = 30


class FrameReader(QObject):
    """在后台线程解码预览帧, 只处理最新的一次请求"""

    # (视频代次, 帧号, BGR 图像)
    frame_ready = Signal(int, int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cond = threading.Condition()  # 保护 _pending 和 _stopped
        self._cap_lock = threading.Lock()   # 保护 _cap, _next_frame 和 _generation
        self._pending = None
        self._stopped = False
        self._cap = None
        self._next_frame = None
        self._generation = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def attach(self, cap, next_frame):
        """接管一个已打开的 VideoCapture, next_frame 是它下一次 read() 返回的帧号"""
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
            self._next_frame = next_frame
            self._generation += 1
            with self._cond:
                self._pending = None

    def detach(self):
        """释放当前视频"""
        self.attach(None, None)

    def request(self, frame_no):
        """请求解码指定帧, 尚未开始解码的旧请求会被覆盖"""
        with self._cond:
            self._pending = frame_no
            self._cond.notify()

    def is_current(self, generation):
        """判断某个结果是否仍属于当前视频"""
        return generation == self._generation

    def stop(self):
        """结束后台线程并释放视频"""
        with self._cond:
            self._stopped = True
            self._cond.notify()
        self._thread.join(timeout=2)
        if not self._thread.is_alive():
            self.detach()

    def _run(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopped or self._pending is not None)
                if self._stopped:
                    return
                frame_no, self._pending = self._pending, None
            try:
                with self._cap_lock:
                    generation = self._generation
                    frame = self._decode(frame_no)
                if frame is not None:
                    self.frame_ready.emit(generation, frame_no, frame)
            except Exception:
                # 单帧解码失败不应结束线程
                traceback.print_exc()

    def _decode(self, frame_no):
        if self._cap is None or not self._cap.isOpened():
            return None
        step = None if self._next_frame is None else frame_no - self._next_frame
        # 解码出错时位置未知, 下次强制重新定位
        self._next_frame = None
        if step is not None and 0 <= step <= MAX_SEQUENTIAL_GRAB:
            for _ in range(step):
                if not self._cap.grab():
                    return None
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = self._cap.read()
        if not ret:
            return None
        self._next_frame = frame_no + 1
        return frame
