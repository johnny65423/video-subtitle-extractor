import os
from backend.config import *
import importlib
import cv2
import numpy as np
from paddleocr import PaddleOCR
from backend.tools.hardware_accelerator import HardwareAccelerator
from backend.tools.paddle_model_config import PaddleModelConfig

# 文字之间的空白宽度达到检测框高度的这个比例时视为空格（实测：空格 0.52~0.79，一般字距与字内空隙 ≤0.26）
SPACE_GAP_RATIO = 0.4
# 白字黑边字幕的文字像素：亮度不低于 TEXT_BRIGHT，且附近有亮度不高于 OUTLINE_DARK 的描边
TEXT_BRIGHT = 190
OUTLINE_DARK = 80


def find_space_gaps(image, poly):
    """
    在检测框内按列投影找出宽度达到空格标准的空白
    :return: 空白中心的 x 坐标列表（图像坐标）
    """
    xs, ys = poly[:, 0], poly[:, 1]
    x0, x1 = max(int(xs.min()), 0), min(int(xs.max()), image.shape[1])
    y0, y1 = max(int(ys.min()), 0), min(int(ys.max()), image.shape[0])
    box_h = y1 - y0
    if box_h <= 0 or x1 - x0 <= 0:
        return []
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    k = max(3, box_h // 15) | 1
    outline = cv2.dilate((gray <= OUTLINE_DARK).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ink_cols = np.nonzero(((gray >= TEXT_BRIGHT) & outline).any(axis=0))[0]
    if len(ink_cols) < 2:
        return []
    widths = np.diff(ink_cols) - 1
    min_gap = SPACE_GAP_RATIO * box_h
    return [x0 + (ink_cols[i] + ink_cols[i + 1]) / 2 for i in np.nonzero(widths >= min_gap)[0]]


def insert_visual_spaces(image, poly, text, words, word_boxes):
    """
    识别模型不会输出文字间的空格；依画面上文字间的空白宽度，在对应位置补回空格
    :param words, word_boxes: 识别结果中每个字（或连续英数字）及其位置
    """
    if image is None or not text or not words or len(words) != len(word_boxes):
        return text
    tokens = [''.join(w) if isinstance(w, (list, tuple)) else str(w) for w in words]
    if ''.join(tokens) != text:
        return text
    gaps = find_space_gaps(image, poly)
    if not gaps:
        return text
    centers = [(b[0] + b[2]) / 2 for b in word_boxes]
    out = tokens[0]
    for i in range(1, len(tokens)):
        if not tokens[i].isspace() and not tokens[i - 1].isspace() \
                and any(centers[i - 1] < g < centers[i] for g in gaps):
            out += ' '
        out += tokens[i]
    return out

# 加载文本检测+识别模型
class OcrRecogniser:
    def __init__(self):
        self.recogniser = None
        # 占位，应该由main.py初始化
        self.hardware_accelerator = HardwareAccelerator()
        # 是否强制使用 server 模型
        self.prefer_server_models = False
        # 文本检测像素阈值，None 表示使用模型默认值(0.3)
        self.det_thresh = None

    @staticmethod
    def y_round(y):
        y_min = y + 10 - y % 10
        y_max = y - y % 10
        if abs(y - y_min) < abs(y - y_max):
            return y_min
        else:
            return y_max

    def predict(self, image):
        if not self.recogniser:
            self.recogniser = self.init_model()

        # PaddleOCR 3.x: 使用 predict_iter 获取结果
        results = list(self.recogniser.predict_iter(image, return_word_box=True))
        if not results:
            return [], []

        res = results[0]
        dt_polys = res.get('dt_polys', [])
        rec_texts = res.get('rec_texts', [])
        rec_scores = res.get('rec_scores', [])
        rec_polys = res.get('rec_polys', [])
        text_words = res.get('text_word', [])
        text_word_boxes = res.get('text_word_boxes', [])
        if len(rec_polys) == len(rec_texts) == len(text_words) == len(text_word_boxes):
            rec_texts = [insert_visual_spaces(image, np.asarray(poly), text, words, boxes)
                         for poly, text, words, boxes in zip(rec_polys, rec_texts, text_words, text_word_boxes)]

        if len(dt_polys) == 0:
            return [], []

        # 将 dt_polys (numpy array, shape (N, points, 2)) 转换为旧的 dt_box 格式
        # 旧格式: [[(x1,y1),(x2,y2),(x3,y3),(x4,y4)], ...]
        dt_box = []
        coordinate_list = []
        for poly in dt_polys:
            points = [(int(p[0]), int(p[1])) for p in poly]
            # 取 AABB 用于排序
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            coordinate_list.append([xmin, xmax, ymin, ymax])
            dt_box.append(points)

        # 将 rec_texts + rec_scores 转换为旧的 rec_res 格式
        rec_res = [(text, float(score)) for text, score in zip(rec_texts, rec_scores)]

        # 计算有多少行字幕，将每行字幕最小的ymin值放入lines
        lines = []
        for i in coordinate_list:
            rounded_y = self.y_round(i[2])
            if not any(abs(rounded_y - line_y) <= 10 for line_y in lines):
                lines.append(rounded_y)
        lines = sorted(lines)

        for i in coordinate_list:
            for j in lines:
                if abs(j - self.y_round(i[2])) <= 10:
                    i[2] = j

        to_rank_res = list(zip(coordinate_list, rec_res, dt_box))
        # 用sorted替代冒泡排序：先按ymin，再按xmin
        ranked_res = sorted(to_rank_res, key=lambda x: (x[0][2], x[0][0]))
        # 重建 dt_box 和 rec_res（排序后）
        sorted_dt_box = []
        sorted_rec_res = []
        for coord, rec, box in ranked_res:
            # 将 coordinate 转换回 4 点格式
            xmin, xmax, ymin, ymax = coord
            sorted_dt_box.append([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
            sorted_rec_res.append(rec)

        return sorted_dt_box, sorted_rec_res

    def init_model(self):
        model_config = PaddleModelConfig(self.hardware_accelerator, prefer_server=self.prefer_server_models)

        # PaddleOCR 3.x 使用 device 参数替代 use_gpu
        if self.hardware_accelerator.has_cuda():
            device = 'gpu:0'
        else:
            device = 'cpu'

        kwargs = dict(
            text_detection_model_dir=model_config.DET_MODEL_PATH,
            text_recognition_model_dir=model_config.REC_MODEL_PATH,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=0,
            device=device,
            # paddlepaddle 3.3 的 oneDNN 推论会抛出 ConvertPirAttribute2RuntimeAttribute 错误，导致 OCR 进程中断
            enable_mkldnn=False,
        )
        if self.det_thresh is not None:
            kwargs['text_det_thresh'] = self.det_thresh
        if model_config.DET_MODEL_NAME:
            kwargs['text_detection_model_name'] = model_config.DET_MODEL_NAME
        if model_config.REC_MODEL_NAME:
            kwargs['text_recognition_model_name'] = model_config.REC_MODEL_NAME

        return PaddleOCR(**kwargs)


def get_coordinates(dt_box):
    """
    从返回的检测框中获取坐标
    :param dt_box 检测框返回结果
    :return list 坐标点列表
    """
    coordinate_list = list()
    if isinstance(dt_box, list):
        for i in dt_box:
            i = list(i)
            (x1, y1) = int(i[0][0]), int(i[0][1])
            (x2, y2) = int(i[1][0]), int(i[1][1])
            (x3, y3) = int(i[2][0]), int(i[2][1])
            (x4, y4) = int(i[3][0]), int(i[3][1])
            xmin = max(x1, x4)
            xmax = min(x2, x3)
            ymin = max(y1, y2)
            ymax = min(y3, y4)
            coordinate_list.append((xmin, xmax, ymin, ymax))
    return coordinate_list
