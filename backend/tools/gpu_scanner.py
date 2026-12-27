"""
GPU 字幕帧扫描：取代 VideoSubFinder 找出字幕出现/消失/换句的时间点

流程：
  1. ffmpeg 以 NVDEC 硬件解码，并在解码器内直接裁剪出字幕区域（h264_cuvid 等的 -crop），
     不支持的编码格式则改用 CPU 解码 + crop 滤镜
  2. 以 NV12 格式通过管道传给 Python，每帧只有字幕区域大小
  3. 用「亮色文字 + 暗色描边」的像素遮罩判断字幕出现、消失与换句（此步不做 OCR），
     遮罩只保留连续数帧都出现的像素，避免背景移动被误判为换句
  4. 每个稳定片段取一帧彩色图交给调用方（送 OCR），扫描结束后返回所有片段的起止时间

目前的遮罩规则针对「白字黑边」的字幕样式
"""
import json
import subprocess
import sys
from dataclasses import dataclass

import cv2
import numpy as np

# 文字遮罩参数（像素门槛以 REFERENCE_WIDTH 宽、遮罩为半分辨率的画面为基准，其他分辨率由 scale 换算）
REFERENCE_WIDTH = 640
BRIGHT = 190            # 字幕文字亮度下限
DARK = 80               # 描边亮度上限
MIN_TEXT_PIXELS = 150   # 半分辨率遮罩中，至少这么多像素才视为有字幕
CHANGE_RATIO = 0.35     # 遮罩与片段参考遮罩的差异比例超过此值视为换句
MIN_CHANGE_PIXELS = 120 # 换句时变化的像素数至少要这么多，避免小遮罩上的微小变动被当成换句
SMALL_TEXT_PIXELS = 15  # 像素数介于此值与 MIN_TEXT_PIXELS 之间的小字幕（如「看看」「在這裡嗎？」），需集中在水平置中的一小块才算字幕
SMALL_TEXT_MAX_CENTER_OFFSET = 0.15  # 小字幕水平中心偏离画面中央的最大比例
SMALL_TEXT_WIDE_PIXELS = 60          # 小字幕像素数达到此值时不再限制宽度，只要求置中（背景有纹理时遮罩会被拉宽）
SMALL_TEXT_CLUSTER_GAP = 0.05        # 水平方向相邻像素间隔超过此比例（占区域宽度）即视为不同群聚
SMALL_TEXT_MAX_WIDTH = 0.7           # 小字幕占区域宽度的最大比例（细字体的整句字幕像素数也不多，宽度不能压太窄）
SAMPLE_OFFSET = 3       # 片段开始后第几帧拿去 OCR（避开淡入），同时也是片段的最短帧数
RETRY_OFFSET = 15       # 片段持续超过这么多帧时，再取第 RETRY_OFFSET+1 帧作为备用：第一张辨识不出文字时改用它（背景变化后可能就辨识得出）
THICK_SIZE = 5          # 半分辨率遮罩中，亮区能容下此边长的方块就视为粗大亮块而非笔画
STABLE_FRAMES = 3       # 只保留连续这么多帧都出现的遮罩像素：字幕显示期间静止，移动的背景杂讯会被滤掉

CUVID_DECODERS = {
    'h264': 'h264_cuvid', 'hevc': 'hevc_cuvid', 'av1': 'av1_cuvid', 'vp9': 'vp9_cuvid',
    'vp8': 'vp8_cuvid', 'mpeg2video': 'mpeg2_cuvid', 'mpeg4': 'mpeg4_cuvid', 'vc1': 'vc1_cuvid',
}
CREATE_NO_WINDOW = 0x08000000 if sys.platform == 'win32' else 0


@dataclass
class Segment:
    start: int          # 起始帧序号（从0开始）
    end: int            # 结束帧序号（含）
    present: bool       # 是否有字幕
    sampled: bool = False
    retry_sent: bool = False


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=CREATE_NO_WINDOW).stdout


def probe_codec(video_path):
    out = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name',
                '-of', 'json', video_path])
    return json.loads(out)['streams'][0]['codec_name']


def count_leading_discarded(video_path):
    """
    统计开头时间戳为负的帧数（如剪辑时从前一个关键帧开始的片段），
    这些帧播放时应被跳过，但 cuvid 解码器仍会输出它们
    """
    out = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals', '%+30',
                '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', video_path])
    count = 0
    for line in out.split():
        value = line.split(',')[0].strip()
        try:
            if float(value) < 0:
                count += 1
        except ValueError:
            continue
    return count


def ffmpeg_available():
    try:
        _run(['ffmpeg', '-hide_banner', '-version'])
        _run(['ffprobe', '-hide_banner', '-version'])
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def is_small_centered_text(mask):
    """
    少量像素时判断是否为置中的小字幕，而非分散的背景杂讯
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return False
    w = mask.shape[1]
    # 背景的高光边缘等杂讯会散落在各处并拉偏整体重心，只取像素最多的水平群聚（字幕笔画彼此相邻）来判断
    xs = np.sort(xs)
    splits = np.nonzero(np.diff(xs) > SMALL_TEXT_CLUSTER_GAP * w)[0] + 1
    xs = max(np.split(xs, splits), key=len)
    if len(xs) < SMALL_TEXT_PIXELS:
        return False
    x_lo, x_hi = np.percentile(xs, (5, 95))
    center = (x_lo + x_hi) / 2 / w
    if abs(center - 0.5) > SMALL_TEXT_MAX_CENTER_OFFSET:
        return False
    return len(xs) >= SMALL_TEXT_WIDE_PIXELS or (x_hi - x_lo) / w <= SMALL_TEXT_MAX_WIDTH


def text_mask(y, inner=None, scale=1.0):
    """
    :param inner (y0, y1, x0, x1) 只保留此范围（原图像素坐标）内的遮罩，None 表示整张图
    :param scale 影片宽度相对 REFERENCE_WIDTH 的倍数：遮罩以 2*scale 倍缩小，使 1080p 等高分辨率影片
           缩小后的笔画粗细与像素数和基准分辨率相当，各项像素门槛才能通用。1.0 为不换算（绝对像素）
    """
    factor = max(1.0, 2 * scale)
    th, tw = max(1, round(y.shape[0] / factor)), max(1, round(y.shape[1] / factor))
    small = cv2.resize(y, (tw, th), interpolation=cv2.INTER_AREA)
    # 亮度用区块取最大值缩小：细笔画经面积平均后亮度会被稀释到门槛以下
    k = max(2, round(factor))
    peak = cv2.resize(cv2.dilate(y, np.ones((k, k), np.uint8)), (tw, th), interpolation=cv2.INTER_NEAREST)
    bright = peak >= BRIGHT
    # 字幕笔画很细，大块亮区（白衣服、天空、墙面）不是字幕：开运算找出粗大亮块（及其边缘）并排除，
    # 避免它们与暗背景的交界被当成文字，把遮罩的范围与重心拉偏
    thick = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, np.ones((THICK_SIZE, THICK_SIZE), np.uint8))
    bright &= ~cv2.dilate(thick, np.ones((3, 3), np.uint8)).astype(bool)
    if scale > 1.0:
        # 高分辨率下描边只有几个像素宽，面积平均后会被周围亮色稀释到门槛以上，同样改用区块最小值
        low = cv2.resize(cv2.erode(y, np.ones((k, k), np.uint8)), (tw, th), interpolation=cv2.INTER_NEAREST)
    else:
        low = small
    dark = cv2.dilate((low <= DARK).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    mask = bright & dark
    if inner is not None:
        iy0, iy1, ix0, ix1 = (int(v / factor) for v in inner)
        limited = np.zeros_like(mask)
        limited[iy0:iy1, ix0:ix1] = mask[iy0:iy1, ix0:ix1]
        mask = limited
    return mask


class GpuSubtitleScanner:
    """
    :param video_path 视频路径
    :param sub_area 字幕区域（像素坐标，含 xmin/xmax/ymin/ymax）
    :param frame_width / frame_height 视频尺寸
    :param on_sample(segment_start, bgr_image, crop_origin, is_retry) 片段稳定后回调，bgr_image 为字幕区域彩色图，
           is_retry 为 True 时是同一片段的备用图（第一张辨识不出文字时才需要），
           crop_origin 为 (y0, x0) 字幕区域在整帧中的位置
    :param on_progress(frame_index) 进度回调
    :param on_process_start(popen) ffmpeg 启动后回调，用于登记以便停止任务时结束进程
    :param margin 字幕区域向外多截取的像素，与 OCR 时裁剪的边距一致，让边距内是真实画面
    :param scale 文字遮罩的缩放倍数（影片宽度 / REFERENCE_WIDTH），见 text_mask；1.0 表示以绝对像素判断
    """

    def __init__(self, video_path, sub_area, frame_width, frame_height,
                 on_sample, on_progress=None, on_process_start=None, margin=0, scale=1.0):
        self.video_path = video_path
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.on_sample = on_sample
        self.scale = scale
        self.on_progress = on_progress
        self.on_process_start = on_process_start
        y0 = max(0, int(sub_area.ymin) - margin)
        y1 = min(self.frame_height, int(sub_area.ymax) + margin)
        x0 = max(0, int(sub_area.xmin) - margin)
        x1 = min(self.frame_width, int(sub_area.xmax) + margin)
        # NV12 需要偶数尺寸与偶数起点
        y0 -= y0 % 2
        x0 -= x0 % 2
        y1 -= (y1 - y0) % 2
        x1 -= (x1 - x0) % 2
        if y1 - y0 < 4 or x1 - x0 < 4:
            raise ValueError('subtitle area too small')
        self.box = (y0, y1, x0, x1)
        # 字幕区域本身（扣除 margin）在裁剪图中的范围，遮罩只在此范围内计算，避免边距内的水印等杂物干扰判断
        self.inner = (max(0, int(sub_area.ymin) - y0), min(y1 - y0, int(sub_area.ymax) - y0),
                      max(0, int(sub_area.xmin) - x0), min(x1 - x0, int(sub_area.xmax) - x0))
        self.decoder_mode = None
        self.stopped = False

    def _build_command(self, use_cuvid, codec):
        y0, y1, x0, x1 = self.box
        if use_cuvid:
            return ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-hwaccel', 'cuda',
                    '-c:v', CUVID_DECODERS[codec],
                    '-crop', f'{y0}x{self.frame_height - y1}x{x0}x{self.frame_width - x1}',
                    '-i', self.video_path, '-an', '-sn', '-vf', 'format=nv12',
                    '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']
        return ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', self.video_path, '-an', '-sn',
                '-vf', f'crop={x1 - x0}:{y1 - y0}:{x0}:{y0},format=nv12',
                '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']

    def scan(self, use_gpu=True):
        """
        执行扫描，返回有字幕的片段列表 [Segment]
        硬件解码一帧都读不到时自动改用 CPU 解码重试
        """
        codec = probe_codec(self.video_path)
        attempts = []
        if use_gpu and codec in CUVID_DECODERS:
            attempts.append(True)
        attempts.append(False)
        for use_cuvid in attempts:
            segments, frames = self._scan_once(use_cuvid, codec)
            if frames > 0 or self.stopped:
                self.decoder_mode = 'nvdec' if use_cuvid else 'cpu'
                return segments
        return []

    def _scan_once(self, use_cuvid, codec):
        y0, y1, x0, x1 = self.box
        h, w = y1 - y0, x1 - x0
        frame_bytes = w * h * 3 // 2
        skip = count_leading_discarded(self.video_path) if use_cuvid else 0
        proc = subprocess.Popen(self._build_command(use_cuvid, codec), stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, bufsize=0, creationflags=CREATE_NO_WINDOW)
        if self.on_process_start:
            self.on_process_start(proc)
        buf = bytearray(frame_bytes)
        view = memoryview(buf)
        segments = []
        seg = None
        ref_mask = None
        recent = []
        idx = -1
        try:
            while True:
                got = 0
                while got < frame_bytes:
                    n = proc.stdout.readinto(view[got:])
                    if not n:
                        break
                    got += n
                if got < frame_bytes:
                    break
                if skip > 0:
                    skip -= 1
                    continue
                idx += 1
                nv12 = np.frombuffer(buf, np.uint8)
                y = nv12[:w * h].reshape(h, w)
                raw_mask = text_mask(y, self.inner, self.scale)
                recent.append(raw_mask)
                if len(recent) > STABLE_FRAMES:
                    recent.pop(0)
                mask = raw_mask
                for m in recent[:-1]:
                    mask = mask & m
                pixels = int(np.count_nonzero(mask))
                present = pixels >= MIN_TEXT_PIXELS
                if not present and SMALL_TEXT_PIXELS and pixels >= SMALL_TEXT_PIXELS:
                    present = is_small_centered_text(mask)
                new_seg = seg is None or present != seg.present
                if not new_seg and present:
                    union = np.count_nonzero(mask | ref_mask)
                    changed = np.count_nonzero(mask ^ ref_mask)
                    new_seg = changed / max(union, 1) > CHANGE_RATIO and changed >= MIN_CHANGE_PIXELS
                if new_seg:
                    start = idx
                    if present and seg is not None:
                        # 稳定遮罩要连续数帧才会出现新字幕，起点回推到字幕实际出现的帧，并从前一片段扣除
                        start = max(seg.start + 1, idx - (len(recent) - 1))
                        seg.end = min(seg.end, start - 1)
                    seg = Segment(start, idx, present)
                    segments.append(seg)
                    ref_mask = mask
                else:
                    seg.end = idx
                if present and not seg.sampled and idx - seg.start >= SAMPLE_OFFSET - 1:
                    seg.sampled = True
                    bgr = cv2.cvtColor(nv12.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
                    self.on_sample(seg.start, bgr, (y0, x0), False)
                elif present and seg.sampled and not seg.retry_sent and idx - seg.start >= RETRY_OFFSET:
                    seg.retry_sent = True
                    bgr = cv2.cvtColor(nv12.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
                    self.on_sample(seg.start, bgr, (y0, x0), True)
                if self.on_progress and idx % 30 == 0:
                    self.on_progress(idx)
        finally:
            proc.stdout.close()
            ret = proc.wait()
            # 被外部结束（停止任务）时返回码非0且已读到帧
            if ret != 0 and idx >= 0:
                self.stopped = True
        return [s for s in segments if s.present and s.sampled], idx + 1
