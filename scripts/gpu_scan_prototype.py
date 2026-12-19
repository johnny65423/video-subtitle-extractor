"""
全 GPU 字幕扫描原型（实验用，未整合进主程序）

流程：
  1. NVDEC 硬件解码，并在解码器内直接裁剪出字幕区域（h264_cuvid / hevc_cuvid 的 -crop）
  2. 只取亮度(Y)平面通过管道传给 Python，每帧只有字幕区域大小
  3. 用「亮色文字 + 暗色描边」的像素遮罩判断字幕出现、消失与换句（不做 OCR）
  4. 每个稳定片段只取一帧送 PaddleOCR（GPU）
  5. 合并文字相同的相邻片段，输出 SRT

用法：
  python scripts/gpu_scan_prototype.py <视频> <输出.srt> [--area ymin,ymax,xmin,xmax]
  area 为占画面的比例，默认与界面上的字幕选区设置一致
"""
import argparse
import difflib
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 文字遮罩参数
BRIGHT = 190          # 字幕文字亮度下限
DARK = 80             # 描边亮度上限
MIN_TEXT_PIXELS = 150  # 半分辨率遮罩中，至少这么多像素才视为有字幕
CHANGE_RATIO = 0.35   # 遮罩与片段参考遮罩的差异比例超过此值视为换句
SAMPLE_OFFSET = 3     # 片段开始后第几帧拿去 OCR（避开淡入）
MIN_SEGMENT = 3       # 少于此帧数的片段不做 OCR
DROP_SCORE = 0.75     # 与主程序默认值相同
MERGE_SIMILARITY = 0.8
MERGE_GAP_SEC = 0.5

CUVID = {'h264': 'h264_cuvid', 'hevc': 'hevc_cuvid', 'av1': 'av1_cuvid', 'vp9': 'vp9_cuvid', 'mpeg2video': 'mpeg2_cuvid'}


def probe(video):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=codec_name,width,height,r_frame_rate', '-of', 'json', video],
                         capture_output=True, text=True, check=True).stdout
    st = json.loads(out)['streams'][0]
    num, den = st['r_frame_rate'].split('/')
    return st['codec_name'], int(st['width']), int(st['height']), float(num) / float(den)


def count_leading_discarded(video):
    """
    统计开头时间戳为负的帧数（如剪辑时从前一个关键帧开始的片段），这些帧播放时应被跳过，
    但 cuvid 解码器仍会输出它们
    """
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals', '%+30',
                          '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', video],
                         capture_output=True, text=True, check=True).stdout
    return sum(1 for line in out.split() if line.strip() and float(line.split(',')[0]) < 0)


def crop_box(width, height, area):
    ymin, ymax, xmin, xmax = area
    y0, y1 = int(height * ymin), int(height * ymax)
    x0, x1 = int(width * xmin), int(width * xmax)
    # NV12 需要偶数尺寸
    y1 -= (y1 - y0) % 2
    x1 -= (x1 - x0) % 2
    return y0, y1, x0, x1


def start_decoder(video, codec, width, height, box):
    y0, y1, x0, x1 = box
    if codec in CUVID:
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-hwaccel', 'cuda', '-c:v', CUVID[codec],
               '-crop', f'{y0}x{height - y1}x{x0}x{width - x1}', '-i', video,
               '-an', '-vf', 'format=gray', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']
        mode = 'nvdec'
    else:
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', video, '-an',
               '-vf', f'crop={x1 - x0}:{y1 - y0}:{x0}:{y0},format=gray', '-fps_mode', 'passthrough',
               '-f', 'rawvideo', '-']
        mode = 'cpu'
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0), mode


def text_mask(y):
    small = cv2.resize(y, (y.shape[1] // 2, y.shape[0] // 2), interpolation=cv2.INTER_AREA)
    bright = small >= BRIGHT
    dark = cv2.dilate((small <= DARK).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    return bright & dark


def read_exact(stream, buf):
    view = memoryview(buf)
    got = 0
    while got < len(buf):
        n = stream.readinto(view[got:])
        if not n:
            return False
        got += n
    return True


class OcrWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        from backend.tools.ocr import OcrRecogniser
        from backend.tools.hardware_accelerator import HardwareAccelerator
        accel = HardwareAccelerator.instance()
        accel.set_enabled(True)
        self.ocr = OcrRecogniser()
        self.ocr.hardware_accelerator = accel
        self.jobs = queue.Queue(maxsize=64)
        self.results = {}
        self.calls = 0
        self.busy = 0.0

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            seg_id, img = job
            t = time.time()
            _, rec_res = self.ocr.predict(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            self.busy += time.time() - t
            self.calls += 1
            self.results[seg_id] = ''.join(text for text, score in rec_res if score >= DROP_SCORE).strip()


def scan(video, area):
    codec, width, height, fps = probe(video)
    box = crop_box(width, height, area)
    h, w = box[1] - box[0], box[3] - box[2]
    worker = OcrWorker()
    worker.start()
    proc, mode = start_decoder(video, codec, width, height, box)
    ff = psutil.Process(proc.pid)
    ff_cpu = 0.0
    buf = bytearray(w * h)

    segments = []   # [start, end, present]
    seg = None
    ref_mask = None
    idx = -1
    t0 = time.time()
    skip = count_leading_discarded(video)
    while read_exact(proc.stdout, buf):
        if skip > 0:
            skip -= 1
            continue
        idx += 1
        y = np.frombuffer(buf, np.uint8).reshape(h, w)
        mask = text_mask(y)
        present = int(mask.sum()) >= MIN_TEXT_PIXELS
        new_seg = seg is None or present != seg[2]
        if not new_seg and present:
            union = np.count_nonzero(mask | ref_mask)
            new_seg = np.count_nonzero(mask ^ ref_mask) / max(union, 1) > CHANGE_RATIO
        if new_seg:
            seg = [idx, idx, present]
            segments.append(seg)
            ref_mask = mask
        else:
            seg[1] = idx
        # 片段稳定到第 SAMPLE_OFFSET 帧时送 OCR（只送一次）
        if present and idx - seg[0] == max(SAMPLE_OFFSET, MIN_SEGMENT) - 1:
            worker.jobs.put((seg[0], y.copy()))
        if idx % 300 == 0:
            try:
                ff_cpu = sum(ff.cpu_times()[:2])
            except psutil.NoSuchProcess:
                pass
    proc.wait()
    decode_wall = time.time() - t0
    worker.jobs.put(None)
    worker.join()
    total_wall = time.time() - t0

    # 合并文字相同的相邻片段
    cues = []
    for start, end, present in segments:
        if not present or start not in worker.results:
            continue
        text = worker.results[start]
        if not text:
            continue
        s, e = start / fps, (end + 1) / fps
        if cues and s - cues[-1][1] <= MERGE_GAP_SEC and \
                difflib.SequenceMatcher(None, cues[-1][2], text).ratio() >= MERGE_SIMILARITY:
            last = cues[-1]
            # 保留较长片段的文字
            if (e - s) > last[3]:
                last[2], last[3] = text, e - s
            last[1] = e
        else:
            cues.append([s, e, text, e - s])
    stats = dict(mode=mode, frames=idx + 1, crop=f'{w}x{h}', segments=len(segments),
                 ocr_calls=worker.calls, ocr_busy=round(worker.busy, 1), decode_wall=round(decode_wall, 1),
                 total_wall=round(total_wall, 1), ffmpeg_cpu=round(ff_cpu, 1),
                 python_cpu=round(sum(psutil.Process().cpu_times()[:2]), 1), cues=len(cues))
    return cues, stats


def fmt(t):
    ms = int(round(t * 1000))
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('srt')
    ap.add_argument('--area', default='0.8167,1,0.025,0.9609')
    args = ap.parse_args()
    cues, stats = scan(args.video, [float(v) for v in args.area.split(',')])
    with open(args.srt, 'w', encoding='utf-8') as f:
        for i, (s, e, text, _) in enumerate(cues, 1):
            f.write(f'{i}\n{fmt(s)} --> {fmt(e)}\n{text}\n\n')
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
