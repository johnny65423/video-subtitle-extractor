import os
import platform
import re
import sys
from multiprocessing import Queue, Process
import cv2
from PIL import ImageFont, ImageDraw, Image
from tqdm import tqdm
from backend.tools.ocr import OcrRecogniser, get_coordinates
from backend.tools.constant import SubtitleArea
from backend.tools import constant
from threading import Thread
import queue
from types import SimpleNamespace
import shutil
import numpy as np
from collections import namedtuple
from backend.config import tr


def extract_subtitles(data, text_recogniser, img, raw_subtitles,
                      sub_area, options, dt_box_arg, rec_res_arg, ocr_loss_debug_path):
    """
    提取视频帧中的字幕信息
    """
    # 从参数中获取检测框与检测结果
    dt_box = dt_box_arg
    rec_res = rec_res_arg
    # 如果没有检测结果，则获取检测结果
    if dt_box is None or rec_res is None:
        dt_box, rec_res = predict_in_sub_area(text_recogniser, img, sub_area, options)
        # rec_res格式为： ("hello", 0.997)
    # 获取文本坐标
    coordinates = get_coordinates(dt_box)
    # 将结果写入txt文本中
    if options.REC_CHAR_TYPE == 'en':
        # 如果识别语言为英文，则去除中文
        text_res = [(re.sub('[\u4e00-\u9fa5]', '', res[0]), res[1]) for res in rec_res]
    else:
        text_res = [(res[0], res[1]) for res in rec_res]
    line = ''
    loss_list = []
    for content, coordinate in zip(text_res, coordinates):
        text = content[0]
        prob = content[1]
        if sub_area is not None:
            selected = False
            # 初始化超界偏差为0
            overflow_area_rate = 0
            # 使用AABB矩形重叠判断（比Shapely Polygon快得多）
            c_xmin, c_xmax, c_ymin, c_ymax = coordinate
            # 计算交集矩形
            inter_xmin = max(sub_area.xmin, c_xmin)
            inter_ymin = max(sub_area.ymin, c_ymin)
            inter_xmax = min(sub_area.xmax, c_xmax)
            inter_ymax = min(sub_area.ymax, c_ymax)
            has_intersection = inter_xmin < inter_xmax and inter_ymin < inter_ymax
            drop_reason = ''
            # 如果有交集
            if has_intersection:
                sub_area_w = sub_area.xmax - sub_area.xmin
                sub_area_h = sub_area.ymax - sub_area.ymin
                sub_area_size = sub_area_w * sub_area_h
                inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
                coord_area = (c_xmax - c_xmin) * (c_ymax - c_ymin)
                # 计算越界允许偏差
                overflow_area_rate = ((sub_area_size + coord_area - inter_area) / sub_area_size) - 1
                # 如果越界比例低于设定阈值且该行文本识别的置信度高于设定阈值
                not_overflow = overflow_area_rate <= options.SUB_AREA_DEVIATION_RATE
                confident = prob > options.DROP_SCORE
                if not_overflow and confident:
                    # 保留该帧
                    selected = True
                    line += f'{str(data["i"]).zfill(8)}\t{coordinate}\t{text}\n'
                    raw_subtitles.append(f'{str(data["i"]).zfill(8)}\t{coordinate}\t{text}\n')
                else:
                    if not not_overflow:
                        drop_reason = tr['Main']['OcrDropOutOfBoxRate'].format(int(options.SUB_AREA_DEVIATION_RATE * 100), int(overflow_area_rate * 100))
                    elif not confident:
                        drop_reason = tr['Main']['OcrDropConfidentLow'].format(int(options.DROP_SCORE * 100))
            else:
                drop_reason = tr['Main']['OcrDropNoIntercetion']
            if drop_reason:
                tqdm.write(tr['Main']['OcrResultWithDropReason'].format(text, round(prob * 100,1), drop_reason))
            else:
                tqdm.write(tr['Main']['OcrResult'].format(text, round(prob * 100,1)))
            # 保存丢掉的识别结果
            loss_info = namedtuple('loss_info', 'text prob overflow_area_rate coordinate selected')
            loss_list.append(loss_info(text, prob, overflow_area_rate, coordinate, selected))
        else:
            raw_subtitles.append(f'{str(data["i"]).zfill(8)}\t{coordinate}\t{text}\n')
    # 输出调试信息
    dump_debug_info(options, line, img, loss_list, ocr_loss_debug_path, sub_area, data)


# 单笔画文字（如「一、二」）增强：字幕区域四周以边缘像素补边，再放大后识别
SMALL_TEXT_PAD = 24
SMALL_TEXT_SCALE = 2
SMALL_TEXT_DET_THRESH = 0.2


def predict_small_text(text_recogniser, img):
    """
    补边并放大后识别，再把检测框坐标换算回原图坐标
    小而细的笔画（如「一」）在原尺寸下检测模型常检测不到
    """
    padded = cv2.copyMakeBorder(img, SMALL_TEXT_PAD, SMALL_TEXT_PAD, SMALL_TEXT_PAD, SMALL_TEXT_PAD,
                                cv2.BORDER_REPLICATE)
    scaled = cv2.resize(padded, None, fx=SMALL_TEXT_SCALE, fy=SMALL_TEXT_SCALE, interpolation=cv2.INTER_CUBIC)
    dt_box, rec_res = text_recogniser.predict(scaled)
    h, w = img.shape[:2]

    def back(v, limit):
        return int(min(max(v / SMALL_TEXT_SCALE - SMALL_TEXT_PAD, 0), limit))
    dt_box = [[(back(x, w), back(y, h)) for x, y in box] for box in dt_box]
    return sort_boxes_by_line(dt_box, rec_res)


def sort_boxes_by_line(dt_box, rec_res):
    """
    按行重新排序：垂直中心落在同一行高度范围内的框视为同一行，行内由左至右
    「一」这类扁平文字的上缘比同行其他字低很多，按上缘分行会被误判为另一行
    """
    items = []
    for box, rec in zip(dt_box, rec_res):
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), box, rec))
    items.sort(key=lambda it: it[0])
    lines = []
    for it in items:
        if lines:
            line = lines[-1]
            line_height = max(i[1] for i in line)
            line_center = sum(i[0] for i in line) / len(line)
            if abs(it[0] - line_center) <= max(line_height, it[1]) / 2:
                line.append(it)
                continue
        lines.append([it])
    ordered = [it for line in lines for it in sorted(line, key=lambda i: i[2])]
    return [it[3] for it in ordered], [it[4] for it in ordered]


def predict_in_sub_area(text_recogniser, img, sub_area, options):
    """
    只对字幕区域（加少量边距）进行OCR，再把检测框坐标换算回整张视频帧的坐标
    边距让刚好压在区域边界上的文字能被完整检测，之后照常被越界规则过滤
    """
    small_text = getattr(options, 'SMALL_TEXT_ENHANCE', False)
    if sub_area is None:
        return predict_small_text(text_recogniser, img) if small_text else text_recogniser.predict(img)
    h, w = img.shape[:2]
    margin = 16 + int(options.SUB_AREA_DEVIATION_RATE * max(sub_area.width, sub_area.height))
    x0 = max(0, int(sub_area.xmin) - margin)
    y0 = max(0, int(sub_area.ymin) - margin)
    # 对齐到10的倍数：predict 会把行的 y 坐标按10像素取整分组，对齐后换算回原坐标结果不变
    y0 -= y0 % 10
    x1 = min(w, int(sub_area.xmax) + margin)
    y1 = min(h, int(sub_area.ymax) + margin)
    if x1 <= x0 or y1 <= y0:
        return predict_small_text(text_recogniser, img) if small_text else text_recogniser.predict(img)
    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    if small_text:
        dt_box, rec_res = predict_small_text(text_recogniser, crop)
    else:
        dt_box, rec_res = text_recogniser.predict(crop)
    dt_box = [[(x + x0, y + y0) for x, y in box] for box in dt_box]
    return dt_box, rec_res


def dump_debug_info(options, line, img, loss_list, ocr_loss_debug_path, sub_area, data):
    loss = False
    if options.DEBUG_OCR_LOSS and options.REC_CHAR_TYPE in ('ch', 'japan ', 'korea', 'ch_tra'):
        loss = len(line) > 0 and re.search(r'[\u4e00-\u9fa5\u3400-\u4db5\u3130-\u318F\uAC00-\uD7A3\u0800-\u4e00]', line) is None
    if loss:
        if not os.path.exists(ocr_loss_debug_path):
            os.makedirs(ocr_loss_debug_path, mode=0o777, exist_ok=True)
        img = cv2.rectangle(img, (sub_area.xmin, sub_area.ymin), (sub_area.xmax, sub_area.ymax), constant.BGR_COLOR_BLUE, 2)
        for loss_info in loss_list:
            coordinate = loss_info.coordinate
            color = constant.BGR_COLOR_GREEN if loss_info.selected else constant.BGR_COLOR_RED
            text = f"[{loss_info.text}] prob:{loss_info.prob:.4f} or:{loss_info.overflow_area_rate:.2f}"
            img = paint_chinese_opencv(img, text, pos=(coordinate[0], coordinate[2] - 30), color=color)
            img = cv2.rectangle(img, (coordinate[0], coordinate[2]), (coordinate[1], coordinate[3]), color, 2)
        cv2.imwrite(os.path.join(os.path.abspath(ocr_loss_debug_path), f'{str(data["i"]).zfill(8)}.png'), img)


FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'NotoSansCJK-Bold.otf')
FONT = ImageFont.truetype(FONT_PATH, 20)


def paint_chinese_opencv(im, chinese, pos, color):
    img_pil = Image.fromarray(im)
    fill_color = color  # (color[2], color[1], color[0])
    position = pos
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, chinese, font=FONT, fill=fill_color)
    img = np.array(img_pil)
    return img


def ocr_task_consumer(ocr_queue, raw_subtitle_path, sub_area, video_path, options, progress_queue):
    """
    消费者： 消费ocr_queue，将ocr队列中的数据取出，进行ocr识别，写入字幕文件中
    :param ocr_queue (current_frame_no当前帧帧号, frame 视频帧, dt_box检测框, rec_res识别结果)
    :param raw_subtitle_path
    :param sub_area
    :param video_path
    :param options
    """
    data = {'i': 1}
    # 初始化文本识别对象
    text_recogniser = OcrRecogniser()
    text_recogniser.hardware_accelerator = options.HARDWARD_ACCELERATOR
    if getattr(options, 'SMALL_TEXT_ENHANCE', False):
        # 实验得出对「一、二」等单笔画文字最佳的设置：server 模型 + 较低的检测阈值
        text_recogniser.prefer_server_models = True
        text_recogniser.det_thresh = SMALL_TEXT_DET_THRESH
    # 丢失字幕的存储路径
    ocr_loss_debug_path = os.path.join(os.path.abspath(os.path.splitext(video_path)[0]), 'loss')
    # 删除之前的缓存垃圾
    if os.path.exists(ocr_loss_debug_path):
        shutil.rmtree(ocr_loss_debug_path, True)

    raw_subtitles = []
    processed_count = 0
    # 已辨识出文字的帧号：同一帧号的备用图只在第一张辨识不出文字时才需要辨识
    recognised_frames = set()
    try:
        while True:
            try:
                item = ocr_queue.get(block=True)
                frame_no, frame, dt_box, rec_res = item[:4]
                is_retry = len(item) > 4 and item[4]
                if frame_no == -1:
                    # frame 是生产者统计的总帧数
                    total_tasks = frame if frame is not None else processed_count
                    progress_queue.put((-1, total_tasks))
                    return
                if not (is_retry and frame_no in recognised_frames):
                    data['i'] = frame_no
                    before = len(raw_subtitles)
                    extract_subtitles(data, text_recogniser, frame, raw_subtitles, sub_area, options, dt_box,
                                        rec_res, ocr_loss_debug_path)
                    if len(raw_subtitles) > before:
                        recognised_frames.add(frame_no)
                processed_count += 1
                progress_queue.put((frame_no, processed_count))
            except Exception as e:
                print(e)
                progress_queue.put(-1)
                break
    finally:
        # 按帧号排序（稳定排序）：备用图的结果可能晚于后续片段才产生
        raw_subtitles.sort(key=lambda line: int(line.split('\t', 1)[0]))
        with open(raw_subtitle_path, mode='w+', encoding='utf-8') as raw_subtitle_file:
            for line in raw_subtitles:
                raw_subtitle_file.write(line)


def ocr_task_producer(ocr_queue, task_queue, progress_queue, video_path, raw_subtitle_path):
    """
    生产者：负责生产用于OCR识别的数据，将需要进行ocr识别的数据加入ocr_queue中
    :param ocr_queue (current_frame_no当前帧帧号, frame 视频帧, dt_box检测框, rec_res识别结果)
    :param task_queue (total_frame_count总帧数, current_frame_no当前帧帧号, dt_box检测框, rec_res识别结果, subtitle_area字幕区域)
    :param progress_queue
    :param video_path
    :param raw_subtitle_path
    """
    cap = open_video_capture(video_path)
    sw_cap = cap if not cap.get(cv2.CAP_PROP_HW_ACCELERATION) else None
    tbar = None
    frame_count = 0
    while True:
        try:
            # 从任务队列中提取任务信息
            task = task_queue.get(block=True)
            total_frame_count, current_frame_no, dt_box, rec_res, total_ms, default_subtitle_area = task[:6]
            # 可选的第7项：已截取好的字幕区域图片 (bgr, y0, x0, 视频高, 视频宽, 是否为备用图)，由GPU扫描提供
            crop_payload = task[6] if len(task) > 6 else None
            if tbar is None:
                # 以 pythonw 启动时没有 stderr，tqdm 写入会抛异常导致生产者线程退出
                tbar = tqdm(total=round(total_frame_count), position=1, disable=sys.stderr is None)
            # current_frame 等于-1说明所有视频帧已经读完
            if current_frame_no == -1:
                # ocr识别队列加入结束标志，附带总帧数
                ocr_queue.put((-1, frame_count, None, None))
                # 通过 progress_queue 提前通知总帧数，让主进程可以精确计算进度
                progress_queue.put((-2, frame_count))
                # 更新进度条
                tbar.update(tbar.total - tbar.n)
                break
            tbar.update(round(current_frame_no - tbar.n))
            is_retry = False
            if crop_payload is not None:
                ret, frame = True, frame_from_crop(*crop_payload[:5])
                is_retry = len(crop_payload) > 5 and crop_payload[5]
            else:
                ret, frame = read_frame(cap, current_frame_no, total_ms)
            if not ret and cap is not sw_cap:
                # 硬件解码读取失败时，改用软件解码重试
                if sw_cap is None:
                    sw_cap = cv2.VideoCapture(video_path)
                ret, frame = read_frame(sw_cap, current_frame_no, total_ms)
            # 如果读取成功
            if ret:
                frame_count += 1
                # 根据默认字幕位置，则对视频帧进行裁剪，裁剪后处理
                if default_subtitle_area is not None:
                    frame = frame_preprocess(default_subtitle_area, frame)
                # print(f"current_frame_no: {current_frame_no}")
                ocr_queue.put((current_frame_no, frame, dt_box, rec_res, is_retry))
        except Exception as e:
            print(e)
            break
    cap.release()
    if sw_cap is not None and sw_cap is not cap:
        sw_cap.release()


def open_video_capture(video_path):
    """
    优先使用GPU硬件解码(D3D11)打开视频，以降低跳转读取视频帧时的CPU占用
    跳转到指定帧需从前一个关键帧开始解码，软件解码时每帧CPU开销很大
    硬件解码不可用时回退为软件解码
    """
    if platform.system() == 'Windows':
        try:
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11])
            if cap.isOpened():
                return cap
            cap.release()
        except cv2.error:
            pass
    return cv2.VideoCapture(video_path)


def frame_from_crop(img, y0, x0, frame_height, frame_width):
    """
    将字幕区域图片贴回与视频同尺寸的画布上，使后续坐标计算与读取整帧时一致
    """
    frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    h = min(img.shape[0], frame_height - y0)
    w = min(img.shape[1], frame_width - x0)
    frame[y0:y0 + h, x0:x0 + w] = img[:h, :w]
    return frame


def read_frame(cap, current_frame_no, total_ms):
    """
    跳转到指定位置并读取视频帧
    """
    # 如果total_ms不为空，则使用了VSF提取字幕
    if total_ms is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, total_ms)
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_no - 1)
    return cap.read()


def subtitle_extract_handler(task_queue, progress_queue, video_path, raw_subtitle_path, sub_area, options):
    """
    创建并开启一个视频帧提取线程与一个ocr识别线程
    :param task_queue 任务队列，(total_frame_count总帧数, current_frame_no当前帧, dt_box检测框, rec_res识别结果, subtitle_area字幕区域)
    :param progress_queue 进度队列
    :param video_path 视频路径
    :param raw_subtitle_path 原始字幕文件路径
    :param sub_area 字幕区域
    :param options 选项
    """
    # 删除缓存
    if os.path.exists(raw_subtitle_path):
        os.remove(raw_subtitle_path)
    # 创建一个OCR队列，大小建议值8-20
    ocr_queue = queue.Queue(20)
    # 创建一个OCR事件生产者线程
    ocr_event_producer_thread = Thread(target=ocr_task_producer,
                                       args=(ocr_queue, task_queue, progress_queue, video_path, raw_subtitle_path,),
                                       daemon=True)
    # 创建一个OCR事件消费者提取线程
    ocr_event_consumer_thread = Thread(target=ocr_task_consumer,
                                       args=(ocr_queue, raw_subtitle_path, sub_area, video_path, options, progress_queue,),
                                       daemon=True)
    # 开启消费者线程
    ocr_event_producer_thread.start()
    # 开启生产者线程
    ocr_event_consumer_thread.start()
    # join方法让主线程任务结束之后，进入阻塞状态，一直等待其他的子线程执行结束之后，主线程再终止
    ocr_event_producer_thread.join()
    ocr_event_consumer_thread.join()


def async_start(video_path, raw_subtitle_path, sub_area, options):
    """
    开始进程处理异步任务
    options.REC_CHAR_TYPE
    options.DROP_SCORE
    options.SUB_AREA_DEVIATION_RATE
    options.DEBUG_OCR_LOSS
    options.HARDWARD_ACCELERATOR
    """
    assert 'REC_CHAR_TYPE' in options, "options缺少参数：REC_CHAR_TYPE"
    assert 'DROP_SCORE' in options, "options缺少参数: DROP_SCORE'"
    assert 'SUB_AREA_DEVIATION_RATE' in options, "options缺少参数: SUB_AREA_DEVIATION_RATE"
    assert 'DEBUG_OCR_LOSS' in options, "options缺少参数: DEBUG_OCR_LOSS"
    assert 'HARDWARD_ACCELERATOR' in options, "options缺少参数: HARDWARD_ACCELERATOR"
    # 创建一个任务队列
    # 任务格式为：(total_frame_count总帧数, current_frame_no当前帧, dt_box检测框, rec_res识别结果, subtitle_area字幕区域)
    task_queue = Queue()
    # 创建一个进度更新队列
    progress_queue = Queue()
    # 新建一个进程
    p = Process(target=subtitle_extract_handler,
                args=(task_queue, progress_queue, video_path, raw_subtitle_path, sub_area, SimpleNamespace(**options),))
    # 启动进程
    p.start()
    return p, task_queue, progress_queue


def frame_preprocess(subtitle_area, frame):
    """
    将视频帧进行裁剪
    """
    # 对于分辨率大于1920*1080的视频，将其视频帧进行等比缩放至1280*720进行识别
    # paddlepaddle会将图像压缩为640*640
    # if self.frame_width > 1280:
    #     scale_rate = round(float(1280 / self.frame_width), 2)
    #     frames = cv2.resize(frames, None, fx=scale_rate, fy=scale_rate, interpolation=cv2.INTER_AREA)
    # 如果字幕出现的区域在下部分
    if subtitle_area == SubtitleArea.LOWER_PART:
        cropped = int(frame.shape[0] // 2)
        # 将视频帧切割为下半部分
        frame = frame[cropped:]
    # 如果字幕出现的区域在上半部分
    elif subtitle_area == SubtitleArea.UPPER_PART:
        cropped = int(frame.shape[0] // 2)
        # 将视频帧切割为下半部分
        frame = frame[:cropped]
    return frame


if __name__ == "__main__":
    pass
