"""对单个画面做字幕提取测试, 在独立的子进程中执行"""
import contextlib
import io

# 子进程内缓存已加载的模型, 设置不变时不重复加载
_recogniser = None
_recogniser_key = None


def recognise_frame(frame, sub_area, settings):
    """
    按正式提取时的识别与过滤规则处理一个画面

    :param frame: BGR 原始画面
    :param sub_area: 原始画面坐标的字幕区域
    :param settings: 界面当前的识别设置
    :return: (通过过滤的文字列表, 逐条识别结果说明)
    """
    global _recogniser, _recogniser_key
    from backend.config import config
    from backend.tools.hardware_accelerator import HardwareAccelerator
    from backend.tools.ocr import OcrRecogniser
    from backend.tools import subtitle_ocr

    # 子进程启动后界面设置可能已改变, 以传入值为准
    config.language.value = settings['language']
    config.mode.value = settings['mode']
    accelerator = HardwareAccelerator.instance()
    accelerator.set_enabled(settings['hardware_acceleration'])
    small_text = settings['small_text_enhance']

    key = (settings['language'], settings['mode'], settings['hardware_acceleration'], small_text)
    if _recogniser is None or key != _recogniser_key:
        recogniser = OcrRecogniser()
        recogniser.hardware_accelerator = accelerator
        if small_text:
            recogniser.prefer_server_models = True
            recogniser.det_thresh = subtitle_ocr.SMALL_TEXT_DET_THRESH
        _recogniser, _recogniser_key = recogniser, key

    options = subtitle_ocr.SimpleNamespace(
        REC_CHAR_TYPE=settings['language'],
        DROP_SCORE=settings['drop_score'],
        SUB_AREA_DEVIATION_RATE=settings['sub_area_deviation_rate'],
        DEBUG_OCR_LOSS=False,
        SMALL_TEXT_ENHANCE=small_text,
    )
    raw_subtitles = []
    messages = io.StringIO()
    with contextlib.redirect_stdout(messages):
        subtitle_ocr.extract_subtitles({'i': 1}, _recogniser, frame, raw_subtitles, sub_area,
                                       options, None, None, None)
    # raw_subtitles 每行格式: 帧号\t坐标\t文字\n
    texts = [line.rstrip('\n').split('\t', 2)[2] for line in raw_subtitles]
    if settings['convert_to_traditional']:
        from opencc import OpenCC
        converter = OpenCC('s2tw')
        texts = [converter.convert(text) for text in texts]
    return texts, messages.getvalue().strip()
