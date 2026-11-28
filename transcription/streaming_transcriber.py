import queue
import threading
import time
from typing import Optional

import numpy as np
from loguru import logger

from utils.helpers import sanitize_text
from transcription.vad import SpeechVAD

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None

# 标点恢复节流：块时长 0.15s 时逐块重跑标点模型（对越来越长的 pending 文本，
# 最多 ~6.7 次/秒）CPU 开销过大，按"距上次 ≥0.3s 或新增 ≥2 字符"节流。提前出
# 字幕本就要等 stable 秒，节流带来的 ≤0.3s 标点滞后不影响感知延迟
PUNCT_MIN_INTERVAL_SEC = 0.3
PUNCT_MIN_NEW_CHARS = 2


class StreamingTranscriber:
    """sherpa-onnx 流式语音转写器（真流式，逐块增量解码）

    与 WhisperTranscriber 接口完全兼容（load_model / start_transcription /
    stop_transcription），main.py 按配置选择后端。

    - 每 0.5s 音频块增量送入在线解码器，说话过程中模型持续产出部分结果
    - 内置端点检测：句尾停顿 rule1 秒 / 长静音 rule2 秒 → 产出最终文本并复位流
    - 断句符号稳定提前出字幕：按小句（第一个未提交的 ，。？！； 等符号前的
      内容）独立计时，stable 秒内未被修正即提前输出，不必等整句说完
    - 原文直通显示：分段稳定即推送显示端上屏，译文随后按小句追加
    - 部分结果实时上屏（ghost text）：未稳定文本随解码即时以灰色显示，稳定后
      转正，上屏延迟从"stable 秒+切块粒度"降到切块粒度级（partial_display 可关）
    - CPU 即可实时（RTF << 1），不占显存；可通过 provider 换 CUDA
    - 可选挂接标点恢复模型，字幕更自然
    """

    def __init__(self, config: dict):
        self.config = config
        wcfg = config['whisper']
        scfg = config.get('streaming', {})

        self.model_dir = scfg.get('model_dir',
                                  'models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20')
        self.decoding_method = scfg.get('decoding_method', 'modified_beam_search')
        self.rule1_min_trailing_silence = scfg.get('rule1_min_trailing_silence', 1.0)
        self.rule2_min_trailing_silence = scfg.get('rule2_min_trailing_silence', 2.5)
        self.provider = scfg.get('provider', 'cpu')  # cpu/cuda
        self.num_threads = scfg.get('num_threads', 2)
        self.punct_model_dir = scfg.get('punctuation_model', '')
        self.punct = None  # 可选标点恢复模型（流式 zipformer 不输出标点）

        acfg = config['audio']
        self.volume_threshold = acfg.get('volume_threshold', 30)

        # Silero VAD：音量达标但非语音的块（噪声/呼吸/背景音乐）置零喂入，
        # 减少静音/噪声段的幻觉文本；加载失败自动回退音量阈值判定
        self.vad = SpeechVAD(config)

        # 与 whisper 配置对齐的语言设置：bilingual zh-en 模型按输入自动区分
        self.language_hint = wcfg.get('language', 'zh')

        # 断句符号稳定提前出字幕：说话不停顿时，只要符号前的句子 stable 秒内
        # 未被修正就先输出（不必等整句说完的静音端点）。依赖标点恢复模型
        self.early_emit_enabled = scfg.get('early_emit_punctuation', True)
        self.early_emit_stable_sec = float(scfg.get('early_emit_stable_sec', 1.0))
        self.partial_display = bool(scfg.get('partial_display', True))
        self.break_puncts = '，。？！；,.?!;'
        self.final_puncts = '。？！.?!'  # 句末符号：显示端据此"换句"（清空追加缓冲区）

        # 原文直通显示队列：分段一旦稳定立即把原文推给显示端（不等翻译），
        # main.py 注入 translation_queue。推送失败时条目带 seg=False 兜底走合并通道
        self._display_queue = None
        self._committed_len = 0        # 已提前输出的原文前缀长度（字符数）
        self._pending_punct_key = ""   # 上一次标点恢复对应的原文
        self._pending_punctuated = ""  # 其恢复结果（含标点）
        self._last_punct_ts = 0.0      # 上次成功跑标点的时刻（节流用）
        self._candidate = ""           # 当前等待稳定的候选句（含标点）
        self._candidate_since = 0.0    # 候选首次出现的时间
        self._last_ghost = ""          # 上一次推送的未稳定文本（seg_partial 去重）

        self.recognizer = None
        self.running = False
        self.transcribe_thread: Optional[threading.Thread] = None

        # 流状态
        self._stream = None
        self._last_text = ""   # 跨语句去重
        self._stream_started = False

    def load_model(self):
        """加载 sherpa-onnx 在线识别模型（含可选标点模型）"""
        if sherpa_onnx is None:
            raise RuntimeError("sherpa-onnx 未安装，请执行: pip install sherpa-onnx")

        import os
        full_dir = self.model_dir
        if not os.path.isdir(full_dir):
            raise RuntimeError(f"流式模型目录不存在: {full_dir}")

        def find(prefix: str, prefer_int8: bool) -> str:
            """选模型文件：encoder/joiner 用 int8（更快），decoder 用 fp32（精度）"""
            candidates = sorted(
                f for f in os.listdir(full_dir)
                if f.startswith(prefix) and f.endswith('.onnx'))
            if not candidates:
                raise RuntimeError(f"{full_dir} 中找不到 {prefix}*.onnx")
            if prefer_int8:
                int8 = [f for f in candidates if '.int8.' in f]
                if int8:
                    return os.path.join(full_dir, int8[0])
            fp32 = [f for f in candidates if '.int8.' not in f]
            return os.path.join(full_dir, (fp32 or candidates)[0])

        tokens = os.path.join(full_dir, 'tokens.txt')
        if not os.path.isfile(tokens):
            raise RuntimeError(f"找不到 tokens.txt: {tokens}")

        logger.info("正在加载流式识别模型（encoder/decoder/joiner，随后加载标点模型）...")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=find('encoder', prefer_int8=True),
            decoder=find('decoder', prefer_int8=False),
            joiner=find('joiner', prefer_int8=True),
            num_threads=self.num_threads,
            decoding_method=self.decoding_method,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=self.rule1_min_trailing_silence,
            rule2_min_trailing_silence=self.rule2_min_trailing_silence,
            rule3_min_utterance_length=20,
            provider=self.provider,
        )
        logger.info(f"sherpa-onnx 流式模型加载完成: {full_dir} (provider={self.provider})")

        self._load_punctuation()
        self.vad.load()

    def _load_punctuation(self):
        """加载标点恢复模型（可选）：给流式结果补 。，？等标点"""
        import os
        if not self.punct_model_dir or not os.path.isdir(self.punct_model_dir):
            if self.punct_model_dir:
                logger.warning(f"标点模型目录不存在，字幕将无标点: {self.punct_model_dir}")
            return
        model_onnx = os.path.join(self.punct_model_dir, 'model.onnx')
        if not os.path.isfile(model_onnx):
            logger.warning(f"标点模型文件缺失: {model_onnx}")
            return
        pcfg = sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=model_onnx,
                num_threads=self.num_threads,
                provider=self.provider,
            ))
        self.punct = sherpa_onnx.OfflinePunctuation(pcfg)
        logger.info(f"标点恢复模型加载完成: {self.punct_model_dir}")

    # ------------------------------------------------------------------ 服务生命周期

    def start_transcription(self, audio_queue: queue.Queue, text_queue: queue.Queue,
                            display_queue: queue.Queue = None):
        """开始转写服务（接口与 WhisperTranscriber 一致，display_queue 为可选扩展）。

        display_queue：原文直通显示通道（main.py 传入 translation_queue）。
        每个分段一旦稳定即推送 {'type': 'seg_original', ...} 事件，显示端立即
        追加原文，不必等翻译；译文随后由翻译线程以 seg_translation 事件追加。
        """
        if self.running:
            logger.warning("转写服务已在运行")
            return
        if self.recognizer is None:
            self.load_model()
        self._display_queue = display_queue

        self._stream = self.recognizer.create_stream()
        self._stream_started = False
        self._last_text = ""
        self._reset_early_emit_state()
        self.running = True
        self.transcribe_thread = threading.Thread(
            target=self._transcribe_loop,
            args=(audio_queue, text_queue),
            daemon=True
        )
        self.transcribe_thread.start()
        logger.info(f"流式转写服务已启动 (decoding={self.decoding_method}, "
                    f"endpoint rule1={self.rule1_min_trailing_silence}s, "
                    f"断句提前出字幕={'开' if self.early_emit_enabled and self.punct is not None else '关'}, "
                    f"VAD={'开' if self.vad.available else '关'})")

    def stop_transcription(self):
        """停止转写服务"""
        self.running = False
        if self.transcribe_thread:
            self.transcribe_thread.join(timeout=3)
        logger.info("流式转写服务已停止")

    # ------------------------------------------------------------------ 主循环

    def _transcribe_loop(self, audio_queue: queue.Queue, text_queue: queue.Queue):
        while self.running:
            try:
                audio_item = audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"转写循环异常: {e}")
                continue

            try:
                self._handle_chunk(audio_item, text_queue)
            except Exception as e:
                logger.error(f"处理音频块失败: {e}")
                self._reset_stream()

    def _handle_chunk(self, audio_item, text_queue: queue.Queue):
        if isinstance(audio_item, dict):
            audio_data = audio_item['data']
            timestamp = audio_item.get('timestamp', time.time())
        else:
            audio_data = audio_item
            timestamp = time.time()

        audio_np = self._convert_audio_data(audio_data)
        if audio_np is None or len(audio_np) == 0:
            return

        peak = float(np.max(np.abs(audio_np * 32768.0)))
        speech = peak > self.volume_threshold
        if speech and self.vad is not None and self.vad.available:
            # 音量达标后由 VAD 二次确认：非语音（噪声/呼吸/背景音乐）置零喂入
            speech = self.vad.is_speech(audio_np)
        if speech:
            self._stream_started = True
        else:
            # 静音段全长度送入流——端点检测依赖真实静音时长判定句尾
            audio_np = np.zeros(len(audio_np), dtype=np.float32)

        t0 = time.time()
        self._stream.accept_waveform(16000, audio_np)
        while self.recognizer.is_ready(self._stream):
            self.recognizer.decode_stream(self._stream)

        partial = self._current_result()
        decode_ms = (time.time() - t0) * 1000
        if partial and self._stream_started:
            logger.debug(f"流式部分结果 ({decode_ms:.0f}ms): {partial}")

        # 断句符号稳定 → 提前出字幕（说话不停顿也按标点切句，不等整句说完）
        if partial and self._stream_started and self.early_emit_enabled:
            try:
                self._maybe_early_emit(partial, timestamp, text_queue)
            except Exception as e:
                logger.warning(f"提前出字幕检测失败: {e}")

        # 部分结果实时上屏（ghost text）：未稳定文本随解码即时显示，比等
        # stable 秒的提前出字幕更快一步；稳定后由 seg_original 转正替换
        if self.partial_display and self._stream_started and self._display_queue is not None:
            self._push_partial_event(partial[self._committed_len:])

        # 端点触发 → 产出该句剩余部分并复位流（已提前输出的前缀不再重复）
        if self.recognizer.is_endpoint(self._stream):
            self._flush_endpoint(partial, timestamp, text_queue)

    def _current_result(self) -> str:
        try:
            res = self.recognizer.get_result_all(self._stream)
            return res.text
        except AttributeError:
            return self.recognizer.get_result(self._stream)

    def _flush_endpoint(self, partial: str, timestamp: float, text_queue: queue.Queue):
        """端点触发收尾：输出该句剩余部分（sentence_end 标记句末）并复位流。

        - 剩余部分非空 → 正常输出（显示端追加后换句）
        - 剩余为空但本轮已有提前输出的分段 → 补一个句末标记事件，
          让显示端把"以逗号收尾"的行标记为已完结，下一句到来时清屏
        """
        tail = partial[self._committed_len:] if self._committed_len else partial
        if tail.strip():
            self._emit(tail.strip(), timestamp, text_queue, sentence_end=True)
        elif self._committed_len:
            self._push_original_event("", sentence_end=True)
        self._reset_stream()

    def _reset_stream(self):
        """复位识别流：reset 保留解码器状态清理，等价于开启新语句"""
        self._stream_started = False
        self._reset_early_emit_state()
        if self.recognizer is None:
            return  # 模型未加载（如单元测试）也要保证状态被复位
        try:
            self.recognizer.reset(self._stream)
        except AttributeError:
            self._stream = self.recognizer.create_stream()

    def _reset_early_emit_state(self):
        """复位提前出字幕状态（新语句从零开始累计）"""
        self._committed_len = 0
        self._candidate = ""
        self._pending_punct_key = ""
        self._pending_punctuated = ""
        self._last_punct_ts = 0.0
        self._last_ghost = ""

    def _maybe_early_emit(self, partial: str, timestamp: float, text_queue: queue.Queue):
        """断句符号稳定检测 → 提前出字幕（按小句逐个提交）。

        流式识别过程中，标点模型周期性作用于尚未输出的原文片段；取**第一个**
        未提交的断句符号（，。？！；等）前的内容作为候选句——这样后续语音继续
        时标点模型补充的新符号不会改变当前候选，小句各自独立计时，说话不停顿
        也能逐小句输出。候选在 early_emit_stable_sec 内未被修正即认为相对稳定，
        直接输出，不再等整句说完的静音端点。已输出部分记录在 _committed_len，
        端点触发时只输出剩余部分，避免重复字幕。
        """
        if self.punct is None or not partial:
            return
        pending_raw = partial[self._committed_len:]
        if not pending_raw:
            return

        # 原文有变化才重跑标点恢复；再按"时间间隔/新增字数"节流——0.15s 块节奏
        # 下多数重跑只新增 0~1 字，逐块全量重跑 CPU 划不来（见 PUNCT_* 常量说明）
        if pending_raw != self._pending_punct_key:
            due = (time.time() - self._last_punct_ts >= PUNCT_MIN_INTERVAL_SEC
                   or len(pending_raw) >= len(self._pending_punct_key) + PUNCT_MIN_NEW_CHARS)
            if due:
                try:
                    self._pending_punctuated = self.punct.add_punctuation(pending_raw)
                    self._pending_punct_key = pending_raw
                    self._last_punct_ts = time.time()
                except Exception as e:
                    # 失败不记 key/时刻：下一块原文未变也会尽快重试，且 ghost 不会复用失败前的旧结果
                    self._pending_punct_key = ""
                    self._pending_punctuated = ""
                    logger.warning(f"标点恢复失败（本轮跳过提前出字幕）: {e}")

        punctuated = self._pending_punctuated
        first_idx = -1
        for i, ch in enumerate(punctuated):
            if ch in self.break_puncts:
                first_idx = i
                break
        if first_idx < 0:
            self._candidate = ""  # 修正后断句符号消失，候选作废
            return
        candidate = punctuated[:first_idx + 1]

        if candidate != self._candidate:
            # 新候选（或候选被修正）：重新计时
            self._candidate = candidate
            self._candidate_since = time.time()
            return

        if time.time() - self._candidate_since < self.early_emit_stable_sec:
            return  # 稳定时长不够，继续等（期间若被修正会在上面重新计时）

        # 校验候选与原文逐字一致（忽略空白/大小写/标点差异），防止标点模型
        # 改动文字或大小写导致与原始识别文本错位
        cand_compact = self._compact_text(candidate)
        if not cand_compact:
            return
        consumed = 0   # 候选对应的原文片段长度（用于推进已提交偏移）
        pos = 0
        for ch in pending_raw:
            if pos >= len(cand_compact):
                break
            if not ch.isalnum():
                consumed += 1  # 跳过原文中的空白/标点
                continue
            if ch.lower() != cand_compact[pos]:
                return  # 文字被修正：等下一轮标点恢复后重新验证
            pos += 1
            consumed += 1
        if pos < len(cand_compact):
            return

        sentence_end = candidate[-1] in self.final_puncts
        self._emit(candidate, timestamp, text_queue,
                   punctuated_already=True, sentence_end=sentence_end)
        self._committed_len += consumed
        self._candidate = ""
        self._pending_punct_key = ""
        self._pending_punctuated = ""
        logger.debug(f"断句符号已稳定，提前输出: {candidate}")

    @staticmethod
    def _compact_text(text: str) -> str:
        """可比对文本：仅保留字母/数字/汉字（小写化，忽略空白与标点）"""
        return ''.join(ch for ch in text if ch.isalnum()).lower()

    def _emit(self, text: str, timestamp: float, text_queue: queue.Queue,
              punctuated_already: bool = False, sentence_end: bool = False):
        if not text:
            return
        clean = sanitize_text(text)
        if self.punct is not None and not punctuated_already:
            try:
                clean = self.punct.add_punctuation(clean)
            except Exception as e:
                logger.warning(f"标点恢复失败（用原文）: {e}")
        if len(clean) > 1 and clean != self._last_text:
            self._last_text = clean
            logger.info(f"流式转写结果: {clean}")
            # 原文直通显示：分段稳定即上屏，不等翻译。推送失败时条目带
            # seg=False，翻译结果将携带原文兜底显示（保证原文不丢）
            seg_pushed = self._push_original_event(clean, sentence_end)
            item = {
                'text': clean,
                'timestamp': time.time(),
                'first_timestamp': timestamp,
                'seg': seg_pushed,          # True：显示端已直收原文，译文走追加通道
                'sentence_end': sentence_end,
            }
            try:
                text_queue.put(item, timeout=0.5)
            except queue.Full:
                # 实时字幕保新弃旧：挤掉最旧的待翻译结果，保住当前最新一条
                try:
                    text_queue.get_nowait()
                    text_queue.put(item, timeout=0.5)
                    logger.warning("文本队列已满，已丢弃最旧字幕以保住最新结果")
                except Exception:
                    logger.warning("文本队列已满，丢弃结果")

    def _push_original_event(self, text: str, sentence_end: bool) -> bool:
        """把刚稳定的原文分段直推显示端（不等翻译），返回是否推送成功。

        text 为空时只发句末标记（显示端据此换句，不追加内容）。
        """
        if self._display_queue is None:
            return False
        event = {
            'type': 'seg_original',
            'text': text,
            'sentence_end': sentence_end,
            'timestamp': time.time(),
        }
        try:
            self._display_queue.put(event, timeout=0.2)
            return True
        except queue.Full:
            logger.warning("显示通道拥塞，本分段原文改由翻译结果携带兜底")
            return False

    def _push_partial_event(self, text: str):
        """把未稳定的部分结果推给显示端（seg_partial 事件，灰色临时显示）。

        - 内容未变不重推：按文本变化节流，每块最多一个事件
        - 标点恢复已覆盖当前文本时复用其结果（key 匹配意味着该次标点成功），
          ghost 与稳定后的观感一致
        - 队列拥塞直接丢弃：ghost 属临时显示，绝不挤占正式字幕通道
        """
        if text == self._last_ghost:
            return
        self._last_ghost = text
        if self.punct is not None and self._pending_punct_key == text:
            text = self._pending_punctuated or text
        event = {'type': 'seg_partial', 'text': text, 'timestamp': time.time()}
        try:
            self._display_queue.put(event, timeout=0.05)
        except queue.Full:
            pass

    def _convert_audio_data(self, audio_data: bytes) -> Optional[np.ndarray]:
        try:
            return np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as e:
            logger.error(f"音频数据转换失败: {e}")
            return None

    def transcribe_sync(self, audio_data: bytes) -> str:
        """同步转写方法（用于测试）：一次性喂入并取结果"""
        if self.recognizer is None:
            self.load_model()
        audio_np = self._convert_audio_data(audio_data)
        if audio_np is None or len(audio_np) == 0:
            return ""
        stream = self.recognizer.create_stream()
        # 分 0.5s 块喂入，模拟真实流式
        hop = 8000
        for off in range(0, len(audio_np), hop):
            stream.accept_waveform(16000, audio_np[off:off + hop])
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
        tail = np.zeros(16000, dtype=np.float32)  # 1s 静音触发端点
        stream.accept_waveform(16000, tail)
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)
        if self.recognizer.is_endpoint(stream):
            return self.recognizer.get_result(stream).strip()
        return self.recognizer.get_result(stream).strip()
