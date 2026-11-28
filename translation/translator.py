import torch
import threading
import queue
import time
import json
import os
import subprocess
import urllib.request
from typing import Dict, List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from loguru import logger

# 句末符号：流式译文按句提交的边界（\n 兼容批量输入按行合并后的输出分隔）
SENTENCE_END_CHARS = '。！？!?；;\n'

# 流式部分文本的最小推送间隔（秒）：生成逐 token 推进，不节流会刷爆显示队列
PARTIAL_MIN_INTERVAL_SEC = 0.1


class _SentenceCommitter:
    """文本增量 → 句子提交与部分文本节流的共享逻辑。

    缓冲区出现句末符号即提交该句；end() 提交剩余未完成文本兜底（无句末
    符号的输出整段一次提交，语义退化为整批一次事件）。回调异常一律吞掉
    并告警——流式上屏失败绝不能影响翻译主流程。
    token 版（transformers generate）与文本版（llama.cpp SSE）共用。
    """

    def __init__(self, on_partial, on_sentence,
                 partial_interval: float = PARTIAL_MIN_INTERVAL_SEC):
        self._on_partial = on_partial
        self._on_sentence = on_sentence
        self._partial_interval = partial_interval
        self._buffer = ""  # 尚未提交（未遇句末符号）的文本
        self._last_partial_ts = 0.0

    def put_text(self, delta: str) -> None:
        """追加一段文本增量，随即可能有句子被提交/部分文本被推送"""
        if not delta:
            return
        self._buffer += delta
        self._commit_completed()
        self._push_partial()

    def end(self) -> None:
        """生成结束：提交缓冲区剩余文本，清除部分显示"""
        try:
            rest = self._buffer.strip()
            self._buffer = ""
            if rest:
                self._on_sentence(rest)
            self._on_partial("")
        except Exception as e:
            logger.warning(f"流式解码收尾失败（忽略）: {e}")

    def _commit_completed(self) -> None:
        """提交缓冲区内所有已完成的句子（按最早出现的句末符号切分）"""
        while True:
            idx = -1
            for ch in SENTENCE_END_CHARS:
                pos = self._buffer.find(ch)
                if pos >= 0 and (idx < 0 or pos < idx):
                    idx = pos
            if idx < 0:
                break
            sentence = self._buffer[:idx + 1].strip()
            self._buffer = self._buffer[idx + 1:]
            if sentence:
                self._on_sentence(sentence)

    def _push_partial(self) -> None:
        now = time.time()
        if (self._buffer.strip()
                and now - self._last_partial_ts >= self._partial_interval):
            self._last_partial_ts = now
            self._on_partial(self._buffer.strip())


class _SentenceStreamer(_SentenceCommitter):
    """generate 逐 token 增量解码版：HF generate() 在解码循环内每步调用
    put(新 token)，结束时调用 end()。每步全量重解码并与上次结果差分（token
    级增量解码在多字节合并时可能回改先前字符），差分出的文本增量交给基类。
    """

    def __init__(self, tokenizer, on_partial, on_sentence,
                 partial_interval: float = PARTIAL_MIN_INTERVAL_SEC,
                 prompt_len: int = 0):
        super().__init__(on_partial, on_sentence, partial_interval)
        self._tokenizer = tokenizer
        self._prompt_len = int(prompt_len)
        self._prompt_checked = False
        self._ids: List[int] = []
        self._last_text = ""

    def put(self, value) -> None:
        try:
            row = value[0] if value.ndim > 1 else value
            if not self._prompt_checked:
                # HF generate() 的首次 put 携带完整输入 prompt（transformers 5.x
                # utils.py: streamer.put(input_ids)），按 token 数比对确认后跳过，
                # 否则提示词会被逐句当译文提交（真机已复现）
                self._prompt_checked = True
                if self._prompt_len and len(row) == self._prompt_len:
                    return
            self._ids.extend(int(t) for t in row.tolist())
            text = self._tokenizer.decode(self._ids, skip_special_tokens=True)
            delta = (text[len(self._last_text):]
                     if text.startswith(self._last_text) else text)
            self._last_text = text
            self.put_text(delta)
        except Exception as e:
            logger.warning(f"流式解码步骤失败（忽略）: {e}")


class _TranslationEmitter:
    """流式译文事件发射器（仅 seg 分段模式使用，挂到 translation_queue 上）。

    - on_partial：句内部分文本 → seg_translation_partial（灰色先行显示）。
      put_nowait 不阻塞生成线程，队列满直接丢弃——部分文本只是体验优化
    - on_sentence：句子完成 → seg_translation，与既有追加语义一致；put 带
      超时，失败置 lost 供调用方整批兜底（事件绝不能丢）
    current_lang 由 translate_text 循环切换（每个目标语言一次 generate）。
    """

    def __init__(self, display_queue: queue.Queue, post_process=None,
                 first_timestamp=None,
                 partial_interval: float = PARTIAL_MIN_INTERVAL_SEC):
        self.queue = display_queue
        self.post_process = post_process or (lambda text, lang: text)
        self.first_timestamp = first_timestamp
        self.partial_interval = partial_interval
        self.current_lang = None
        self.committed = 0   # 已逐句上屏的句子数
        self.lost = False    # 句子事件投递失败（调用方需整批兜底）

    def on_partial(self, text: str) -> None:
        if not self.current_lang or not text:
            return
        event = {'type': 'seg_translation_partial',
                 'translations': {self.current_lang: text},
                 'timestamp': time.time()}
        try:
            self.queue.put_nowait(event)
        except queue.Full:
            pass  # 部分文本可丢

    def on_sentence(self, text: str) -> None:
        if not self.current_lang or not text:
            return
        text = self.post_process(text, self.current_lang)
        if not text:
            return
        event = {'type': 'seg_translation',
                 'translations': {self.current_lang: text},
                 'timestamp': time.time()}
        if self.first_timestamp is not None:
            event['first_timestamp'] = self.first_timestamp
        try:
            self.queue.put(event, timeout=0.1)
            self.committed += 1
        except queue.Full:
            self.lost = True
            logger.warning("显示队列已满，流式句子投递失败")


class _LlamaCppServer:
    """llama-server 子进程管理：拉起 GGUF 量化翻译模型、等健康检查、停止。

    复用语义：start() 前若配置端口已有健康服务（如用户手动起的），直接复用
    且 stop() 不杀它（_owns_server=False）。GPU 显存占用约 4.6GB（Q4_K_M
    7B + KV cache），对比 transformers fp16 ~14.8GB。
    """

    HEALTH_TIMEOUT_SEC = 120  # 冷启动加载 4.4GB 权重 + 显存分配可能要几十秒

    def __init__(self, server_exe: str, model_path: str, host: str, port: int,
                 ctx_size: int = 8192, ngl: int = 99, extra_args: List[str] = None):
        self.server_exe = server_exe
        self.model_path = model_path
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.ngl = ngl
        self.extra_args = extra_args or []
        self.process: Optional[subprocess.Popen] = None
        self.owns_server = False

    def health(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(
                    f"http://{self.host}:{self.port}/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def start(self) -> None:
        if self.health():
            logger.info(f"llama-server 已在 {self.host}:{self.port} 运行，直接复用")
            return
        # 相对路径（config 相对 cwd/exe 目录）解析为绝对路径：Windows CreateProcess
        # 对带 / 的相对路径报 WinError 2，且校验存在给出可读错误
        exe = os.path.abspath(self.server_exe)
        model = os.path.abspath(self.model_path)
        if not os.path.isfile(exe):
            raise RuntimeError(f"llama-server 不存在: {exe}（检查 translation.llama_cpp.server）")
        if not os.path.isfile(model):
            raise RuntimeError(f"GGUF 模型不存在: {model}（检查 translation.llama_cpp.model）")
        cmd = [exe,
               '-m', model,
               '--host', self.host, '--port', str(self.port),
               '--ctx-size', str(self.ctx_size),
               '-ngl', str(self.ngl),
               '--jinja'] + self.extra_args
        logger.info(f"启动 llama-server: {' '.join(cmd)}")
        try:
            # CREATE_NO_WINDOW：打包为 GUI 程序时不闪控制台窗口
            self.process = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except Exception as e:
            raise RuntimeError(f"启动 llama-server 失败: {e}")
        self.owns_server = True
        deadline = time.time() + self.HEALTH_TIMEOUT_SEC
        while time.time() < deadline:
            if self.health():
                logger.info(f"llama-server 就绪 ({self.host}:{self.port})")
                return
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server 进程退出（code={self.process.returncode}），"
                                   f"检查模型路径/GPU 驱动")
            time.sleep(0.5)
        self.stop()
        raise RuntimeError("llama-server 健康检查超时")

    def stop(self) -> None:
        if not self.owns_server or self.process is None:
            return
        try:
            self.process.terminate()
            self.process.wait(timeout=5)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass
        self.process = None
        logger.info("llama-server 已停止")


class TencentTranslator:
    """腾讯HY-MT1.5翻译器"""
    
    def __init__(self, config: dict):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.device = config['translation']['device_map']
        self.target_languages = config['translation']['target_languages']
        self.running = False
        self.translate_thread: Optional[threading.Thread] = None

        # 批量合并翻译：翻译一条小句约 2s（生成耗时），说话节奏快于翻译时
        # 会在 text_queue 积压，译文越落越后。把队列里已积压的小句合并成
        # 一批、一次生成完成整批翻译（合并调用摊薄固定开销，输出吞吐不变）
        tcfg = config['translation']
        self.max_new_tokens = int(tcfg.get('max_new_tokens', 100))
        self.batch_max_items = int(tcfg.get('batch_max_items', 6))
        self.batch_max_new_tokens = int(tcfg.get('batch_max_new_tokens', 512))
        # 流式译文上屏：句子生成完成即推送显示事件，不等整批生成结束
        self.streaming_display = bool(tcfg.get('streaming_display', True))
        # 翻译后端：llama-cpp = GGUF 量化模型（llama-server 子进程，Q4_K_M 约
        # 0.1s/句、显存 ~4.6GB）；transformers = HF fp16（约 1.9s/句、~14.8GB）
        self.backend = str(tcfg.get('backend', 'transformers')).lower()
        lcfg = tcfg.get('llama_cpp', {}) or {}
        self.llama_server_exe = str(lcfg.get('server', ''))
        self.llama_model = str(lcfg.get('model', ''))
        self.llama_host = str(lcfg.get('host', '127.0.0.1'))
        self.llama_port = int(lcfg.get('port', 8123))
        self.llama_ctx_size = int(lcfg.get('ctx_size', 8192))
        self.llama_ngl = int(lcfg.get('ngl', 99))
        self.llama_server: Optional[_LlamaCppServer] = None
        
        # 语言映射表
        self.language_names = {
            'zh': '中文',
            'en': '英语',
            'ja': '日语',
            'ko': '韩语',
            'fr': '法语',
            'es': '西班牙语',
            'de': '德语',
            'ru': '俄语',
            'it': '意大利语',
            'pt': '葡萄牙语',
            'ar': '阿拉伯语'
        }
    
    def load_model(self):
        """加载翻译模型（llama-cpp 后端拉起 llama-server；transformers 后端加载 HF 权重）"""
        if self.backend == 'llama-cpp':
            return self._load_llama_cpp()
        try:
            model_name = self.config['translation']['model_name']
            quantization = self.config['translation']['quantization']
            
            logger.info(f"正在加载翻译模型: {model_name}")
            logger.info(f"量化设置: {quantization}")
            
            # 准备模型加载参数
            model_kwargs = {
                'torch_dtype': torch.float16,
                'device_map': self.device,
                'trust_remote_code': True
            }
            
            # 应用量化设置 - 使用兼容的方法
            if quantization == "4bit":
                try:
                    # 尝试使用bitsandbytes量化
                    from transformers import BitsAndBytesConfig
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    model_kwargs['quantization_config'] = quantization_config
                    logger.info("使用BitsAndBytes 4bit量化")
                except ImportError:
                    logger.warning("bitsandbytes未安装，使用float16精度")
                    model_kwargs['torch_dtype'] = torch.float16
            elif quantization == "8bit":
                try:
                    from transformers import BitsAndBytesConfig
                    quantization_config = BitsAndBytesConfig(
                        load_in_8bit=True,
                        bnb_8bit_compute_dtype=torch.float16
                    )
                    model_kwargs['quantization_config'] = quantization_config
                    logger.info("使用BitsAndBytes 8bit量化")
                except ImportError:
                    logger.warning("bitsandbytes未安装，使用float16精度")
                    model_kwargs['torch_dtype'] = torch.float16
            
            # 加载分词器（本地缓存优先：联网探测 huggingface.co 可能卡住数十秒到数分钟）
            t_tok = time.time()
            logger.info("正在加载分词器（本地缓存优先）...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except Exception:
                logger.warning("分词器本地缓存未命中，尝试联网获取...")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True
                )
            logger.info(f"分词器加载完成，耗时 {time.time() - t_tok:.1f}s")
            
            # 特殊处理腾讯模型可能需要的额外参数
            if "HY-MT" in model_name:
                if quantization in ("4bit", "8bit"):
                    # 显式配置了量化：尊重配置（8bit 约 7.5GB，显存紧张时避免溢出到共享内存变慢 10 倍）
                    logger.info(f"HY-MT 使用 {quantization} 量化加载")
                else:
                    model_kwargs.pop('quantization_config', None)
                    model_kwargs['torch_dtype'] = torch.float16
                    logger.info("针对腾讯HY模型使用特殊加载配置")
            
            t_model = time.time()
            logger.info("正在加载模型权重（fp16 约 15GB，需 30 秒到数分钟，取决于磁盘速度；期间无输出属正常）...")
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    local_files_only=True,
                    **model_kwargs
                )
            except Exception:
                logger.warning("模型权重本地缓存未命中，尝试联网获取...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **model_kwargs
                )
            logger.info(f"翻译模型加载完成，耗时 {time.time() - t_model:.1f}s")

            # 预热：首条字幕不应背上生成内核的冷启动开销
            try:
                t0 = time.time()
                self.translate_text("你好。", ['en'])
                logger.info(f"翻译模型预热完成，耗时 {time.time() - t0:.1f}s")
            except Exception as e:
                logger.warning(f"翻译预热失败（不影响运行）: {e}")
            
        except Exception as e:
            # 打印完整 traceback 与 transformers 实际加载位置：
            # PyInstaller 打包后 transformers 懒加载注册表的失败会把底层异常
            # 包装成一条误导性消息（"Could not import module ..."），必须看全栈
            import traceback
            import transformers as _tf
            logger.error(f"翻译模型加载失败: {e}")
            logger.error(f"transformers 加载自: {getattr(_tf, '__file__', '?')}")
            logger.error(f"完整 traceback:\n{traceback.format_exc()}")
            raise

    def _load_llama_cpp(self):
        """llama-cpp 后端：启动/复用 llama-server 并预热（幂等：已就绪则直接返回）"""
        if self.llama_server is not None:
            return  # 已加载（重复 load_model 调用，见 start_translation 的守卫说明）
        if not self.llama_server_exe or not self.llama_model:
            logger.warning("llama_cpp.server/model 未配置，回退 transformers 后端")
            self.backend = 'transformers'
            return self.load_model()
        t0 = time.time()
        self.llama_server = _LlamaCppServer(
            self.llama_server_exe, self.llama_model, self.llama_host,
            self.llama_port, self.llama_ctx_size, self.llama_ngl)
        self.llama_server.start()
        # 预热：首条字幕不应背上服务端首次编译/加载开销
        try:
            t1 = time.time()
            self.translate_text("你好。", ['en'])
            logger.info(f"翻译模型预热完成，耗时 {time.time() - t1:.1f}s")
        except Exception as e:
            logger.warning(f"翻译预热失败（不影响运行）: {e}")
        logger.info(f"llama-cpp 翻译后端就绪（GGUF: {self.llama_model}），"
                    f"耗时 {time.time() - t0:.1f}s")
    
    def start_translation(self, text_queue: queue.Queue, translation_queue: queue.Queue):
        """开始翻译服务"""
        if self.running:
            logger.warning("翻译服务已在运行")
            return

        # llama-cpp 后端 self.model 恒为 None，须按 llama_server 判断，否则二次
        # load_model 会用复用实例（不持有进程）覆盖持有者，退出时进程成孤儿
        if self.model is None and self.llama_server is None:
            self.load_model()
            
        self.running = True
        self.translate_thread = threading.Thread(
            target=self._translate_loop,
            args=(text_queue, translation_queue),
            daemon=True
        )
        self.translate_thread.start()
        logger.info("翻译服务已启动")
    
    def stop_translation(self):
        """停止翻译服务"""
        self.running = False
        if self.translate_thread:
            self.translate_thread.join(timeout=2)
        if self.llama_server is not None:
            self.llama_server.stop()  # 复用的外部实例不会被杀（owns_server=False）
            self.llama_server = None
        logger.info("翻译服务已停止")
    
    def _translate_loop(self, text_queue: queue.Queue, translation_queue: queue.Queue):
        """翻译主循环：单条取出 + 积压合并成批翻译"""
        while self.running:
            try:
                # 获取待翻译文本（兼容纯文本与带元数据的 dict 两种格式）
                item = text_queue.get(timeout=1.0)
                if not item:
                    continue
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"取待翻译文本失败: {e}")
                continue

            try:
                batch = self._collect_batch(item, text_queue)
                self._translate_batch(batch, translation_queue)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"翻译过程中发生错误: {e}")
                continue

    def _collect_batch(self, first: object, text_queue: queue.Queue) -> List[object]:
        """取出首批 + 队列中已积压的小句，合并为一批（上限 batch_max_items）。

        无积压时立即返回单条（不额外等待、不增加延迟）；有积压时一次
        get_nowait 循环全部取出，整批一次生成完成翻译。超出上限的部分
        留在队列里下一轮继续（配合转写端"保新弃旧"，积压有硬上限）。
        """
        batch = [first]
        while len(batch) < self.batch_max_items:
            try:
                nxt = text_queue.get_nowait()
            except queue.Empty:
                break
            if nxt:
                batch.append(nxt)
        if len(batch) > 1:
            logger.info(f"翻译积压合并: {len(batch)} 条小句一次生成")
        return batch

    def _translate_batch(self, batch: List[object], translation_queue: queue.Queue):
        """翻译一批小句：合并文本单次生成（每个目标语言一次调用），
        构造一条合并结果事件；分段模式下显示端把整批译文一次追加进缓冲区"""
        texts = []
        seg_flags = []
        first_tss = []
        for it in batch:
            if isinstance(it, dict):
                texts.append(str(it.get('text') or ''))
                seg_flags.append(bool(it.get('seg')))
                ts = it.get('first_timestamp')
                if ts is not None:
                    first_tss.append(ts)
            else:
                texts.append(str(it))
                seg_flags.append(False)
        texts = [t for t in texts if t.strip()]
        if not texts:
            return

        merged_text = '\n'.join(texts)
        # 分段模式（seg=True）：原文已由转写端直推显示端上屏，这里只发译文
        # 事件，显示端把整批译文追加进译文缓冲区；整句模式沿用合并格式
        seg_mode = any(seg_flags)
        # 输出上限随批内条数放大（每条约需 max_new_tokens 的生成预算），
        # 封顶 batch_max_new_tokens 防止单批生成过长拖慢整体节奏
        max_new = min(self.max_new_tokens * len(texts), self.batch_max_new_tokens)

        # 流式译文上屏：句子生成完成立即推送 seg_translation 事件（感知延迟
        # 从整批生成结束提前到首句完成时刻）；失败（lost）时下方整批兜底
        emitter = None
        if seg_mode and self.streaming_display:
            emitter = _TranslationEmitter(
                translation_queue,
                post_process=self._post_process_translation,
                first_timestamp=min(first_tss) if first_tss else None)

        if emitter is not None:
            translations = self.translate_text(merged_text, self.target_languages,
                                               max_new_tokens=max_new,
                                               display_emitter=emitter)
        else:
            translations = self.translate_text(merged_text, self.target_languages,
                                               max_new_tokens=max_new)

        if emitter is not None and emitter.committed and not emitter.lost:
            logger.info(f"翻译流式上屏 ({len(texts)} 条合并 {emitter.committed} 句): "
                        f"{merged_text[:40]}{'…' if len(merged_text) > 40 else ''}")
            return

        if emitter is not None and emitter.committed and emitter.lost:
            # 部分句子已上屏、后续句子投递失败：整批兜底携带全量译文，会把已
            # 上屏的句子再显示一遍（译文重复）。实时字幕宁可丢一句也不重复，
            # 跳过兜底（与转写端"保新弃旧"同一取舍）
            logger.warning(f"流式上屏部分失败（已上屏 {emitter.committed} 句，"
                           "后续投递丢队），跳过整批兜底避免译文重复")
            return

        if seg_mode:
            translation_result = {
                'type': 'seg_translation',
                'translations': translations,
                'original': merged_text,
                'timestamp': self._get_current_timestamp()
            }
        else:
            translation_result = {
                'original': merged_text,
                'translations': translations,
                'timestamp': self._get_current_timestamp()
            }
        if first_tss:
            translation_result['first_timestamp'] = min(first_tss)

        logger.info(f"翻译完成 ({len(texts)} 条合并): "
                    f"{merged_text[:40]}{'…' if len(merged_text) > 40 else ''} "
                    f"-> {list(translations.values())}")

        # 放入翻译结果队列
        try:
            translation_queue.put(translation_result, timeout=0.1)
        except queue.Full:
            logger.warning("翻译队列已满，丢弃结果")

    def translate_text(self, text: str, target_languages: List[str],
                       max_new_tokens: int = None,
                       display_emitter: '_TranslationEmitter' = None) -> Dict[str, str]:
        """翻译文本到多种语言（max_new_tokens 为空时用配置默认值）。

        display_emitter：流式上屏发射器（seg 分段模式传入）；为空时只返回
        完整译文，不发中间事件。"""
        translations = {}

        for lang in target_languages:
            try:
                if display_emitter is not None:
                    display_emitter.current_lang = lang
                if self.backend == 'llama-cpp':
                    translated = self._translate_single_llama(
                        text, lang, max_new_tokens, display_emitter=display_emitter)
                else:
                    translated = self._translate_single(text, lang, max_new_tokens,
                                                        display_emitter=display_emitter)
                if translated:
                    translations[lang] = translated
            except Exception as e:
                logger.error(f"{lang}翻译失败: {e}")
                translations[lang] = ""

        return translations

    def _translate_single(self, text: str, target_lang: str,
                          max_new_tokens: int = None,
                          display_emitter: '_TranslationEmitter' = None) -> str:
        """翻译到单个语言（使用HY-MT官方提示词格式）"""
        try:
            # HY-MT官方格式：将下面的文本翻译成{目标语言}，不要额外解释。{原文}
            lang_name = self.language_names.get(target_lang, target_lang)
            prompt_text = f"将下面的文本翻译成{lang_name}，不要额外解释。{text}"

            messages = [{"role": "user", "content": prompt_text}]

            # return_dict=True 统一返回 BatchEncoding，跨版本行为一致（已实测验证）
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True
            ).to(self.model.device)

            # 流式上屏：句子完成即经 emitter 推送 seg_translation（后处理逐句
            # 做在 emitter 内），句内部分文本灰色先行显示
            streamer = None
            if display_emitter is not None:
                streamer = _SentenceStreamer(
                    self.tokenizer,
                    on_partial=display_emitter.on_partial,
                    on_sentence=display_emitter.on_sentence,
                    partial_interval=display_emitter.partial_interval,
                    prompt_len=int(inputs['input_ids'].shape[-1]))

            # 生成翻译（streamer 为 None 时与原行为完全一致）
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
            )

            # 只解码新生成的部分，避免提示词回显污染结果
            input_len = inputs['input_ids'].shape[-1]
            generated = outputs[0][input_len:]
            translated_text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

            if not translated_text:
                logger.warning(f"({target_lang}) 生成结果为空，原文: {text[:30]}")
                return ""

            # 简单后处理
            translated_text = self._post_process_translation(translated_text, target_lang)

            return translated_text

        except Exception as e:
            logger.error(f"单语种翻译失败 ({target_lang}): {e}")
            return ""

    def _translate_single_llama(self, text: str, target_lang: str,
                                max_new_tokens: int = None,
                                display_emitter: '_TranslationEmitter' = None) -> str:
        """llama-cpp 后端：OpenAI 兼容 HTTP 翻译（SSE 流式，句子完成即上屏）"""
        try:
            lang_name = self.language_names.get(target_lang, target_lang)
            prompt_text = f"将下面的文本翻译成{lang_name}，不要额外解释。{text}"
            payload = {
                'messages': [{'role': 'user', 'content': prompt_text}],
                'temperature': 0,
                'max_tokens': int(max_new_tokens or self.max_new_tokens),
                'stream': True,
            }
            streamer = None
            if display_emitter is not None:
                streamer = _SentenceCommitter(
                    on_partial=display_emitter.on_partial,
                    on_sentence=display_emitter.on_sentence,
                    partial_interval=display_emitter.partial_interval)

            body = json.dumps(payload).encode('utf-8')
            url = f"http://{self.llama_host}:{self.llama_port}/v1/chat/completions"
            req = urllib.request.Request(url, data=body,
                                         headers={'Content-Type': 'application/json'})
            parts: List[str] = []
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw in resp:
                    line = raw.decode('utf-8', errors='replace').strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk['choices'][0]['delta'].get('content') or ''
                    except (KeyError, IndexError, json.JSONDecodeError):
                        continue  # 心跳/usage 等非内容帧
                    parts.append(delta)
                    if streamer is not None:
                        streamer.put_text(delta)
            if streamer is not None:
                streamer.end()

            translated_text = ''.join(parts).strip()
            if not translated_text:
                logger.warning(f"({target_lang}) llama-cpp 生成结果为空，原文: {text[:30]}")
                return ""
            return self._post_process_translation(translated_text, target_lang)

        except Exception as e:
            logger.error(f"单语种翻译失败 ({target_lang}): {e}")
            return ""
    
    def _post_process_translation(self, text: str, lang: str) -> str:
        """翻译结果后处理"""
        # 移除可能的重复内容
        if '|' in text:
            text = text.split('|')[0].strip()
        
        # 移除开头的标点符号
        import re
        text = re.sub(r'^[^\w\u4e00-\u9fff]+', '', text)
        
        # 限制长度
        max_length = 100
        if len(text) > max_length:
            text = text[:max_length] + "..."
            
        return text.strip()
    
    def _get_current_timestamp(self) -> float:
        """获取当前时间戳"""
        import time
        return time.time()
    
    def translate_sync(self, text: str, target_lang: str = "en") -> str:
        """同步翻译方法（用于测试）"""
        if self.backend == 'llama-cpp':
            if self.llama_server is None:
                self.load_model()
            return self._translate_single_llama(text, target_lang)
        if self.model is None:
            self.load_model()
        return self._translate_single(text, target_lang)