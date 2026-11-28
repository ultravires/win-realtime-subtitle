import html
import queue
import sys
from typing import Optional

from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QMenu
from PyQt6.QtCore import Qt, QTimer
from loguru import logger

# 单区域最大显示字符数：超长文本保留末尾（最新的内容），避免浮窗无限增高
MAX_TEXT_LEN = 300

# 未稳定部分结果（ghost text）的显示色：灰色，与已稳定的原文区分
PENDING_COLOR = "#9e9e9e"

# 浮窗布局参数（px）
PAD_X = 24      # 左右内边距
PAD_Y = 14      # 上下内边距
LABEL_GAP = 6   # 原文与译文间距


class SubtitleWindow(QWidget):
    """字幕浮窗：上半部分显示识别原文，下半部分显示翻译文本。

    - 无边框、置顶、半透明圆角背景，默认停靠屏幕底部居中，可按住左键拖动
    - 分段追加式：流式模式下小句一旦稳定，原文立即追加到当前行（不等翻译），
      译文就绪后逐条追加到译文缓冲区；句末标记后，下一句到来时清屏换行
    - 整句路径（合并格式，如 faster-whisper 后端）：维持"新句替换旧句"
    - 跨线程数据经 subtitle_queue 由 Qt 定时器在主线程消费，控件只在 Qt 线程更新
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.subtitle_queue = queue.Queue()
        self._current_text = ""   # 当前展示内容标记（供 get_active_count 使用）
        self._drag_offset = None  # 拖动时的鼠标偏移
        self._user_moved = False  # 用户拖动后不再自动回到底部居中
        self._width = 0
        self._y_offset = 100
        # 分段追加缓冲区：当前句的原文小句 / 译文小句（翻译缓冲区）
        self._orig_parts: list = []
        self._trans_parts: list = []
        self._sentence_ended = False  # 上一分段是否句末；下一分段到来时清屏换句
        self._pending_text = ""  # 未稳定的部分结果（seg_partial，灰色临时显示）
        # 流式翻译的未完成句（seg_translation_partial，灰色先行显示，句完成转正）
        self._trans_partial_text = ""
        # 右键菜单回调（由 SubtitleManager 注入）：设置对话框 / 退出请求
        self._settings_opener = None
        self._quit_requester = None
        self.init_ui()
        self.setup_timer()

    def init_ui(self):
        """初始化UI"""
        cfg = self.config.get('subtitle', {}) or {}
        screen = QApplication.primaryScreen().availableGeometry()

        # 窗口属性：无边框 + 置顶 + 工具窗口（不进任务栏）+ 不抢键盘焦点
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("实时字幕")

        alpha = max(0, min(int(float(cfg.get('background_alpha', 0.55)) * 255), 255))
        self._width = max(420, min(int(screen.width() * float(cfg.get('width_ratio', 0.6))),
                                   screen.width()))
        self._y_offset = max(0, int(cfg.get('y_offset', 100)))

        # 半透明圆角背景画在窗口自身上（objectName 选择器限定，不影响子控件）
        self.setObjectName("subtitleRoot")
        self.setStyleSheet(f"""
            #subtitleRoot {{
                background-color: rgba(0, 0, 0, {alpha});
                border-radius: 14px;
            }}
            QLabel {{
                background: transparent;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(PAD_X, PAD_Y, PAD_X, PAD_Y)
        layout.setSpacing(LABEL_GAP)

        # 上半部分：识别原文
        self.original_label = QLabel("等待语音输入…")
        self.original_label.setWordWrap(True)
        self.original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 富文本格式：ghost text 用灰色 span 标记区分未稳定部分（内容已 HTML 转义）
        self.original_label.setTextFormat(Qt.TextFormat.RichText)
        self.original_label.setStyleSheet(
            f'color: {cfg.get("original_color", "white")};'
            'font-family: "Microsoft YaHei", "微软雅黑", Arial, sans-serif;'
            f'font-size: {int(cfg.get("original_font_size", 22))}px;'
            'font-weight: bold;'
        )

        # 下半部分：翻译文本
        self.translation_label = QLabel("")
        self.translation_label.setWordWrap(True)
        self.translation_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 富文本格式：流式部分译文用灰色 span 标记区分未完成句（内容已 HTML 转义）
        self.translation_label.setTextFormat(Qt.TextFormat.RichText)
        self.translation_label.setStyleSheet(
            f'color: {cfg.get("translation_color", "#ffd966")};'
            'font-family: "Microsoft YaHei", "微软雅黑", Arial, sans-serif;'
            f'font-size: {int(cfg.get("translation_font_size", 18))}px;'
        )

        layout.addWidget(self.original_label)
        layout.addWidget(self.translation_label)

        self._update_geometry()
        logger.info("字幕浮窗初始化完成")

    def setup_timer(self):
        """设置定时器：100ms 排空一次字幕队列"""
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_subtitle)
        self.timer.start(100)

    def put_subtitle(self, data: dict):
        """投喂字幕（线程安全：任意线程可调用，控件更新由 Qt 线程定时器完成）"""
        try:
            self.subtitle_queue.put(data, timeout=0.1)
        except queue.Full:
            logger.warning("字幕队列已满，丢弃数据")

    def update_subtitle(self):
        """定时器回调：排空队列并更新浮窗"""
        try:
            while True:
                try:
                    data = self.subtitle_queue.get_nowait()
                except queue.Empty:
                    break
                self.add_subtitle(data)
        except Exception as e:
            logger.error(f"更新字幕失败: {e}")

    def add_subtitle(self, data: dict):
        """处理字幕事件（必须在 Qt 线程内调用，经定时器驱动）。

        五种事件：
        - seg_partial：未稳定的部分结果（ghost text）→ 灰色临时显示，稳定后被
          seg_original 转正；只更新 pending，不影响句末状态
        - seg_original：转写端刚稳定的原文小句 → 追加到原文行立即显示（不等翻译）；
          句末标记（sentence_end）在追加后置位，下一小句到来时清屏换句
        - seg_translation：该小句译文就绪 → 追加进译文缓冲区（每个语言一条），
          流式部分译文随之清除
        - seg_translation_partial：流式生成的部分译文 → 灰色先行显示，
          句完成（seg_translation）后转正
        - 合并格式（无 type，整句路径）：原文+译文一次性展示并视为句末
        """
        try:
            etype = data.get('type')
            if etype == 'seg_partial':
                self._pending_text = str(data.get('text') or '').strip()
            elif etype == 'seg_translation_partial':
                parts = self._ordered_translations(data.get('translations') or {})
                self._trans_partial_text = "\n".join(p for p in parts if p)
            elif etype == 'seg_original':
                text = str(data.get('text') or '').strip()
                # 已稳定小句上屏：ghost 随之转正/清除（无论本段是否为空文本）
                self._pending_text = ""
                if self._sentence_ended:
                    self._reset_buffers()
                if text:
                    self._orig_parts.append(text)
                self._sentence_ended = bool(data.get('sentence_end'))
            elif etype == 'seg_translation':
                self._trans_parts.extend(
                    self._ordered_translations(data.get('translations') or {}))
                self._trans_partial_text = ""  # 部分译文转正
            else:
                original = str(data.get('original', '') or '')
                translations = data.get('translations', {}) or {}
                self._pending_text = ""  # 整句路径无 ghost
                if self._sentence_ended:
                    self._reset_buffers()
                if original:
                    self._orig_parts.append(original)
                self._trans_parts.extend(
                    t for t in self._ordered_translations(translations)
                    if t != original)
                # 整句路径默认句末（whisper 后端/直通）；sherpa 拥塞兜底的合并
                # 条目会显式携带 sentence_end，按条目标记为准
                self._sentence_ended = bool(data.get('sentence_end', True))

            self._render()
        except Exception as e:
            logger.error(f"添加字幕失败: {e}")

    def _reset_buffers(self):
        """清空追加缓冲区（换句）"""
        self._orig_parts.clear()
        self._trans_parts.clear()
        self._trans_partial_text = ""

    def _ordered_translations(self, translations: dict) -> list:
        """按配置目标语言顺序取译文，其余语言兜底追加（去重、保持顺序）"""
        parts = []
        for lang in self.config['translation'].get('target_languages', []):
            v = translations.get(lang)
            if v and str(v) not in parts:
                parts.append(str(v))
        for k, v in translations.items():
            if v and str(v) not in parts:
                parts.append(str(v))
        return parts

    def _render(self):
        """把追加缓冲区渲染到浮窗（缓冲区超长时丢弃最旧的小句）。

        原文行 = 已稳定小句 + 未稳定部分结果（灰色）；译文行 = 已提交译文 +
        流式部分译文（灰色）。内容与上次相比全部为空且窗口未显示时跳过重排；
        全部清空但窗口已显示时仍渲染一次——否则上一帧的 ghost/字幕会残留在屏上。
        """
        self._trim_parts(self._orig_parts, MAX_TEXT_LEN)
        self._trim_parts(self._trans_parts, MAX_TEXT_LEN)

        committed_display = self._clip("".join(self._orig_parts))
        pending_display = self._pending_text.strip()
        translation_display = self._clip("\n".join(self._trans_parts))
        translation_pending = self._clip(self._trans_partial_text)

        if (not committed_display and not pending_display
                and not translation_display and not translation_pending
                and not self.isVisible()):
            return

        self.original_label.setText(
            self._original_markup(committed_display, pending_display))
        self.translation_label.setText(
            self._translation_markup(translation_display, translation_pending))
        self._current_text = (f"{committed_display}|{pending_display}|"
                              f"{translation_display}|{translation_pending}")
        self._update_geometry()
        if not self.isVisible():
            self.show()
        shown = (committed_display + " " + pending_display).strip()
        logger.debug(f"更新字幕: {shown[:50]}")

    @staticmethod
    def _trim_parts(parts: list, max_len: int):
        """累计长度超限时从最旧的小句开始丢弃，保住最新内容"""
        total = sum(len(p) for p in parts)
        while parts and total > max_len:
            total -= len(parts.pop(0))

    @staticmethod
    def _clip(text: str) -> str:
        """超长文本保留末尾（最新的内容）"""
        text = text.strip()
        if len(text) > MAX_TEXT_LEN:
            return "…" + text[-MAX_TEXT_LEN:]
        return text

    @staticmethod
    def _original_markup(committed: str, pending: str) -> str:
        """原文行 → QLabel 富文本：未稳定部分以灰色附加在已稳定原文后。

        两段文本均经 html.escape（识别文本理论上可能含 <>& 等字符，标签按
        RichText 解析时必须转义，避免被当作 HTML 吞掉）。
        """
        committed_h = html.escape(committed)
        if not pending:
            return committed_h
        dim = f'<span style="color: {PENDING_COLOR};">{html.escape(pending)}</span>'
        return f"{committed_h} {dim}" if committed_h else dim

    @staticmethod
    def _translation_markup(committed: str, pending: str) -> str:
        """译文行 → QLabel 富文本：流式部分译文以灰色附在已提交译文后。

        富文本模式下 \n 不换行，已提交译文的多行以 <br/> 分隔。
        """
        committed_h = html.escape(committed).replace("\n", "<br/>")
        if not pending:
            return committed_h
        dim = f'<span style="color: {PENDING_COLOR};">{html.escape(pending)}</span>'
        return f"{committed_h}<br/>{dim}" if committed_h else dim

    def _update_geometry(self):
        """内容变化后按固定宽度重算窗口高度；未拖动时保持屏幕底部居中停靠"""
        try:
            screen = QApplication.primaryScreen().availableGeometry()
            inner_w = max(120, self._width - 2 * PAD_X)
            self.original_label.setFixedWidth(inner_w)
            self.translation_label.setFixedWidth(inner_w)

            def label_h(lbl: QLabel) -> int:
                # wordWrap 标签按给定宽度取换行后高度；不可用时退回 sizeHint
                h = lbl.heightForWidth(inner_w)
                if not h or h <= 0:
                    h = max(lbl.sizeHint().height(), lbl.minimumSizeHint().height())
                return max(h, lbl.minimumSizeHint().height())

            total = (2 * PAD_Y + LABEL_GAP
                     + label_h(self.original_label) + label_h(self.translation_label))
            self.setFixedWidth(self._width)
            self.resize(self._width, max(total, 2 * PAD_Y + 40))

            if not self._user_moved:
                x = screen.x() + (screen.width() - self._width) // 2
                y = screen.y() + screen.height() - self.height() - self._y_offset
                self.move(x, y)
            self._clamp_into_screen(screen)
        except Exception as e:
            logger.error(f"字幕浮窗布局失败: {e}")

    def _clamp_into_screen(self, screen):
        """保证浮窗完整落在屏幕内"""
        geo = self.frameGeometry()
        x = min(max(geo.x(), screen.x()), screen.right() - geo.width() + 1)
        y = min(max(geo.y(), screen.y()), screen.bottom() - geo.height() + 1)
        if (x, y) != (geo.x(), geo.y()):
            self.move(x, y)

    # ---------------------------------------------------------------- 拖动支持

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = (event.globalPosition().toPoint()
                                 - self.frameGeometry().topLeft())
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self._user_moved = True
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        event.accept()

    def contextMenuEvent(self, event):
        """右键菜单：设置（声音来源/翻译语言）与退出"""
        menu = QMenu(self)
        act_settings = menu.addAction("设置…") if self._settings_opener else None
        act_quit = menu.addAction("退出")
        chosen = menu.exec(event.globalPos())
        if chosen is None:
            return
        if chosen is act_settings and self._settings_opener:
            try:
                self._settings_opener()
            except Exception as e:
                logger.error(f"打开设置失败: {e}")
        elif chosen is act_quit and self._quit_requester:
            self._quit_requester()

    # ---------------------------------------------------------------- 状态与清理

    def get_active_count(self) -> int:
        """当前是否有字幕在展示（供监控统计，接口与弹幕窗口对齐）"""
        return 1 if self._current_text else 0

    def clear_all_subtitles(self):
        """清空展示内容（必须运行在 Qt 线程内；经 aboutToQuit 信号触发）"""
        self.original_label.setText("")
        self.translation_label.setText("")
        self._current_text = ""
        self._reset_buffers()
        self._sentence_ended = False
        self._pending_text = ""
        self._trans_partial_text = ""
        logger.info("已清空字幕浮窗内容")


class SubtitleManager:
    """字幕浮窗管理器：QApplication 与事件循环运行在主线程。

    Qt 要求 GUI 应用在主线程创建 QApplication 并运行其事件循环
    （非主线程创建在 Windows 上实测 access violation 崩溃），因此：
    - start() 在主线程创建窗口并显示，但**不阻塞**
    - run_event_loop() 在主线程启动事件循环并阻塞，直至 quit
    - 跨线程只通过线程安全通道交互：
      · 数据面：subtitle_queue（queue.Queue），控件更新由主线程定时器完成
      · 控制面：request_quit() 只置标志，app.quit() 仅由事件循环内部触发
    生命周期接口与 DanmakuManager 完全一致，main.py 按 display_mode 选择。
    """

    QUIT_CHECK_INTERVAL_MS = 200
    mode_label = "字幕浮窗"

    def __init__(self, config: dict):
        self.config = config
        self.app: Optional[QApplication] = None
        self.window: Optional[SubtitleWindow] = None
        self.running = False
        self._quit_timer: Optional[QTimer] = None
        self._quit_requested = False  # 跨线程退出请求标志（request_quit 置位）
        self._settings_opener = None  # 设置对话框回调（main.py 注入，Qt 主线程调用）

    def set_settings_opener(self, opener):
        """注入"设置"入口（在浮窗右键菜单触发）。start() 前后调用均可。"""
        self._settings_opener = opener
        if self.window is not None:
            self.window._settings_opener = opener

    def start(self):
        """在主线程创建 QApplication 与字幕浮窗并显示（非阻塞，不运行事件循环）。

        失败时抛异常，由调用方决定回退策略（如回退到控制台显示）。
        """
        if self.running:
            logger.warning("字幕浮窗已在运行")
            return
        try:
            # 只传 argv[0]，避免 Qt 解析 main.py 的命令行参数
            self.app = QApplication(sys.argv[:1])
            self.window = SubtitleWindow(self.config)
            # 右键菜单入口：设置（main 注入）与退出（走 request_quit 标志位路径）
            self.window._settings_opener = self._settings_opener
            self.window._quit_requester = self.request_quit
            # 事件循环退出时清空浮窗内容（aboutToQuit 在主线程内触发）
            self.app.aboutToQuit.connect(self.window.clear_all_subtitles)
            self.window.show()
            self.running = True
            self._quit_requested = False
            logger.info("字幕浮窗已创建（GUI 模式）")
        except Exception as e:
            self.running = False
            logger.error(f"字幕浮窗启动失败: {e}")
            raise

    def run_event_loop(self, quit_check=None):
        """运行 Qt 事件循环，阻塞直至退出。必须在主线程调用。

        退出判定（每 200ms 由主线程定时器轮询）：quit_check() 为 True，或
        request_quit() 曾被调用。app.quit() 只能由事件循环内部（本定时器回调）
        触发——实测 PyQt6 在 exec() 启动前从其他线程调用 app.quit() 会死锁
        整个进程（持有 GIL 的 C++ 调用永不返回），跨线程退出必须走标志位。
        返回 app.exec() 的退出码。
        """
        if self.app is None or not self.running:
            raise RuntimeError("字幕浮窗未启动，无法运行事件循环")

        def effective_quit() -> bool:
            if self._quit_requested:
                return True
            return bool(quit_check()) if quit_check is not None else False

        # 退出条件在事件循环启动前已满足：直接返回，不进入 exec()
        # （exec 启动前没有任何机制能退出它，进入即死锁风险）
        if effective_quit():
            logger.info("退出条件在事件循环启动前已满足，跳过事件循环")
            self.running = False
            return 0

        def _check():
            try:
                if effective_quit():
                    logger.info("检测到退出条件，退出字幕事件循环")
                    self.app.quit()
            except Exception as e:
                logger.error(f"退出检查异常，强制退出事件循环: {e}")
                self.app.quit()

        self._quit_timer = QTimer()
        self._quit_timer.timeout.connect(_check)
        self._quit_timer.start(self.QUIT_CHECK_INTERVAL_MS)

        rc = self.app.exec()

        self._quit_timer.stop()
        self.running = False
        logger.info("字幕 Qt 事件循环已退出")
        return rc

    def request_quit(self):
        """请求退出事件循环（线程安全：仅置标志，可从任意线程调用）。

        绝不直接调用 app.quit()——事件循环未启动时调用它会死锁（见
        run_event_loop 文档）；标志由启动前检查或循环内轮询定时器消费。
        """
        self._quit_requested = True

    def stop(self):
        """停止字幕浮窗。须在主线程调用（Qt 控件只能由其所在线程操作）。"""
        if self.app is None:
            self.running = False
            return
        try:
            if self._quit_timer is not None:
                self._quit_timer.stop()
            if self.window is not None:
                self.window.clear_all_subtitles()
                self.window.close()
        except Exception as e:
            logger.error(f"字幕浮窗清理失败: {e}")
        self.running = False
        self.request_quit()  # 兜底：异常路径下事件循环若仍在运行则请求退出
        logger.info("字幕浮窗已停止")

    def is_running(self) -> bool:
        """字幕浮窗是否在运行（供监控线程上报状态）"""
        return self.running

    def add_result(self, data: dict):
        """添加字幕结果（线程安全，与 DanmakuManager.add_result 接口一致）"""
        if self.window and self.running:
            self.window.put_subtitle(data)
