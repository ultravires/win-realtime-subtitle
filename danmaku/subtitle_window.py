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

# 上一句（已完成句）展示区的样式：整体调暗缩小，视觉层级让位于当前句
PREV_ORIG_COLOR = "#a8a8a8"
PREV_TRANS_COLOR = "#a08d54"
PREV_FONT_SCALE = 0.8

# 浮窗布局参数（px）
PAD_X = 24      # 左右内边距
PAD_Y = 14      # 上下内边距
LABEL_GAP = 6   # 原文与译文间距


class SubtitleWindow(QWidget):
    """字幕浮窗：三段式展示——上一句原文 / 上一句译文 / 当前识别原文（+译文行）。

    - 无边框、置顶、半透明圆角背景，默认停靠屏幕底部居中，可按住左键拖动
    - 分段追加式：流式模式下小句一旦稳定，原文立即追加到当前行（不等翻译），
      译文就绪后按语言拼入同一段（一句一段译文，不逐小句换行）；下一句第一个
      小句到来时，把已完成的原文/译文整体"晋升"为上一句（调暗缩小显示），
      当前行清空重新累积
    - 整句路径（合并格式，如 faster-whisper 后端）：同样按句晋升上一句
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
        # 分段追加缓冲区：当前句的原文小句 / 各语言译文小句（翻译缓冲区）
        self._orig_parts: list = []
        self._trans_parts: dict = {}  # lang → 已提交小句译文列表（到达顺序）
        self._sentence_ended = False  # 上一分段是否句末；下一分段到来时清屏换句
        self._pending_text = ""  # 未稳定的部分结果（seg_partial，灰色临时显示）
        # 流式翻译的未完成句（seg_translation_partial，灰色先行显示，句完成转正）
        self._trans_partial: dict = {}  # lang → 该语言的流式部分译文
        # 上一句展示缓冲：句切换时由当前句已完成的原文/译文晋升而来（调暗显示）
        self._prev_orig_text = ""
        self._prev_trans_text = ""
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

        # 上一句区块：已完成句的原文/译文（句切换时晋升而来），调暗缩小显示，
        # 让视觉焦点落在下方当前句；无内容时隐藏，不占布局空间
        prev_orig_size = max(12, int(int(cfg.get("original_font_size", 22)) * PREV_FONT_SCALE))
        prev_trans_size = max(12, int(int(cfg.get("translation_font_size", 18)) * PREV_FONT_SCALE))

        self.prev_original_label = QLabel("")
        self.prev_original_label.setWordWrap(True)
        self.prev_original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # 富文本格式：与当前行复用同一套 HTML 转义标记逻辑
        self.prev_original_label.setTextFormat(Qt.TextFormat.RichText)
        self.prev_original_label.setStyleSheet(
            f'color: {PREV_ORIG_COLOR};'
            'font-family: "Microsoft YaHei", "微软雅黑", Arial, sans-serif;'
            f'font-size: {prev_orig_size}px;'
            'font-weight: bold;'
        )
        self.prev_original_label.setVisible(False)

        self.prev_translation_label = QLabel("")
        self.prev_translation_label.setWordWrap(True)
        self.prev_translation_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prev_translation_label.setTextFormat(Qt.TextFormat.RichText)
        self.prev_translation_label.setStyleSheet(
            f'color: {PREV_TRANS_COLOR};'
            'font-family: "Microsoft YaHei", "微软雅黑", Arial, sans-serif;'
            f'font-size: {prev_trans_size}px;'
        )
        self.prev_translation_label.setVisible(False)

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

        layout.addWidget(self.prev_original_label)
        layout.addWidget(self.prev_translation_label)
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
          句末标记（sentence_end）在追加后置位；下一小句到来时先把当前句晋升为
          上一句（调暗展示），再清空当前行开始新句
        - seg_translation：该小句译文就绪 → 按语言拼入当前句的译文段（每语言
          一段，句内小句译文连成一段而非逐行），流式部分译文随之清除
        - seg_translation_partial：流式生成的部分译文 → 灰色内联在同段末尾
          先行显示，句完成（seg_translation）后转正
        - 合并格式（无 type，整句路径）：原文+译文一次性展示，同样按句晋升上一句

        晋升放在"下一句到来"而不是句末事件上：译文比原文晚到，句末时刻译文
        缓冲往往还没填充，等到下一句第一个小句出现时再搬运才能保证上一句的
        原文/译文配对完整。
        """
        try:
            etype = data.get('type')
            if etype == 'seg_partial':
                self._pending_text = str(data.get('text') or '').strip()
            elif etype == 'seg_translation_partial':
                # 覆盖式记录：同一语言新推送的部分译文替换旧的部分
                for lang, text in self._ordered_translation_items(
                        data.get('translations') or {}):
                    self._trans_partial[lang] = text
            elif etype == 'seg_original':
                text = str(data.get('text') or '').strip()
                # 已稳定小句上屏：ghost 随之转正/清除（无论本段是否为空文本）
                self._pending_text = ""
                if self._sentence_ended:
                    self._promote_to_previous()
                    self._reset_buffers()
                if text:
                    self._orig_parts.append(text)
                self._sentence_ended = bool(data.get('sentence_end'))
            elif etype == 'seg_translation':
                for lang, text in self._ordered_translation_items(
                        data.get('translations') or {}):
                    self._trans_parts.setdefault(lang, []).append(text)
                self._trans_partial.clear()  # 部分译文转正
            else:
                original = str(data.get('original', '') or '')
                translations = data.get('translations', {}) or {}
                self._pending_text = ""  # 整句路径无 ghost
                if self._sentence_ended:
                    self._promote_to_previous()
                    self._reset_buffers()
                if original:
                    self._orig_parts.append(original)
                for lang, t in self._ordered_translation_items(translations):
                    if t != original:
                        self._trans_parts.setdefault(lang, []).append(t)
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
        self._trans_partial.clear()

    def _promote_to_previous(self):
        """句切换前把当前句晋升为"上一句"：原文与译文整体搬到调暗展示区。

        只搬运已提交的小句；ghost 与流式部分译文不参与（前者属于新句的输入，
        后者会在译文事件到达后落到新句的译文缓冲区）。原文缓冲为空时不覆盖
        上一句——例如句末端点只产出空标记、没有稳定文本时，保留更早的上一句。
        """
        if not self._orig_parts:
            return
        self._prev_orig_text = self._clip("".join(self._orig_parts))
        prev_paras = self._trans_paragraphs(self._trans_parts, {})
        self._prev_trans_text = "\n".join(c for c, _, _ in prev_paras)

    def _trans_paragraphs(self, parts: dict, partial: dict) -> list:
        """构建译文段落：每个语言一段 [(已提交文本, 灰色部分译文, 连接符)]。

        同一句内各小句的译文按语言拼成一段（zh/ja 直接连写，其他语言空格
        连接，与原文行的小句拼接方式对应），流式部分译文内联同段末尾。
        语言顺序按配置 target_languages，未配置语言按出现顺序兜底追加。
        """
        order = [l for l in self.config['translation'].get('target_languages', [])
                 if l in parts or l in partial]
        order += [l for l in list(parts) + list(partial) if l not in order]
        paras = []
        for lang in order:
            sep = "" if lang.startswith(("zh", "ja")) else " "
            committed = self._clip(sep.join(t for t in parts.get(lang, []) if t))
            pending = self._clip(partial.get(lang, ""))
            if committed or pending:
                paras.append((committed, pending, sep))
        return paras

    def _ordered_translation_items(self, translations: dict) -> list:
        """按配置目标语言顺序取 (语言, 译文) 对，其余语言兜底追加（保序）"""
        items = []
        for lang in self.config['translation'].get('target_languages', []):
            v = translations.get(lang)
            if v:
                items.append((lang, str(v)))
        for lang, v in translations.items():
            if v and lang not in {l for l, _ in items}:
                items.append((lang, str(v)))
        return items

    def _render(self):
        """把追加缓冲区渲染到浮窗（缓冲区超长时丢弃最旧的小句）。

        当前原文行 = 已稳定小句 + 未稳定部分结果（灰色）；当前译文行 = 每个
        目标语言一段（句内小句译文拼接成段）+ 流式部分译文（灰色内联）。
        上一句区（调暗缩小）独立展示，句切换时由 _promote_to_previous 整体
        晋升，内容为空时隐藏对应标签。内容与上次相比全部为空且窗口未显示时
        跳过重排；全部清空但窗口已显示时仍渲染一次——否则上一帧的
        ghost/字幕会残留在屏上。
        """
        self._trim_parts(self._orig_parts, MAX_TEXT_LEN)
        for lang in list(self._trans_parts):
            self._trim_parts(self._trans_parts[lang], MAX_TEXT_LEN)
            if not self._trans_parts[lang]:
                del self._trans_parts[lang]

        prev_orig_display = self._prev_orig_text
        prev_trans_display = self._prev_trans_text
        committed_display = self._clip("".join(self._orig_parts))
        pending_display = self._pending_text.strip()
        trans_paras = self._trans_paragraphs(self._trans_parts, self._trans_partial)
        trans_plain = "\n".join(c for c, _, _ in trans_paras)

        if (not prev_orig_display and not prev_trans_display
                and not committed_display and not pending_display
                and not trans_paras
                and not self.isVisible()):
            return

        # 上一句区：复用当前行的富文本标记逻辑（无 pending 段），空则隐藏标签
        self.prev_original_label.setText(
            self._original_markup(prev_orig_display, ""))
        self.prev_original_label.setVisible(bool(prev_orig_display))
        self.prev_translation_label.setText(self._translation_markup(
            [(p, "", "") for p in prev_trans_display.split("\n")]))
        self.prev_translation_label.setVisible(bool(prev_trans_display))

        self.original_label.setText(
            self._original_markup(committed_display, pending_display))
        self.translation_label.setText(self._translation_markup(trans_paras))
        self._current_text = (f"{prev_orig_display}|{prev_trans_display}|"
                              f"{committed_display}|{pending_display}|"
                              f"{trans_plain}")
        self._update_geometry()
        if not self.isVisible():
            self.show()
        shown = (committed_display + " " + pending_display).strip()
        logger.debug(f"更新字幕: {shown[:50]}")

    @staticmethod
    def _trim_parts(parts: list, max_len: int):
        """累计长度超限时从最旧的小句开始丢弃，保住最新内容。

        至少保留一条：单条小句本身超长时不再继续 pop（整条丢光会让句切换
        时上一句区拿不到任何内容），尾部截断交给 _clip 处理。
        """
        total = sum(len(p) for p in parts)
        while len(parts) > 1 and total > max_len:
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
    def _translation_markup(paragraphs: list) -> str:
        """译文行 → QLabel 富文本：每个语言一段，段间以 <br/> 分隔。

        段内：已提交的小句译文按连接符拼成一段（一句一段译文），流式部分
        译文以灰色内联在同段末尾——与原文行的 ghost 内联方式一致，不再
        另起一行。文本均经 html.escape（译文理论上可能含 <>& 等字符）。
        paragraphs: [(已提交文本, 灰色部分译文, 连接符), ...]
        """
        rendered = []
        for committed, pending, sep in paragraphs:
            piece = html.escape(committed)
            if pending:
                dim = (f'<span style="color: {PENDING_COLOR};">'
                       f'{html.escape(pending)}</span>')
                piece = f"{piece}{sep}{dim}" if piece else dim
            if piece:
                rendered.append(piece)
        return "<br/>".join(rendered)

    def _update_geometry(self):
        """内容变化后按固定宽度重算窗口高度；未拖动时保持屏幕底部居中停靠"""
        try:
            screen = QApplication.primaryScreen().availableGeometry()
            inner_w = max(120, self._width - 2 * PAD_X)
            all_labels = (self.prev_original_label, self.prev_translation_label,
                          self.original_label, self.translation_label)
            for lbl in all_labels:
                lbl.setFixedWidth(inner_w)

            def label_h(lbl: QLabel) -> int:
                # wordWrap 标签按给定宽度取换行后高度；不可用时退回 sizeHint
                h = lbl.heightForWidth(inner_w)
                if not h or h <= 0:
                    h = max(lbl.sizeHint().height(), lbl.minimumSizeHint().height())
                return max(h, lbl.minimumSizeHint().height())

            # 隐藏的标签（无内容的上一句区）不占布局空间，跳过其高度与间距
            shown = [lbl for lbl in all_labels if not lbl.isHidden()]
            gaps = max(0, len(shown) - 1) * LABEL_GAP
            total = 2 * PAD_Y + gaps + sum(label_h(lbl) for lbl in shown)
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
        self.prev_original_label.setText("")
        self.prev_original_label.setVisible(False)
        self.prev_translation_label.setText("")
        self.prev_translation_label.setVisible(False)
        self.original_label.setText("")
        self.translation_label.setText("")
        self._current_text = ""
        self._reset_buffers()
        self._prev_orig_text = ""
        self._prev_trans_text = ""
        self._sentence_ended = False
        self._pending_text = ""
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
