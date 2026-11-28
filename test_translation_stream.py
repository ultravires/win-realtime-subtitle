# -*- coding: utf-8 -*-
"""流式译文上屏单元测试（不加载模型：fake tokenizer/generate 逐 token 喂流）。

覆盖：_SentenceStreamer 句切分/节流/兜底提交、_TranslationEmitter 投递语义、
_translate_batch 流式与整批兜底路径、SubtitleWindow 部分译文渲染（offscreen）。

运行: python test_translation_stream.py
"""
import os
import queue
import sys
import time

import torch


class FakeTokenizer:
    """假分词器：token id i+2 → 文本片段 pieces[i]（0/1 为 pad/eos 占位）"""

    def __init__(self, pieces):
        self._pieces = pieces
        self.pad_token_id = 0
        self.eos_token_id = 1

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            i = int(i)
            if 2 <= i < 2 + len(self._pieces):
                out.append(self._pieces[i - 2])
        return ''.join(out)

    def apply_chat_template(self, messages, **kwargs):
        class _Inputs(dict):
            def to(self, device):
                return self
        # 输入占位 3 个 token（假模型返回长度 3+生成数，切片后即全部生成部分）
        return _Inputs(input_ids=torch.tensor([[7, 8, 9]]))


class FakeModel:
    """假模型：generate 时逐 token 调 streamer.put，结束后 streamer.end()。

    prompt_first=True 时模拟 HF generate 的行为：首次 put 先投完整输入
    prompt（3 个占位 token 7,8,9），之后才是生成 token。"""

    def __init__(self, pieces, prompt_first=False):
        self.pieces = pieces  # 每个生成 token 对应的文本片段
        self.prompt_first = prompt_first
        self.device = 'cpu'

    def generate(self, streamer=None, **kwargs):
        if streamer is not None and self.prompt_first:
            streamer.put(torch.tensor([[7, 8, 9]]))
        for i in range(len(self.pieces)):
            tok_id = i + 2
            if streamer is not None:
                streamer.put(torch.tensor([[tok_id]]))
        if streamer is not None:
            streamer.end()
        # 返回序列 = 输入占位（7,8,9）+ 生成 token（2..2+n-1），与 FakeTokenizer 映射一致
        gen_ids = [i + 2 for i in range(len(self.pieces))]
        return torch.tensor([[7, 8, 9] + gen_ids])


def _make_translator(output_pieces, streaming_display=True,
                     target_languages=('zh',), prompt_first=False):
    from translation.translator import TencentTranslator
    config = {'translation': {
        'device_map': 'cpu',
        'target_languages': list(target_languages),
        'max_new_tokens': 100,
        'batch_max_items': 4,
        'batch_max_new_tokens': 512,
        'streaming_display': streaming_display,
    }}
    tr = TencentTranslator(config)
    tr.tokenizer = FakeTokenizer(output_pieces)
    tr.model = FakeModel(output_pieces, prompt_first=prompt_first)
    return tr


# ------------------------------------------------------------------ 流解码器

def test_streamer_commit_with_punct():
    """句末符号到达即提交整句（含标点），余文由 end() 兜底"""
    from translation.translator import _SentenceStreamer
    tok = FakeTokenizer(['早上好。', '今天', '天气不错。'])
    sentences = []
    s = _SentenceStreamer(tok, on_partial=lambda t: None, on_sentence=sentences.append)
    for i in range(3):
        s.put(torch.tensor([[i + 2]]))
    s.end()
    assert sentences == ['早上好。', '今天天气不错。'], sentences
    print("[通过] 句末符号即时提交")


def test_streamer_newline_boundary():
    """\\n 也作为句边界（批量合并输出按行分隔），空行不产生事件"""
    from translation.translator import _SentenceStreamer
    tok = FakeTokenizer(['译文一。', '\n', '译文二。'])
    sentences = []
    s = _SentenceStreamer(tok, on_partial=lambda t: None, on_sentence=sentences.append)
    for i in range(3):
        s.put(torch.tensor([[i + 2]]))
    s.end()
    assert sentences == ['译文一。', '译文二。'], sentences
    print("[通过] \\n 边界切分且空行跳过")


def test_streamer_no_punct_flush():
    """整段无句末符号：end() 兜底整段一次提交（退化为整批语义）"""
    from translation.translator import _SentenceStreamer
    tok = FakeTokenizer(['今天天气', '不错'])
    sentences = []
    s = _SentenceStreamer(tok, on_partial=lambda t: None, on_sentence=sentences.append)
    s.put(torch.tensor([[2]]))
    s.put(torch.tensor([[3]]))
    s.end()
    assert sentences == ['今天天气不错'], sentences
    print("[通过] 无标点余文兜底提交")


def test_streamer_partial_throttle():
    """部分文本按最小间隔节流推送；end() 后清除部分显示"""
    from translation.translator import _SentenceStreamer
    tok = FakeTokenizer(['早上好\n', '今天', '天气不错'])
    partials, sentences = [], []
    s = _SentenceStreamer(tok, on_partial=partials.append, on_sentence=sentences.append)
    s.put(torch.tensor([[2]]))  # "早上好\n" → 提交"早上好"，缓冲空，无部分文本
    time.sleep(0.12)
    s.put(torch.tensor([[3]]))  # "今天" → 距上次推送超间隔 → 推送
    time.sleep(0.05)
    s.put(torch.tensor([[4]]))  # "今天天气不错" → 未到节流间隔 → 不推送
    time.sleep(0.12)
    s.end()  # 兜底提交"今天天气不错"，清除部分显示
    assert sentences == ['早上好', '今天天气不错'], sentences
    assert partials == ['今天', ''], partials
    print("[通过] 部分文本节流与 end 清除")


# ------------------------------------------------------------------ 发射器

def test_emitter_sentence_postprocess():
    """句子事件逐句做后处理；后处理清空则不发事件"""
    from translation.translator import _TranslationEmitter
    post = lambda t, lang: t[:6] if len(t) > 1 else ''  # 单字符（如"。"）清空
    em = _TranslationEmitter(queue.Queue(), post_process=post)
    em.current_lang = 'zh'
    em.on_sentence('今天天气不错啊')  # 截断到 6 字
    em.on_sentence('。')  # 后处理清空 → 跳过
    # 校验内部队列：_TranslationEmitter 的 queue 就是显示队列
    events = []
    while not em.queue.empty():
        events.append(em.queue.get_nowait())
    assert [e['translations']['zh'] for e in events] == ['今天天气不错'], events
    assert em.committed == 1 and not em.lost
    print("[通过] 发射器逐句后处理")


def test_emitter_lost_on_full():
    """显示队列满：句子事件置 lost（调用方整批兜底），部分文本静默丢弃"""
    from translation.translator import _TranslationEmitter
    q = queue.Queue(maxsize=1)
    em = _TranslationEmitter(q, post_process=lambda t, lang: t)
    em.current_lang = 'zh'
    em.on_sentence('句子甲')            # 提交（队列空→占满）
    em.on_partial('部分文本')           # 部分文本 Full → 丢弃不告警
    assert em.queue.qsize() == 1 and em.committed == 1
    em.on_sentence('句子乙')            # 队列满，0.1s 超时 → lost
    assert em.lost is True
    print("[通过] 队列满时句子置 lost、部分文本可丢")


# ------------------------------------------------------------------ 批量集成

def test_batch_streaming_events():
    """seg 模式流式上屏：逐句 seg_translation，不发整批兜底事件"""
    tr = _make_translator(['早上好。', '今天', '天气不错。'])
    out_q = queue.Queue()
    batch = [
        {'text': 'おはよう', 'seg': True, 'first_timestamp': 5.0},
        {'text': 'いい天気', 'seg': True, 'first_timestamp': 6.0},
    ]
    tr._translate_batch(batch, out_q)
    events = []
    while not out_q.empty():
        events.append(out_q.get_nowait())
    sentences = [e for e in events if e.get('type') == 'seg_translation']
    partials = [e for e in events if e.get('type') == 'seg_translation_partial']
    assert [s['translations']['zh'] for s in sentences] == ['早上好。', '今天天气不错。'], events
    assert sentences[0]['first_timestamp'] == 5.0
    assert partials, "应有灰色部分文本事件"
    assert all('original' not in s for s in sentences), "流式路径不应再发整批兜底事件"
    print("[通过] 批量流式逐句事件结构正确")


def test_batch_streaming_disabled():
    """streaming_display=false：沿用整批一次事件的老路径"""
    tr = _make_translator(['早上好。'], streaming_display=False)
    out_q = queue.Queue()
    tr._translate_batch([{'text': 'おはよう', 'seg': True}], out_q)
    ev = out_q.get_nowait()
    assert ev['type'] == 'seg_translation'
    assert ev['translations'] == {'zh': '早上好。'}
    assert ev['original'] == 'おはよう'
    assert out_q.empty()
    print("[通过] 关闭流式时保持整批事件路径")


def test_batch_no_punct_fallback():
    """模型输出无句末符号：end 兜底整段一次提交，等效整批语义"""
    tr = _make_translator(['今天天气', '不错'])
    out_q = queue.Queue()
    tr._translate_batch([{'text': '今日はいい天気', 'seg': True}], out_q)
    events = []
    while not out_q.empty():
        events.append(out_q.get_nowait())
    sentences = [e for e in events if e.get('type') == 'seg_translation']
    assert len(sentences) == 1, events
    assert sentences[0]['translations']['zh'] == '今天天气不错'
    assert not any(e.get('type') not in ('seg_translation', 'seg_translation_partial')
                   for e in events), events
    print("[通过] 无标点输出走兜底提交")


def test_batch_merged_mode_untouched():
    """整句模式（无 seg 标记）：不受流式影响，保持合并格式"""
    tr = _make_translator(['Hello!'])
    out_q = queue.Queue()
    tr._translate_batch(['hello'], out_q)
    ev = out_q.get_nowait()
    assert 'type' not in ev
    assert ev['original'] == 'hello'
    assert ev['translations'] == {'zh': 'Hello!'}
    assert out_q.empty()
    print("[通过] 整句模式保持合并格式")


def test_batch_prompt_put_skipped():
    """HF generate 首次 put 携带输入 prompt：不得被当译文提交（真机已复现）"""
    tr = _make_translator(['今天天气不错。'], prompt_first=True)
    out_q = queue.Queue()
    tr._translate_batch([{'text': '今日はいい天気', 'seg': True}], out_q)
    events = []
    while not out_q.empty():
        events.append(out_q.get_nowait())
    sentences = [e for e in events if e.get('type') == 'seg_translation']
    assert [s['translations']['zh'] for s in sentences] == ['今天天气不错。'], events
    print("[通过] prompt 首投被跳过，只提交生成译文")


def test_text_committer_sentences():
    """文本增量版提交器（llama.cpp SSE 路径）：句末符号切分与 end 兜底"""
    from translation.translator import _SentenceCommitter
    sentences = []
    c = _SentenceCommitter(on_partial=lambda t: None, on_sentence=sentences.append)
    c.put_text("今天的天气")
    c.put_text("真好啊。")  # 句完成
    c.put_text("下一句没有句末符号")
    c.end()  # 兜底提交余文
    assert sentences == ['今天的天气真好啊。', '下一句没有句末符号'], sentences
    c.put_text("")  # 空 delta 不影响缓冲
    c.put_text("又是新的一句。")  # end 后继续喂也不崩
    print("[通过] 文本增量提交器句切分与兜底")


def test_backend_config_plumbing():
    """llama-cpp 后端配置读取：backend/llama_cpp 节生效，默认 transformers"""
    from translation.translator import TencentTranslator
    base = {'device_map': 'cpu', 'target_languages': ['zh'],
            'max_new_tokens': 100, 'batch_max_items': 4, 'batch_max_new_tokens': 512}
    tr = TencentTranslator({'translation': dict(base)})
    assert tr.backend == 'transformers' and tr.llama_server is None
    tr2 = TencentTranslator({'translation': {**base, 'backend': 'llama-cpp',
                                             'llama_cpp': {'server': 'srv.exe',
                                                           'model': 'm.gguf',
                                                           'port': 9999, 'ngl': 50}}})
    assert tr2.backend == 'llama-cpp'
    assert tr2.llama_server_exe == 'srv.exe' and tr2.llama_model == 'm.gguf'
    assert tr2.llama_port == 9999 and tr2.llama_ngl == 50
    print("[通过] 后端配置读取正确")


# ------------------------------------------------------------------ 浮窗渲染

def test_subtitle_window_partial_translation():
    """字幕浮窗：部分译文灰色先行、句完成转正、换句清屏时一并清除"""
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    from danmaku.subtitle_window import SubtitleWindow, PENDING_COLOR

    app = QApplication.instance() or QApplication(sys.argv[:1])
    config = {
        'subtitle': {'width_ratio': 0.6, 'original_font_size': 22,
                     'translation_font_size': 18},
        'translation': {'target_languages': ['zh']},
    }
    w = SubtitleWindow(config)

    # 原文先上屏，部分译文灰色先行
    w.add_subtitle({'type': 'seg_original', 'text': 'こんにちは', 'sentence_end': False})
    w.add_subtitle({'type': 'seg_translation_partial', 'translations': {'zh': '你好'}})
    markup = w.translation_label.text()
    assert '你好' in markup and PENDING_COLOR in markup, markup

    # 句完成转正：部分文本清除、进入已提交缓冲区
    w.add_subtitle({'type': 'seg_translation', 'translations': {'zh': '你好。'}})
    markup2 = w.translation_label.text()
    assert PENDING_COLOR not in markup2 and '你好。' in markup2, markup2
    assert w._trans_partial_text == ''

    # 上一分段句末 → 下一分段到来时清屏，流式部分译文一并清除
    w.add_subtitle({'type': 'seg_original', 'text': 'さようなら', 'sentence_end': True})
    w.add_subtitle({'type': 'seg_translation_partial', 'translations': {'zh': '再见'}})
    assert w._trans_partial_text == '再见'
    w.add_subtitle({'type': 'seg_original', 'text': 'また', 'sentence_end': False})
    assert w._trans_partial_text == ''
    assert w._orig_parts == ['また'] and w._trans_parts == []
    print("[通过] 浮窗部分译文渲染与换句清理")


if __name__ == "__main__":
    test_streamer_commit_with_punct()
    test_streamer_newline_boundary()
    test_streamer_no_punct_flush()
    test_streamer_partial_throttle()
    test_emitter_sentence_postprocess()
    test_emitter_lost_on_full()
    test_batch_streaming_events()
    test_batch_streaming_disabled()
    test_batch_no_punct_fallback()
    test_batch_merged_mode_untouched()
    test_batch_prompt_put_skipped()
    test_text_committer_sentences()
    test_backend_config_plumbing()
    test_subtitle_window_partial_translation()
    print("\n全部流式译文上屏测试通过 ✓")
    sys.exit(0)
