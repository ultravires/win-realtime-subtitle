#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""字幕浮窗三段式展示（上一句原文/译文 + 当前识别原文）冒烟测试。

驱动 add_subtitle 走完流式/合并/空句端点等场景，断言上一句区的晋升与
显隐行为，并把关键状态截图到临时目录供人工核对视觉效果。
测试期间屏幕上会短暂出现字幕浮窗（约几秒）。
"""

import os
import sys
import tempfile

from PyQt6.QtWidgets import QApplication

from utils.helpers import load_config
from danmaku.subtitle_window import SubtitleWindow


def main():
    config = load_config("config/config.yaml")
    app = QApplication(sys.argv[:1])
    window = SubtitleWindow(config)
    window.show()

    out_dir = tempfile.mkdtemp(prefix="subtitle_threeline_")
    shots = []

    def snap(tag: str):
        app.processEvents()
        path = os.path.join(out_dir, f"{tag}.png")
        window.grab().save(path)
        shots.append((tag, path))
        print(f"[{tag}] 窗口高度={window.height()}px")
        print(f"  prev_orig  visible={window.prev_original_label.isVisible()} "
              f"text={window.prev_original_label.text()[:60]!r}")
        print(f"  prev_trans visible={window.prev_translation_label.isVisible()} "
              f"text={window.prev_translation_label.text()[:60]!r}")
        print(f"  curr_orig  text={window.original_label.text()[:80]!r}")
        print(f"  curr_trans text={window.translation_label.text()[:80]!r}")

    add = window.add_subtitle

    # ---- 场景 A：第一句流式（两小句 + 各自译文），上一句区应隐藏 ----
    add({'type': 'seg_original', 'text': '今天天气真好', 'sentence_end': False})
    add({'type': 'seg_translation', 'translations': {'en': 'The weather is really nice today'}})
    add({'type': 'seg_original', 'text': '我们出去散步吧', 'sentence_end': True})
    add({'type': 'seg_translation', 'translations': {'en': "Let's go out for a walk"}})
    snap("A_first_sentence")
    assert not window.prev_original_label.isVisible(), "首句时上一句区不应显示"
    assert '今天天气真好' in window.original_label.text()

    # ---- 场景 B：第二句第一个小句到来 → 句一整体晋升为上一句；带 ghost ----
    add({'type': 'seg_partial', 'text': '接下来我们看看'})
    add({'type': 'seg_original', 'text': '接下来我们看看公园里的花', 'sentence_end': False})
    add({'type': 'seg_translation', 'translations': {'en': 'Next let us look at the flowers in the park'}})
    snap("B_promoted")
    prev_orig = window.prev_original_label.text()
    prev_trans = window.prev_translation_label.text()
    assert window.prev_original_label.isVisible(), "晋升后上一句原文应显示"
    assert window.prev_translation_label.isVisible(), "晋升后上一句译文应显示"
    assert '今天天气真好' in prev_orig and '我们出去散步吧' in prev_orig, \
        f"上一句原文不完整: {prev_orig}"
    assert 'nice today' in prev_trans and 'walk' in prev_trans, \
        f"上一句译文不完整: {prev_trans}"
    assert '公园里的花' in window.original_label.text()
    assert '接下来我们看看' in window.original_label.text()  # ghost 已被 seg_original 转正

    # ---- 场景 C：句二收尾 + 合并格式整句 → 句二晋升，当前行显示整句 ----
    add({'type': 'seg_original', 'text': '花丛旁边有很多人在拍照', 'sentence_end': True})
    add({'type': 'seg_translation', 'translations': {'en': 'Many people are taking photos by the flowers'}})
    add({'original': '最后他们决定去喝咖啡', 'translations': {'en': 'Finally they decided to grab coffee'}})
    snap("C_merged_promote")
    prev_orig = window.prev_original_label.text()
    assert '公园里的花' in prev_orig and '花丛旁边' in prev_orig, \
        f"合并句到来前上一句应为句二: {prev_orig}"
    assert 'photos' in window.prev_translation_label.text()
    assert '喝咖啡' in window.original_label.text()

    # ---- 场景 D：空句末端点（无稳定文本）→ 上一句不被清空；新句不覆盖 ----
    add({'type': 'seg_original', 'text': '', 'sentence_end': True})
    add({'type': 'seg_original', 'text': '新的一句开始了', 'sentence_end': False})
    snap("D_empty_endpoint")
    assert '喝咖啡' in window.prev_original_label.text(), \
        "空句端点不应清空上一句展示"
    assert '新的一句开始了' in window.original_label.text()

    # ---- 场景 E：长句晋升后超长截断 ----
    add({'type': 'seg_original', 'text': '这是一段非常长的句子' * 30, 'sentence_end': True})
    add({'type': 'seg_translation', 'translations': {'en': 'long ' * 80}})
    add({'type': 'seg_original', 'text': '新句', 'sentence_end': False})
    snap("E_long_clip")
    assert len(window.prev_original_label.text()) < 2000

    # ---- 场景 G：流式部分译文灰色内联同段（不另起一行），转正后无灰色 ----
    add({'type': 'seg_original', 'text': '流式测试句', 'sentence_end': False})
    add({'type': 'seg_translation_partial', 'translations': {'zh': '流式部分译'}})
    mark = window.translation_label.text()
    assert '流式部分译' in mark and '9e9e9e' in mark, f"部分译文未灰色先行: {mark}"
    assert '<br/>' not in mark, f"部分译文不应另起一行: {mark}"
    add({'type': 'seg_translation', 'translations': {'zh': '流式部分译文。'}})
    mark2 = window.translation_label.text()
    assert '9e9e9e' not in mark2 and '流式部分译文。' in mark2, f"转正异常: {mark2}"
    snap("G_inline_partial")

    # ---- 场景 F：清空 ----
    window.clear_all_subtitles()
    snap("F_cleared")
    assert not window.prev_original_label.isVisible()
    assert window.original_label.text() == ""

    print("\n截图目录:", out_dir)
    for tag, path in shots:
        print(f"  {tag}: {path}")
    print("三段式字幕冒烟测试通过")


if __name__ == "__main__":
    main()
