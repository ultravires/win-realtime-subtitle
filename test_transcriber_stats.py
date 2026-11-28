#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""转写管线统计计数（可观测性）的单元测试，不加载任何模型。

用合成音频块直接驱动 WhisperTranscriber 的块处理路径（model=None 时
_transcribe_audio 内部异常被捕获返回空串），验证各静默丢弃通道都有计数、
周期统计日志能归零重报。
"""

import time

from transcription.whisper_transcriber import WhisperTranscriber


def make_config() -> dict:
    return {
        'whisper': {
            'device': 'cpu', 'compute_type': 'int8', 'model_size': 'tiny',
            'language': 'ja', 'beam_size': 1,
            'max_window_sec': 3.0, 'silence_flush_sec': 0.8,
        },
        'audio': {'chunk_duration': 0.15, 'volume_threshold': 30, 'sample_rate': 16000},
        'vad': {},  # 不加载：available=False，回退音量阈值路径
    }


def chunk(peak: int, seconds: float = 0.15) -> dict:
    """合成一块 16kHz s16le 音频，振幅即峰值"""
    import numpy as np
    samples = (np.ones(int(16000 * seconds), dtype=np.int16) * peak).tobytes()
    return {'data': samples, 'timestamp': time.time()}


def main():
    w = WhisperTranscriber(make_config())
    tq = []

    # ---- 低于音量阈值的块 → below_volume 计数，不入窗 ----
    for _ in range(10):
        w._handle_chunk(chunk(5), tq)
    assert w._stats['chunks'] == 10 and w._stats['below_volume'] == 10
    assert w._window == [], "静音块不应入窗"

    # ---- 连续响亮块填满 3.0s 窗口 → 触发转写；model=None → 识别空结果 ----
    for _ in range(20):  # 20 × 0.15s = 3.0s
        w._handle_chunk(chunk(3000), tq)
    assert w._stats['flushed'] == 1, f"窗口应达到上限触发转写: {w._stats}"
    assert w._stats['asr_empty'] == 1, f"无模型应计为空结果: {w._stats}"
    assert w._stats['emitted'] == 0
    assert w._window == [], "转写后窗口应清空"

    # ---- 周期统计日志：输出后归零 ----
    w._log_stats_delta(time.time())
    assert all(v == 0 for v in w._stats.values()), f"统计未归零: {w._stats}"

    # ---- 全零周期不输出（持续静音时不刷屏）——通过 stats_ts 回拨模拟 ----
    w._stats_ts = time.time() - w.stats_interval
    w._log_stats_delta(time.time() + w.stats_interval)  # 直接调用，验证不抛异常

    print("[通过] 转写统计计数与周期归零")


if __name__ == "__main__":
    main()
