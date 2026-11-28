#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单实例互斥锁的单元测试，不加载任何模型。

同一进程内重复 CreateMutexW 同名对象同样命中 ERROR_ALREADY_EXISTS，
因此进程内即可验证"第二次获取被拒绝"；--allow-multiple 必须无条件放行。

运行: python test_single_instance.py
"""
import sys


def test_first_acquire_succeeds():
    from main import _acquire_instance_lock
    assert _acquire_instance_lock() is True
    print("[通过] 首次获取单实例锁成功")


def test_second_acquire_blocked():
    from main import _acquire_instance_lock
    assert _acquire_instance_lock() is False
    print("[通过] 第二次获取被拒绝（重复启动会被拦截）")


def test_allow_multiple_bypasses():
    from main import _acquire_instance_lock
    assert _acquire_instance_lock(allow_multiple=True) is True
    print("[通过] --allow-multiple 无条件放行")


if __name__ == "__main__":
    test_first_acquire_succeeds()
    test_second_acquire_blocked()
    test_allow_multiple_bypasses()
    print("\n全部单实例锁测试通过 ✓")
    sys.exit(0)
