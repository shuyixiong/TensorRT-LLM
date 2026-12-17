# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TRTLLM_WORKER_DISABLE_GC is honoured by every executor worker, MPI and Ray."""

import gc
import inspect

import pytest

from tensorrt_llm.executor.utils import maybe_disable_worker_gc


@pytest.fixture
def restore_gc():
    enabled = gc.isenabled()
    yield
    if enabled:
        gc.enable()
    else:
        gc.disable()


@pytest.mark.parametrize("value", [None, "0", ""])
def test_gc_stays_on_unless_requested(monkeypatch, restore_gc, value):
    if value is None:
        monkeypatch.delenv("TRTLLM_WORKER_DISABLE_GC", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_WORKER_DISABLE_GC", value)
    gc.enable()
    assert maybe_disable_worker_gc() is False
    assert gc.isenabled()


def test_gc_off_when_requested(monkeypatch, restore_gc):
    monkeypatch.setenv("TRTLLM_WORKER_DISABLE_GC", "1")
    monkeypatch.setenv("TORCH_DYNAMO_RUN_GC_AFTER_COMPILE", "1")
    gc.enable()
    assert maybe_disable_worker_gc() is True
    assert not gc.isenabled()


def test_dynamo_post_compile_gc_off_with_worker_gc(monkeypatch, restore_gc):
    torch_dynamo_config = pytest.importorskip("torch._dynamo.config")
    monkeypatch.setenv("TRTLLM_WORKER_DISABLE_GC", "1")
    monkeypatch.delenv("TORCH_DYNAMO_RUN_GC_AFTER_COMPILE", raising=False)
    monkeypatch.setattr(torch_dynamo_config, "run_gc_after_compile", True)
    maybe_disable_worker_gc()
    assert torch_dynamo_config.run_gc_after_compile is False


@pytest.mark.parametrize("module_name, owner", [
    ("tensorrt_llm.executor.worker", "worker_main"),
    ("tensorrt_llm.executor.ray.gpu_worker", "RayGPUWorker.__init__"),
])
def test_both_worker_paths_call_the_helper(module_name, owner):
    """The MPI worker and the Ray GPU worker both apply the setting."""
    module = pytest.importorskip(module_name)
    obj = module
    for part in owner.split("."):
        obj = getattr(obj, part)
    assert "maybe_disable_worker_gc()" in inspect.getsource(obj)
