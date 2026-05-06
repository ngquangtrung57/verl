# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import logging

import numpy as np
import uvicorn
from fastapi import FastAPI

logger = logging.getLogger(__file__)


def get_max_position_embeddings(hf_config) -> int:
    max_len = getattr(hf_config, "max_position_embeddings", None)
    if max_len is None:
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            max_len = getattr(text_config, "max_position_embeddings", None)

    if max_len is None:
        raise ValueError("max_position_embeddings not found in HFModelConfig!")
    return int(max_len)


class _UvicornServerAutoPort(uvicorn.Server):
    """Uvicorn Server that reports the system-assigned port when port=0."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.actual_port: int | None = None
        self._startup_done: asyncio.Event = asyncio.Event()

    async def startup(self, sockets=None) -> None:
        try:
            await super().startup(sockets=sockets)
            if self.servers and self.config.port == 0:
                sock = self.servers[0].sockets[0]
                self.actual_port = sock.getsockname()[1]
            else:
                self.actual_port = self.config.port
        finally:
            self._startup_done.set()

    async def get_port(self) -> int | None:
        await self._startup_done.wait()
        return self.actual_port


async def run_uvicorn(app: FastAPI, server_args, server_address) -> tuple[int, asyncio.Task]:
    app.server_args = server_args
    config = uvicorn.Config(app, host=server_address, port=0, log_level="warning")
    server = _UvicornServerAutoPort(config)
    server_task = asyncio.create_task(server.serve())
    server_port = await server.get_port()
    if server_port is None:
        # server.startup() failed. await the task to re-raise exception from server.serve()
        await server_task

        # Fails on unexpected situation.
        raise RuntimeError("Unexpected: HTTP server started without reporting listened port")
    logger.info(f"HTTP server started on port {server_port}")
    return server_port, server_task


async def ensure_async_iterator(iterable):
    """Convert an iterable to an async iterator."""
    if hasattr(iterable, "__aiter__"):
        async for item in iterable:
            yield item
    else:
        for item in iterable:
            yield item


def qwen2_5_vl_dedup_image_tokens(prompt_ids: list[int], processor):
    """Deduplicate consecutive image tokens in prompt_ids for Qwen2.5-VL, since vLLM will replicate the
    <|image_pad|> and <|video_pad|> token by image_data.
    For example,
    ```
    <|vision_start|><|image_pad|><|image_pad|>...<|image_pad|><|vision_end|>
    =>
    <|vision_start|><|image_pad|><|vision_end|>
    ```

    For Qwen3-VL, the HF processor pre-expands videos into per-frame blocks (one
    <vision_start>...<vision_end> span per frame, with timestamps in between).
    Plain consecutive-pad dedup leaves K stray <vision_start> <pad> <vision_end>
    blocks (one per frame) — vLLM's PromptReplacement then expands only the FIRST
    block per video item, leaving K-1 stray <video_pad> tokens whose mask exceeds
    the vision encoder output (masked_scatter assertion in qwen3_vl forward).

    For Qwen3-VL we therefore collapse ALL per-frame video blocks into a SINGLE
    <vision_start><video_pad><vision_end> per video so vLLM's single replacement
    matches exactly. This currently assumes one video per prompt.
    """
    if processor is None or not hasattr(processor, "image_processor"):
        return prompt_ids
    if "Qwen2VLImageProcessor" not in processor.image_processor.__class__.__name__:
        return prompt_ids

    is_qwen3vl = "Qwen3VL" in processor.__class__.__name__
    arr = np.array(prompt_ids)

    if is_qwen3vl:
        # For Qwen3-VL videos, the HF processor pre-expands one video into
        # K per-frame <vision_start>...<vision_end> spans (K = grid_thw[0]).
        # Collapse all consecutive video spans into a single <vs, vp, ve> first.
        vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        vp_id = processor.video_token_id
        vs_pos = np.where(arr == vs_id)[0]
        ve_pos = np.where(arr == ve_id)[0]
        if len(vs_pos) > 0 and len(vs_pos) == len(ve_pos):
            is_video_block = [
                bool(np.any(arr[s + 1 : e] == vp_id))
                for s, e in zip(vs_pos, ve_pos)
            ]
            if any(is_video_block):
                first_vid = is_video_block.index(True)
                last_vid = len(is_video_block) - 1 - is_video_block[::-1].index(True)
                head = arr[: vs_pos[first_vid]].tolist()
                tail = arr[ve_pos[last_vid] + 1 :].tolist()
                arr = np.array(head + [int(vs_id), int(vp_id), int(ve_id)] + tail)

    # Standard dedup: collapse consecutive image_pad / video_pad runs to one.
    # Needed for Qwen2/2.5-VL and for Qwen3-VL image-only prompts (where the HF
    # processor expands <|image_pad|> in-place so consecutive pads need dedup).
    mask = np.ones(len(arr), dtype=bool)
    is_value = (arr == processor.image_token_id) | (arr == processor.video_token_id)
    mask[1:] &= ~(is_value[1:] & is_value[:-1])
    return arr[mask].tolist()
