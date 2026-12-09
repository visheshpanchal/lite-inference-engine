from collections import deque
from dataclasses import dataclass, field

import torch

from bench.data_models import Chunk, Request, Status
from bench.inference import Inference
from bench.kv_cache import ContinuousKVCache, KVCacheConfig
from model.config import Config as ModelConfig
import time


@dataclass
class ContinuousBatchConfig:
    batch_size: int = field(default=16)          # max request
    max_seq_len: int = field(default=2048)      # prompt + output tokens per slot




class ContinuousBatchScheduler:
    """
    Continuous Batch Scheduler.
    """

    def __init__(self, model_config: ModelConfig, batch_config: ContinuousBatchConfig):
        self.model_cfg = model_config
        self.scheduler_cfg = batch_config
        self.waiting_queue: deque[Request] = deque()
        self.still_processing: list[Request] = []
        self.finished: list[Request] = []
        self._inference = Inference(config=model_config)

        self.batch = self.create_batch()

    def create_batch(self) -> ContinuousKVCache:
        """KV cache with one slot per batch row, allocated once for the scheduler's lifetime."""
        return ContinuousKVCache(KVCacheConfig(
            num_layers=self.model_cfg.num_layers,
            batch_size=self.scheduler_cfg.batch_size,
            num_heads=self.model_cfg.num_kv_heads,
            head_dim=self.model_cfg.head_dim,
            max_seq_len=self.scheduler_cfg.max_seq_len,
            device=torch.device(self.model_cfg.device),
            dtype=self.model_cfg.dtype,
        ))

    def wait(self) -> bool:
        """Return true something waiting or something running."""
        return len(self.waiting_queue) > 0 or len(self.still_processing) > 0

    def add_requests(self, requests: list[Request | str]):
        for request in requests:
            if isinstance(request, str):
                request = Request(prompt=request)
            if request.metrics.t_send == 0.0:
                request.metrics.t_send = time.perf_counter()
            request.prompt_token_ids = self._inference.encode(request.prompt)
            request.status = Status.WAITING
            self.waiting_queue.append(request)


    def add_token(self, request: Request, token_id: int) -> Chunk:
        """
        Add token_id to request.
        """
        now = time.perf_counter()
        text = self._inference.decode_token(token_id)
        request.output_token_ids.append(token_id)
        request.output_text += text

        if token_id in request.eos_token_ids:
            request.finish_reason = "stop"
        elif len(request.output_token_ids) >= request.max_new_tokens:
            request.finish_reason = "length"
        elif request.num_tokens >= self.scheduler_cfg.max_seq_len:
            request.finish_reason = "max_seq_len"

        # Metrics Update
        metrics = request.metrics
        if metrics.n_out == 0:
            metrics.t_1 = now
        metrics.n_out += 1
        metrics.t_i.append(now)
        if request.finish_reason is not None:
            metrics.t_n = now

        return Chunk(request.request_id, text, token_id,
                     finished=request.finish_reason is not None, finish_reason=request.finish_reason)

    def _check(self):
        for req in [r for r in self.still_processing if r.finish_reason is not None]:
            req.status = Status.COMPLETED
            self.batch.free(req.slot)
            req.slot = None
            req.metrics.t_end = time.perf_counter()
            self.still_processing.remove(req)
            self.finished.append(req)

    def prefill(self) -> list[Chunk]:
        """
        Prefill Stage if KV Cache space available.
        """
        chunks = []
        while self.waiting_queue and self.batch.has_free_slot():
            req = self.waiting_queue.popleft()
            if len(req.prompt_token_ids) >= self.scheduler_cfg.max_seq_len:
                req.status = Status.COMPLETED
                req.finish_reason =  "long_prompt"
                req.metrics.t_end = time.perf_counter()
                self.finished.append(req)
                chunks.append(Chunk(req.request_id, "", -1, True, req.finish_reason))
                continue

            req.slot = self.batch.allocate()
            req.status = Status.RUNNING
            self.still_processing.append(req)  # Updated in still processing so it won't be go out in loop

            first_token = self._inference.prefill(req, self.batch)
            chunks.append(self.add_token(req, first_token))
        return chunks

    def decode(self) -> list[Chunk]:
        running = [r for r in self.still_processing if r.finish_reason is None]
        if not running:
            return []
        next_tokens = self._inference.decode(running, self.batch)
        return [self.add_token(req, tok) for req, tok in zip(running, next_tokens)]

    def get_chunk_batch(self) -> list[Chunk]:
        chunks = self.prefill()
        self._check()          # requests that finished right after prefill
        chunks += self.decode()
        self._check()          # free slots for the next step
        return chunks
