# import uuid
#
# from bench.data_models import Request
# from model.config import Config
# from enum import Enum, auto
# from dataclasses import dataclass
# from abc import ABC, abstractmethod
#
#
# class ModelRunner(ABC):
#
#     @abstractmethod
#     def prefill(self):
#         pass
#
#     @abstractmethod
#     def decode(self):
#         pass
#
#     @abstractmethod
#     def free(self):
#         pass
#
# class Engine:
#     def __init__(self, config: Config):
#         self.batch: list[Request] = []
#         self.config = config
#
#     def add_prompt(self, text: str):
#         req = Request(uuid.uuid4(), text, dict())
#         self.batch.append(req)
#
#     def get_batch_size(self):
#         return len(self.batch)
#
#     def get_prompts(self):
#         return [ req.prompt  for req in self.batch ]

