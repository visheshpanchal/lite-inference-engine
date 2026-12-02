from transformers import AutoTokenizer
from model.qwen3 import Qwen3CausalLM
from model.config import Config

from safetensors import safe_open
import torch

MODEL = "Qwen/Qwen3-0.6B"
MODEL_PATH = "PATH_OF_WEIGHTS"
config = Config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

with safe_open(MODEL_PATH, framework="pt") as safe_model:
    model = Qwen3CausalLM(config).to(device=DEVICE, dtype=DTYPE)
    tensor = safe_model.get_tensors()
    model.load_state_dict(tensor)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tokens = tok("Hello World. I need you help.").input_ids
    tokens = torch.tensor(tokens, device=DEVICE).unsqueeze(0)
    tokens = model.generate(tokens)
    ls = tok.decode(tokens)
    for string in ls:
        print(string)
    pass
