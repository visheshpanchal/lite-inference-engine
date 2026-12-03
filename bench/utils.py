
import torch


class CudaSync:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return False