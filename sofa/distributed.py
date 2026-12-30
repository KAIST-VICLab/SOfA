import os

import torch
import torch.distributed as dist


def setup():
    """Joins the process group of torchrun, if there is one. Returns the device, the rank and the world size."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        device, backend = torch.device("cuda", local_rank), "nccl"
    else:
        device, backend = torch.device("cpu"), "gloo"
    if "RANK" not in os.environ:
        return device, 0, 1
    dist.init_process_group(backend)
    return device, dist.get_rank(), dist.get_world_size()
