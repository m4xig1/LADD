"""
contains some basic utills for multi gpu learning and config parsing
"""


import os, random, sys
import torch
import torch.distributed as dist
from typing import Dict, Any, List
import yaml
import logging


def ddp_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()

def ddp_rank() -> int:
    return dist.get_rank() if ddp_is_initialized() else 0

def ddp_world_size() -> int:
    return dist.get_world_size() if ddp_is_initialized() else 1

def is_rank0() -> bool:
    return ddp_rank() == 0

def ddp_barrier():
    if ddp_is_initialized():
        dist.barrier()

def ddp_init(backend="nccl"):
    if ddp_is_initialized():
        return
    # torchrun sets these
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend=backend, init_method="env://")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    else:
        pass

def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def deep_update(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) 
    return cfg


def make_logger(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("ladd")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")

    if is_rank0():
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# class TBLogger:
#     def __init__(self, save_dir: str, rank: int = 0):
#         self.rank = rank
#         from torch.utils.tensorboard import SummaryWriter

#         self.writer = SummaryWriter(save_dir) if rank == 0 else None

#     def log_scalar(self, name: str, value: float, step: int):
#         if self.writer:
#             self.writer.add_scalar(name, value, step)

# class CSVLogger:
#     def __init__(self, path: str):
#         self.path = path
#         self._header_written = os.path.exists(path)

#     def log(self, row: Dict[str, Any]):
#         if not is_rank0():
#             return
#         os.makedirs(os.path.dirname(self.path), exist_ok=True)
#         keys = list(row.keys())
#         if not self._header_written:
#             with open(self.path, "w", encoding="utf-8") as f:
#                 f.write(",".join(keys) + "\n")
#             self._header_written = True
#         with open(self.path, "a", encoding="utf-8") as f:
#             f.write(",".join(str(row[k]) for k in keys) + "\n")
