


from typing import Any

from fvcore.common.checkpoint import Checkpointer, PeriodicCheckpointer
from torch import nn

import dinov2.distributed as dist


class PeriodicCheckpointerWithCleanup(PeriodicCheckpointer):
    @property
    def does_write(self) -> bool:
        pass
        return self.checkpointer.save_dir and self.checkpointer.save_to_disk

    def save_best(self, **kwargs: Any) -> None:
        pass
        self.checkpointer.save(f"{self.file_prefix}_best", **kwargs)

    def has_checkpoint(self) -> bool:
        return self.checkpointer.has_checkpoint()

    def get_checkpoint_file(self) -> str:
        return self.checkpointer.get_checkpoint_file()

    def load(self, path: str, checkpointables=None) -> dict[str, Any]:
        return self.checkpointer.load(path=path, checkpointables=checkpointables)

    def step(self, iteration: int, **kwargs: Any) -> None:
        if not self.does_write:
            return
        super().step(iteration=iteration, **kwargs)


def resume_or_load(checkpointer: Checkpointer, path: str, *, resume: bool = True) -> dict[str, Any]:
    pass


    if resume and checkpointer.has_checkpoint():
        path = checkpointer.get_checkpoint_file()
    return checkpointer.load(path)


def build_periodic_checkpointer(
    model: nn.Module,
    save_dir="",
    *,
    period: int,
    max_iter=None,
    max_to_keep=None,
    **checkpointables: Any,
) -> PeriodicCheckpointerWithCleanup:
    pass
    checkpointer = Checkpointer(model, save_dir, **checkpointables, save_to_disk=dist.is_main_process())
    return PeriodicCheckpointerWithCleanup(checkpointer, period, max_iter=max_iter, max_to_keep=max_to_keep)
