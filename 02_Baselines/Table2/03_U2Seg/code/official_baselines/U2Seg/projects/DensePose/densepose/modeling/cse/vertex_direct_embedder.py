

import pickle
import torch
from torch import nn

from detectron2.utils.file_io import PathManager

from .utils import normalize_embeddings


class VertexDirectEmbedder(nn.Module):
    pass


    def __init__(self, num_vertices: int, embed_dim: int):
        pass


        super(VertexDirectEmbedder, self).__init__()
        self.embeddings = nn.Parameter(torch.Tensor(num_vertices, embed_dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        pass


        self.embeddings.zero_()

    def forward(self) -> torch.Tensor:
        pass


        return normalize_embeddings(self.embeddings)

    @torch.no_grad()
    def load(self, fpath: str):
        pass


        with PathManager.open(fpath, "rb") as hFile:
            data = pickle.load(hFile)
            for name in ["embeddings"]:
                if name in data:
                    getattr(self, name).copy_(
                        torch.tensor(data[name]).float().to(device=getattr(self, name).device)
                    )
