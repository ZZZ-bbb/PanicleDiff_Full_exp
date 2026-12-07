


import csv
from enum import Enum
import logging
import os
from typing import Any, Callable, List, Optional, Tuple, Union, Dict

import numpy as np

from ..extended import ExtendedVisionDataset
from ..decoders import DecoderType

logger = logging.getLogger("dinov2")

CELL_TYPE = [
    "BJ",
    "LHCN-M2",
    "RH-30",
    "SH-SY5Y",
    "U-2 OS",
    "ASC TERT1",
    "HaCaT",
    "A-431",
    "U-251 MG",
    "HEK 293",
    "A549",
    "RT4",
    "HeLa",
    "MCF7",
    "PC-3",
    "hTERT-RPE1",
    "SK-MEL-30",
    "EFO-21",
    "AF22",
    "HEL",
    "Hep G2",
    "HUVEC TERT2",
    "THP-1",
    "CACO-2",
    "JURKAT",
    "RPTEC TERT1",
    "SuSa",
    "REH",
    "HDLM-2",
    "K-562",
    "hTCEpi",
    "NB-4",
    "HAP1",
    "OE19",
    "SiHa",
]

PROTEIN_LOCALIZATION = [
    "nucleoplasm",
    "nuclear membrane",
    "nucleoli",
    "nucleoli fibrillar center",
    "nuclear speckles",
    "nuclear bodies",
    "endoplasmic reticulum",
    "golgi apparatus",
    "peroxisomes",
    "endosomes",
    "lysosomes",
    "intermediate filaments",
    "actin filaments",
    "focal adhesion sites",
    "microtubules",
    "microtubule ends",
    "cytokinetic bridge",
    "mitotic spindle",
    "microtubule organizing center",
    "centrosome",
    "lipid droplets",
    "plasma membrane",
    "cell junctions",
    "mitochondria",
    "aggresome",
    "cytosol",
    "cytoplasmic bodies",
    "rods & rings",
]


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"
    SSL = "ssl"


def get_csv_fpath(split):
    pass

    if split == _Split.TRAIN.value.upper() or split == _Split.TRAIN or split == "TRAIN":
        return "whole_images_512_train.csv"
    elif split == _Split.VAL.value.upper() or split == _Split.VAL or split == "VAL":
        return "whole_images_512_test.csv"


class _WildCard(Enum):
    NONE = "none"
    SEPARATECHANNELS = "separate_channels"


class _Mode(Enum):
    pass


    ALL = "all"
    PROTEIN_LOCALIZATION = "protein_localization"
    CELL_TYPE = "cell_type"

    @property
    def nb_labels(self):
        if self == _Mode.CELL_TYPE:
            return len(CELL_TYPE)
        elif self == _Mode.PROTEIN_LOCALIZATION:
            return len(PROTEIN_LOCALIZATION)
        else:
            return None


def _list_images_from_csv(img_path, csv_path):
    L = []
    with open(csv_path) as filename:
        reader = csv.DictReader(filename)
        for row in reader:
            L.append(os.path.join(img_path, row["ID"] + ".png"))
    return L


def _load_file_names_and_labels_ssl(
    root: str,
) -> Tuple[List[str], List[Any]]:

    curr_img_path = os.path.join(root, "normalized_data")
    csv_train_ssl = os.path.join(root, "whole_images_names.csv")
    image_paths = _list_images_from_csv(curr_img_path, csv_train_ssl)
    labels = [i for i in range(len(image_paths))]
    return image_paths, labels


def _load_file_names_and_labels(
    root: str,
    split: _Split,
    mode: _Mode,
) -> Tuple[List[str], List[Any], np.ndarray]:

    data_path = os.path.join(root, "512_whole_images")
    csv_fpath = os.path.join(root, get_csv_fpath(split))

    image_paths = []
    labels = []

    with open(csv_fpath) as filename:
        reader = csv.DictReader(filename)
        for row in reader:

            add_sample = True
            if mode != _Mode.PROTEIN_LOCALIZATION.value.upper():

                if row["cell_type"] in CELL_TYPE:
                    cell_type = CELL_TYPE.index(row["cell_type"])
                else:
                    cell_type = np.nan

            if mode != _Mode.CELL_TYPE.value.upper():

                prot_loc = np.zeros(len(PROTEIN_LOCALIZATION), dtype=np.int_)
                for k in range(len(PROTEIN_LOCALIZATION)):
                    if row[PROTEIN_LOCALIZATION[k]] == "True":
                        prot_loc[k] = 1
                if prot_loc.max() < 0.5:
                    add_sample = False

            if add_sample:
                if mode == _Mode.PROTEIN_LOCALIZATION.value.upper():
                    labels.append(prot_loc)
                elif mode == _Mode.CELL_TYPE.value.upper():
                    labels.append(cell_type)
                else:
                    labels.append({"prot_loc": prot_loc, "cell_type": cell_type})

                candidate_path = os.path.join(data_path, row["file"].split("/")[-1])
                if os.path.exists(candidate_path):
                    image_paths.append(candidate_path)
                else:
                    candidate_path = os.path.join(
                        data_path, row["file"].split("/")[-1].split(".")[0] + ".tiff"
                    )
                    if os.path.exists(candidate_path):
                        image_paths.append(candidate_path)
                    else:
                        raise FileNotFoundError(f"File {candidate_path} not found.")

        return image_paths, labels


class HPAFoV(ExtendedVisionDataset):
    Split = Union[_Split]
    Mode = Union[_Mode]
    WildCard = Union[_WildCard]

    def __init__(
        self,
        *,
        split: "HPAFoV.Split" = _Split.TRAIN,
        mode: "HPAFoV.Mode" = _Mode.ALL,
        wildcard: "HPAFoV.WildCard" = _WildCard.NONE,
        root: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        image_decoder_type: DecoderType = DecoderType.ChannelSelectDecoder,
        image_decoder_params: Dict[str, Any] = {},
        **kwargs: Any,
    ) -> None:
        super().__init__(
            root,
            transforms,
            transform,
            target_transform,
            image_decoder_type=image_decoder_type,
            image_decoder_params={
                "select_channel": True
                if wildcard == _WildCard.SEPARATECHANNELS or wildcard == "SEPARATE_CHANNELS"
                else False
            },
            **kwargs,
        )
        self.mode = mode
        self.split = split
        self.root = root
        self.wildcard = wildcard
        self.channel_adaptive = True
        if split == _Split.SSL.value.upper() or split == _Split.SSL or split == "SSL":
            self._image_paths, self._labels = _load_file_names_and_labels_ssl(root)
        else:
            self._image_paths, self._labels = _load_file_names_and_labels(root, self.split, self.mode)

        self._channels = np.repeat(np.array([[0, 1, 2, 3]]), len(self._image_paths), axis=0).tolist()

        if self.wildcard == _WildCard.SEPARATECHANNELS.value.upper():
            image_paths, labels, channels = self._image_paths, self._labels, self._channels
            channels = np.array(channels)

            C = channels.shape[1]
            channels = np.concatenate([channels[:, i] for i in range(C)])
            self._channels = np.expand_dims(channels, 1).tolist()
            self.image_paths = image_paths * C
            self.labels = labels * C

    def get_image_relpath(self, index: int) -> str:
        return self._image_paths[index]

    def get_image_data(self, index: int) -> bytes:
        image_relpath = self.get_image_relpath(index)
        image_full_path = os.path.join(self.root, image_relpath)
        with open(image_full_path, mode="rb") as f:
            image_data = f.read()
        if self.channel_adaptive:
            channels = self._channels[index]
            return image_data + bytes(channels) + (len(channels)).to_bytes(1, byteorder="big")
        else:
            return image_data

    def get_target(self, index: int) -> Any:
        return self._labels[index]

    def get_targets(self) -> np.ndarray:
        return np.array(self._labels)

    def __len__(self) -> int:
        return len(self._image_paths)
