import argparse
from pathlib import Path

from PIL import Image
import torch

from model import load_model, predict, read_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--split', type=Path, default=Path(__file__).resolve().parents[1] / '01_Dataset/cvrp_test.txt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--precision', choices=['amp', 'fp32'], default='amp')
    args = parser.parse_args()
    names = read_split(args.split)
    for name in names:
        if not (args.images / name).is_file():
            raise FileNotFoundError(args.images / name)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names, 1):
        with Image.open(args.images / name) as image:
            mask = predict(model, image, device, amp=args.precision == 'amp')
        mask.save(args.output / (Path(name).stem + '.png'))
        if index % 20 == 0 or index == len(names):
            print(f'{index}/{len(names)}', flush=True)


if __name__ == '__main__':
    main()
