import argparse
import csv
import hashlib
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['uav', 'rice'], required=True)
    p.add_argument('--split', choices=['train', 'test'], required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--masks', type=Path, required=True)
    p.add_argument('--names', type=Path)
    a = p.parse_args()
    root = a.data.resolve()
    images = a.images.resolve()
    masks = a.masks.resolve()
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    def index(folder):
        result = {}
        for file in sorted(folder.iterdir()):
            if file.is_file() and file.suffix.lower() in extensions:
                if file.stem in result:
                    raise ValueError('Duplicate image stem: ' + file.stem)
                result[file.stem] = file
        return result

    xs, ys = index(images), index(masks)
    names = [Path(x.strip()).stem for x in a.names.read_text(encoding='utf-8-sig').splitlines() if x.strip()] if a.names else sorted(xs)
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate image IDs')
    rows = []
    for name in names:
        x, y = xs[name], ys[name]
        rows.append(dict(image_id=name, image_relative_path=x.relative_to(root).as_posix(), gt_relative_path=y.relative_to(root).as_posix(), image_sha256=digest(x), gt_sha256=digest(y)))
    filename = 'rice_train_pool.csv' if a.dataset == 'rice' and a.split == 'train' else a.dataset + '_' + a.split + '.csv'
    out = Path(__file__).resolve().parents[1] / 'manifests' / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == '__main__':
    main()
