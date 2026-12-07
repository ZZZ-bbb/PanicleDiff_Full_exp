


from pathlib import Path
import argparse
import csv
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def image_files(directory):
    if not directory.is_dir():
        raise ValueError(f'Image directory not found: {directory}')
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
    stems = [p.stem for p in files]
    if len({s.casefold() for s in stems}) != len(stems):
        raise ValueError(f'Duplicate image stems in {directory}')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', type=Path, default=PACKAGE / '06_Original_Images' / 'test')
    parser.add_argument('--gt-dir', type=Path, default=PACKAGE / '05_Ground_Truth' / 'test')
    parser.add_argument('--output-dir', type=Path, help='New output folder outside this materials package')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and show settings; do not run methods')
    args = parser.parse_args()
    if not args.check_only and args.output_dir is None:
        parser.error('--output-dir is required unless --check-only is used')
    with (PACKAGE / '01_RiceP_Splits' / 'RiceP_test.csv').open(encoding='utf-8-sig', newline='') as f:
        expected = {row['image_name'] for row in csv.DictReader(f)}
    if len(expected) != 91:
        raise ValueError('Expected the packaged 91-image RiceP test split')
    images = image_files(args.image_dir)
    masks = image_files(args.gt_dir)
    if {p.name for p in images} != expected:
        raise ValueError('RGB filenames do not exactly match RiceP_test.csv')
    if {p.stem for p in masks} != {Path(name).stem for name in expected}:
        raise ValueError('GT filenames do not exactly match the RiceP test image stems')

    config = json.loads((HERE / 'ricep_config.json').read_text(encoding='utf-8-sig'))
    config['eval_img_dir'] = str(args.image_dir.resolve())
    config['eval_mask_dir'] = str(args.gt_dir.resolve())
    if args.output_dir is not None:
        output = args.output_dir.resolve()
        for source in (PACKAGE.resolve(), args.image_dir.resolve(), args.gt_dir.resolve()):
            if output == source or source in output.parents or output in source.parents:
                raise ValueError('Use an output folder separate from this package and the inputs')
        if output.exists():
            raise ValueError('Output already exists; choose a new directory')
        config['output_root'] = str(output)
    if args.check_only:
        print(json.dumps({'status': 'inputs_verified', 'images': len(images), 'masks': len(masks),
                          'methods': ['Otsu_LabB', 'HSV_MatureRice', 'YellowIndex', 'GrabCut_MatureRice',
                                      'RGB_KMeans', 'LabXY_KMeans', 'ResNet50_KMeans', 'DINOv2_KMeans'],
                          'inference_run': False, 'config': config}, indent=2, ensure_ascii=True))
        return
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    source = HERE / 'ricep_table1_methods.py'
    spec = importlib.util.spec_from_file_location('_ricep_table1_original', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.CONFIG.clear()
    module.CONFIG.update(config)
    module.main()


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
