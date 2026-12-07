import argparse
import importlib.util
import json
import sys
from pathlib import Path


def run(mode):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    configuration_path = args.config.resolve()
    config = json.loads(configuration_path.read_text(encoding='utf-8-sig'))
    if mode not in config or not isinstance(config[mode], dict):
        parser.error('Configuration must contain the selected mode')
    settings = dict(config[mode])
    for key, value in list(settings.items()):
        if key.endswith('_dir') or key == 'weight_root':
            path = Path(value).expanduser()
            settings[key] = str((configuration_path.parent / path).resolve() if not path.is_absolute() else path)
    if args.describe:
        print(json.dumps({'mode': mode, 'model': 'Segformer', 'config': settings}, ensure_ascii=False, indent=2))
        return
    code = Path(__file__).resolve().parent / 'code'
    spec = importlib.util.spec_from_file_location('pseudo_' + mode, code / (mode + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    unknown = settings.keys() - module.CONFIG.keys()
    if unknown:
        parser.error('Unknown configuration fields: ' + ', '.join(sorted(unknown)))
    module.CONFIG.update(settings)
    if mode == 'train':
        module.set_seed(module.CONFIG['seed'])
    else:
        module.MODEL_CONFIGS = {'Segformer': {'weight_path': str(Path(module.CONFIG['weight_root']) / 'Segformer' / 'Segformer_best_iou.pth'), 'encoder_name': 'mit_b0'}}
    module.main()
