"""Restore ignored website assets from local pipeline outputs without training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Phase 5 run directory (for a rebuilt experiment)')
    parser.add_argument('--analysis', type=Path, help='Matching Phase 6 output directory')
    parser.add_argument('--check', action='store_true', help='Validate sources without copying')
    args = parser.parse_args()
    website = ROOT / 'website_files'
    manifest_path = website / 'artifact_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    sources = {}
    for target, entry in manifest.items():
        source = ROOT / entry['source']
        if args.run and target.startswith('models/'):
            source = ROOT / args.run / 'train/original' / Path(target).stem / 'model.joblib'
        elif args.run and target == 'config/frozen.json':
            source = ROOT / args.run / 'frozen.json'
        elif args.analysis and target == 'config/uncertainty.json':
            source = ROOT / args.analysis / 'uncertainty.json'
        sources[target] = source
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        parser.error('Missing pipeline outputs:\n' + '\n'.join(missing))
    # Check the website selection before modifying any artifacts.
    frozen = json.loads(sources['config/frozen.json'].read_text())
    if Path(frozen['job']).name != 'xgboost-raw-0':
        parser.error('This website expects xgboost-raw-0 as the selected model. A different winner requires updating backend.MODELS and recommendation labels.')
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest(sources['models/xgboost-raw-0.joblib']) != frozen['model_sha256']:
        parser.error('Selected model hash does not match frozen.json')
    if args.check:
        print(f'All {len(sources)} source artifacts exist; frozen model hash matches. No files changed.')
        return
    for target, source in sources.items():
        destination = website / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest[target] = {'source': str(source.relative_to(ROOT)), 'sha256': digest(destination), 'bytes': destination.stat().st_size}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Restored {len(sources)} website artifacts. No models trained.')


if __name__ == '__main__':
    main()
