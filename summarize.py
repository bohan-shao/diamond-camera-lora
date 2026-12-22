"""Rebuild the training plots and verify the reported paired controls without PyTorch."""
import csv
import json
import statistics
from pathlib import Path

runs = []
for folder in ['results', 'replications/81', 'replications/1729']:
    root = Path(folder)
    cfg = json.loads((root / 'config.json').read_text())
    trace = json.loads((root / 'training.json').read_text())
    valid = [row for row in trace if 'val_mae' in row]
    assert len(valid) == 5 and [r['step'] for r in trace] == list(range(50, 1501, 50))
    rows = list(csv.DictReader((root / 'per_scene.csv').open()))
    run = dict(seed=cfg['seed'], loss=[r['loss'] for r in trace],
               validation=[r['val_mae'] for r in valid],
               chosen=min(valid, key=lambda r: r['val_mae'])['step'])
    for route in ['return', 'straight']:
        data = [r for r in rows if r['path'] == route and r.get('model', 'lora') == 'lora']
        assert len(data) == len({(r['scene'], r['noise']) for r in data}) == 192
        run[route] = {k: statistics.mean(float(r[k]) for r in data)
                      for k in ['mae', 'psnr', 'delta_mae', 'last_mae']}
        if folder == 'results':
            for label in ['shift', 'copy']:
                values = [float(r['delta_mae']) for r in rows if r['path'] == route and r['model'] == label]
                assert len(values) == 192
                run[route][label] = statistics.mean(values)
    runs.append(run)
for method, expected in [('shift', 41.0), ('copy', 21.4)]:
    delta = statistics.mean(r['return']['delta_mae'] for r in runs)
    gain = 100*(1-delta/runs[0]['return'][method])
    print(method, gain)
    assert round(gain, 1) == expected
Path('assets/traces.js').write_text('const runs=' + json.dumps(runs, separators=(',', ':')) + ';\n')
