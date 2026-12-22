"""Prepare a lossless filmstrip per scene and route and precompute accuracy curves."""
import json,csv,sys
from pathlib import Path
from PIL import Image
import numpy as np

dest=Path('assets')
dest.mkdir(exist_ok=True)
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
models=['truth','base','lora','shift','copy','reversed']
rows=list(csv.DictReader(Path('results/per_scene.csv').open()))
data={'models':models,'summary':{},'clips':{}}
for route in ('return','straight'):
    stats={}
    with np.load(src/f'{route}.npz') as a:
        x=dict(a)
    for i in range(64):
        strips=[]
        for name in models:
            v=x['truth'][i,3:] if name=='truth' else np.concatenate([x['truth'][i,3:4],x[name][i]])
            strips.append(np.concatenate(v.transpose(0,2,3,1),axis=1))
        Image.fromarray(np.concatenate(strips)).save(dest/f'{route}-{i+30000}.png')
    for k in models[1:]:
        r=[rr for rr in rows if rr['path']==route and rr['model']==k]
        assert len(r)==192
        stats[k]={col:float(np.mean([float(rr[col]) for rr in r])) for col in ('mae','delta_mae','psnr','last_mae')}
        for rr in r:
            if rr['noise']=='713':
                data['clips'][route+'-'+rr['scene']+'-'+k]=[0]+[round(float(rr[f'f{i}']),6) for i in range(1,13)]
    data['summary'][route]=stats
assert len(data['clips'])==640
(dest/'data.js').write_text('const study='+json.dumps(data,separators=(',',':'))+';\n')
