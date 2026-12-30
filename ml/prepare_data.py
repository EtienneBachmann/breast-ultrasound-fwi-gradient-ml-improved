"""Pack precomputed model, gradient and reference fields for ML-only use."""
from pathlib import Path
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def pack(group, archive):
    maps = archive['maps'].astype(np.float32)
    start, reference = maps[0], maps[-1]
    grad = archive['gradient'].astype(np.float32)
    mask = archive['roi'].astype(np.float32)
    n = start.shape[0]
    yy, xx = np.mgrid[:n, :n]
    x = (xx - (n-1)/2) / n * 2
    y = (yy - (n-1)/2) / n * 2
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    grad_rms = np.sqrt(np.mean(grad[mask > 0] ** 2))
    fmin, fmax = {1:(91e3,181e3),2:(181e3,363e3),3:(363e3,726e3)}[group]
    desc = np.stack([np.full_like(start, (group-1)/2), np.full_like(start, fmin/1e6),
                     np.full_like(start, fmax/1e6), np.full_like(start, np.log10(max(grad_rms,1e-30))+24)])
    channels = np.concatenate([((start-1500)/50)[None], (grad/grad_rms)[None], (r/0.7)[None],
        np.cos(theta)[None], np.sin(theta)[None], desc, mask[None]]).astype(np.float32)
    target = ((reference-start)/50 * mask)[None].astype(np.float32)
    return channels, target, mask[None]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=ROOT/'ml/data.npz'); p.add_argument('--holdout',default='F'); a=p.parse_args()
    rows=[]
    for case in 'ABCDEF':
        with np.load(ROOT/'data'/f'{case}.npz') as z: rows.append((*pack(1,z),case))
    X=np.stack([r[0] for r in rows]); Y=np.stack([r[1] for r in rows]); M=np.stack([r[2] for r in rows]); cases=np.array([r[3] for r in rows])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,X=X,Y=Y,mask=M,cases=cases,holdout=a.holdout)
    print(f'{a.output}: {len(rows)} cases, holdout={a.holdout}')
if __name__=='__main__': main()
