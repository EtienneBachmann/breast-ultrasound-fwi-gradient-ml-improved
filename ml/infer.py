"""Apply a saved U-Net update to precomputed fields; no wave solver or FWI."""
import argparse
from pathlib import Path
import numpy as np, torch
from model import GradientConditionedUNet
p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('ml/data.npz')); p.add_argument('--checkpoint',type=Path,default=Path('ml/checkpoint.pt')); p.add_argument('--case',default='F'); p.add_argument('--out',type=Path,default=Path('ml/prediction.npz')); a=p.parse_args()
ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); net=GradientConditionedUNet(); net.load_state_dict(ck['model']); net.eval()
with np.load(a.data) as z:
    i=int(np.flatnonzero(z['cases']==a.case)[0]); x=torch.from_numpy(z['X'][i:i+1]); mask=z['mask'][i,0]; start=z['X'][i,0]*50+1500; truth=start+z['Y'][i,0]*50
with torch.no_grad(): update=net(x)[0,0].numpy()*50*mask
model=np.clip(start+update,1470,1650)
rmse=lambda v:float(np.sqrt(np.mean((v[mask>0]-truth[mask>0])**2)))
a.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(a.out,case=a.case,update_m_s=update,model_m_s=model,rmse_m_s=rmse(model))
print(f'{a.case}: RMSE {rmse(model):.3f} m/s; update saved to {a.out}')
