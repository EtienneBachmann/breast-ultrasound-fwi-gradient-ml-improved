"""Train the clean-room U-Net on archived synthetic fields; no wave solver."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from model import GradientConditionedUNet, update_loss

p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('ml/data.npz')); p.add_argument('--out',type=Path,default=Path('ml/checkpoint.pt')); p.add_argument('--epochs',type=int,default=300); p.add_argument('--seed',type=int,default=17); a=p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
with np.load(a.data) as z:
    x=torch.from_numpy(z['X']); y=torch.from_numpy(z['Y']); mask=torch.from_numpy(z['mask']); cases=z['cases']; holdout=str(z['holdout'])
train=torch.tensor(cases!=holdout); val=torch.tensor(cases==holdout)
if not train.any() or not val.any(): raise ValueError('holdout must name exactly one case')
net=GradientConditionedUNet(); opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=1e-5); history=[]
for epoch in range(a.epochs):
    net.train(); opt.zero_grad(set_to_none=True); loss=update_loss(net(x[train]),y[train],mask[train]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): score=float(update_loss(net(x[val]),y[val],mask[val]))
    history.append(score)
a.out.parent.mkdir(parents=True,exist_ok=True)
torch.save({'model':net.cpu().state_dict(),'holdout':holdout,'seed':a.seed,'epochs':a.epochs,'history':history},a.out)
print(json.dumps({'holdout':holdout,'last_validation_loss':history[-1],'parameters':sum(q.numel() for q in net.parameters())},indent=2))
