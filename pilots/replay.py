"""Regenerate comparisons from the two exploratory Helmholtz experiments."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/'pilot_metrics.csv').open('w',newline='') as stream:
    out=csv.writer(stream)
    out.writerow(['experiment','case','initial_rmse','gradient_rmse','network_rmse'])
    for archive, name in [('acoustic_fields','toy80'),('hr_fast','transfer256')]:
        with np.load(HERE/f'{archive}.npz') as data:
            base,ref,net,mask = [data[k] for k in ['base','ref','pred','roi']]
            if base.ndim==3:
                scaled=base+data['step']
                net=base+net
            else:
                scaled=data['scaled']
            fields = [np.atleast_3d(v) if v.ndim==3 else v[None] for v in [base,scaled,net,ref]]
            for index,images in enumerate(zip(*fields)):
                errors=[float(np.sqrt(np.mean((v[mask]-images[-1][mask])**2))) for v in images[:3]]
                out.writerow([name,index,*errors])
                fig,axes=plt.subplots(1,4,figsize=(12,3.7),layout='constrained')
                fig.suptitle(f'{name}   /   Example {index}   •   Exploratory Helmholtz study',weight='bold')
                label='Train-fitted step' if name=='toy80' else 'Oracle step'
                for ax,v,title in zip(axes,images,['Blurred start',label,'Network','Target']):
                    im=ax.imshow(v,vmin=1450,vmax=1650,cmap='viridis',interpolation='nearest')
                    ax.set_title(title)
                    ax.axis('off')
                fig.colorbar(im,ax=axes,label='Sound speed (m/s)',shrink=.8)
                fig.savefig(HERE/f'{name}_{index:02d}.png',dpi=110)
                plt.close(fig)
