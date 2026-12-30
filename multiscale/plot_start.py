"""Plot paired first updates from saved procedural phantom runs."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(4, 4, figsize=(12, 12.8))
fig.subplots_adjust(left=.108, right=.986, bottom=.095, top=.881, wspace=.045, hspace=.16)
fig.text(.025, .963, 'First update in each frequency band', fontsize=22, weight='bold', color='#142e49')
fig.text(.025, .931, 'Same input within each row   •   Synthetic ultrasound tomography   •   Labels show ROI RMSE in m/s', fontsize=13)
for ax, title in zip(axes[0], ['Starting model', 'One FWI iteration', 'One network update', 'Reference']):
    ax.set_title(title, fontsize=14, weight='bold', pad=12)
for i, n in enumerate([64,128,256,640]):
    with np.load(root / f'results/start{i+1}.npz') as data:
        maps, roi = data['maps'], data['roi']
    for j, (ax, model) in enumerate(zip(axes[i], maps)):
        v = n//8
        im = ax.imshow(model[v:-v,v:-v], cmap='viridis', vmin=1460, vmax=1650, interpolation='nearest')
        ax.set_axis_off()
        if j < 3:
            error = np.sqrt(np.mean((model[roi] - maps[-1][roi])**2))
            ax.text(.04,.04,f'{error:.2f}', transform=ax.transAxes, color='white', fontsize=12,
                    bbox=dict(facecolor='#12263b',edgecolor='none',pad=3))
    axes[i,0].text(-.05,.5,f'Group {i+1}\n{n} × {n}',transform=axes[i,0].transAxes,ha='right',va='center',fontsize=12,weight='bold')
fig.colorbar(im,cax=fig.add_axes([.22,.048,.60,.014]),orientation='horizontal',label='Sound speed (m/s)')
fig.savefig(root/'first_update.png',dpi=180)
