"""Group 1, two updates from water and their recomputed gradients."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
z = np.load(root/'results/g1_gradients.npz')
ref = np.load(root/'results/start1.npz')['maps'][-1]
mask = z['roi']
g = z['g'].astype(float)
rms = np.sqrt(np.mean(g[:,mask]**2,axis=1))
g /= rms[0]
fig, axes = plt.subplots(2,2,figsize=(10,10.4))
fig.subplots_adjust(left=.126,right=.883,top=.847,bottom=.08,wspace=.06,hspace=.16)
fig.text(.50,.959,'First update from homogeneous water',ha='center',weight='bold',fontsize=20,color='#152d43')
fig.text(.50,.92,'Synthetic phantom   •   Group 1   •   91–181 kHz   •   Initial speed 1,500 m/s',ha='center',fontsize=12)
for j,title in enumerate(['Without network  /  FWI','With network  /  N1-aug']):
    i=j+1
    m=z['models'][i]
    err=np.sqrt(np.mean((m[mask]-ref[mask])**2))
    axes[0,j].set_title(title,fontsize=15,weight='bold',pad=10,color='#152d43')
    a=axes[0,j].imshow(m[8:-8,8:-8],cmap='viridis',vmin=1470,vmax=1580,interpolation='nearest')
    b=axes[1,j].imshow(g[i,8:-8,8:-8],cmap='RdBu_r',vmin=-2.5,vmax=2.5,interpolation='nearest')
    for ax,label in zip(axes[:,j],[f'ROI RMSE   {err:.2f} m/s',f'RMS   {rms[i]/rms[0]:.1%} of initial']):
        ax.set_axis_off()
        ax.text(.5,-.065,label,transform=ax.transAxes,ha='center',fontsize=12)
for i,(artist,title,unit) in enumerate([(a,'Updated model','Sound speed (m/s)'),(b,'Recomputed gradient','Gradient / initial ROI RMS')]):
    p=axes[i,1].get_position()
    fig.text(.075,p.y0+p.height/2,title,rotation=90,va='center',ha='center',fontsize=14,weight='bold',color='#152d43')
    fig.colorbar(artist,cax=fig.add_axes([.90,p.y0,.016,p.height]),label=unit)
fig.savefig(root/'g1_gradients.png',dpi=200)
