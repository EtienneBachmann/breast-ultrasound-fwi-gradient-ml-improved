"""Rebuild from compact anonymous result archives. Python, NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
S=D/'results'
data=np.load(S/'target.npz')
ref,roi=data['ref'],data['roi']
arms=['fwi0','reg0','aug0','aug1','aug2']
runs=[np.load(S/f'high_{name}.npz') for name in arms]
rows=[]
for name,z in zip(arms,runs):
    e=z['e4'][-1]
    assert np.isclose(np.sqrt(np.mean((z['end4'][roi]-ref[roi])**2)),e[3],rtol=1e-5)
    rows.append(e)
    print(name,e,'budgets',*[int(z[f'b{k}']) for k in (1,2,3)],'relaxed',z['relaxed'])
print('Mean learned',np.mean(rows[2:],0))
np.savetxt(D/'scores.csv',np.column_stack([arms,np.array(rows)]),fmt='%s',delimiter=',',header='arm,relative_roi,relative_non_skin,relative_skin,rmse_ms,bias_tissue_ms',comments='')
plt.rcParams.update({'font.size':11,'text.color':'#172942','axes.titleweight':'bold','axes.titlepad':8})
fig,axes=plt.subplots(2,4,figsize=(15,8.7))
fig.subplots_adjust(left=.025,right=.935,top=.86,bottom=.11,wspace=.06,hspace=.19)
fig.text(.026,.953,'Breast ultrasound tomography   /   Synthetic phantom',fontsize=21,weight='bold')
fig.text(.026,.909,'Full-waveform inversion from homogeneous water   •   100 emitters × 100 receivers   •   91 kHz to 1.45 MHz   •   No added noise',fontsize=13)
def show(ax,field,title,vmin,vmax,cmap):
    im=ax.imshow(field[80:-80,80:-80],cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest',extent=(-90,90,-90,90))
    ax.set_title(title)
    ax.set_axis_off()
    return im
for i,(v,label) in enumerate(zip([ref]+[z['end4'] for z in runs[:3]],['Reference on inversion grid','FWI','Regularized FWI','Learned update + FWI (r0)'])):
    im=show(axes[0,i],v,label,1460,1650,'viridis')
    if i:
        er=show(axes[1,i],np.where(roi,v-ref,np.nan),f'ROI RMSE   {rows[i-1][3]:.2f} m/s',-45,45,'RdBu_r')
axes[0,0].plot([-81,-61],[-80,-80],lw=3,color='white')
axes[0,0].text(-71,-76,'20 mm',ha='center',color='white')
for j,(artist,title) in enumerate([(im,'Sound speed (m/s)'),(er,'Estimate − reference (m/s)')]):
    b=axes[j,-1].get_position()
    fig.colorbar(artist,cax=fig.add_axes([.946,b.y0,.009,b.height]),extend='both',label=title)
ax=axes[1,0]
colors=['#40619c','#c76627','#007e70']
for i,z in enumerate(runs):
    y=z['e4'][:,3]
    if i>=2: y=np.r_[z['e_start4'][3],y]
    ax.plot(np.arange(21-len(y),21),y,color=colors[min(i,2)],alpha=1 if i<3 else .45,lw=2 if i<3 else 1,label=['FWI','Reg. FWI','Learned + FWI',None,None][i])
ax.set_title('Final band · ROI RMSE (m/s)')
ax.set_xlabel('Update index in group 4')
ax.set_xticks([0,5,10,15,20])
ax.spines[['top','right']].set_visible(False)
ax.set_position(ax.get_position().shrunk(.86,.92).translated(.025,.02))
ax.grid(alpha=.18)
ax.legend(fontsize=9,frameon=False,loc='center right')
fig.text(.026,.022,'Bottom row shows signed errors. The three green curves show different training replicas. Maps show replica 0, selected in advance.',fontsize=11)
fig.savefig(D/'synthetic_fwi.png',dpi=200)
