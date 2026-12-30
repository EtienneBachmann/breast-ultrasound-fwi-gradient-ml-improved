"""Recompute metrics and plots from frozen G1 outputs. No GPU required."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
from phantoms import CASES, reference

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'figures'
INK = '#132e47'
TEAL = '#006955'
BLUE = '#285083'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.titlecolor':INK})


def read(case):
    ref, roi = reference(case)
    with np.load(ROOT/'data'/f'{case}.npz', allow_pickle=False) as z:
        start, fwi, ml, saved = z['maps'].astype(float)
        g = z['gradient'].astype(float)
        if not np.array_equal(roi,z['roi']) or not np.allclose(ref,saved,atol=.0001,rtol=0):
            raise ValueError(f'{case}: regenerated phantom or ROI differs from archive')
        if int(z['seed']) != 8002 or not np.all(start==1500):
            raise ValueError(f'{case}: inconsistent starting conditions')
    def rms(v):
        return np.sqrt(np.mean(v[roi]**2))
    errors = [rms(v-saved) for v in (start,fwi,ml)]
    gain = 100*(1-errors[2]/errors[1])
    return [start, g/rms(g), fwi-start, ml-start, fwi, ml, saved], [*errors,gain]


def image(ax, v, kind):
    border = len(v)//8
    options = dict(cmap='viridis',vmin=1470,vmax=1580 if len(v)==64 else 1650)
    if kind in ('gradient','delta'):
        bound = 4 if kind=='gradient' else 80
        options = dict(cmap='RdBu_r',vmin=-bound,vmax=bound)
    if kind=="delta" and len(v)>64:
        options = dict(cmap="RdBu_r",norm=AsinhNorm(linear_width=3,vmin=-100,vmax=100))
    ax.set_axis_off()
    return ax.imshow(v[border:-border,border:-border], interpolation='nearest', **options)


def text(fig,x,y,label,size=12,color=INK,align='center'):
    fig.text(x,y,label,fontsize=size,ha=align,va='center',color=color,weight='bold')


def detail(case,fields,scores,group=1):
    band = {1:'91–181',2:'181–363',3:'363–726'}[group]
    start_label = 'Water · 1,500 m/s' if group==1 else f'From group {group-1} · shared input'
    filename = case if group==1 else f'{case}_g{group}'
    initial,g,df,dm,fwi,ml,ref = fields
    e0,ef,em,gain = scores
    fig=plt.figure(figsize=(16,10))
    text(fig,.032,.95,f'Phantom {case}   /   First update in group {group} of breast ultrasound FWI',22,align='left')
    fig.text(.032,.891,'Same observations and initial gradient. Standard FWI takes one optimization step. N1-aug predicts a speed change from the model and gradient.',fontsize=13)
    direction='lower' if gain>=0 else 'higher'
    text(fig,.032,.847,f'With ML, the root mean square error is {abs(gain):.1f}% {direction} than after one standard FWI step.',16,TEAL if gain>=0 else BLUE,'left')
    for x,name in zip([.246,.468,.69,.894],['Starting model','Applied speed change','Updated model','Reference']):
        text(fig,x,.773,name,15)
    def panel(x,y,v,kind='speed'):
        return image(fig.add_axes([x-.08,y-.128,.16,.256]),v,kind)
    for y,title,method,col,delta,model,e in [
            (.615,'Without ML','FWI',BLUE,df,fwi,ef),(.285,'With ML','N1-aug',TEAL,dm,ml,em)]:
        text(fig,.085,y+.02,title,15,col)
        text(fig,.085,y-.018,method,13,col)
        speed=panel(.246,y,initial)
        text(fig,.246,y-.148,start_label)
        text(fig,.357,y,'+',26,col)
        change=panel(.468,y,delta,'delta')
        text(fig,.468,y-.148,'Blue = slower · Red = faster',11)
        text(fig,.58,y,'=',26,col)
        panel(.69,y,model)
        text(fig,.69,y-.148,f'RMSE {e:.2f} m/s',14,col)
    panel(.894,.615,ref)
    text(fig,.894,.467,f'Initial RMSE {e0:.2f} m/s')
    panel(.894,.285,g,'gradient')
    text(fig,.894,.432,'Initial gradient',13)
    text(fig,.894,.137,'Scale ±4 × ROI RMS',11)
    for x,im,title in [(.19,speed,'Sound speed (m/s)'),(.68,change,'Change (m/s)')]:
        if group>1 and im is change: title = 'Δ speed (m/s) · asinh'
        text(fig,x-.015,.079,title,12,align='right')
        cb=fig.colorbar(im,cax=fig.add_axes([x,.072,.26,.015]),orientation='horizontal',extend='both')
        if group>1:
            ticks=[-100,-30,-10,-3,0,3,10,30,100] if im is change else [1470,1500,1550,1600,1650]
            cb.set_ticks(ticks,labels=[str(v) for v in ticks])
    text(fig,.5,.016,f'Synthetic data   •   100 sources × 100 receivers   •   {band} kHz   •   {len(g)} × {len(g)} inversion grid   •   Replica 0',11)
    fig.savefig(OUT/f'{filename}.png',dpi=200 if group>1 else 150)
    plt.close(fig)


def gallery(records):
    fig,axes=plt.subplots(len(records),6,figsize=(15,2.5*len(records)+2))
    fig.subplots_adjust(left=.082,right=.987,top=.884,bottom=.084,wspace=.06,hspace=.19)
    text(fig,.035,.965,'One inversion step   /   Six synthetic breast phantoms',23,align='left')
    fig.text(.035,.93,'Every run starts from water at 1,500 m/s. Compare the two updated models with the reference. Labels give ROI RMSE in m/s.',fontsize=13)
    for ax,title in zip(axes[0],['Initial gradient','FWI change','ML change','After FWI','After ML','Reference']):
        ax.set_title(title,weight='bold',fontsize=14,pad=12)
    for row,(case,(fields,scores)) in enumerate(records.items()):
        for j,v in enumerate(fields[1:]):
            ax=axes[row,j]
            im=image(ax,v,['gradient','delta','delta','speed','speed','speed'][j])
            if j==0:
                ax.text(-.24,.5,case,transform=ax.transAxes,fontsize=22,va='center',weight='bold')
            if j in (3,4):
                ax.text(.5,-.11,f'{scores[j-2]:.2f} m/s',transform=ax.transAxes,fontsize=13,
                        ha='center',weight='bold',color=BLUE if j==3 else TEAL)
    for x,j,title in [(.08,0,'Gradient / ROI RMS'),(.39,1,'Speed change (m/s)'),(.70,5,'Sound speed (m/s)')]:
        text(fig,x+.12,.057,title)
        fig.colorbar(axes[0,j].images[0],cax=fig.add_axes([x,.034,.24,.01]),orientation='horizontal',extend='both')
    fig.savefig(OUT/'comparison.png',dpi=155)
    plt.close(fig)


def multiband(rows):
    """Compare applied increments and updated models from a shared starting point."""
    fig,axes=plt.subplots(3,6,figsize=(18,11.8))
    fig.subplots_adjust(left=.077,right=.99,top=.78,bottom=.16,wspace=.065,hspace=.21)
    text(fig,.025,.95,'Breast ultrasound FWI   /   Learning the first sound-speed update',25,align='left')
    fig.text(.025,.888,'Phantom C   •   FWI scales the negative gradient. The U-Net predicts a spatial update from the gradient and starting model.',fontsize=16,color=INK)
    for left,right,title in [(0,0,'Input'),(1,2,'Speed change'),(3,4,'Updated model'),(5,5,'Target')]:
        x0=axes[0,left].get_position().x0
        x1=axes[0,right].get_position().x1
        text(fig,(x0+x1)/2,.838,title,16)
        fig.add_artist(plt.Line2D([x0,x1],[.819,.819],transform=fig.transFigure,color='#afbfcb'))
    for j,(ax,title) in enumerate(zip(axes[0],['Shared start']+['FWI','ML · N1-aug']*2+['Reference'])):
        ax.set_title(title,fontsize=14,pad=8,weight='bold',color=TEAL if j in (2,4) else BLUE if j in (1,3) else INK)
    for i,(fields,scores) in enumerate(rows):
        start,_,df,dm,fw,ml,ref=fields
        n=len(start)
        b=n//8
        y=axes[i,0].get_position().y0+.09
        text(fig,.038,y+.05,f'G{i+1}',18)
        text(fig,.038,y+.015,['91–181','181–363','363–726'][i]+' kHz',12)
        text(fig,.038,y-.013,f'{n} × {n}',12)
        text(fig,.038,y-.05,f'{scores[3]:.1f}% gain',12,TEAL)
        for j,(ax,v) in enumerate(zip(axes[i],[start,df,dm,fw,ml,ref])):
            ax.set_axis_off()
            crop=v[b:-b,b:-b]
            if j in (1,2):
                change=ax.imshow(crop,cmap='RdBu_r',norm=AsinhNorm(linear_width=3,vmin=-100,vmax=100),interpolation='nearest')
            else:
                speed=ax.imshow(crop,cmap='viridis',vmin=1470,vmax=1650,interpolation='nearest')
            if j in (0,3,4):
                k=[0,3,4].index(j)
                ax.text(.5,-.108,f'{scores[k]:.2f} m/s',transform=ax.transAxes,ha='center',weight='bold',
                        fontsize=14,color=[INK,BLUE,TEAL][k])
    for x,im,title,ticks in [(.105,speed,'Sound speed (m/s)',[1470,1500,1550,1600,1650]),
                             (.565,change,'Applied speed change (m/s) · asinh scale',[-100,-30,-10,-3,0,3,10,30,100])]:
        text(fig,x+.165,.101,title,14)
        cb=fig.colorbar(im,cax=fig.add_axes([x,.075,.33,.013]),orientation='horizontal',extend='both')
        cb.set_ticks(ticks,labels=[str(t) for t in ticks])
    fig.text(.5,.014,'Labels show model RMSE. Gain is the reduction relative to one FWI step. Both methods start from the same model in each row. Synthetic data, replica 0.',ha='center',fontsize=13,color=INK)
    fig.savefig(OUT/'C_multiband.png',dpi=175)
    plt.close(fig)


def gradient_diagnostic(rows):
    fig,axes=plt.subplots(3,3,figsize=(11,12))
    fig.subplots_adjust(left=.14,right=.985,top=.87,bottom=.10,wspace=.06,hspace=.12)
    text(fig,.5,.958,'Phantom C   /   How the gradient changes after one step',20)
    fig.text(.5,.914,'Same observations and source encoding within each row. Each row uses its initial gradient RMS as the scale.',ha='center',fontsize=12)
    for ax,label in zip(axes[0],['Initial gradient','After FWI','After N1-aug']):
        ax.set_title(label,weight='bold',fontsize=14)
    for i,(fields,_) in enumerate(rows):
        with np.load(ROOT/'data'/f'C_g{i+1}.npz') as z:
            mask=z['roi']
            scale=np.sqrt(np.mean(z['gradient'][mask].astype(float)**2))
        with np.load(ROOT/'data'/'C_post.npz') as z:
            gf,gm=z[f'g{i+1}'].astype(float)/scale
        axes[i,0].text(-.18,.5,f'G{i+1}',transform=axes[i,0].transAxes,ha='center',fontsize=17,weight='bold')
        for ax,v in zip(axes[i],[fields[1],gf,gm]):
            b=len(v)//8
            im=ax.imshow(v[b:-b,b:-b],cmap='RdBu_r',vmin=-3,vmax=3,interpolation='nearest')
            ax.set_axis_off()
    fig.colorbar(im,cax=fig.add_axes([.25,.06,.56,.014]),orientation='horizontal',extend='both',label='Signed gradient / initial ROI RMS')
    fig.savefig(OUT/'C_gradients.png',dpi=175)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    records={case:read(case) for case in CASES}
    with (ROOT/'scores.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['case','initial_rmse_ms','fwi_rmse_ms','ml_rmse_ms','relative_gain_percent'])
        for case,(fields,scores) in records.items():
            out.writerow([case,*[round(v,5) for v in scores]])
            detail(case,fields,scores)
    gallery(records)
    with (ROOT/'C_bands.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['group','initial_rmse_ms','fwi_rmse_ms','ml_rmse_ms','relative_gain_percent'])
        rows=[]
        for k in (1,2,3):
            with np.load(ROOT/'data'/f'C_g{k}.npz') as z:
                initial,fw,ml,target = z['maps'].astype(float)
                mask = z['roi']
                g = z['gradient'].astype(float)
            def rms(a):
                return np.sqrt(np.mean(a[mask]**2))
            scores = [rms(a-target) for a in (initial,fw,ml)]
            scores.append(100*(1-scores[2]/scores[1]))
            fields=[initial,g/rms(g),fw-initial,ml-initial,fw,ml,target]
            rows.append((fields,scores))
            if k>1:
                detail('C',fields,scores,k)
            out.writerow([k,*[round(v,5) for v in scores]])


    multiband(rows)
    gradient_diagnostic(rows)


if __name__=='__main__':
    main()
