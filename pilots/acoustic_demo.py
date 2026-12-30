"""CPU frequency-domain acoustic inversion demo. Run from repository root."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter
import torch
from model import GradientConditionedUNet, update_loss

torch.set_num_threads(4)
torch.manual_seed(17)
rng = np.random.default_rng(2026)
n = 80
y, x = np.mgrid[:n, :n] - n//2
r = np.hypot(x, y)
roi = r < 25
angle = np.arange(32)*np.pi/16
ring = np.rint(30*np.array([np.sin(angle), np.cos(angle)])).astype(int)+40
rec = np.ravel_multi_index(tuple(ring), (n,n))
sources = np.zeros((n*n, 8), complex)
sources[rec[::4], np.arange(8)] = 1
D = sparse.diags([1.,-2.,1.], [-1,0,1], shape=(n,n))
lap = sparse.kronsum(D,D).tocsc()
sponge = 1 + 2j*(np.maximum(np.maximum(abs(x),abs(y))-31,0)/9)**2

def fields(c, f):
    mass = (2*np.pi*f*(0.1/30)/c)**2*sponge
    lu = splu(lap + sparse.diags(mass.ravel(), format="csc"))
    return lu, lu.solve(sources), mass

def sample():
    a = rng.uniform(0, np.pi)
    u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a)
    rho = np.hypot(u/rng.uniform(19,22), v/rng.uniform(15,19))
    rho += .03*np.sin(4*np.arctan2(v,u)+a)
    texture = gaussian_filter(rng.normal(size=r.shape), 2)
    gland = texture/texture.std() > 1.6*rho-.65
    truth = np.select([rho>1, rho>.92, gland], [1500.,1650.,1515.],1470.)
    current = 1500+roi*gaussian_filter(truth-1500,rng.uniform(2,3))
    target = 1500+roi*gaussian_filter(truth-1500,1.)
    grad = np.zeros_like(current)
    for f in (45000., 60000.):
        obs = fields(truth,f)[1][rec]
        lu, wave, mass = fields(current,f)
        rhs = np.zeros_like(wave)
        rhs[rec] = wave[rec]-obs
        adj = lu.solve(rhs,trans="H")
        grad += (2*mass/current*(adj.conj()*wave).sum(1).reshape(r.shape)).real
    rms = np.sqrt(np.mean(grad[roi]**2))
    channels = np.stack([(current-1500)/50,roi*grad/rms,r/30,x/(r+1e-9),
                         y/(r+1e-9),0*r,0*r+.045,0*r+.060,0*r+np.log10(rms),roi])
    return channels, (target-current)/50, truth

X,Y,T = map(np.stack,zip(*(sample() for _ in range(64))))
X,Y = torch.Tensor(X),torch.Tensor(Y[:,None])
net = GradientConditionedUNet()
opt = torch.optim.AdamW(net.parameters(),lr=.001)
for epoch in range(20):
    for ids in torch.randperm(48).split(8):
        opt.zero_grad()
        loss = update_loss(net(X[ids]),Y[ids],X[ids,9:10])
        loss.backward()
        opt.step()
g = X[:,1:2]
alpha = (g[:48]*Y[:48]).sum()/g[:48].square().sum()
with torch.no_grad():
    pred = net.eval()(X[48:])[:,0].numpy()*50*roi
base = X[48:,0].numpy()*50+1500
ref = base+50*Y[48:,0].numpy()
step = (alpha*g[48:,0]).numpy()*50
for name, delta in [('Initial',0),('Gradient',step),('U-Net',pred)]:
    print(name, np.sqrt(np.mean(((base+delta-ref)[:,roi])**2,axis=1)).mean())

truth = T[48:]
grad = g[48:,0].numpy()
import matplotlib.pyplot as plt
from pathlib import Path

fig, axes = plt.subplots(3,3,figsize=(10,10),layout="constrained")
fig.suptitle("Synthetic ultrasound tomography  |  One model update",weight="bold",fontsize=17)
def panel(ax, data, title, limit=None):
    opts = dict(cmap="viridis",vmin=1460,vmax=1650) if limit is None else dict(
        cmap="RdBu_r",vmin=-limit,vmax=limit)
    im = ax.imshow(data[0], interpolation="nearest", **opts)
    ax.set_title(title,fontsize=11)
    ax.set_axis_off()
    fig.colorbar(im,ax=ax,shrink=.78,extend="both" if limit else "neither")

panel(axes[0,0],truth,"Acoustic phantom (m/s)")
panel(axes[0,1],ref,"Smoothed target (m/s)")
panel(axes[0,2],grad,"Adjoint gradient / ROI RMS",4)
for col, (title, model) in enumerate(zip(["Initial","Scaled gradient","U-Net"],[base,base+step,base+pred])):
    panel(axes[1,col],model,title+" (m/s)")
    error = model-ref
    rmse = np.sqrt(np.mean(error[0,roi]**2))
    panel(axes[2,col],error,f"Error  |  ROI RMSE {rmse:.2f} m/s",40)
Path("assets").mkdir(exist_ok=True)
fig.savefig("assets/acoustic_demo.png",dpi=170)
