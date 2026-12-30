"""Generate the procedural acquisition grids in mm and m/s."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# seed, radii, shear, vertical shift, texture scale, radial threshold,
# gland threshold offset, gland speed, skin speed
CASES = {
    'A': (2026,65,54, .08,0,7,2.6,.90,1515,1650),
    'B': (2027,59,61,-.16,4,9,1.8,1.35,1530,1570),
    'C': (2028,66,51,-.08,2,7,2.3,1.20,1515,1650),
    'D': (2029,54,65, .14,-3,9,2.0,1.10,1530,1570),
    'E': (2030,62,57, .04,5,7,2.2,1.30,1525,1610),
    'F': (2031,58,56,-.12,0,9,2.2,1.30,1525,1610),
}

def generate(case, n=480):
    seed, rx, ry, shear, shift, scale, slope, offset, gland, skin = CASES[case]
    x,y = np.meshgrid(*[(np.arange(n)+.5)*240/n-120]*2)
    a = np.arctan2(y,x)
    rho = np.hypot((x+shear*y)/rx,(y+shift)/ry)+.038*np.cos(3*a)+.019*np.sin(5*a)
    rng = np.random.default_rng(seed)

    def texture(s):
        z = gaussian_filter(rng.standard_normal((960,960)),s*4)
        return map_coordinates(z/z.std(),[(y+120)*4-.5,(x+120)*4-.5])

    detail = (2.3,.28,.8) if scale==7 else (3,.30,1.1)
    field = texture(scale)+.65*texture(detail[0])+detail[1]*texture(detail[2])
    labels = np.select([rho>1,rho>.973,field>slope*rho-offset],[0,3,2],1).astype('u1')
    return labels, np.array([1500,1470,gland,skin],np.float32)[labels]


def reference(case):
    """Average slowness by cell area and rasterize the 84 mm ROI."""
    _, c = generate(case)
    edges = np.linspace(0,480,65)
    pixels = np.arange(480)
    overlap = np.minimum(edges[1:,None],pixels+1)-np.maximum(edges[:-1,None],pixels)
    weights = overlap.clip(min=0)/7.5
    y,x = np.mgrid[:480,:480]+.5-240
    mask = np.hypot(x,y) <= 168
    return 1/(weights @ (1/c.astype(float)) @ weights.T), weights @ mask @ weights.T >= .5
