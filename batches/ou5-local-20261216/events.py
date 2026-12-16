"""Conjunction-matched photometric events on a periodic complete curve."""
from scipy.signal import find_peaks
import numpy as np
GRID=np.arange(512)/512-.5

EVENTS=("primary","secondary")
EPS=1e-4


def morphology(y, second):
    # Same two-bin prominence rule as the earlier corpus comparison for panels
    # without native only_horizon curves. Triple the orbit to include both edges.
    n=len(y)
    spacing=min(second,1-second)
    half_window=max(3,min(n//3,int(np.ceil(.45*spacing*n))))
    inverted=np.tile(-y,3)
    peaks,prop=find_peaks(inverted,prominence=EPS,wlen=2*half_window+1,width=(0,None),rel_height=.5)
    middle=(peaks>=n)&(peaks<2*n)
    timing=GRID[peaks%n]
    result=[]
    for expected in (0.,second):
        dist=np.abs((timing-expected+.5)%1-.5)
        eligible=np.flatnonzero(middle & (dist<=min(.14,.44*spacing)))
        matches=[]
        for j in eligible:
            h=peaks[j]
            base=inverted[h]-prop["prominences"][j]
            if max(inverted[h-1],inverted[h+1])-base>=EPS:
                matches.append(j)
        if not matches:
            result.append((0.,None,None))
            continue
        j=max(matches,key=lambda v:prop["prominences"][v])
        result.append((float(prop["prominences"][j]),float(prop["widths"][j]/n),float(timing[j])))
    return result


def compare_events(a,b):
    vals={}
    for event,(d,w,t),(dp,wp,tp) in zip(EVENTS,a,b,strict=True):
        matched=w is not None and wp is not None
        flag=("matched" if matched else "missed" if w is not None else "invented" if wp is not None else "absent")
        vals.update({event+"_flag":flag,event+"_depth_abs":abs(d-dp),
                     event+"_width_abs":abs(w-wp) if matched else "",
                     event+"_timing_abs":abs((t-tp+.5)%1-.5) if matched else ""})
    return vals
