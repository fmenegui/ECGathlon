"""Separate pixel density from paper speed in the four-panel Time24 simulator."""
import cv2
import numpy as np

from .interventions import X0, render, read_tool


def geometry(w, v, fixed=True):
    """w changes horizontal paper span, v changes mm/s. Only x pitch varies."""
    if not all(np.isfinite(t) and t > 0 for t in (w, v)):
        raise ValueError("Positive finite scales required")
    pitch = 3.0 / v if fixed else 3.0
    width = 250 * w * pitch
    if width > 940 or width < 300:
        raise ValueError("Unsupported horizontal span")
    return width, pitch, 25 * v * pitch


def draw(x, w, v, fixed=True):
    """Anisotropic raster. Rerender ink at the target density before drawing grid."""
    width, pitch, pps = geometry(w, v, fixed)
    if not fixed:
        return render(x, w, v)
    # Use the original strokes and 200 ms pulse at 75 px/s. Change x grid
    # and horizontal calibration label. Vertical pitch stays 3 px/mm.
    sheets = render(x, width / 750, 1.)
    # Reconstruct the white background to avoid leaving the old grid inside
    # antialiased traces. The only surviving strokes in this crop are redrawn.
    from ..protocolo import LEADS
    from .interventions import text
    for j, a in enumerate(sheets):
        a[:1551] = 255
        text(a, "%g mm/s     10 mm/mV     1 mV / 200 ms" % (25*v), (30,45), .92)
        grid = a[66:1551,5:1103]
        grid[::3,:] = 237
        grid[::15,:] = 207
        mm = np.arange(int((grid.shape[1]-1)/pitch)+1)
        cols = np.rint(mm*pitch).astype(int)
        grid[:,cols] = np.minimum(grid[:,cols],237)
        grid[:,cols[mm % 5 == 2]] = 207
        for r in range(3):
            y = 315+495*r
            text(a, LEADS[3*j+r], (10,y-56), .8)
            end = 44+.2*pps
            pulse = np.rint(16*np.array([[27,y],[44,y],[44,y-30],
                                          [end,y-30],[end,y],[end+12,y]])).astype("int32")
            cv2.polylines(a,[pulse],False,20,2,cv2.LINE_8,shift=4)
            xx = X0+np.arange(5000)*width/5000
            path = np.rint(16*np.column_stack([xx,y-30*x[3*j+r]])).astype("int32")
            cv2.polylines(a,[path],False,22,1,cv2.LINE_AA,shift=4)
    return sheets


def visible_read(sheets):
    """Time24 instrument. Locate printed 2 s ticks and trace end, never read w or v."""
    if len(sheets)!=4 or any(a.shape!=(1632,1120) for a in sheets):
        raise ValueError("Expected four Time24 panels")
    ticks = np.flatnonzero(sheets[0][1558,:] < 100)
    if not len(ticks):
        return [None]*4
    centers = [g.mean() for g in np.split(ticks,np.where(np.diff(ticks)>1)[0]+1)]
    if len(centers)<3:
        return [None]*4
    pps = (centers[-1]-centers[0])/(2*(len(centers)-1))
    ends = []
    for a in sheets:
        for y in (315,810,1305):
            ink = np.flatnonzero(a[y-198:y+199,X0:].min(0)<150)
            if len(ink):
                ends.append(ink[-1])
    if len(ends)<10 or pps<=0:
        return [None]*4
    width = float(np.median(ends))
    if not 300<=width<=940:
        return [None]*4
    return read_tool(sheets,width/750,pps/75)
