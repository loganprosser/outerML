import numpy as np
import sys 


# Kasa LS Circle Fit

"""

Hits Should satisfy some x^2 + y^2 = R^2

    assume we have error in tracks
    
    (x+dx)^2 + (y+dy)^2 = R^2
    
    => x^2 + y^2 + 2xdx + 2ydy + dx^2 + dy^2 = R^2
    
    the small variations should bring us to the intended circles 
    
    Try to learn dx, dy and R or commonly subsitute with C := R^2 - x^2 y^2 whihc its its scaled analog
    
    Now just use oridnary LS Ax = b to solve

"""


def KasaCircleFit(x,y):
    # take in a bunch of x,y hits for a single track
    
    x,y  = np.asarray(x), np.asarray(y)
    
    #chat says assertion of 3 hits?
    
    # 2*xc*x + 2*yc*y + C = x^2 + y^2
    A = np.column_stack([
        2 * x,
        2 * y,
        np.ones(len(x))
    ])

    b = x**2 + y**2

    # Least-squares solution
    xc, yc, C = np.linalg.lstsq(A, b, rcond=None)[0]

    R = np.sqrt(C + xc**2 + yc**2)

    return {
        "xc": xc,
        "yc": yc,
        "R": R,
    }
    
    
    
    
    
