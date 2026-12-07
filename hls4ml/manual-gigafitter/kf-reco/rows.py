"""kf-reco: the filter rows. name -> filt() arguments"""
ROWS = {
    "O5":   dict(model="official", n_lin=2, five=True, scat=False),   # official model, 5 parameters (d0 free), no process noise, no scattering term
    "O5s":  dict(model="official", n_lin=2, five=True, scat=True),    # + the official uncorrelated scattering term in v_rphi
    "O4":   dict(model="official", n_lin=2, five=False, scat=False),  # official 4-parameter mode (d0 = 0)
    "O4s":  dict(model="official", n_lin=2, five=False, scat=True),
    "I1":   dict(model="improved", n_lin=1, five=True, pn=True),      # improved: full error matrix, Highland process noise, outside-in, one linearisation (the seed)
    "I2":   dict(model="improved", n_lin=2, five=True, pn=True),      # same, 2 linearisations (as the gigafit's 2 Gauss-Newton steps)
}
