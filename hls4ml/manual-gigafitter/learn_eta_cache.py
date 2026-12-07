"""dump arrays needed by learn_eta.py to learn_eta_cache.npz so analysis can be iterated locally"""
import numpy as np, torch
import learn_eta as LE
import evaluate as EV, gf as G, learn_vars as LV
from pathlib import Path
torch.set_num_threads(8)
HERE = Path(__file__).resolve().parent
v = LV.load("eta")
te, _ = G.load(HERE / "data" / "test_disp.npz", torch.device("cpu"))
G.cache(te, G.PAR.index("eta"), True)
np.savez(HERE / "learn_eta_cache.npz", X=te["t2c"].numpy().astype(np.float64), mk=te["mk"].numpy(), e_base=te["e_base"].numpy(),
         **{k: v[k] for k in ("c","q","pt_fit","eta_fit","d0_fit","z0_fit","phi_rel","sig","nhits","pt","abseta","d0_true","z0_true","e_plain","e_w","nn3","deck","ok")},
         nn3_seeds=np.array(v["nn3_seeds"]), e_gn=LE.gn_errors(te))
