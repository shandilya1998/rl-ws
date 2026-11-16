import sys, pickle, torch, numpy as np
np.set_printoptions(precision=3, suppress=True)
keys = ["thigh", "shank", "thigh_bend", "knee_bend"]
for path in sys.argv[1:]:
    c = torch.load(path, map_location="cpu", weights_only=False)
    es = pickle.loads(c["copt"]["design_generator"]["es"])
    C = np.asarray(es.sm.C); ev, B = np.linalg.eigh(C); D = np.sqrt(ev)
    sv = np.asarray(es.sigma_vec.scaling) * np.ones(4)
    print("==", path.split("rsl_rl/")[1], "iter", es.countiter)
    print(" sigma", round(es.sigma, 3), "sigma_vec", sv, "axis_ratio(D)", round(D.max() / D.min(), 2), "logged-style", round(es.D.max() / es.D.min(), 2))
    print(" D (sqrt eig C) ascending", D)
    for j in range(4):
        print("  axis", j, "len sigma*D", round(es.sigma * D[j], 4), "dir", dict(zip(keys, np.round(B[:, j], 2))))
    print(" sqrt diag C", np.sqrt(np.diag(C)), " sigma*sqrt(diagC)", es.sigma * np.sqrt(np.diag(C)))
    print(" genotype mean", np.asarray(es.mean), " xfavorite(pheno)", np.asarray(es.result.xfavorite))
