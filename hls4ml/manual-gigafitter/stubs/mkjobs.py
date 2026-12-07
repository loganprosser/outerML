"""job list for queue_claim.sh: one line per run = cfg target hidden seed lr name; NN2 (cfg 2), NN3 (cfg 3), all three (cfg 123), 16x16, lr 3e-3, seeds 1-5, five targets
(z0, phi, pt, eta in beam mode on trA+trB; d0 in free mode on wA+wB) = 3 x 5 x 5 = 75 runs, 8000 steps, batch 2048 (train_nets.py defaults).  Slow configurations (NN2, all three: they train through the fits) first."""
TG = ("z0", "phi", "pt", "eta", "d0")
jobs = []
for cfg in ("123", "2", "3"):
    for s in range(1, 6):
        for t in TG:
            jobs.append(f"{cfg} {t} 16x16 {s} 0.003 {cfg}_{t}_16x16_lr0.003_s{s}")
open("jobs.txt", "w").write("\n".join(jobs) + "\n")
print(len(jobs), "jobs")
