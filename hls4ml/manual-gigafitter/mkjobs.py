"""job list for queue_claim.sh: one line per run = cfg target hidden seed lr name  (cfg 0 = no net; 2w = NN2 without its estimate); 8000 steps, batch 2048 (gf.py defaults)
  A: every placement at 16x16 (3 seeds for single placements and all three, 2 for pairs and 2w)
  C: size scan (1 seed; 16x16 from A): NN3 alone 0 (linear) .. 512x512 and 256x256x256, all three 0, 8x8, 64x64, 256x256, 512x512; NN1, NN2 alone 64x64, 256x256;
     lr 3e-3 up to 64 wide, 1e-3 above; lr 3e-4 check at 256x256 (NN3 alone)"""
TG = ("z0", "phi", "pt", "eta", "d0")
lr_of = lambda h: 3e-3 if max(map(int, h.split("x"))) <= 64 else 1e-3
jobs = []
add = lambda c, t, h, s, lr: jobs.append(f"{c} {t} {h} {s} {lr:g} {c}_{t}_{h}_lr{lr:g}_s{s}")
for t in TG:
    add("0", t, "16x16", 1, 3e-3)
for c, seeds in (("3", 3), ("1", 3), ("2", 3), ("123", 3), ("13", 2), ("23", 2), ("12", 2), ("2w", 2)):
    for s in range(1, seeds + 1):
        for t in TG:
            add(c, t, "16x16", s, 3e-3)
for h in ("0", "8x8", "32x32", "64x64", "128x128", "256x256", "512x512", "256x256x256"):
    for t in TG:
        add("3", t, h, 1, lr_of(h))
for t in TG:
    add("3", t, "256x256", 1, 3e-4)
for h in ("0", "64x64", "256x256", "8x8", "512x512"):
    for t in TG:
        add("123", t, h, 1, lr_of(h))
for h in ("64x64", "256x256"):
    for c in ("1", "2"):
        for t in TG:
            add(c, t, h, 1, lr_of(h))
open("jobs.txt", "w").write("\n".join(jobs) + "\n")
print(len(jobs), "jobs")

# D (2026-12-01): every point of A and C (except the lr 3e-4 check) up to 5 seeds -> jobs_seeds.txt; slow configurations (NN1 / NN2 train through the fits) first
have = {tuple(j.split()[:4]) for j in jobs}
slow, fast = [], []
for j in jobs:
    c, t, h, s, lr, _ = j.split()
    if c == "0" or (c == "3" and h == "256x256" and lr == "0.0003"):
        continue
    for s2 in range(int(s) + 1, 6):
        if (c, t, h, str(s2)) not in have:
            have.add((c, t, h, str(s2)))
            (fast if c == "3" else slow).append(f"{c} {t} {h} {s2} {lr} {c}_{t}_{h}_lr{lr}_s{s2}")
open("jobs_seeds.txt", "w").write("\n".join(slow + fast) + "\n")
print(len(slow), "slow +", len(fast), "fast seed jobs")
