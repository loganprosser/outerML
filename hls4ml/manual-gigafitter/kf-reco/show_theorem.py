import json, sys
d = json.load(open(sys.argv[1]))
print(d["n_tracks"], d["n_ok"])
for k, v in d.items():
    if isinstance(v, dict) and ("[ok]" in k or "[all]" in k):
        print(k)
        for t, x in v.items():
            print("  ", t, "sigma_diff max/p99", round(x["sigma_diff"]["max"], 5), round(x["sigma_diff"]["p99"], 6), " rel max/p99", f'{x["sigma_rel_diff"]["max"]:.2e} {x["sigma_rel_diff"]["p99"]:.2e}',
                  " est diff in sigma max/p99", f'{x["estimate_diff_in_sigma"]["max"]:.2e} {x["estimate_diff_in_sigma"]["p99"]:.2e}')
