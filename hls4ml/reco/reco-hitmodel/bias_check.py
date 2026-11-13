import sys, json
import evalhm as E
for m in sys.argv[2:]:
    print(m, json.dumps({k: {t: [round(x, 3) for x in v] for t, v in d.items()} for k, d in E.charge_bias(sys.argv[1], m).items()}))
