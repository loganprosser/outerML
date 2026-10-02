"""Plot Kasa d0 versus truth for 65–100 GeV and above 135 GeV true pT."""

import numpy as np

from plot_kasa_d0_pred_vs_actual_pt_0_30 import common, plot_group


def main():
    data = common.load_tracks()
    pt = np.abs(1.0 / data["truth"][:, 0])
    groups = (
        ((pt >= 65) & (pt < 100), r"$65 \leq p_T < 100$ GeV", "kasa_d0_pred_vs_actual_pt_65_100"),
        ((pt > 135), r"$p_T > 135$ GeV", "kasa_d0_pred_vs_actual_pt_gt_135"),
    )
    for selected, label, stem in groups:
        indices = np.flatnonzero(np.isfinite(pt) & selected)
        plot_group(data, indices, label, stem)


if __name__ == "__main__":
    main()
