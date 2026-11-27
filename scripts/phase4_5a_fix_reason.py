# -*- coding: utf-8 -*-
import pandas as pd
p = "reports/phase4_5A_georgia_label_audit.csv"
d = pd.read_csv(p, encoding="utf-8-sig")
d.loc[d.scope.str.startswith("Scope A'"), "exclusion_reason"] = "isolated sinus-rhythm negatives excluded"
d.loc[d.scope.str.startswith("Scope A''"), "exclusion_reason"] = "rhythm/technical-only negatives excluded"
d.to_csv(p, index=False, encoding="utf-8-sig")
print("updated")
