# -*- coding: utf-8 -*-
"""Phase 0 标签审计：PTB-XL SCP-ECG 标签 + Georgia SNOMED 标签。

只读原始数据；所有输出写入本项目 data/phase0/ 下。
不训练模型，不做特征筛选，不碰测试集指标。
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

# 数据位置统一由 configs/project.yaml 提供（Phase 1 起数据目录已迁移）
_CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "project.yaml")
                      .read_text(encoding="utf-8"))
PTB = Path(_CFG["ptbxl_root"])
GEO = Path(_CFG["georgia_root"])
OUT = Path(__file__).resolve().parents[1] / "data" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)

SPLIT = {**{f"train": range(1, 9)}, **{"val": [9]}, **{"test": [10]}}


def split_of(fold: int) -> str:
    for name, folds in SPLIT.items():
        if fold in folds:
            return name
    raise ValueError(fold)


# ---------------------------------------------------------------- PTB-XL
def load_ptbxl():
    db = pd.read_csv(PTB / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    st = pd.read_csv(PTB / "scp_statements.csv", index_col=0)
    st["diagnostic"] = st["diagnostic"].fillna(0).astype(float)
    st["form"] = st["form"].fillna(0).astype(float)
    st["rhythm"] = st["rhythm"].fillna(0).astype(float)
    return db, st


def ptbxl_audit(db: pd.DataFrame, st: pd.DataFrame) -> dict:
    db = db.copy()
    db["split"] = db["strat_fold"].map(split_of)
    unknown = set().union(*[set(c) for c in db["scp_codes"]]) - set(st.index)
    assert not unknown, f"未知 SCP 编码: {unknown}"

    diag_codes = set(st.index[st["diagnostic"] == 1])
    form_codes = set(st.index[st["form"] == 1])
    rhythm_codes = set(st.index[st["rhythm"] == 1])
    class_map = st["diagnostic_class"].dropna().to_dict()
    sub_map = st["diagnostic_subclass"].dropna().to_dict()

    # 每条记录展开
    rows = []
    for ecg_id, codes in db["scp_codes"].items():
        for code in codes:
            rows.append({
                "ecg_id": ecg_id,
                "code": code,
                "likelihood": codes[code],
                "is_diag": code in diag_codes,
                "is_form": code in form_codes,
                "is_rhythm": code in rhythm_codes,
                "dclass": class_map.get(code),
                "dsub": sub_map.get(code),
            })
    long = pd.DataFrame(rows)
    long = long.merge(db[["patient_id", "strat_fold", "split", "age", "sex"]],
                      left_on="ecg_id", right_index=True, how="left")

    # 1. 每个 SCP 编码的记录/患者数
    per_code = (long.groupby("code")
                .agg(n_records=("ecg_id", "nunique"),
                     n_patients=("patient_id", "nunique"),
                     median_likelihood=("likelihood", "median"),
                     pct_likelihood_zero=("likelihood", lambda s: 100 * (s == 0).mean()),
                     is_diag=("is_diag", "max"),
                     is_form=("is_form", "max"),
                     is_rhythm=("is_rhythm", "max"),
                     dclass=("dclass", "first"),
                     dsub=("dsub", "first"))
                .sort_values("n_records", ascending=False))
    per_code["pct_of_records"] = 100 * per_code["n_records"] / len(db)
    per_code.to_csv(OUT / "ptbxl_scp_code_counts.csv", encoding="utf-8-sig")

    # 2. 官方五分类（诊断超类）
    diag_long = long[long["is_diag"] & long["dclass"].notna()].copy()
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    cls_rows = []
    for c in classes:
        sub = diag_long[diag_long["dclass"] == c]
        recs = set(sub["ecg_id"])
        cls_rows.append({
            "class": c,
            "n_records": len(recs),
            "pct_of_records": 100 * len(recs) / len(db),
            "n_patients": sub["patient_id"].nunique(),
            "median_age": float(db.loc[list(recs), "age"].median()),
            "pct_male": float(100 * (db.loc[list(recs), "sex"] == 1).mean()),
            "n_train": int((db.loc[list(recs), "split"] == "train").sum()),
            "n_val": int((db.loc[list(recs), "split"] == "val").sum()),
            "n_test": int((db.loc[list(recs), "split"] == "test").sum()),
        })
    cls_df = pd.DataFrame(cls_rows).set_index("class")
    # 无任何诊断编码的记录（只有 form/rhythm）
    has_diag = set(diag_long["ecg_id"])
    no_diag = db.index.difference(list(has_diag))
    cls_df.loc["(无诊断编码)"] = [len(no_diag), 100 * len(no_diag) / len(db),
                               int(db.loc[no_diag, "patient_id"].nunique()),
                               float(db.loc[no_diag, "age"].median()),
                               float(100 * (db.loc[no_diag, "sex"] == 1).mean()),
                               int((db.loc[no_diag, "split"] == "train").sum()),
                               int((db.loc[no_diag, "split"] == "val").sum()),
                               int((db.loc[no_diag, "split"] == "test").sum())]
    cls_df.to_csv(OUT / "ptbxl_superclass_counts.csv", encoding="utf-8-sig")

    # 3. 诊断子类
    sub_rows = []
    for sub_, grp in diag_long.groupby("dsub"):
        recs = set(grp["ecg_id"])
        sub_rows.append({
            "subclass": sub_,
            "dclass": grp["dclass"].iloc[0],
            "n_records": len(recs),
            "pct_of_records": 100 * len(recs) / len(db),
            "n_patients": grp["patient_id"].nunique(),
            "n_train": int((db.loc[list(recs), "split"] == "train").sum()),
            "n_val": int((db.loc[list(recs), "split"] == "val").sum()),
            "n_test": int((db.loc[list(recs), "split"] == "test").sum()),
        })
    sub_df = (pd.DataFrame(sub_rows)
              .sort_values(["n_records"], ascending=False)
              .set_index("subclass"))
    sub_df.to_csv(OUT / "ptbxl_subclass_counts.csv", encoding="utf-8-sig")

    # 4. 多标签统计
    n_codes = db["scp_codes"].apply(len)
    n_diag_codes = db["scp_codes"].apply(lambda d: sum(1 for k in d if k in diag_codes))
    classes_per_rec = (diag_long.groupby("ecg_id")["dclass"].nunique()
                       .reindex(db.index, fill_value=0))
    multi = {
        "n_records": int(len(db)),
        "codes_per_record": n_codes.value_counts().sort_index().to_dict(),
        "diag_codes_per_record": n_diag_codes.value_counts().sort_index().to_dict(),
        "records_with_0_diag": int((n_diag_codes == 0).sum()),
        "records_with_1_diag": int((n_diag_codes == 1).sum()),
        "records_with_2plus_diag": int((n_diag_codes >= 2).sum()),
        "records_with_2plus_diag_pct": float(100 * (n_diag_codes >= 2).mean()),
        "diag_classes_per_record": classes_per_rec.value_counts().sort_index().to_dict(),
        "records_with_2plus_classes": int((classes_per_rec >= 2).sum()),
        "records_with_2plus_classes_pct": float(100 * (classes_per_rec >= 2).mean()),
        "mean_codes_per_record": float(n_codes.mean()),
    }

    # 5. 超类共现
    co = pd.DataFrame(0, index=classes, columns=classes, dtype=int)
    rec_classes = diag_long.groupby("ecg_id")["dclass"].apply(lambda s: set(s))
    for cs in rec_classes:
        for a in cs:
            for b in cs:
                co.loc[a, b] += 1
    co.to_csv(OUT / "ptbxl_superclass_cooccurrence.csv", encoding="utf-8-sig")

    # 6. 子类共现（仅 MI 内部与常见传导阻滞）
    top_sub = sub_df.index.tolist()
    sub_co = pd.DataFrame(0, index=top_sub, columns=top_sub, dtype=int)
    rec_subs = diag_long.groupby("ecg_id")["dsub"].apply(lambda s: set(s))
    for ss in rec_subs:
        for a in ss:
            if a in sub_co.index:
                for b in ss:
                    if b in sub_co.columns:
                        sub_co.loc[a, b] += 1
    sub_co.to_csv(OUT / "ptbxl_subclass_cooccurrence.csv", encoding="utf-8-sig")

    # 7. 二分类 NORM vs abnormal
    norm_recs = set(long.loc[long["code"] == "NORM", "ecg_id"])
    abn_recs = set(diag_long.loc[diag_long["dclass"] != "NORM", "ecg_id"])
    binary = {
        "NORM_only_or_with": len(norm_recs),
        "abnormal": len(abn_recs),
        "both": len(norm_recs & abn_recs & set(diag_long.loc[diag_long["dclass"] == "NORM", "ecg_id"])),
        "neither": len(db.index) - len(norm_recs | abn_recs),
    }

    # 8. 诊断子类的"纯标签"子集：该记录只属于这一个诊断子类（单标签、无其他超类）
    pure = {}
    for sub_ in top_sub:
        recs = set(diag_long.loc[diag_long["dsub"] == sub_, "ecg_id"])
        pure[sub_] = int(sum(1 for r in recs
                             if len(rec_classes.get(r, set())) == 1))
    binary["pure_single_class_counts"] = pure

    # 9. likelihood 分布
    lk = long["likelihood"]
    like_stats = {
        "n_statements": int(len(lk)),
        "pct_zero": float(100 * (lk == 0).mean()),
        "pct_100": float(100 * (lk == 100).mean()),
        "pct_lt_100": float(100 * (lk < 100).mean()),
        "quantiles": {str(q): float(lk.quantile(q)) for q in (0, .25, .5, .75, 1)},
        "diagnostic_pct_zero": float(100 * (diag_long["likelihood"] == 0).mean()),
    }

    # 10. 年龄/性别分布
    demo = db[["age", "sex"]].copy()
    demo_stats = {
        "age_median": float(demo["age"].median()),
        "age_p01": float(demo["age"].quantile(.01)),
        "age_p99": float(demo["age"].quantile(.99)),
        "age_gt100": int((demo["age"] > 100).sum()),
        "sex_counts": demo["sex"].value_counts().to_dict(),
    }

    return {
        "n_records": int(len(db)),
        "n_patients": int(db["patient_id"].nunique()),
        "n_scp_codes": int(len(st)),
        "n_scp_diagnostic": len(diag_codes),
        "n_scp_form": len(form_codes),
        "n_scp_rhythm": len(rhythm_codes),
        "superclass_counts": cls_df.to_dict(orient="index"),
        "subclass_counts": sub_df.to_dict(orient="index"),
        "multilabel": multi,
        "cooccurrence": co.to_dict(),
        "binary": binary,
        "likelihood": like_stats,
        "demographics": demo_stats,
        "figures": {
            "n_norm_records": len(norm_recs),
            "n_records_no_diag_code": int(len(no_diag)),
        },
    }


# ---------------------------------------------------------------- Georgia
DX_RE = re.compile(r"^#Dx:\s*(.*)$")


def georgia_audit() -> dict:
    files = sorted(GEO.glob("*.hea"))
    recs = []
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        dx, rx, hx, sx, age, sex = "", "", "", "", None, None
        dur = None
        lines = txt.splitlines()
        if lines:
            parts = lines[0].split()
            if len(parts) >= 4:
                dur = int(parts[3]) / float(parts[2])
        for ln in lines:
            s = ln.strip()
            if s.startswith("#Dx:"):
                dx = s.split(":", 1)[1].strip()
            elif s.startswith("#Rx:"):
                rx = s.split(":", 1)[1].strip()
            elif s.startswith("#Hx:"):
                hx = s.split(":", 1)[1].strip()
            elif s.startswith("#Sx:"):
                sx = s.split(":", 1)[1].strip()
            elif s.startswith("#Age:"):
                v = s.split(":", 1)[1].strip()
                age = None if v.lower() in ("nan", "unknown", "") else float(v)
            elif s.startswith("#Sex:"):
                v = s.split(":", 1)[1].strip()
                sex = v
        recs.append({"record": f.stem, "duration_sec": dur, "age": age, "sex": sex,
                     "dx_raw": dx, "rx_raw": rx, "hx_raw": hx, "sx_raw": sx})
    g = pd.DataFrame(recs)

    def parse_codes(s: str):
        if not s or s.lower() in ("unknown", "nan", ""):
            return []
        raw = [c.strip() for c in re.split(r"[,;|/ ]+", s) if c.strip()]
        # 同一条记录内可能重复列出同一编码；按记录去重（与官方映射的 Georgia 计数一致）
        return list(dict.fromkeys(raw))

    g["dx_codes"] = g["dx_raw"].apply(parse_codes)
    g["n_dx"] = g["dx_codes"].apply(len)
    g["rx_codes"] = g["rx_raw"].apply(parse_codes)

    counter = Counter(c for cs in g["dx_codes"] for c in cs)
    code_df = pd.DataFrame(
        [{"snomed": c, "n_records": n} for c, n in counter.most_common()])
    code_df["pct_of_records"] = 100 * code_df["n_records"] / len(g)
    code_df.to_csv(OUT / "georgia_snomed_counts.csv", index=False, encoding="utf-8-sig")

    rx_counter = Counter(c for cs in g["rx_codes"] for c in cs)
    rx_df = pd.DataFrame(
        [{"rx_code": c, "n_records": n} for c, n in rx_counter.most_common()])
    rx_df.to_csv(OUT / "georgia_rx_counts.csv", index=False, encoding="utf-8-sig")

    multi = {
        "n_records": int(len(g)),
        "records_with_0_dx": int((g["n_dx"] == 0).sum()),
        "records_with_1_dx": int((g["n_dx"] == 1).sum()),
        "records_with_2plus_dx": int((g["n_dx"] >= 2).sum()),
        "dx_per_record": g["n_dx"].value_counts().sort_index().to_dict(),
        "n_unique_snomed": int(code_df["snomed"].nunique()),
        "top_codes": code_df.head(20).to_dict(orient="records"),
    }
    demo = {
        "n": int(len(g)),
        "age_missing": int(g["age"].isna().sum()),
        "age_median": float(g["age"].median()),
        "age_min": float(g["age"].min()),
        "age_max": float(g["age"].max()),
        "sex_counts": g["sex"].value_counts(dropna=False).to_dict(),
        "duration_counts": g["duration_sec"].value_counts().to_dict(),
    }
    return {
        "multi": multi,
        "demographics": demo,
        "n_unique_rx": int(rx_df["rx_code"].nunique()) if len(rx_df) else 0,
    }, g, code_df


if __name__ == "__main__":
    db, st = load_ptbxl()
    res = ptbxl_audit(db, st)
    (OUT / "ptbxl_label_audit.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    gres, gdf, gcode = georgia_audit()
    (OUT / "georgia_label_audit.json").write_text(
        json.dumps(gres, ensure_ascii=False, indent=2), encoding="utf-8")
    gdf.to_csv(OUT / "georgia_records_meta.csv", index=False, encoding="utf-8-sig")

    print("=== PTB-XL ===")
    print(f"records={res['n_records']} patients={res['n_patients']} "
          f"codes={res['n_scp_codes']} diag={res['n_scp_diagnostic']} "
          f"form={res['n_scp_form']} rhythm={res['n_scp_rhythm']}")
    print("\n-- superclass --")
    print(pd.DataFrame(res["superclass_counts"]).T.to_string())
    print("\n-- multilabel --")
    print(json.dumps(res["multilabel"], ensure_ascii=False, indent=1))
    print("\n-- likelihood --")
    print(json.dumps(res["likelihood"], ensure_ascii=False))
    print("\n-- cooccurrence --")
    print(pd.DataFrame(res["cooccurrence"]).to_string())
    print("\n-- top 25 subclass --")
    print(pd.DataFrame(res["subclass_counts"]).T.head(25).to_string())

    print("\n=== Georgia ===")
    print(json.dumps(gres["multi"], ensure_ascii=False, indent=1))
    print(json.dumps(gres["demographics"], ensure_ascii=False, indent=1))
    print(gcode.head(30).to_string())
