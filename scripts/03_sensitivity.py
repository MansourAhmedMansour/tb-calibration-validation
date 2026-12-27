#!/usr/bin/env python3
"""Pre-specified sensitivity analyses (protocol Section 10.1-10.3, 10.5 grade arm).
Reuses functions from 02_analysis by import would rerun it; instead duplicated minimal core.
Outputs results/sensitivity_pooled.csv, results/grade_arm_pooled.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0,str(Path(__file__).parent))
# import metrics helpers without running main: exec only function defs from 02
src=(Path(__file__).parent/"02_analysis.py").read_text()
head=src.split("all_pooled=[]")[0]
# strip data loading that needs grades etc? keep: it loads iso/X/fidx/grades - fine
exec(head,globals())

rows=[]
# 10.2 HIGH quality only; 10.3 EMB/ETH MIC4 excluded
for label,modify in [("HIGH_only",lambda d,drug: d.assign(**{f"y_{drug}":np.where(d[f"q_{drug}"]=="HIGH",d[f"y_{drug}"],np.nan)})),
                     ("EMB_ETH_MIC4_excluded",None)]:
    for drug in PRIMARY:
        if label=="EMB_ETH_MIC4_excluded" and drug not in ["EMB","ETH"]: continue
        d=iso.copy()
        if label=="HIGH_only": d=modify(d,drug)
        else:
            mic=pd.to_numeric(d[f"mic_{drug}"],errors="coerce")
            d.loc[mic==4,f"y_{drug}"]=np.nan
        Xd,_=drug_X(drug)
        res,folds=run_splits(drug,d,f"y_{drug}",Xd,label)
        for split,df in res.items():
            if split=="random": continue
            rows.append(dict(analysis=label,drug=drug,split=split,**metrics(df.y.values,df.p.values)))
        print(label,drug,flush=True)

# 10.1 all-DST population: features matrix is aligned to primary iso order;
# all-DST isolates may include samples outside primary -> feature builder must also
# emit features for all-DST isolate list. Handled via data/features_alldst.npz if present.
ad_path=DATA/"features_alldst.npz"
if ad_path.exists():
    ad_iso=pd.read_csv(DATA/"isolates_alldst.csv",dtype={"COUNTRY":str,"LINEAGE":str})
    calls=pd.read_csv(DATA/"alldst_calls.csv")
    z2=np.load(ad_path,allow_pickle=True)
    Xad=sparse.csr_matrix((z2["data"],z2["indices"],z2["indptr"]),shape=tuple(z2["shape"]))
    assert Xad.shape[0]==len(ad_iso)
    for drug in PRIMARY:
        c=calls[calls.DRUG==drug].set_index("UNIQUEID").CALL
        ad_iso[f"y_{drug}"]=ad_iso.UNIQUEID.map(c).where(ad_iso.UNIQUEID.map(c).isin(["R","S"]))
        cols=[col_of[v] for v in fidx["by_drug"][drug]]
        res,folds=run_splits(drug,ad_iso,f"y_{drug}",Xad[:,cols],"allDST")
        for split,df in res.items():
            if split=="random": continue
            rows.append(dict(analysis="allDST",drug=drug,split=split,**metrics(df.y.values,df.p.values)))
        print("allDST",drug,flush=True)
else:
    print("features_alldst.npz missing - allDST skipped (deviation to log)")

pd.DataFrame(rows).to_csv(RES/"sensitivity_pooled.csv",index=False)

# 10.5 grade-mapping arm: ordinal score = 3 if grade1 present, 2 if grade2, 1 if grade3, 0 none
# (highest confidence present). Logistic mapping fitted on training fold only.
grow=[]
for drug in PRIMARY+SECONDARY:
    score=grades[f"grade_{drug}"].values.astype(float)  # already encoded 3/2/1/0 by builder
    y_all=iso[f"y_{drug}"].map({"R":1,"S":0})
    base=y_all.notna().values
    for split in ["country","lineage"]:
        preds=np.full(len(iso),np.nan)
        if split=="country":
            folds=[]
            for c,sub in iso[base&(iso.COUNTRY!="MISSING")].groupby("COUNTRY"):
                yy=y_all[sub.index]
                if (yy==1).sum()>=50 and (yy==0).sum()>=50: folds.append(c)
            for c in sorted(folds):
                te=np.where(base&(iso.COUNTRY.values==c))[0]
                tr=np.where(base&(iso.COUNTRY.values!="MISSING")&(iso.COUNTRY.values!=c))[0]
                m=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000)
                m.fit(score[tr].reshape(-1,1),y_all.values[tr])
                preds[te]=m.predict_proba(score[te].reshape(-1,1))[:,1]
        else:
            for lin in ["1","2","3","4"]:
                te=np.where(base&(iso.LINEAGE.values==lin))[0]
                tr=np.where(base&iso.LINEAGE.isin(["1","2","3","4"]).values&(iso.LINEAGE.values!=lin))[0]
                yy=y_all.values[te]
                if (yy==1).sum()<50 or (yy==0).sum()<50: continue
                m=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000)
                m.fit(score[tr].reshape(-1,1),y_all.values[tr])
                preds[te]=m.predict_proba(score[te].reshape(-1,1))[:,1]
        msk=~np.isnan(preds)
        grow.append(dict(analysis="grade_mapping",drug=drug,split=split,
                         **metrics(y_all.values[msk],preds[msk])))
    print("grade",drug,flush=True)
pd.DataFrame(grow).to_csv(RES/"grade_arm_pooled.csv",index=False)
print("sensitivity done")
