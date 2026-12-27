#!/usr/bin/env python3
"""Preregistered TB calibration analysis. OSF 10.17605/OSF.IO/782JX.
Reads data/isolates.csv, data/features.npz, data/feature_index.json, data/grades.csv
Writes results/*.csv, results/gates.json, figures/*.png
Seeds: random split 20261227; bootstrap 20261228; recalibration 20261229.
"""
import json, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent.parent
DATA,RES,FIG=BASE/"data",BASE/"results",BASE/"figures"
PRIMARY=["INH","RIF","EMB","LEV","ETH"]; SECONDARY=["MXF","KAN","AMI","CFZ"]
rng_boot=np.random.default_rng(20261228)

iso=pd.read_csv(DATA/"isolates.csv",dtype={"COUNTRY":str,"LINEAGE":str})
z=np.load(DATA/"features.npz",allow_pickle=True)
X=sparse.csr_matrix((z["data"],z["indices"],z["indptr"]),shape=tuple(z["shape"]))
fidx=json.load(open(DATA/"feature_index.json"))  # drug -> list of variant names (cols are global union)
col_of={v:i for i,v in enumerate(fidx["columns"])}
grades=pd.read_csv(DATA/"grades.csv")  # UNIQUEID + grade_<drug> (1/2/3/0 none) aligned to iso order
assert (grades.UNIQUEID.values==iso.UNIQUEID.values).all()
print("iso",iso.shape,"X",X.shape,"nnz",X.nnz)

def fit_predict(Xtr,ytr,Xte):
    # rare filter <5 in training
    counts=np.asarray(Xtr.sum(axis=0)).ravel()
    keep=np.where(counts>=5)[0]
    if len(keep)==0 or len(np.unique(ytr))<2:
        p=np.full(Xte.shape[0], ytr.mean() if len(ytr) else 0.5)
        return p, keep
    m=LogisticRegression(C=1.0,solver="lbfgs",max_iter=1000)
    m.fit(Xtr[:,keep],ytr)
    return m.predict_proba(Xte[:,keep])[:,1], keep

def calib_fit(y,p):
    x=logit(np.clip(p,1e-6,1-1e-6))
    if len(np.unique(y))<2: return np.nan,np.nan,np.nan
    # Newton for intercept+slope
    a,b=0.0,1.0
    for _ in range(50):
        q=expit(a+b*x); r=y-q; w=q*(1-q)
        g=np.array([r.sum(),(r*x).sum()])
        H=np.array([[w.sum(),(w*x).sum()],[(w*x).sum(),(w*x*x).sum()]])
        try: step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError: break
        a+=step[0]; b+=step[1]
        if np.max(np.abs(step))<1e-10: break
    a0=0.0
    for _ in range(50):
        q=expit(a0+x); g=np.sum(y-q); h=-np.sum(q*(1-q))
        if h==0: break
        step=g/h; a0-=step
        if abs(step)<1e-10: break
    return float(a),float(b),float(a0)

def ece(y,p,bins=10):
    order=np.argsort(p); y=y[order]; p=p[order]
    chunks=np.array_split(np.arange(len(y)),bins)
    return float(np.mean([abs(p[c].mean()-y[c].mean()) for c in chunks if len(c)]))

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    inter,slope,citl=calib_fit(y,p)
    out=dict(n=len(y),events=int(y.sum()),frac_R=float(y.mean()),
        calib_intercept=inter,calib_slope=slope,citl=citl,
        brier=float(np.mean((p-y)**2)),ece=ece(y,p),
        auroc=float(roc_auc_score(y,p)) if len(np.unique(y))>1 else np.nan,
        auprc=float(average_precision_score(y,p)) if y.sum()>0 else np.nan)
    pred=(p>=0.5).astype(int)
    tp=int(((pred==1)&(y==1)).sum()); fn=int(((pred==0)&(y==1)).sum())
    tn=int(((pred==0)&(y==0)).sum()); fp=int(((pred==1)&(y==0)).sum())
    out.update(sens=tp/(tp+fn) if tp+fn else np.nan, spec=tn/(tn+fp) if tn+fp else np.nan,
               vme=fn/(tp+fn) if tp+fn else np.nan, major_err=fp/(fp+tn) if fp+tn else np.nan)
    return out

def boot_ci(y,p,B=1000):
    y=np.asarray(y,float); p=np.asarray(p,float); n=len(y)
    keys=["calib_intercept","calib_slope","ece","brier","auroc"]
    vals={k:[] for k in keys}
    for b in range(B):
        idx=rng_boot.integers(0,n,n)
        if len(np.unique(y[idx]))<2: continue
        m=metrics(y[idx],p[idx])
        for k in keys: vals[k].append(m[k])
    return {k:(float(np.nanpercentile(v,2.5)),float(np.nanpercentile(v,97.5))) for k,v in vals.items()}

def drug_X(drug):
    cols=[col_of[v] for v in fidx["by_drug"][drug]]
    return X[:,cols], cols

def run_splits(drug, iso_df, ycol, Xd, label):
    """returns pooled preds df + per-fold rows for country/lineage/random"""
    y_all=iso_df[ycol].map({"R":1,"S":0})
    base_mask=y_all.notna().values
    results={}; fold_rows=[]
    # country
    for split in ["country","lineage","random"]:
        preds=np.full(len(iso_df),np.nan); fold_of=np.array([""]*len(iso_df),dtype=object)
        if split=="country":
            elig=[]
            for c,sub in iso_df[base_mask & (iso_df.COUNTRY!="MISSING")].groupby("COUNTRY"):
                yy=y_all[sub.index]
                if (yy==1).sum()>=50 and (yy==0).sum()>=50: elig.append(c)
            for c in sorted(elig):
                te=np.where(base_mask & (iso_df.COUNTRY.values==c))[0]
                tr=np.where(base_mask & (iso_df.COUNTRY.values!="MISSING") & (iso_df.COUNTRY.values!=c))[0]
                p,keep=fit_predict(Xd[tr],y_all.values[tr].astype(float),Xd[te])
                preds[te]=p; fold_of[te]=c
                fold_rows.append(dict(population=label,drug=drug,split=split,fold=c,
                    n_train=len(tr),n_features_kept=len(keep),**metrics(y_all.values[te],p)))
        elif split=="lineage":
            for lin in ["1","2","3","4"]:
                te=np.where(base_mask & (iso_df.LINEAGE.values==lin))[0]
                tr=np.where(base_mask & iso_df.LINEAGE.isin(["1","2","3","4"]).values & (iso_df.LINEAGE.values!=lin))[0]
                yy=y_all.values[te]
                if (yy==1).sum()<50 or (yy==0).sum()<50:
                    fold_rows.append(dict(population=label,drug=drug,split=split,fold=lin,
                        n_train=len(tr),n_features_kept=0,n=len(te),events=int(np.nansum(yy)),
                        note="ineligible <50R or <50S")); continue
                p,keep=fit_predict(Xd[tr],y_all.values[tr].astype(float),Xd[te])
                preds[te]=p; fold_of[te]=lin
                fold_rows.append(dict(population=label,drug=drug,split=split,fold=lin,
                    n_train=len(tr),n_features_kept=len(keep),**metrics(yy,p)))
        else: # random 5-fold stratified on eligible-country set
            elig_mask=np.zeros(len(iso_df),bool)
            for c,sub in iso_df[base_mask & (iso_df.COUNTRY!="MISSING")].groupby("COUNTRY"):
                yy=y_all[sub.index]
                if (yy==1).sum()>=50 and (yy==0).sum()>=50: elig_mask[sub.index.values]=True
            idx=np.where(elig_mask)[0]
            rng=np.random.default_rng(20261227)
            fold_id=np.zeros(len(idx),int)
            for cls in [0,1]:
                ii=np.where(y_all.values[idx]==cls)[0]; rng.shuffle(ii)
                fold_id[ii]=np.arange(len(ii))%5
            for k in range(5):
                te=idx[fold_id==k]; tr=idx[fold_id!=k]
                p,keep=fit_predict(Xd[tr],y_all.values[tr].astype(float),Xd[te])
                preds[te]=p; fold_of[te]=f"rand{k}"
                fold_rows.append(dict(population=label,drug=drug,split=split,fold=f"rand{k}",
                    n_train=len(tr),n_features_kept=len(keep),**metrics(y_all.values[te],p)))
        m=~np.isnan(preds)
        results[split]=pd.DataFrame(dict(UNIQUEID=iso_df.UNIQUEID.values[m],
            COUNTRY=iso_df.COUNTRY.values[m],LINEAGE=iso_df.LINEAGE.values[m],
            fold=fold_of[m],y=y_all.values[m],p=preds[m],drug=drug,split=split,population=label))
    return results, fold_rows

all_pooled=[]; all_folds=[]; pooled_rows=[]
pred_store={}
for drug in PRIMARY+SECONDARY:
    Xd,_=drug_X(drug)
    res,folds=run_splits(drug,iso,f"y_{drug}",Xd,"primary_UKMYC")
    all_folds+=folds
    for split,df in res.items():
        pred_store[(drug,split)]=df; all_pooled.append(df)
        m=metrics(df.y.values,df.p.values)
        row=dict(population="primary_UKMYC",drug=drug,split=split,
                 primary=drug in PRIMARY,**m)
        if drug in PRIMARY:
            ci=boot_ci(df.y.values,df.p.values)
            for k,(lo,hi) in ci.items(): row[k+"_lo"]=lo; row[k+"_hi"]=hi
        pooled_rows.append(row)
        print(drug,split,"n",m["n"],"slope",round(m["calib_slope"],3),
              "int",round(m["calib_intercept"],3),"auroc",round(m["auroc"],3),flush=True)

pooled=pd.DataFrame(pooled_rows); pooled.to_csv(RES/"pooled_metrics.csv",index=False)
pd.DataFrame(all_folds).to_csv(RES/"per_fold_metrics.csv",index=False)
pd.concat(all_pooled).to_csv(RES/"pooled_predictions.csv",index=False)

# ---- gates ----
gate_drugs=[]
for drug in PRIMARY:
    c=pooled[(pooled.drug==drug)&(pooled.split=="country")].iloc[0]
    r=pooled[(pooled.drug==drug)&(pooled.split=="random")].iloc[0]
    miscal = (c.calib_slope<0.8 or c.calib_slope>1.25 or abs(c.calib_intercept)>0.5)
    drop = r.auroc-c.auroc
    gate_drugs.append(dict(drug=drug,slope=c.calib_slope,intercept=c.calib_intercept,
        auroc_country=c.auroc,auroc_random=r.auroc,auroc_drop=drop,
        miscalibrated=bool(miscal),counts_toward_gate=bool(miscal and drop<0.03)))
n_gate=sum(d["counts_toward_gate"] for d in gate_drugs)
print("H1 gate drugs",gate_drugs,"n",n_gate)

# ---- recalibration ----
rng=np.random.default_rng(20261229)
recal_rows=[]
for drug in PRIMARY:
    df=pred_store[(drug,"country")]
    for country,sub in df.groupby("fold"):
        y=sub.y.values.astype(float); p=sub.p.values
        lp=logit(np.clip(p,1e-6,1-1e-6))
        for nloc in [25,50,100,200,500]:
            if nloc>=len(sub): continue
            for rep in range(200):
                # stratified draw
                idx1=np.where(y==1)[0]; idx0=np.where(y==0)[0]
                n1=int(round(nloc*y.mean())); n1=max(1,min(n1,len(idx1)-1,nloc-1))
                n0=nloc-n1
                if n0>len(idx0)-1: continue
                loc=np.concatenate([rng.choice(idx1,n1,replace=False),
                                    rng.choice(idx0,n0,replace=False)])
                rem=np.setdiff1d(np.arange(len(y)),loc)
                if len(np.unique(y[rem]))<2: continue
                for method in ["intercept_only","platt"]:
                    if method=="intercept_only":
                        a=0.0; x=lp[loc]
                        for _ in range(50):
                            q=expit(a+x); g=np.sum(y[loc]-q); h=-np.sum(q*(1-q))
                            if h==0: break
                            step=g/h; a-=step
                            if abs(step)<1e-10: break
                        p_new=expit(a+lp[rem])
                    else:
                        m=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000)
                        m.fit(lp[loc].reshape(-1,1),y[loc])
                        p_new=m.predict_proba(lp[rem].reshape(-1,1))[:,1]
                    mm=metrics(y[rem],p_new)
                    recal_rows.append(dict(drug=drug,country=country,n_local=nloc,rep=rep,
                        method=method,slope=mm["calib_slope"],intercept=mm["calib_intercept"],
                        ece=mm["ece"],brier=mm["brier"],n_remainder=len(rem)))
    print("recal done",drug,flush=True)
recal=pd.DataFrame(recal_rows); recal.to_csv(RES/"recalibration_draws.csv",index=False)
recal_sum=(recal.groupby(["drug","country","n_local","method"])
    .agg(median_slope=("slope","median"),q1_slope=("slope",lambda s:s.quantile(.25)),
         q3_slope=("slope",lambda s:s.quantile(.75)),median_intercept=("intercept","median"),
         median_ece=("ece","median"),median_brier=("brier","median"),draws=("rep","count"))
    .reset_index())
recal_sum.to_csv(RES/"recalibration_summary.csv",index=False)
# H3: pooled across countries = median across draws and countries (per protocol wording:
# median across draws and countries) -> median of country medians
h3=[]
for drug in PRIMARY:
    for method in ["intercept_only","platt"]:
        for nloc in [25,50,100,200]:
            s=recal_sum[(recal_sum.drug==drug)&(recal_sum.method==method)&(recal_sum.n_local==nloc)]
            if len(s)==0: continue
            med=float(s.median_slope.median())
            h3.append(dict(drug=drug,method=method,n_local=nloc,n_countries=len(s),
                           median_of_country_median_slopes=med,
                           in_range=bool(0.8<=med<=1.25)))
h3df=pd.DataFrame(h3); h3df.to_csv(RES/"recalibration_gate.csv",index=False)
h3_drugs=set()
for drug in PRIMARY:
    if h3df[(h3df.drug==drug)&(h3df.in_range)].shape[0]>0: h3_drugs.add(drug)
print("H3 drugs meeting",h3_drugs)

gates=dict(H1_calibration_failure_gate_pass=bool(n_gate>=2),H1_n_drugs=n_gate,
           H1_per_drug=gate_drugs,
           H3_recalibration_gate_pass=bool(len(h3_drugs)>=2),
           H3_drugs=sorted(h3_drugs))
json.dump(gates,open(RES/"gates.json","w"),indent=2,default=float)
print(json.dumps(gates,indent=2,default=float))

# ---- calibration plots ----
for split in ["country","lineage","random"]:
    fig,axes=plt.subplots(1,5,figsize=(15,3.2),sharex=True,sharey=True)
    for ax,drug in zip(axes,PRIMARY):
        df=pred_store[(drug,split)]; y=df.y.values; p=df.p.values
        order=np.argsort(p); chunks=np.array_split(order,10)
        xs=[p[c].mean() for c in chunks]; ys=[y[c].mean() for c in chunks]
        ns=[len(c) for c in chunks]
        ax.plot([0,1],[0,1],"--",color="grey",lw=1)
        ax.plot(xs,ys,"o-"); ax.set_title(f"{drug} n={len(y)}")
        ax.set_xlabel("mean predicted"); ax.set_xlim(0,1); ax.set_ylim(0,1)
    axes[0].set_ylabel("observed resistant fraction")
    fig.suptitle(f"Calibration by decile, {split}-held-out (primary drugs)")
    fig.tight_layout(); fig.savefig(FIG/f"calibration_{split}.png",dpi=150); plt.close(fig)

# forest-style slope/intercept
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,metric,ideal,band in [(axes[0],"calib_slope",1,(0.8,1.25)),(axes[1],"calib_intercept",0,(-0.5,0.5))]:
    yy=0
    for drug in PRIMARY:
        for split,mark in [("country","o"),("lineage","s"),("random","^")]:
            r=pooled[(pooled.drug==drug)&(pooled.split==split)].iloc[0]
            ax.errorbar(r[metric],yy,xerr=[[r[metric]-r[metric+"_lo"]],[r[metric+"_hi"]-r[metric]]],
                        fmt=mark,label=split if yy<3 else None)
            yy+=1
        yy+=0.5
    ax.axvline(ideal,color="grey",ls="--"); ax.axvspan(band[0],band[1],color="green",alpha=0.08)
    ax.set_yticks([]); ax.set_xlabel(metric)
axes[0].legend(); fig.tight_layout(); fig.savefig(FIG/"forest_calibration.png",dpi=150)
print("done")
