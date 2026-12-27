#!/usr/bin/env python3
"""Build isolate-level dataset + WHO catalogue mutation features.
Protocol: OSF 10.17605/OSF.IO/782JX. Run from analysis/ with PYTHONPATH=.pylibs
Outputs: data/isolates.csv, data/features_primary.npz (sparse), data/feature_index.json,
         data/grade_scores.csv, results/catalogue_matching.csv
"""
import json, gzip, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

BASE = Path(__file__).resolve().parent.parent
GATE0 = BASE.parent / "gate0" / "data_v341"
DATA = BASE / "data"; RES = BASE / "results"
DRUGMAP = {"Isoniazid":"INH","Rifampicin":"RIF","Ethambutol":"EMB","Levofloxacin":"LEV",
           "Ethionamide":"ETH","Moxifloxacin":"MXF","Kanamycin":"KAN","Amikacin":"AMI",
           "Clofazimine":"CFZ"}
ALL_DRUGS = list(DRUGMAP.values())

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

# ---------- isolates / phenotypes ----------
g = pd.read_parquet(GATE0/"GENOMES.parquet").reset_index()
ds = pd.read_parquet(GATE0/"DST_SAMPLES.parquet").reset_index()
uk = pd.read_parquet(GATE0/"UKMYC_PHENOTYPES.parquet").reset_index()
meta = g.merge(ds[["UNIQUEID","COUNTRY_CODE"]],on="UNIQUEID",how="left")
meta["COUNTRY"] = meta.COUNTRY_CODE.where(meta.COUNTRY_CODE.notna() &
    (~meta.COUNTRY_CODE.astype(str).str.strip().isin(["","None","nan"])), "MISSING")
mtb = meta[meta.SPECIES=="M. tuberculosis"].copy()
uk_ids = set(uk.UNIQUEID) & set(mtb.UNIQUEID)
pop = mtb[mtb.UNIQUEID.isin(uk_ids)].copy().reset_index(drop=True)
assert len(pop)==15121, len(pop)
iso = pop[["UNIQUEID","COUNTRY","LINEAGE","SUBLINEAGE"]].copy()
iso["LINEAGE"]=iso.LINEAGE.astype(str).str.replace("lineage","",regex=False)
for drug in ALL_DRUGS+["RFB"]:
    sub = uk[(uk.DRUG==drug)&(uk.UNIQUEID.isin(uk_ids))][["UNIQUEID","BINARY_PHENOTYPE","PHENOTYPE_QUALITY","MIC"]]
    sub = sub.rename(columns={"BINARY_PHENOTYPE":f"y_{drug}","PHENOTYPE_QUALITY":f"q_{drug}","MIC":f"mic_{drug}"})
    iso = iso.merge(sub,on="UNIQUEID",how="left")
iso.to_csv(DATA/"isolates.csv",index=False)
print("isolates",iso.shape); print(iso.COUNTRY.value_counts().head())
print(iso.LINEAGE.value_counts(dropna=False))

# all-DST sensitivity phenotypes (consensus rule, protocol 10.1)
dm = pd.read_parquet(GATE0/"DST_MEASUREMENTS.parquet").reset_index()
dm = dm[dm.UNIQUEID.isin(set(mtb.UNIQUEID)) & dm.DRUG.isin(ALL_DRUGS)]
rows=[]
for (uid,drug),sub in dm.groupby(["UNIQUEID","DRUG"],observed=True):
    calls=set(sub.PHENOTYPE.dropna().astype(str))
    if "R" in calls and "S" not in calls: c="R"
    elif "S" in calls and "R" not in calls: c="S"
    elif "R" in calls and "S" in calls: c="DISCORDANT"
    else: c=None
    rows.append((uid,drug,c))
ad = pd.DataFrame(rows,columns=["UNIQUEID","DRUG","CALL"])
ad.to_csv(DATA/"alldst_calls.csv",index=False)
# all-DST population isolates (genome n DST) with country/lineage
ad_ids = set(pd.read_parquet(GATE0/"DST_MEASUREMENTS.parquet").reset_index().UNIQUEID)
ad_iso = mtb[mtb.UNIQUEID.isin(ad_ids)][["UNIQUEID","COUNTRY","LINEAGE"]].copy()
ad_iso["LINEAGE"]=ad_iso.LINEAGE.astype(str).str.replace("lineage","",regex=False)
ad_iso.to_csv(DATA/"isolates_alldst.csv",index=False)
print("alldst isolates",len(ad_iso))

# ---------- WHO catalogue ----------
cat = pd.read_csv(DATA/"who_catalogue_v2_master_file.txt",sep="\t",
    usecols=["drug","gene","mutation","variant","INITIAL CONFIDENCE GRADING"],dtype=str)
cat["DRUG"]=cat.drug.map(DRUGMAP); cat=cat[cat.DRUG.notna()].copy()
cat["grade"]=cat["INITIAL CONFIDENCE GRADING"].str.extract(r"^(\d)\)").astype(float)
cat.to_csv(DATA/"who_catalogue_parsed.csv",index=False)
print(cat.groupby(["DRUG","grade"]).size().unstack(fill_value=0))

# genomic coordinates: (pos,ref,alt) -> graded_variant ; also variant -> set of (pos,ref,alt)
vcf_map={}
for line in gzip.open(DATA/"who_catalogue_v2_genomic_coordinates.vcf.gz","rt"):
    if line.startswith("#"): continue
    f=line.rstrip("\n").split("\t")
    name=f[7].split("=",1)[1]
    vcf_map[(int(f[1]),f[3],f[4])]=name
print("vcf entries",len(vcf_map))
json.dump({f"{k[0]}|{k[1]}|{k[2]}":v for k,v in vcf_map.items()},
          open(DATA/"who_vcf_map.json","w"))

for f in ["who_catalogue_v2_master_file.txt","who_catalogue_v2_genomic_coordinates.vcf.gz","MUTATIONS.parquet"]:
    p=DATA/f
    if p.exists(): print(f, p.stat().st_size, sha(p))

# ---------- variant matching (declared operationalization) ----------
# WHO variant -> CRyPTIC (GENE, MUTATION) exact string, or special rule.
# Protein missense/synonymous: 3-letter -> 1-letter. Stop * -> !.
# c./n. SNV: lowercase ref+pos+alt in same gene.
# inhA_c.-154G>A = fabG1 c-15t ; inhA_c.-777C>T = fabG1 L203L with ALT cta.
# LoF = stop(!) OR frameshift indel (len%3!=0, coding) OR start-loss M1 definite
#       OR deletion >=50bp, in that gene.
# Specific p.Xxx###fs = frameshift indel with ceil(GENE_POSITION/3)==###.
# p.Met1? = definite M1 substitution (excl X/Z unknown/minor).
# Minor-allele rows (Z/X-suffixed MUTATION) do not exact-match: excluded.
AA={'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G',
'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
'Thr':'T','Trp':'W','Tyr':'Y','Val':'V','Ter':'!','*':'!'}
import re
def convert(gene,variant):
    """return (kind, gene, key) kind in exact|lof|fs|start|special"""
    if variant=="inhA_c.-154G>A": return ("exact","fabG1","c-15t")
    if variant=="inhA_c.-777C>T": return ("special","fabG1","L203L_cta")
    rest=variant.split("_",1)[1] if "_" in variant else variant
    if rest=="LoF" or rest=="deletion": return ("lof",gene,rest)
    m=re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*|\?)",rest)
    if m:
        a,pos,b=m.groups()
        if b=="?": return ("start",gene,pos)
        return ("exact",gene,f"{AA[a]}{pos}{AA.get(b,'!')}")
    m=re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)fs",rest)
    if m: return ("fs",gene,m.group(2))
    m=re.fullmatch(r"[cn]\.(-?\d+)([A-Z])>([A-Z])",rest)
    if m:
        pos,a,b=m.groups(); return ("exact",gene,f"{a.lower()}{pos}{b.lower()}")
    m=re.fullmatch(r"[cn]\.(-?\d+)(del|ins|dup)([A-Z]*)",rest)
    if m:
        pos,typ,seq=m.groups()
        typ="ins" if typ=="dup" else typ
        return ("exact",gene,f"{pos}_{typ}_{seq.lower()}" if seq else f"{pos}_{typ}")
    return ("unmatched",gene,rest)

mut=pd.read_parquet(DATA/"mutations_catalogue_genes.parquet").reset_index()
mut["MUTATION"]=mut.MUTATION.astype(str)
# index exact rows: (gene,mutation) -> array of UNIQUEID
exact={}
for (gname,mname),sub in mut.groupby(["GENE","MUTATION"],observed=True):
    exact[(gname,mname)]=sub.UNIQUEID.values
# special L203L cta
sp=mut[(mut.GENE=="fabG1")&(mut.MUTATION=="L203L")&(mut.ALT.astype(str).str.lower()=="cta")]
exact[("fabG1","L203L_cta")]=sp.UNIQUEID.values
# LoF / fs / start per gene
def lof_ids(gene):
    sub=mut[mut.GENE==gene]
    stop=sub[sub.MUTATION.str.endswith("!")]
    fs=sub[(sub.INDEL_LENGTH.notna())&(sub.INDEL_LENGTH%3!=0)&(sub.GENE_POSITION>0)]
    start=sub[sub.MUTATION.str.fullmatch(r"M1[A-WY-Z]")&(~sub.MUTATION.str.endswith(("X","Z")))]
    bigdel=sub[(sub.INDEL_LENGTH.notna())&(sub.INDEL_LENGTH<=-50)]
    return np.unique(np.concatenate([stop.UNIQUEID.values,fs.UNIQUEID.values,
                                     start.UNIQUEID.values,bigdel.UNIQUEID.values]))
_fs=mut[(mut.INDEL_LENGTH.notna())&(mut.INDEL_LENGTH%3!=0)&(mut.GENE_POSITION>0)].copy()
_fs["CODON"]=np.ceil(_fs.GENE_POSITION/3).astype(int)
_fs_groups={(g,int(c)):sub.UNIQUEID.values for (g,c),sub in _fs.groupby(["GENE","CODON"],observed=True)}
def fs_ids(gene,codon):
    return _fs_groups.get((gene,int(codon)),np.array([]))
def start_ids(gene):
    sub=mut[(mut.GENE==gene)&(mut.MUTATION.str.fullmatch(r"M1[A-WY-Z]"))&(~mut.MUTATION.str.endswith(("X","Z")))]
    return sub.UNIQUEID.values
lof_cache={}; fs_cache={}
_vid_cache={}
def variant_ids(gene,variant):
    if variant in _vid_cache: return _vid_cache[variant]
    out=_variant_ids(gene,variant); _vid_cache[variant]=out; return out
def _variant_ids(gene,variant):
    kind,gname,key=convert(gene,variant)
    if kind=="exact" or kind=="special": return exact.get((gname,key),np.array([])),kind
    if kind=="lof":
        if gname not in lof_cache: lof_cache[gname]=lof_ids(gname)
        return lof_cache[gname],kind
    if kind=="fs":
        k=(gname,key)
        if k not in fs_cache: fs_cache[k]=fs_ids(gname,key)
        return fs_cache[k],kind
    if kind=="start": return start_ids(gname),kind
    return np.array([]),kind

# feature columns = union of grade1/2 variants across drugs (name drug-specific in by_drug)
cat12=cat[cat.grade.isin([1,2])].drop_duplicates(["DRUG","variant"])
columns=sorted(cat12.variant.unique())
col_of={v:i for i,v in enumerate(columns)}
by_drug={d:sorted(cat12[cat12.DRUG==d].variant.unique()) for d in ALL_DRUGS}
json.dump({"columns":columns,"by_drug":by_drug},open(DATA/"feature_index.json","w"),indent=1)

def build_matrix(id_list):
    pos={u:i for i,u in enumerate(id_list)}
    rows=[];cols=[];match_rows=[]
    # variant -> ids (unique variants across drugs; gene from catalogue first occurrence)
    var_gene=cat12.drop_duplicates("variant").set_index("variant").gene.to_dict()
    for v in columns:
        ids,kind=variant_ids(var_gene[v],v)
        hit=[pos[u] for u in np.unique(ids) if u in pos]
        rows+=hit; cols+=[col_of[v]]*len(hit)
        match_rows.append(dict(variant=v,gene=var_gene[v],kind=kind,
                               n_isolates_in_population=len(hit)))
    X=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(id_list),len(columns)))
    X.data[:]=1
    return X,pd.DataFrame(match_rows)

X,mr=build_matrix(iso.UNIQUEID.tolist())
sparse.save_npz(DATA/"features.npz",X)
# save in npz format expected by 02 (data/indices/indptr/shape) - save_npz already does
mr.to_csv(RES/"catalogue_matching_primary.csv",index=False)
print("X",X.shape,"nnz",X.nnz); print(mr.sort_values("n_isolates_in_population").to_string())

ad_iso=pd.read_csv(DATA/"isolates_alldst.csv")
Xad,_=build_matrix(ad_iso.UNIQUEID.tolist())
sparse.save_npz(DATA/"features_alldst.npz",Xad)
print("Xad",Xad.shape,Xad.nnz)

# grades: per drug highest confidence present: grade1->3, grade2->2, grade3->1, none->0
grades=pd.DataFrame({"UNIQUEID":iso.UNIQUEID})
pos={u:i for i,u in enumerate(iso.UNIQUEID)}
for drug in ALL_DRUGS:
    score=np.zeros(len(iso),int)
    for grade,val in [(3,1),(2,2),(1,3)]:
        sub=cat[(cat.DRUG==drug)&(cat.grade==grade)].drop_duplicates("variant")
        hit=set()
        for _,r in sub.iterrows():
            ids,kind=variant_ids(r.gene,r.variant)
            hit.update([pos[u] for u in np.unique(ids) if u in pos])
        idx=list(hit)
        if idx: score[idx]=np.maximum(score[idx],val)
    grades[f"grade_{drug}"]=score
    print(drug,pd.Series(score).value_counts().sort_index().to_dict())
grades.to_csv(DATA/"grades.csv",index=False)
