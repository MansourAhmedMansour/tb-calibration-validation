# Deviations / operationalizations log
Date: 2026-12-27. Registration: OSF https://osf.io/782jx, DOI 10.17605/OSF.IO/782JX.

1. **Variant matching operationalization** (protocol 7.2.3 did not specify string formats):
   WHO protein variants converted 3-letter to 1-letter amino acid (p.Ser315Thr -> katG S315T);
   stop * -> ! (CRyPTIC format); c./n. SNVs -> lowercase ref+position+alt in same gene;
   inhA_c.-154G>A matched as fabG1 c-15t and inhA_c.-777C>T as fabG1 L203L with ALT=cta
   (genomic loci verified in WHO genomic-coordinates VCF: 1674048 G>A and 1673425 C>T).
   LoF = any stop (!), frameshift indel (length %3 != 0, coding), definite start-loss
   (M1 substitution excl. X/Z), or deletion >=50 bp in the gene.
   Specific p.Xxx###fs = frameshift indel with ceil(GENE_POSITION/3) == ###.
   p.Met1? = definite M1 substitution. Minor-allele rows (Z/X-suffixed MUTATION strings)
   do not exact-match and are therefore excluded from features.
   Unmatched grade 1/2 variants (0 isolates): rpoB_p.Phe433dup, rpoB_p.Thr444dup,
   rpoB_p.Gln432_Asp435delinsHis, Rv0678_p.Glu49fs, ethA_p.Cys403Tyr, katG_p.Met1?
   (last two matched by rule but absent in primary population).
2. **Software**: scikit-learn 1.10.0 (C parameter deprecated in favour of alpha=1/C;
   C=1.0 used as registered, alpha equivalent 1.0), numpy 1.26.4, pandas 2.1.4,
   scipy 1.11.4, pyarrow 17.0.0, Python 3.12.3. Unpenalised logistic fits approximated
   with C=1e6 (calibration/grade/Platt fits) except calibration slope/intercept and
   intercept-only recalibration, which used exact Newton solvers.
3. **Separated calibration fits**: 5 per-fold calibration logistic fits diverged
   (RIF PAK, LEV SWE, CFZ CHN/IND/VNM country folds). Slope/intercept set to NaN and
   flagged in per_fold_metrics.csv; CITL/ECE/AUROC reported. No pooled fit diverged.
4. **Recalibration gate summary**: "pooled across eligible countries (median across
   draws and countries)" implemented as median of per-country median slopes.
5. **WHO catalogue files**: master file and genomic-coordinates VCF from
   GTB-tbsequencing/mutation-catalogue-2023 commit 0bb3914348c5a4c981859601447834c08f03ee3d.
   SHA-256: master ff7600c1fbd4150422f696cdc9c94b2b324a139d10ca1518461f1a98c105e9cf;
   VCF fad70e81d32744f39d3358fe5f25e88a984dcfbf59eb4e29f50f46b516fdc747.
   CRyPTIC MUTATIONS.parquet MD5 d5feeeae14304006ba67aaaef84cff03 (matches Zenodo ETag),
   SHA-256 3f502fff7e369396b7345ad1182941fe25b7280f5baed09166e4b1bcf5bb668e.
6. No other deviation. Primary drugs, exclusions, eligibility, model, C=1.0, threshold,
   metrics and gates exactly as registered.
