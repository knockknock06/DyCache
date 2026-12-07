# Tracing the paper's 0.47% area claim

Checked on 2026-11-05 against Baijun HEAD
`9f28064b` (full hash in `git-report-history.json`). All 13 reachable commits,
all reflogs, and the two unreachable tree objects were inspected. The initial
commit is `d52fbc7f` (2026-07-20).

The two RTL modules and their area/power reports are byte-identical in every
commit up to that check. (On 2026-11-14 the two modules received English
comments only; their logic is unchanged and the reports are untouched.)
`git-report-history.json` records each commit and six SHA-256 hashes;
the original copies remain in the local research tree. The only later
change under these two units was making their filelists relative.

| Evidence | TopK area | Residency arithmetic area | Added area |
|---|---:|---:|---:|
| Initial and current Genus reports | 0.032425148 mm² | 0.154541802 mm² | 0.186966950 mm² |
| Earlier `ref2/DyCache (8).pdf`, Power and Area Analysis | 0.192 mm² | 0.155 mm² | 0.347 mm² |

The earlier paper explicitly divides 0.347 mm² by 74.19 mm²: **0.46772%**,
rounded to 0.47%. It also gives TopK power 0.120 W and residency power 0.059 W,
total 0.179 W / 52.27 W = 0.34245%. The archived RTL reports instead give
0.0195194 W and 0.0591177 W. The final paper retains 0.47% / 0.34% in Fig.12.

The earlier paper's TopK area and power are approximately six times the
single-unit reports. This is a numerical observation, **not evidence of six
instances**: no corresponding six-unit top, synthesis result, or figure-data
script was found in this repository. Its prose describes a shared engine.
Multiplying the exact report by six also does not give the quoted rounded
0.192 mm² / 0.120 W exactly. However, multiplying the README-rounded
0.032 mm² and 0.020 W by six gives those paper values exactly. This is a
possible arithmetic origin, not a recovered implementation or configuration.

Fig.12 has another discrepancy: the final PDF labels the added-area inset
TopK/residency as 67.04%/32.96% and the power inset as 55.33%/44.67%.
The earlier prose's area ratio is 55.33%/44.67%, while its power ratio is
67.04%/32.96%. This suggests the two inset ratios may have been exchanged;
the original plotting script was not found, so this remains an inference.

The AE computes **0.25255%** added area from the raw reports and the matching
20 MiB SRAM / final VPU baseline. It preserves the paper claims separately in
`../paper_fig12_claims.json`; it does not synthesize a missing result by scaling
TopK or present the paper figure as an independently reproduced RTL result.
