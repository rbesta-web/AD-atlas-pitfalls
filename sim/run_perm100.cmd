@echo off
rem 100 donor-level permutations per cell type (200 random genes, genes-detected covariate), for permutation calibration.
cd /d %~dp0..
set REFIT_GENES=200
set REFIT_PERM=100
set REFIT_NGENES=1
set REFIT_PS=CPS_Global
set REFIT_TAG=_perm100
for %%s in (Sst L6-CT Astrocyte) do python sim\02_refit_allen_real.py %%s 10 > results\sim\refit_%%s_perm100.log 2>&1
