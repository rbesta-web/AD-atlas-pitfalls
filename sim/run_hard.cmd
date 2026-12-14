set REFIT_GENES=500
set REFIT_PERM=10
set REFIT_TAG=_hard
cd /d %~dp0..
for %%s in (Sst L6-CT Astrocyte) do python sim\02_refit_allen_real.py %%s 10 > results\sim\refit_%%s_hard.log 2>&1
