cd /d %~dp0..
set REFIT_GENES=500
set REFIT_PERM=5
set REFIT_NGENES=0
set REFIT_PS=MTG_CPS
set REFIT_TAG=_mtgcps
python sim\02_refit_allen_real.py Sst 10 > results\sim\refit_Sst_mtgcps.log 2>&1
set REFIT_PS=CPS_Global_pTau
set REFIT_TAG=_ptau
python sim\02_refit_allen_real.py Sst 10 > results\sim\refit_Sst_ptau.log 2>&1
set REFIT_PS=CPS_Global_ABeta
set REFIT_TAG=_abeta
python sim\02_refit_allen_real.py Sst 10 > results\sim\refit_Sst_abeta.log 2>&1
set REFIT_PS=CPS_Global
set REFIT_GENES=1000
set REFIT_NGENES=1
set REFIT_TAG=_full
for %%s in (Sst L6-CT Astrocyte) do python sim\02_refit_allen_real.py %%s 10 > results\sim\refit_%%s_full.log 2>&1
