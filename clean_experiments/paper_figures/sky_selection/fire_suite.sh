source $HOME/venvs/galactopinns/bin/activate
cd sky_selection
CAT=/orcd/pool/007/pablomer/galactoPINNs/data/pulsars/data.csv

for sim in m12i m12b m12c m12f m12m m12r m12w; do
  python suite.py --sim $sim --catalog $CAT      # reuses ../cache/<sim>_oldstars_r5_age1.npz
done
python summary.py                                 # 7-row grid across all sims
