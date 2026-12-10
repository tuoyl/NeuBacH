set -e
PY=".venv/Scripts/python.exe -I"
NEW=E:/NeuBacH/m2_f23h; CUT=378691200
MON="veto_s32,large_evt_s32,pm_s32,self_csi_s256,blind_26-30_s256,blind_30-50_s256,blind_50-80_s256,blind_80-100_s256,blind_100-150_s256,csi_b0_s256,csia_b0_s256,csi_b1_s256,csia_b1_s256,csi_b2_s256,csia_b2_s256,csi_b3_s256,csia_b3_s256,csi_b4_s256,csia_b4_s256,csi_b5_s256,csia_b5_s256,csi_b6_s256,csia_b6_s256,csi_b7_s256,csia_b7_s256,csi_b8_s256,csia_b8_s256"
ROWS="--rows E:/NeuBacH/inputs_v1/rows.parquet --rows E:/NeuBacH/saa_rows/rows.parquet"
[ -e $NEW ] && { echo "root exists"; exit 3; }
date
$PY scripts/m2/root.py D:/NeuBacH/t24 $NEW 0 --table-only --rows E:/NeuBacH/saa_rows/rows.parquet
FIRST=0 CACHE_BLANK=E:/NeuBacH/inputs_v1/cache_all_lcs2 CACHE_CRAB=E:/NeuBacH/chain/cache_crab_lc CACHE_CRAB_NEW=E:/NeuBacH/chain/cache_crab_new_lc SEEDS='1 2 3' PREDICT_OPTS="$ROWS" sh scripts/m2/forward_all.sh D:/NeuBacH/t24 $NEW $CUT D:/NeuBacH/crab_r5 E:/NeuBacH/crab_m2f23h D:/NeuBacH/crab_new5 E:/NeuBacH/crab_new_m2f23h --epochs 120 --last --monitors "$MON" --monitor-activation csi_b,self_csi,blind_ --occulted 3
echo CHAIN-DONE; date
