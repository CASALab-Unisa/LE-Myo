# Data folder

Put the NinaPro databases here (they are not included in the repository). Download the
per-participant `.zip` archives from <https://ninapro.hevs.ch/> and unpack them with
`bash scripts/unpack_ninapro.sh <DB> <folder with the .zip files>`, or by hand, so that:

```
data/
├── Ninapro_DB7/Subject_1/S1_E1_A1.mat, S1_E2_A1.mat          (Subject_1 ... Subject_20)
├── Ninapro_DB2/DB2_s1/S1_E1_A1.mat, S1_E2_A1.mat, S1_E3_A1.mat   (DB2_s1 ... DB2_s40)
├── Ninapro_DB3/DB3_s1/S1_E1_A1.mat, S1_E2_A1.mat, S1_E3_A1.mat   (DB3_s1 ... DB3_s11)
└── Ninapro_DB6/DB6_s1_a/, DB6_s1_b/                           (optional, S<j>_D<d>_T<t>.mat)
```

The preprocessing (`bash scripts/preprocess_all.sh`) writes the windows next to them:

```
data/
├── DB7_400_100_normx/{EMG,ACC,GLOVE}{Train,Test}/s<j>.h5
├── DB2_400_100_normx/...
└── DB3_400_100_normx/...
```

This folder is the default of all scripts. To keep the data elsewhere, set `DATA=/path/to/folder`
for the shell scripts or `--data-root /path/to/folder` for the Python scripts (or the `LEMYO_DATA`
environment variable).
