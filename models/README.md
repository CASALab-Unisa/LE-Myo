# Models folder

Trained models are written here by the scripts (they are not included in the repository). Each `.pt`
file holds the network weights; the `.json` next to it holds the settings needed to rebuild the
network (database, number of classes, input modalities). `inference/predict.py` needs both.

| Files | Content | Produced by |
|---|---|---|
| `population/<DB>_pre.pt` + `.json` | population model, all participants of DB7 / DB2 / DB3 | `bash scripts/run_intra.sh <DB>` |
| `population/<DB>_pre_fold<k>.pt` + `.json` | population model without the target fold *k* (DB7, DB2) | `bash scripts/run_personalization.sh <DB> <B>` |
| `population/DB2_pre.pt` + `.json` | DB2 population model used to initialize DB3 | `INIT=DB2 bash scripts/run_personalization.sh DB3 <B>` |
| `population/DB3_loso_s<j>.pt`, `DB2DB3_loso_s<j>.pt` | DB3 leave-one-subject-out (from scratch / after DB2) | `INIT=DB3` or `INIT=DB2DB3 bash scripts/run_personalization.sh DB3 <B>` |
| `population/DB6_loso_s<j>.pt` | DB6 leave-one-subject-out, all sessions | `bash scripts/run_cross_session.sh <B>` |
| `<DB>_intra_seed<S>/s<j>.pt` + `.json` | intra-subject model of participant *j* (complete framework) | `bash scripts/run_intra.sh <DB>` |
| `<DB>_B<B>_<init>_FT/s<j>.pt` + `.json` | personalized model, supervised fine-tuning with *B* labeled repetitions | `bash scripts/run_personalization.sh <DB> <B>` |
| `<DB>_B<B>_<init>_ST/s<j>.pt` + `.json` | personalized model after self-training | `bash scripts/run_personalization.sh <DB> <B>` |
| `DB6_B<B>_FT/`, `DB6_B<B>_ST/` | DB6 models calibrated on session 1 | `bash scripts/run_cross_session.sh <B>` |
| `DB7_demo_seed123/s<j>.pt` | demo on a few DB7 participants | `bash scripts/demo_db7.sh` |

`<init>` is `sameDB` for DB7/DB2 and `scratch`, `DB2`, `DB3` or `DB2DB3` for DB3. Any other model can
be produced directly: `training/pretrain_population.py --out models/population/<name>.pt` and
`training/train_subject.py --save-model models/<experiment>`.

Use them for inference (README, section 7):

```bash
python inference/predict.py --model models/DB7_B1_sameDB_ST/s1.pt                     # personalized model
python inference/predict.py --model models/population/DB7_pre_fold0.pt --subject 1     # zero-shot
bash scripts/run_inference.sh models/DB7_intra_seed123                                  # all participants
```
