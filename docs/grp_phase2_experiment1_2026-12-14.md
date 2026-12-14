# RiYU GRP比較実験 第2段階・実験1報告

2026年12月14日。前回のGRP比較実験基盤を大規模データ向けに改修し、年間層化した固定データセットで学習半荘数1,000 / 5,000 / 10,000 / 50,000 / 100,000の比較を行った。本報告の数値はすべて固定validationに対する単一seedの結果であり、最終testは一度も評価していない。GRPの最終仕様は確定しない。

## 1. 前回実装からの変更

- 月内でseed付きハッシュ順に並べ、12か月をround-robinで混ぜる固定選択計画を追加した。小規模trainは大規模trainの厳密なprefixになる。
- validation 10,000半荘、最終test 10,000半荘、train最大100,000半荘を固定した。同一半荘の全局・全視点は常に同じsplitに属する。
- 通常実験はtrainとvalidationだけをロードする。最終testは`--evaluate-test`を明示した場合だけロード・評価する。
- Parquetは必要列だけをrow-group単位で読み、Python辞書を介さずNumPy配列へ変換する方式を追加した。従来の一括読み込みも比較用に維持した。
- チェックポイントにモデル、optimizer、epoch、Early Stopping、Python / NumPy / PyTorch / DataLoader generatorの乱数状態、更新回数、設定・データ照合情報を保存した。
- 順位別Brier / ECE / reliability bin、4着確率、複数報酬体系の期待順位点・キャリブレーション、半荘単位bootstrap、対応付きモデル差bootstrapを追加した。
- モデル単体のバッチ推論・1状態推論と、データ処理・指標計算を含む推論を分離して計測するようにした。
- 完了済み実験の再利用、複数seed集計、学習曲線作図を追加した。

## 2. 発見した問題と修正

1. 従来は各実験終了時にtestを評価していた。モデル選択への漏洩になるため、明示unlock方式に変更した。
2. 旧ローダはParquet全体を`to_pydict()`へ展開し、不要なPython objectとメモリpeakを生んでいた。列選択・row-group走査へ変更した。
3. 再開チェックポイントは乱数・Early Stopping・DataLoader generatorを完全には保持していなかった。全状態と再開契約を保存し、CPUで4 epoch連続実行と2 epoch + 再開2 epochのパラメータが完全一致するテストを追加した。
4. 同点順位の固定席index利用は、起家が常にseat 0でないデータに一般化できなかった。起家から時計回りを優先する実装へ修正した。
5. 学習データ量上限がsplit内半荘順を明示的に保持していなかった。選択計画の`split_index`でnested prefixを固定した。

## 3. 牌譜、抽出、分割

入力は`data/high_rank/2020.db`（2,211,529,728 bytes）。エラーなし・四麻・半荘の対象は218,858半荘で、`log_hash`重複は0だった。前回予備実験の1,000半荘を候補から除外した。

選択seedは20261211。各月内を`SHA-256(seed, 匿名半荘ID)`で並べ、1月から12月をround-robinで抽出した。validation 10,000、test 10,000を先に固定し、残りの先頭100,000をtrainとした。各splitの各月件数は833〜8,334の範囲でほぼ均等である。

| 項目 | 結果 |
|---|---:|
| 利用可能な半荘 | 218,858 |
| 選択した半荘 | 120,000 |
| train / validation / test | 100,000 / 10,000 / 10,000 |
| 受理 / 拒否 | 120,000 / 0 |
| 局数 | 1,276,229 |
| 学習行（4視点） | 5,104,916 |
| train / validation / test行 | 4,253,124 / 425,368 / 426,424 |
| 加工済みParquet | 66,053,952 bytes |
| 選択計画Parquet | 8,881,950 bytes |
| データ加工時間 | 約37分50秒 |

加工時間は、計測追加前に本データを生成したためParquetの作成・最終更新時刻差から推定した値である。次回生成からはbuilderが経過時間とpeak RSSをmanifestへ直接記録する。データ加工時peak RSSは今回の実測値がなく、推測値は記載しない。

分割監査では、split間重複0、前回予備データとの重複0、選択計画と加工済みデータのindex不一致0だった。選択計画とデータ本体は巨大・再生成可能なためGit対象外とし、SHA-256、抽出条件、split件数をmanifestへ保存した。

## 4. 同点順位の検証

[天鳳マニュアル](https://tenhou.net/man/)の同点時は東1局の風順という規則に合わせ、東1局の親から時計回りの席順で順位を確定する。雀魂も公式大会ページ（[四象戦](https://mahjongsoul.com/sisousen202612/)、[雀魂杯](https://mahjongsoul.com/PlayJyantamaCup/)）に、同点時は起家に近い方を上位とする記載がある。

天鳳10,000半荘を元牌譜の`owari`確定順位と照合した。全件で東1局親はseat 0、最終点同点は104件、順位不一致は0だった。雀魂decode形式には任意の`final_ranks`を追加し、存在する場合は点数・起家からの計算順位と一致しなければ拒否する。

## 5. ローダ比較

100,000 train + 10,000 validation半荘を独立processで測定した。

| 方式 | 読み込み秒 | 最大RSS | NumPy配列本体 |
|---|---:|---:|---:|
| 一括Parquet | 0.7639 | 2,354,348,032 B | 299,423,488 B |
| row-group | **0.4904** | **1,285,177,344 B** | 299,423,488 B |

row-group方式は約36%高速で、peak RSSを約45%削減したため実験1に採用した。学習時の行シャッフルは固定seedのPyTorch DataLoader generatorで行う。GRPの配列本体は約299 MBなので、読み込み後はNumPyへ一括保持する方が学習中の反復I/Oより効率的と判断した。

## 6. 実験1の条件

前回のModel B（基本情報、持ち点、点差、現在順位なし）を固定した。MLP 64-64、ReLU、Cross Entropy、Adam、learning rate 0.001、batch 256、点数除数100,000、CPU、seed 42。最大100 epoch、Early Stopping patience 12、min delta 1e-5とした。parameter数は全条件5,380。

validationは全条件で同じ10,000半荘・425,368行。主要指標はCEとBrier。95%信頼区間は学習行ではなく半荘を単位に500回再標本化した。順位点は暫定`[90, 45, 0, -135]`に加え、`[45, 15, -15, -45]`と`[90, 30, 0, -120]`を外部設定から評価した。報酬値は正式仕様ではなく、モデル選択の主要指標にしていない。

## 7. 実験1の結果

| Train半荘 | Train行 | CE | Brier | Accuracy | ECE | 暫定点RMSE | Best epoch | 更新回数 | 学習秒 | 最大RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 42,352 | 1.128961 | 0.619326 | 0.464196 | 0.008360 | 69.7477 | 71 | 13,778 | 135.22 | 1,506,902,016 B |
| 5,000 | 212,804 | 1.119599 | 0.614452 | 0.468204 | 0.004513 | 69.5567 | 45 | 47,424 | 111.58 | 1,059,012,608 B |
| 10,000 | 425,496 | 1.118124 | 0.613783 | 0.469984 | 0.005838 | 69.5366 | 30 | 69,846 | 112.98 | 1,071,120,384 B |
| 50,000 | 2,125,696 | 1.115312 | 0.612533 | 0.470929 | 0.005375 | 69.4949 | 19 | 257,424 | 213.32 | 1,255,849,984 B |
| 100,000 | 4,253,124 | **1.114574** | **0.612139** | **0.472210** | **0.001261** | **69.4782** | 20 | 531,648 | 405.52 | 1,746,403,328 B |

学習時間はepoch計測の累計であり、データ読み込みと最終評価を含まない。小規模条件は収束までのepoch数が多いため、1,000件が5,000件より長い。RSSは各条件を独立processで測定したが、Python / PyTorchの基礎メモリを含むのでデータ量だけの消費量ではない。

CEの半荘bootstrap 95%区間は順に`[1.12444, 1.13428]`、`[1.11518, 1.12478]`、`[1.11338, 1.12342]`、`[1.11069, 1.12069]`、`[1.11006, 1.11970]`。単独モデルの区間は重なるため、同じ半荘を対応させた差を別途評価した。

| 比較（A→B） | CE改善 A−B (95% CI) | Brier改善 A−B (95% CI) |
|---|---:|---:|
| 1k→5k | 0.009365 `[0.008573, 0.010171]` | 0.004875 `[0.004457, 0.005310]` |
| 5k→10k | 0.001473 `[0.000907, 0.002011]` | 0.000668 `[0.000366, 0.000957]` |
| 10k→50k | 0.002815 `[0.002347, 0.003283]` | 0.001252 `[0.001014, 0.001495]` |
| 50k→100k | 0.000736 `[0.000381, 0.001093]` | 0.000392 `[0.000206, 0.000573]` |

各差は10,000半荘を単位に2,000回の対応付きbootstrapで算出し、すべての95%区間が0を上回った。したがって100,000件までの増量効果は検出できる。一方、50,000→100,000件はCE改善0.00074に対して学習時間が約1.90倍で、限界改善は小さい。

![実験1の学習曲線](../artifacts/grp/phase2-experiments/grp-phase2-scaling-learning-curves.png)

元のepoch別ログは各`grp-phase2-scaling-*/epochs.jsonl`、機械可読集計は`grp-phase2-scaling-summary.json`、対応付き差は`paired-*-vs-*.json`に保存した。

## 8. 考察と暫定候補

実測として、学習データ増量は100,000半荘までCEとBrierを一貫して改善した。改善の大部分は1,000→5,000件で得られ、50,000件以降は逓減した。100,000件は精度最良かつ24 GB内で安全に実行できるが、1条件約6.8分である。

後続の正規化・入力・ネットワーク比較では、条件数とseed数が多いため50,000半荘を暫定screening規模に採用する。100,000半荘はscreening上位候補の確認に使う。これは計算効率上の暫定方針であり、Model B、50,000件、正規化100,000除算を最終仕様として確定するものではない。

単一seedのExperiment 1ではseed間平均・標準偏差を推定できない。集計機能は実装済みだが、少なくとも5 seedを指定されたExperiment 3で使用する。

## 9. 未解決・未実施

- 実験2（正規化）、実験3（A〜D × 5 seed）、実験4（ネットワーク構造）、実験5（出力構造）は未実施。比較軸を混ぜず、実験1を先に完了する方針を優先した。
- 100,000件・大型network・大batchでのCPU/MPS再比較は未実施。今回のModel BはCPUで十分短時間だったため、ネットワーク構造候補を絞った後に再計測する。
- 最終test 10,000半荘は未開封。実験2〜5と複数seed比較が終わるまで開けない。
- データ加工時peak RSSは計測追加前の生成だったため欠測。再生成する場合は新manifestに記録される。
- 雀魂の実データ集合で、任意`final_ranks`を用いた大量同点監査は未実施。schema・不一致拒否・単体テストは追加済み。
- 方式J（24順列出力）と席回転整合性は未実装で、実験5の作業範囲として残る。

## 10. 再現方法

```sh
# 年間層化の選択計画（前回予備1,000半荘を除外）
python tools/plan_grp_dataset.py data/high_rank/2020.db \
  --output artifacts/grp/phase2-selection.parquet \
  --train-matches 100000 --validation-matches 10000 --test-matches 10000 \
  --seed 20261211 --exclude-dataset artifacts/grp/preliminary-dataset.parquet

# 加工済みデータ
python tools/build_grp_dataset.py data/high_rank/2020.db \
  --output artifacts/grp/phase2-dataset.parquet \
  --selection-plan artifacts/grp/phase2-selection.parquet

# ローダ比較、実験1、学習曲線
python tools/bench_grp_loader.py configs/grp/phase2_scaling.json --mode row_group \
  --output artifacts/grp/phase2-loader-row-group.json
python tools/run_grp_scaling.py configs/grp/phase2_scaling.json \
  --prefix grp-phase2-scaling --reuse-complete --resume-incomplete
MPLBACKEND=Agg python tools/plot_grp_learning_curves.py \
  artifacts/grp/phase2-experiments --prefix grp-phase2-scaling \
  --output artifacts/grp/phase2-experiments/grp-phase2-scaling-learning-curves.png

# 中断した単一条件の厳密再開
python tools/run_grp_experiment.py configs/grp/phase2_scaling.json \
  --set 'experiment_id="my-run"' --set 'training.max_train_matches=50000' --resume

# 最終testを使うのは全比較・選択終了後の確定評価だけ
python tools/run_grp_experiment.py configs/grp/phase2_scaling.json \
  --set 'experiment_id="selected-final"' --evaluate-test
```

実験2は`normalization.method`と`normalization.fixed_value`を1条件ずつoverrideして50,000件で実行する。実験3は次の形でseedごとにA〜Dを実行し、`tools/aggregate_grp_results.py`で平均・標準偏差を集計する。

```sh
python tools/run_grp_ablation.py configs/grp/phase2_scaling.json \
  --prefix grp-phase2-features-seed42 \
  --set 'training.max_train_matches=50000' --set 'training.seed=42'
```

## 11. 保存物と検証

- 設定: `configs/grp/phase2_scaling.json`
- 抽出・データmanifest: `artifacts/grp/phase2-selection.manifest.json`、`phase2-dataset.manifest.json`
- 分割・順位監査: `phase2-split-audit.json`、`phase2-ranking-audit.json`
- ローダ比較: `phase2-loader-in-memory.json`、`phase2-loader-row-group.json`
- 実験集計: `artifacts/grp/phase2-experiments/grp-phase2-scaling-summary.json` / `.md`
- 学習曲線: `grp-phase2-scaling-learning-curves.png`と各`epochs.jsonl`
- 各実験: config、epochログ、validation指標、bootstrap、環境、Git HEAD、ソースSHA-256。model `.pt`と予測 `.npz`はローカル保存のみ。

GRP・雀魂関連29テストは通過し、Python compileallも通過した。全Pythonテストでは94件通過後、サンドボックスがPyTorch共有メモリmanagerを拒否して既存並列self-play 1件が失敗し、後続の長時間テストを中断した。該当1件は制限外で単独再実行して通過した。CPU厳密再開、row-groupと一括ローダの配列一致、test未評価、半荘bootstrap、同点順位不一致拒否を含む。実験時のベースGit HEADは`052de19826615600982195420c0018b11ad5bff7`で、各結果にはdirty状態と実行ソースのSHA-256を保存している。
