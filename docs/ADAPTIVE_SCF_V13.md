# 適応 SCF 第13版の実験機能

通常入力の既定は[第10版](ADAPTIVE_SCF_V10.md)と共通。変更を段階別に測るため、遮蔽、
格子精度、基底再利用、非コリニア初期化を独立に指定する。
[事前登録](../benchmarks/results/rtx5080_scf_v13_20261227/PROTOCOL.md)と
[測定結果](../benchmarks/results/rtx5080_scf_v13_20261227/RESULTS.md)には予熱と本計時を分けて記載する。

## 電荷遮蔽と固定幅

通常混合を A、通常幅での熱的遮蔽を NS と表す。末尾の数字は履歴数を表す。
Band、RMM-DIISK、Pulay 開始5、毎回 Pulay を基本とする。自由電子モデルで
遮蔽の適用先を限定する例を示す。モデル電子数16は今回の Li のセルに固有の値である。

```text
scf.Mixing.Type                       rmm-diisk
scf.Mixing.History                    15
scf.Mixing.StartPulay                 5
scf.Mixing.EveryPulay                 1
scf.Adaptive                          mixing
scf.Adaptive.Width                    none
scf.Adaptive.AutoPath                 off
scf.Adaptive.ChargeScreening          on
scf.Adaptive.Screening.FreeElectron   on
scf.Adaptive.Screening.Electrons      16
scf.Adaptive.Screening.Rule           on
scf.Adaptive.Screening.Scope          bulk-metal
```

`Scope` の指定は利用者の事前分類に従う。`legacy` は従来規則を維持する。
明示指定で遮蔽の候補になるのは、非磁性の `bulk-metal` でモデル電子数が指定された場合だけ。
`vacuum`、`nonmetal`、`unknown` では通常混合を選ぶ。モデル電子数は強度計算だけに
使い、系の総電子数には影響しない。選択結果は `<scf_scope>` と遮蔽の実適用回数で確認する。

薄膜の試験では `Scope` と `Rule` を外し、自由電子遮蔽に
`scf.Adaptive.Screening.Floor 0.05` などを追加する。非零波数での電荷の補正係数に
0〜1 の下限を置く。既定は 0。ゼロ波数と磁化の補正は変えない。

コリニア強磁性体の固定幅対照は次の組合せで試す。自由電子、規則選択、自動経路は外す。

```text
scf.SpinPolarization            on
scf.EigenvalueSolver            Band
scf.Mixing.Type                 rmm-diisk
scf.Mixing.History              12
scf.Mixing.StartPulay           5
scf.Mixing.EveryPulay           1
scf.Adaptive                    mixing
scf.Adaptive.Width              all
scf.Adaptive.SpinMix            split
scf.Adaptive.ChargeScreening    on
scf.Adaptive.FixedWidths        0.20 0.40
```

2値は順に外挿後の電荷と磁化の更新幅を表す。`split` と `extended` で利用できる。
安全上の制限と解除を優先し、`<scf_fixed>` に要求幅と実効幅、制限の集計を残す。
固定共通幅 0.20／0.20、固定分離幅 0.20／0.40 と 0.20／0.80 をすべて報告する。

## CUDA 混合精度の切替

既存の5積、補正2回、最後の FP64 確認を維持し、以下のうち一項目ずつを変える。
実際に CUDA の対象経路に入ったことをログで照合する。

| キーワード | 値 | 作用 |
|---|---|---|
| `scf.Adaptive.GridFP64` | `current` | 現行の格子演算 |
| 同上 | `hamiltonian`、`density`、`both` | H、密度、または双方を残差に応じて FP64 に固定 |
| 同上 | `always` | 初回から双方の格子積分を FP64 に固定 |
| `scf.Adaptive.BasisReuse` | `W1` | 既存の3積による基底の採否判定 |
| 同上 | `W0` | 第1パスを毎回 FP32 から開始 |
| 同上 | `W2` | 前回の棄却と残差を使い、次の第1パスの試行を1回だけ省く |

格子は丸め前の二乗残差が2回連続で 10⁻¹² 以下になった次の反復から切り替える。
全ランクで判定をそろえ、確認ステップの経路を優先する。軌道表は共通。
W2 は同じ k 点とスピンで第1パスが棄却され、前回確定残差が 10⁻⁴ を超えた場合に限る。
第2パスで第1パスの履歴を変更しない。W2 でも古い基底の無条件採用は行わない。

`scf.Adaptive.Trace on` の診断専用に、`GridFP64 current` と
`scf.Adaptive.GridReplay on` で格子の同一入力を再計算できる。`BasisReuse W2` と
`scf.Adaptive.BasisReplay on` では省いた採否判定を観測する。
同期を含むので再生時の総時間は性能比較に用いない。

## NC 初期化と検証

実験用 `scf.NCInitialization staged` は一つの MPI 起動で、コリニア前段と NC 後段を
別々に初期化・解放する。標準の `off` では従来どおり一段だけ実行する。
対象は +z 向き、無拘束、固定構造の PBE・Band。両段の応力、FP32、GEMMul8 を切る。
NC 後段の例は次のとおり。入力には元の原子、PAO、VPS と k 点を指定する。

```text
scf.XcType                             GGA-PBE
scf.EigenvalueSolver                   Band
scf.SpinPolarization                   nc
scf.SpinOrbit.Coupling                 on
scf.Constraint.NC.Spin                 off
scf.stress.tensor                      off
scf.fp32.enable                        off
scf.gemmul8.enable                     off
scf.Adaptive                           off
scf.Mixing.Type                        rmm-diisk
scf.Mixing.History                     12
scf.Mixing.StartPulay                  5
scf.Mixing.EveryPulay                  2
scf.Init.Mixing.Weight                 0.10
scf.Min.Mixing.Weight                  0.001
scf.Max.Mixing.Weight                  0.40
scf.criterion                          1e-10
scf.maxIter                            360
scf.restart                            alloff
MD.Type                                Nomd
scf.NCInitialization                   staged
scf.NCInitialization.Transfer          file
scf.NCInitialization.DensityOnly       off
scf.NCInitialization.Trace             on
```

前段は SOC なし、NS、履歴12、毎回 Pulay、判定値 10⁻⁶ Ha。
`file` は専用ディレクトリの検証済み電荷ファイルを `c2n` で読む F。
`memory` は各ランクの B 格子の差分密度2成分を所有して復元する M。
`DensityOnly on` の場合だけ前段の後処理を省く。後段のエネルギーと力は評価する。
`scf.NCInitialization.PreKgrid 9 9 9` のように前段の k 点だけを減らせる。
実空間格子や原子の変更を許す指定ではない。

入力対象外の理由は `<nc_stage> direct`、不正な指定は `<nc_stage> error` に出る。
前段の未収束、保存失敗、世代や配置の不一致、読込失敗はエラー終了とし、
原子密度に戻った結果を移行成功として扱わない。自動生成された2入力を
`ncpre_*_rst/` に保存する。`Trace on` では `<nc_initial>` に実際の初期磁化、
`<nc_slab>` に初期および最初の3出力のランク別密度検査値を出す。
`<nc_axis>` は混合・対角化前の第1出力の横磁化比を表す。これは方向の判定だけである。

### スピン射影による予測（P）

上の入力で `scf.NCInitialization projected` を指定すると、最初の反復で完全な NC＋SOC を
解く。CPU、分散固有値解法、1ランクで複数 k 点を解く場合は直接法を継続する。対象は
CUDA の `gpusolver` で各ランクが1個の k 点を担当し、実際に root dense 経路が使われた場合。
初回の B 格子から横磁化の比 η、全磁化の z 成分、原子の反転と重なり行列を調べる。
η が 0.05 以下、全磁化の z 成分が 10⁻³ μB 超で、反転や小さな重なり固有値がなければ、
初回出力を復帰用に保存し、横成分をゼロにする。

予測中は SOC の対角ブロックを残して上下の複素固有値問題を解く。全固有値を併合して
元の列番号を保ち、NC と同じ本数をエネルギー順に選ぶ。縮退が保持数をまたぐ場合は
予測を棄却する。全 k 点・両スピン共通の化学ポテンシャルで、スピン別と併合後の
上端2状態の占有を監視する。重みを除いた最大値が 10⁻³ を超える場合や、解や密度に
異常があった場合は、初回の NC 密度に戻す。

予測の3回目以降で残差が2回続けて 10⁻⁴ 以下になれば完全な NC に戻す。
2倍を超える増加が2回連続した場合、40回または残り2回に達した場合も復帰する。
移行時と復帰時に履歴を破棄する。予測解での停止を禁止し、復帰後に完全な NC を
少なくとも2回実行する。`<nc_prediction>` に移行判定・復帰理由・予測の時間、
`<nc_projected_k>` に k 点別の選択本数と占有を出す。

`tools/project_scf_v13.py` は C++ の状態選択を合成行列で検証する。
実行ファイル `openmx_nc_chain` は `BUILD_TESTING=ON` で明示的にビルドする試験用ターゲット。
`tools/nc_check_v13.py` の `--gpu --projection --capture --ranks 8 --k 2` で、Fe₂ の
最初の射影時の行列・固有値・逆変換後の係数を保存し、
`tools/check_nc_matrices_v13.py` で同じ H と S の射影済み 2n 次解と照合する。
行列保存は試験用の起動に限定し、計時に含めない。

Fe64 では [射影の追加条件](../benchmarks/results/rtx5080_scf_v13_20261227/launch/nc-further.md)
で直接法と同じ入力に射影の指定だけを加える。`tools/nc_projected_v13.py` で、
予測中の8ランクの記録から復帰判定を再計算する。予測後の残差の最小値と N6 は
復帰後の完全な NC に限定し、予測を含む通算回数も併記する。
`--capture` は `openmx_nc_chain` と組み合わせ、初回の重なり行列と最初の予測時の
行列を保存する。保持数の比較は `OPENMX_TEST_SCF_OPERATOR=ON` の試験ビルドを使う。
全数の試験では `SCF_TEST_V13_NC_FULL=1` がランクに渡り、予測中だけ 1,664 本に増える。
初回と復帰後の NC、通常ビルドには影響しない。

次は 8 MPI × 2 OpenMP での実行例。各起動で専用の MPS を使い、
`$scratch/nc/DFT_DATA19` をリポジトリのデータへのリンクにしておく。
`$rank_bind` は先頭引数にランク数を取り、割付を `binding.$rank` に記録する
スクリプト。`$test_bin` は上記の検査を有効にしたビルド先を指す。

```bash
for states in 1075 1664; do
  out="$scratch/nc/Fe64-P$states"
  SCF_TEST_V13_ORDERED=1 OPENMX_DENSITY_GRID_GPU=0 \
    python3 tools/nc_projected_v13.py "$out" --inputs "$results/inputs" \
    --launch "$test_bin/openmx_nc_chain" --rank-prefix "bash $rank_bind 8" \
    --capture --keep "$states"
  python3 tools/nc_projected_v13.py "$out" --inputs "$results/inputs" \
    --output "$report/Fe64-P$states.json.gz"
done
python3 tools/nc_projected_v13.py "$report" --compare
```

通常の P は `--launch` に `openmx` を指定し、`--capture`、`--keep` と試験用の環境変数を外す。
行列検査の電荷は8つの等重みの k 点・両スピンで化学ポテンシャルを共通にして求める。
射影前の H に戻した場合の残差も記録する。予測用のバンドエネルギーと復帰後の
全エネルギーは別々の量である。

## 動作検査と再集計

初期化に使う入力値は計算コンテキストの `OpenMXNCInput` が参照し、1回の DFT 呼出しで
使う格子と MPI 通信域は `OpenMXNCGrid` で渡す。片付け時に入力の参照を解除する。
前段から後段に渡す密度だけは、前段を解放する前に C++ 側で所有する。
ファイルとメモリで転送モードが食い違うランク、同じ世代を二重に読む要求、
前段での読込要求も、格子を書き換える前に全ランクで拒否する。

GPU のメモリ見積もりも計算の境界で破棄する。対角化前は保守的な空き容量を
確保し、必要量が分かった後はその分を残して軌道表の常駐を判定する。
前段の推定値を残すと、次の入力の初回から常駐の判定が変わり得る。
コリニア、NC の固有値・固有ベクトル・密度行列と密度格子の5項目は
`openmx_core_gpu_phase_needs(core)` から同じ計算のデータを参照する。
`Free_Arrays_with_context` がネイティブ資源をクリアするときに初期化し、
同一計算の SCF 反復間では見積もりを再利用する。
`core-native-resource-phase-needs` は2つのコンテキストで、通常の更新、クリア、
終了時の独立性を検査する。

CPU ビルドで `BUILD_TESTING=ON` にした後、例えば次のように実行する。
`build/cpu` は実際のビルド先に合わせる。MPI テストは書き込み可能な場所で実行する。

```bash
cmake --build build/cpu --target openmx openmx_nc_density_mpi openmx_nc_chain openmx_mixing_history_tests
ctest --test-dir build/cpu -R '^core-mixing-history-' --output-on-failure
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 1 2 4 8; do
  mpiexec -np "$n" build/cpu/openmx_nc_density_mpi || exit 1
done
export PYTHONPATH="$PWD/tests:$PWD/tools"
results=benchmarks/results/rtx5080_scf_v13_20261227
python3 tests/run_scf_v13_cpu.py build/cpu/work/openmx build/controls-v13 --ranks 2
python3 tools/nc_check_v13.py "$results/inputs" build/cpu/work/openmx \
  build/cpu/openmx_nc_chain build/chain-v13 --ranks 2 --k 3
```

試験ごとに未使用の出力先を指定する。二段階計算の失敗時の動作は同じ検査に
`--reject`、CPU での射影対象外の確認には `--projection --k 2 --criterion 1e-10` を使う。

記録済みの計測を再集計するには、第7版の DNA と第10版の測定記録、NumPy、
SciPy が必要になる。過去の記録はリポジトリ内の `benchmarks/results/` に置く。
次のコマンドは OpenMX を起動せず、試験定義のハッシュと各試行の記録を照合し、
主試験・NC・履歴保存の集計表を書き直す。行列を再構成する際の丸めの差を抑えるため、
集計時の BLAS は1スレッドとする。

保存した集計表は Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4 で再現を確認した。
NumPy 2.4.6 と SciPy 1.17.1 でも検査は通ったが、信頼区間や履歴の復元に伴う
係数差などに丸めの違いが出た。測定時間、収束回数、採否の判定は一致した。

```bash
export PYTHONPATH="$PWD/tests:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
results=benchmarks/results/rtx5080_scf_v13_20261227
python3 tests/test_scf_v13.py
python3 tools/report_scf_v13.py "$results"
python3 tools/report_nc_scf_v13.py "$results"
python3 tools/nc_fe64_v13.py "$results"
for bits in 64 32; do
  python3 tools/history_scf_v13.py "$results/history" "$bits"
done
python3 tools/live_history_scf_v13.py "$results"
python3 tools/nc_residual_v13.py "$results/nc" --summarize
for report in "$results/nc" "$results/nc/matched"; do
  python3 tools/nc_projected_v13.py "$report" --compare | cmp - "$report/Fe64-retention.json"
done
```

生ログから再作成する場合は、`runs/` と `nc/` を含む作業ディレクトリを
`--work` で指定する。SCF の全条件が終了した起動だけを `sessions/` に追加する。
`Cpu`、`Small` は Intel 版、`Native`、`Iron` は第10版と同じ CUDA 版を使用する。
遮蔽の拡張と固定幅は `v13a`、格子と基底は `warm1`、NC の機能試験は別ビルドで、
同一条件の計時に異なるバイナリを混ぜない。

独立確認の入力と順序は `tools/confirm_scf_v13.py` が先に登録する。
格子・基底の探索で両入力に共通する候補が出なければ、予備計時の条件を追加しない。
候補が出た場合は予備4対から必要数を算定し、どちらか一方で24対を超えれば保留する。
DNA でも順序を均等に割り付け、退避の再発や対差の標準偏差が対照平均の0.25%を
超えた場合は保留する。採否の検定に探索・予熱・予備計時は含めない。

FePt では電子数、初回から3回目までの密度更新と再始動の読込を `functional_ok`、
NC 収束まで確認した結果を `solution_ok` に記録する。Fe64 の NC＋SOC は
`tools/nc_fe64_v13.py` で別に扱う。SOC ありの直接法で作る厳密参照、探索、
予備、確認の各段階で別の入力と順序を登録する。磁化の方向を回転せず、
全磁化と各原子の磁化のベクトル差を照合する。コリニアで得た磁化は参照に使わない。
初期磁化の微小な揺らぎは出力値を記録し、乱数種は方式の順序に用いる。
前段がある場合はその時間と段間の移行を含め、全体の経過時間と突き合わせる。

`python3 tools/nc_fe64_v13.py "$results" --register reference --binary pgf` で
入力、プログラム、ライブラリ、PAO・VPS、乱数種を記録し、試行名・方式・種を
標準出力に書く。登録先は `launch/Fe64-reference.json`。その出力順に
`tools/nc_scf_v13.py Fe64` を専用の MPS セッションで実行し、各試行を
`nc/` 以下の新しいディレクトリに保存する。集計には
`python3 tools/nc_fe64_v13.py "$results" --work "$scratch"` を用いる。
`explore` では直接法 D と前段5条件をそれぞれ予熱・本計時の順に実行する。
参照が未収束でも探索での成否を残す。厳密参照と D・C6 の両方式が条件を満たした場合に
独立計時の `pilot` に進める。予熱や探索で偶然速かった補助条件は主比較に代入しない。

### GPU の密度と行列の検査

同一プロセスの回帰試験は格子のビット列を照合する。同じ入力を独立に実行しても
差が出る場合は厳密検査の結果を残し、別の2起動で実際の全格子の差を調べる。
以下は Linux・Open MPI を使った診断例。CUDA ビルドで作った実行ファイルの
絶対パスを `openmx` と `chain` に指定する。共有ライブラリの関数を経由しない
静的リンク構成には適用できない。再実行時は毎回新しい作業場所を使う。

```bash
export PYTHONPATH="$PWD/tests:$PWD/tools"
results=benchmarks/results/rtx5080_scf_v13_20261227
scratch=$(mktemp -d "$PWD/build/trace-nc-XXXXXXXX")
gcc -O2 -Wall -Wextra -Werror -fPIC -shared tests/nc_slab_probe.c -ldl -o "$scratch/probe.so"
for i in 1 2; do
  status=0
  python3 tools/nc_check_v13.py "$results/inputs" "$openmx" "$chain" "$scratch/run-$i" \
    --gpu --ranks 2 --k 3 --keep-going --mpiexec 'mpiexec --bind-to none' \
    --rank-prefix "env LD_PRELOAD=$scratch/probe.so" || status=$?
  printf 'run %s, strict status %s\n' "$i" "$status"
done
mkdir "$scratch/report"
python3 tools/nc_roundoff_v13.py "$scratch/report" "$scratch/run-1" "$scratch/run-2"
```

`--keep-going` は異常のあった条件も保存し、残りを続ける。厳密照合の失敗時は
終了値が1になる。診断では入力、ログ、各実行の終了値、全成分から再計算した検査値を
照合する。これらに欠落があれば差の集計は行わない。GPU の小行列切替の下限を1に
設定した機能試験であり、実運用の下限値での速度判定には使用しない。

FePt については `nc_slab_probe.c` を前段と後段の両方で読み込ませて計算し、
`python3 tools/nc_roundoff_v13.py "$scratch/report" "$file_run" "$memory_run" --fept`
で全ランクの B 格子を比較できる。検査値は浮動小数点数のビット表現を参照し、
正負のゼロだけを同一として扱う。保存配列は変更しない。

Fe₂ の単独 D の再現性を調べるには、上の `nc_check_v13.py` に
`--grid-controls` を追加して新しい出力先を指定する。標準設定、
`OPENMX_SETHAM_MATRIX_GPU=0`、`OPENMX_DENSITY_GRID_GPU=0`、両方を指定した
4条件を各3回、毎回独立に起動する。固有値計算は全条件で GPU を使う。
同じ条件の1回目を基準に、初期磁化、最初に異なる密度格子の時点、残差列、
バンドエネルギー列、最終物理量の差を `tools/report_nc_scf_v13.py` で集計する。

CUDA の試験ビルド（`OPENMX_TEST_SCF_OPERATOR=ON`）に限り、
`SCF_TEST_V13_ORDERED=1` を設定して、同じ密行列要素へ寄与する周期像を
入力配列の添字順に加算できる。コリニアの上三角と複素共役の転記、NC の実部・虚部
それぞれについて1要素を1スレッドが担当する。通常の加算と同じバイナリで比較し、
`<nc_ordered>` に現れる表の幅と要素数を記録する。実験用の指定を無効にすると
元の並列加算に戻る。GPU とホストで同じ小行列を検査する例を示す。

```bash
gcc -std=c11 -O2 -Wno-unknown-pragmas -Imodules/basis/include \
    tests/test_scf_ordered_assembly.c -o "$scratch/ordered-host"
"$scratch/ordered-host"
nvc -acc -O3 -Imodules/basis/include tests/test_scf_ordered_assembly.c -o "$scratch/ordered-gpu"
"$scratch/ordered-gpu"
```

同じ試験ビルドで密度格子の差を調べる場合は `OPENMX_BAND_PROFILE=1` で
実行経路を記録する。CUDA の密度格子で `OPENMX_DENSITY_GRID_GPU_LOCAL=2` を
指定すると、共有表が常駐していなくても CSR の経路を試す。既定のオンザフライ
計算も検証するには、上記の CSR 指定を外し `SCF_TEST_V13_OTF_PAIRS=1` を使う。
この指定で、FP64 の通常バッチでは同じ格子点を更新する原子対の計算を
対ごとのカーネルに分け、順番に起動する。`<nc_otf_pairs>` に実際の対数が出る。
小さな系で丸め誤差の原因を調べるための指定であり、計時には用いない。

同じ試験ビルドで `SCF_TEST_V13_SERIAL_OLP=1` を指定すると、
`Set_OLP_Kin` 内の二中心積分の計算だけをランクごとに1スレッドで実行する。
重なり行列 S の安定化に使う微小な乱数の列が同じでも、OpenMP で呼び出す順により
各軌道対に割り当てられる値が変わり得るためである。振幅や乱数の種は変更せず、
`<nc_serial_olp>` で担当ランクと対の数を記録する。この変更は定常の SCF 反復の
並列度には影響しない。標準ビルドではこれらの試験用変数を読み込まない。

Fe64 の射影予測の保持数を変える検査では、最初の予測の H と S を同じ条件で保存する。
`tools/nc_projected_v13.py "$report" --compare --work "$scratch/nc"` で
1,075状態と1,664状態を比較し、`--work` を指定したときは各 k 点の3個の
ハミルトニアンブロックと重なり行列の数値差を `Fe64-matrices.csv` に出力する。
生の行列は各計算の検査値と照合する。`Fe64-captured-density.csv` では、2回の起動の
固有値、固有ベクトル、化学ポテンシャルから各 k 点の密度行列とエネルギー密度行列を
再構成し、両者の相対差を求める。保持数のみの影響は同じ行列を直接解いて調べる。
独立起動で入力行列が変わった場合、両者の差を保持数だけの効果と解釈できない。

混合精度の行列は `OPENMX_TEST_SCF_OPERATOR=ON` の試験ビルドで
`SCF_TEST_V13_BASIS=1` を指定した計算から得る。保存した演算子と直交化写像を
`python3 tools/basis_scf_v13.py 計算ディレクトリ 出力.csv` で検査する。
占有列ごとの固有対残差に加え、占有列を QR 分解し、同じ空間内での回転に
依存しない残差と射影行列の固有値差を出す。これは保存後の診断に限り、
SCF 内の固有値、固有ベクトル、収束判定は変更しない。
転送量は別起動の Nsight Systems の SQLite 出力から
`python3 tools/transfer_scf_v13.py 入力.sqlite 出力名 --ranks 8` で集計する。
[計測条件](../benchmarks/results/rtx5080_scf_v13_20261227/device/README.md)を参照。

### NC の停滞の診断

速度計測から分けて `tests/nc_residual_probe.c` と `tests/nc_slab_probe.c` を使う。
`openmx_core_reciprocal_gram` と `openmx_scf_nc_signature` を共有ライブラリから
呼び出す Linux 版が対象。実行ファイルと MPI ランクのみにプリロードする。
第5回以降の NC の重み付き残差をランクごとに記録し、通常の格子演算は変えない。

```bash
gcc -std=c11 -O2 -fPIC -shared -Icore/include -Imodules/scf/include \
  tests/nc_residual_probe.c tests/nc_slab_probe.c -ldl -o "$scratch/nc-sample.so"
# Use this rank prefix with nc_scf_v13.py in a separate MPS session.
prefix="bash $rank_bind 8 env LD_PRELOAD=$scratch/nc-sample.so"
python3 tools/nc_residual_v13.py "$report/Fe64-residual-D.json.gz" \
  --source "$scratch/nc/Fe64-residual-D"
python3 tools/nc_residual_v13.py "$report" --compare "$scratch/nc"
python3 tools/nc_residual_v13.py "$report" --summarize
```

`rank_bind` はランク割付用スクリプトのパス、`report` は NC 診断の出力先を表す。
最初の集計は D、C6、F について別々に行う。個別の残差分解は保存した JSON だけで
再集計できる。`--compare` には C6、F のログ、ランクの割付記録、前段の密度ファイルと
生の格子データを使う。前段の書き出し時（`Fe64-checkpoint.csv`）、回転した初期密度と
後段の第1〜3回の更新（`Fe64-transfer.csv`）を分けて照合する。
`Fe64-stages.csv` には各段階の収束と GPU 求解回数を記録する。プロファイルを
無効にした計算では、格子演算の記録数ゼロから演算回数を推定できない。
格子の重複や欠落、内積行列の先頭と3成分の二乗和の不一致、印字残差との不一致は
エラーにする。横成分は複素非対角1成分として OpenMX 内部のノルムに合わせる。
力や再始動用の密度を作るため、SCF の最終回と同じ番号で混合を再び呼び出す場合がある。
残差分解と履歴試験ではこの記録も検証するが、反復回数や SCF 中の履歴再構成回数には
含めない。起動から終了までの時間にはこの処理も含まれる。

### 履歴の精度試験

`openmx::scf::DifferenceHistory` は最新の1行を FP64 のまま保持する。
古い行と新しい行の差を循環バッファに書き、復元時は最新の行から順に加算する。
FP32 保存時には差分ごとに最大絶対値を FP64 で保持する。差のない行を扱え、
保持中の差分は反復のたびに量子化し直さない。状態の再初期化でバッファを破棄する。

[追加診断の条件](../benchmarks/results/rtx5080_scf_v13_20261227/launch/nc-further.md)には
第7版の DNA の混合直前の履歴と、別に実行する SCF の比較を記した。
次の例は第7版の `width5` の生データが手元にある場合の再生手順。
`dna` は `report.json` と `capture/` を持つディレクトリ。
`--dna` と `--library` を省くと、第13版の記録済みの内積と誤差から再集計する。

```bash
g++ -std=c++20 -O3 -fPIC -shared -Imodules/scf/include tests/scf_history_replay.cpp \
  -o "$scratch/history-replay.so"
for bits in 64 32; do
  python3 tools/history_scf_v13.py "$results/history" "$bits" \
    --dna "$dna" --library "$scratch/history-replay.so"
done
```

実際の SCF の試験は `-DOPENMX_TEST_SCF_HISTORY=ON` で専用ビルドを作る。
`python3 tools/live_history_scf_v13.py "$results" --register htrial1` の出力を順に使い、
`tools/benchmark_scf_v10.py` の `--rank-prefix` で各ランクに
`env SCF_TEST_V13_HISTORY=raw`、`fp64`、`fp32` をそれぞれ指定する。
新しい作業場所で実行し、集計は `python3 tools/live_history_scf_v13.py "$results"`
で行う。生データを取り込むときだけ `--work "$scratch"` を追加する。
動作確認では全条件とも古い行を含めて内積行列を FP64 で作り直す。
差分を使う2条件は既存の作業配列に履歴を復元するため、差分バッファが別に必要になる。
通常のビルドではこの検査コードをコンパイルしない。

[実計算の集計](../benchmarks/results/rtx5080_scf_v13_20261227/history/sensitivity.csv)の
`payload_MiB` は履歴の保存領域だけを指す。格子点数を G、履歴上限を H、
スピン数を S、MPI ランク数を R とすると、通常保存と FP64 差分は
`4 S × 8 G H` バイト、FP32 差分は `4 S × (8 G + (H − 1) × (4 G + 8 R))` バイト。
係数4は密度と残差の実部・虚部を表す。全体のメモリ消費は別に
`peak_rss_MiB` で比較する。これは同時刻のプロセスツリーの RSS の和の最大観測値で、
共有領域を重複して含むことがある。

[反復ごとの表](../benchmarks/results/rtx5080_scf_v13_20261227/history/gram.csv)の
`condition` は残差の内積行列の2ノルム条件数。`scaled_condition` は各残差を
単位長に換算した場合の条件数で、対角成分がすべて正のときだけ事後計算する。
この換算は SCF 中の混合や収束判定には使わない。
