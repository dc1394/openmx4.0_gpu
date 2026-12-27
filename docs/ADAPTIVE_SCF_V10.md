# RMM-DIISK の電荷遮蔽と残差による検証

[第7版](ADAPTIVE_SCF_V7.md)から、通常の混合幅を保ったまま電荷の更新にだけ遮蔽を掛ける
経路を分離した。すべて実験用で、通常入力の既定は変わらない。
[測定前に決めた条件](../benchmarks/results/rtx5080_scf_v10_20261226/PROTOCOL.md)と
[測定結果](../benchmarks/results/rtx5080_scf_v10_20261226/README.md)も参照。

## 手動指定

周期 Band、RMM-DIISK、毎回 Pulay の計算で試す。通常幅と比較するときは
同じ物理条件で `scf.Adaptive off` に戻し、実験用の指定を取り除く。

```text
scf.Mixing.Type                rmm-diisk
scf.Mixing.EveryPulay          1
scf.Adaptive                   mixing
scf.Adaptive.Width             none
scf.Adaptive.ChargeScreening   on
scf.Adaptive.AutoPath          off
```

この組合せを NS と表記する。非磁性とコリニアスピンの電荷成分だけが対象で、後者の
磁化成分は通常の混合幅を使う。既存の Gram 行列、履歴係数、混合前の外挿、原子の
Hartree 項、更新の上限処理は変えない。波数 G がゼロの成分は従来どおり扱い、
それ以外では更新の電荷成分に `G²/(G²+κ²)` を掛ける。
既存の大残差時の保護や不正な入力に対する保護を優先する。
適用条件から外れた NS を、幅を変更する混合に切り替えることはない。

| キーワード | 既定 | 意味 |
|---|---|---|
| `scf.Adaptive.Screening.Fixed` | 0 | 正なら κ² を指定値に固定する（bohr⁻²）。0 で解除。 |
| `scf.Adaptive.Screening.FreeElectron` | off | 体積 Ω と電子数 N から κ² = (4/π)(3π²N/Ω)^(1/3) を求める。Fixed と排他。 |
| `scf.Adaptive.Screening.Scale` | 1 | κ² に掛ける正の倍率。 |
| `scf.Adaptive.Screening.Cap` | 0 | 倍率適用後の κ² の上限（bohr⁻²）。0 で解除。 |
| `scf.Adaptive.Screening.Electrons` | 0 | 自由電子モデルのセル全体の N。0 なら実際の電子数を使う。電子数、電荷、擬ポテンシャル自体は変更しない。 |
| `scf.Adaptive.Screening.Rule` | off | 初回の Pulay 混合で遮蔽の有無を選ぶ。下記の制限がある。 |

Fixed と FreeElectron がともに無効なら、各回の占有数から計算した熱的な
κ² = 4π (∂N/∂μ)/Ω を使う。自由電子モデルが対象とする電子数と擬ポテンシャルの
価電子数には差があり得る。例えばこの検証で使った Na54 のモデルは54電子、
実際の電子数は486である。`Electrons` は Rule または FreeElectron と併用する。

### どの入力で試すか

最初に試す対象は、真空層のない周期的な非磁性金属で、32原子以上かつ
`S_FE = κ²_FE / (Gmin² + κ²_FE)` が0.80以上のセル。これは目安で、
Al16 や Cu27 でも改善した。NS を手動指定し、熱的な値を使う場合は上記のまま、
自由電子の値を使う場合は次の行を加える。

```text
scf.Adaptive.Screening.FreeElectron on
```

- Al108・900 K と Cu64・450 K では熱的な値を使う履歴7の NS が、履歴を調整した
  通常幅より少ない反復で同じ残差に達した。小セルや低温で熱的な値が大きすぎるときは、
  自由電子の値を比較に含める。Cu4 では強度を替えても改善は一貫しなかった。
- 真空を含む薄膜では通常幅を優先する。狭いギャップと高い電子温度が組み合わさると
  Ge64 のように熱的な判定が遮蔽を選ぶこともある。物質の金属・非金属を同定する
  判定には使わない。スピン分極時には磁化の収束を別に確認する。
- 過去の計算との比較では、初期密度、k点、電子温度、混合履歴、精度指定を合わせる。
  総反復数だけでなく、同じ NormRD に達する回と、通常の収束判定による最終エネルギー、
  力、応力を比較する。

## 1回だけ選ぶ規則

NS に次の行を追加すると、非磁性でのみ規則を試せる。固定値や自由電子の値を使う場合も
金属の判定には占有数から求めた熱的な値を使う。

```text
scf.Adaptive.Screening.Rule on
```

1. Kerker 重みの構築時に逆格子の非ゼロ最小波数 Gmin を集計する。
2. 占有数の検査を通り、熱的な κ² が自由電子の κ² の 0.1 倍以上で、
   `S_FE = κ²_FE / (Gmin² + κ²_FE)` が 0.80 以上なら NS を選ぶ。それ以外は通常幅とする。
3. 最小値の集約と選択の配信は最初の1回だけ行う。選択結果はその SCF 内で変更しない。
   通常幅、自由電子、固定値で確定したら以後は占有数の微分も不要になる。
   熱的な強度を選んだときはその計算だけを継続する。

ログの `<scf_screen>` で `first`（初回判定）、`evaluations`（占有数の評価回数）、
`selected`、`applied`（遮蔽が有効だった回数）、`thermal`、`free_k2`、`S_FE` を確認できる。
`grid_minima` は追加の最小値の集約回数、`votes` は旧自動選択の合意回数。
手動指定では判定を行わないため `selected` ではなく `applied` と `first_k2` を見る。
`scf.Adaptive.Trace on` は別測定に使う。手動 NS の追跡時は応答の割線を採取するため
格子走査を実行する。規則を有効にした場合は追跡中も幅を推定しない。
`scf.Adaptive.AutoPath on` は第7版の比較条件であり、規則とは併用できない。
通常幅への確定後は、明示的に観測窓が初期化されるまで合意通信を省く。

## 混合精度の確認に関する探索

`scf.Adaptive.ConfirmResidual on` は既定で無効。非磁性の Fermi 分布を用いる
適応混合の Band・DIISK で、混合精度から FP64 へ切り替えるときの停止制限を緩める。
停止判定時と密度更新後の両方で NormRD が `100 × scf.criterion` 未満であり、
再試行や判定条件の変更がなければ、全ランク合意のうえ FP64 の1回目から
通常の停止判定を認める。FP64 の再計算と収束判定自体は必要。
`ConfirmStart`、`ConfirmHorizon` と排他である。`<scf_confirm>` に出る
`before`、`after` は内部の残差の二乗。`permit_first=1` でもその回に収束するとは限らない。

## 測定資料の再集計

リポジトリのルートで Python 3、NumPy、SciPy を使う。第7版の参照は DNA にのみ利用する。

```sh
R=benchmarks/results/rtx5080_scf_v10_20261226
R7=benchmarks/results/rtx5080_scf_v7_20261224
python3 tools/report_scf_v10.py "$R" --v7 "$R7"
python3 tools/plot_scf_v10.py "$R"  # Matplotlib と Noto Sans CJK JP を使用
python3 tests/test_scf_v10.py
```

- `tools/inputs_scf_v10.py` は未使用入力と独立した幾何計算、`tools/plan_scf_v10.py` は
  調整と強度選択、`tools/design_scf_v10.py` は参照と独立起動の仕様を担当する。
  `specs/` の JSON に入力ハッシュ、乱数シード、条件、順序を決めるラウンドがある。
- `tools/benchmark_scf_v10.py` は1起動分を実行する。実行済みのディレクトリを再使用しない。
  `tools/harvest_scf_v10.py` は実行順、ログ、入力、実際の積数、密度、参照値を照合し、
  各試行の物理量と反復系列を `sessions/*.json.gz` に収める。
- `jobs.csv` の `N5`、`N6`、`N8` は、それぞれ NormRD が 10⁻⁵、10⁻⁶、10⁻⁸ 以下に
  初めて達した反復で、空欄は未到達。`r` は Pulay 開始の次の回から正の印字値だけで
  求めた対数収束率。`last_residual` は停止判定行の値で、反復ごとの丸め値と区別する。
  `M` は確認前、`F` は確認中の反復数。CPU・全区間 FP64 は `M` が全反復数、`F` が0。
  実際の GPU の演算方式は `product_totals` と `products_*` で確認する。
- `accurate` は参照との差、`scf_ok` はこれに収束と磁性系での目的解への到達を要求する。
  `accepted` はさらに実行経路も確認する。例えば小セルで全バンドを補正した場合、
  補空間への更新が不要なので `product_path` は4となる。これは遮蔽の比較には使えるが、
  5積の性能評価では `scope` が偽となり、`accepted` も偽となる。
- 計時に使うのは `t1` と `t2`。精度の合否には予熱も含める。
  `diag` は上限60、判定値10⁻¹⁴の診断であり、確認に入ったかどうかは実績で分ける。
  コリニアの `spin_norm` には Kerker 重みを反映した電荷・磁化成分を出す。
  両成分の二乗和が全残差の二乗に一致することも検査する。
- `repeatability.csv` では系列・入力・条件ごとに標準試行の到達反復を比較する。
  `same` は全試行で同じ反復に到達、`missed` は全て未到達、`changed` は一部だけ
  未到達または到達反復が異なることを表す。独立起動の数は `starts` に記録する。

## 個別の起動を再現する

`launch/measure` はこの測定機（物理18コア、論理CPUの番号は0〜17と18〜35）で
1起動分を再実行するためのスクリプト。入力ファイルと PAO/VPS は最初に照合する。
新しい出力先を使う。同名の実行がある場合はそこで中止する。

```sh
R=benchmarks/results/rtx5080_scf_v10_20261226
(cd "$R" && sha256sum -c --quiet probes.sha256)
sha256sum -c --quiet "$R/materials.sha256"

# NVIDIA HPC SDK と Open MPI の環境。GPU が空いているときに実行
bash "$R/launch/measure" /path/to/cuda/openmx Native-Al108k2T900-D /path/to/new-work
# Intel oneAPI と Intel MPI の環境で CPU の診断を実行
bash "$R/launch/measure" /path/to/cpu/openmx Cpu-Al108k2T900-D /path/to/new-work
```

`Hist-` と `Tune-` は a35c8401 の実行ファイル、残りは第10版の実行ファイルを使う。
いずれも同じビルドの共有ライブラリーと組にする。コンパイラー等は
`launch/host.txt`、実行ファイルと共有ライブラリーのハッシュは `binaries.sha256` にある。
再集計ではこれらのハッシュ、各入力、各ランクの記録、起動内の順番を照合する。
初期の `Hist-` のみランク別記録の導入前で、起動時の設定とログを保存した。
別環境の測定はこの結果ディレクトリと分けて管理する。

## 原記録から検算する場合

上の再集計は `sessions/` に保存した反復系列を使う。さらに元のログを照合するには、
測定時の `inputs/`、`runs/`、`bin/` とリポジトリの PAO / VPS を使う。
`timetable.csv` は開始と終了の記録ファイルの更新日時に依存するため、コピー時は
日時を保存する。以下は測定機のリポジトリのルートで実行する Bash の例。
空の一時ディレクトリで検算し、保存済みの集計や起動条件は変更しない。

```bash
set -euo pipefail
R=benchmarks/results/rtx5080_scf_v10_20261226
R7=benchmarks/results/rtx5080_scf_v7_20261224
W=build/scf-v10-20261226
P=$(mktemp -d)
echo "$P"
(cd "$R" && sha256sum -c --quiet probes.sha256)
sha256sum -c --quiet "$R/materials.sha256"
(cd "$W" && sha256sum -c --quiet "$OLDPWD/$R/binaries.sha256")
cp -a "$R" "$P/check"
python3 tools/harvest_scf_v10.py "$W" "$P/check"
python3 tools/report_scf_v10.py "$P/check" --v7 "$R7"
python3 tools/plot_scf_v10.py "$P/check"
diff -qr "$R" "$P/check"
```

測定機での再生成では表と図まで一致した。他の環境では数値ライブラリーやフォント、
Matplotlib のバージョンによって下位桁や画像ファイルが異なる場合がある。

### 登録、条件選択、既存ログの再分析

引き続き同じシェルで、当時の順序に従って入力、履歴、遮蔽強度、各起動の設定を
再計算する。全条件の比較には参照の再試行も含める。登録表の Cu32・450 K（2×2×2）はパネルと重なり、
追跡では同じ入力を1回だけ使う。Na54 は当初の仕様と再測定用の仕様を共に保存した。

```bash
S="$P/design"
python3 tools/inputs_scf_v10.py "$S/inputs"
for stage in hist tune control sweep choice; do
    python3 tools/plan_scf_v10.py "$stage" "$W" "$S" --v7 "$R7"
done
for stage in Native Cpu Mixed ref blind short iron; do
    python3 tools/design_scf_v10.py "$stage" "$W" "$S"
done
mapfile -t names < <(awk -F, 'NR>1 {print $2}' "$S/registration.csv")
python3 tools/design_scf_v10.py trace "$W" "$S" --systems "${names[@]}"
python3 tools/design_scf_v10.py ref "$W" "$S" --level 2 --systems \
    Al32k2 Al32k2T300 Al32k2T450 Al32k2T600 Al4k3 Al4k3T300 Al4k3cold Fe64k2max360
python3 tools/design_scf_v10.py ref "$W" "$S" --level 3 --systems Al4k3cold
python3 tools/design_scf_v10.py replay "$W" "$S" --systems Na54k2T300
cp -a "$P/check/response-bands.csv" "$P/check/sessions" "$S/"
python3 tools/design_scf_v10.py direction "$W" "$S"
for mode in Native Cpu Mixed DNA; do
    python3 tools/design_scf_v10.py power "$W" "$S" --mode "$mode"
done
for stage in check memory pilot; do
    python3 tools/dna_scf_v10.py "$stage" "$W" "$S"
done
diff -qr "$R/specs" "$S/specs"
for f in controls.json choice.json strengths.csv registration.csv pilot-{Native,Cpu,Mixed,DNA}.json; do
    cmp "$R/$f" "$S/$f"
done
```

次の2件は第7版の DNA の元ログと、以前の Fe64 の元ログも必要になる。
これらは過去の測定の再分析であり、第10版の独立起動には含めない。

```bash
python3 tools/dna_scf_v10.py past build/scf-v7-20261224 "$S" --v7 "$R7"
python3 tools/reanalyze_scf_v10.py "$R7" build/scf-five-v3-20261220/times "$S"
for f in v7-dna-memory.csv v7-metrics.csv old-fe.csv old-fe-steps.json.gz; do
    cmp "$R/$f" "$S/$f"
done
```
